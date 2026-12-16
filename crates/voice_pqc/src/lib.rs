//! Unified Pure-Rust Hybrid Post-Quantum Lattice Cryptography for Voice (`rlib` + `cdylib`):
//!   - Key Exchange: X25519 + NIST FIPS 203 ML-KEM-1024 (Category 5 Module-Lattice KEM)
//!   - Hybrid Combiner: NIST SP 800-227 / X-Wing-style SHA3-256 combiner + transcript-bound HKDF-SHA256
//!   - Transport AEAD: Zero-allocation in-place hardware AES-NI AES-256-GCM with 8-byte header AAD,
//!     single-syscall coalesced framing, monotonic nonces, and automatic SHA3-256 forward-secrecy
//!     key ratcheting every 65,536 frames
//!   - Biometric Voice Vault: X-Wing (X25519 + ML-KEM-1024) + AES-256-GCM confidentiality +
//!     NIST FIPS 204 ML-DSA-87 (Category 5 Module-Lattice) digital signature + Windows DPAPI
//!   - Python Worker Binding (`voice_pqc.dll` cdylib): Runs the exact same pure-Rust crypto & socket
//!     transport on the Python side too — zero OpenSSL C surface, zero key bytes in Python GC memory,
//!     and automatic GIL release during encrypted I/O!

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use aes_gcm::aead::{Aead, AeadInPlace, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce, Tag};
use anyhow::{anyhow, bail, Context, Result};
use fips203::ml_kem_1024;
use fips203::traits::{Decaps, Encaps, KeyGen as KemKeyGen, SerDes as KemSerDes};
use fips204::ml_dsa_87;
use fips204::traits::{KeyGen as DsaKeyGen, Signer, Verifier};
use hkdf::Hkdf;
use rand_core::{OsRng, RngCore};
use sha2::Sha256;
use sha3::{Digest, Sha3_256};
use windows::Win32::Foundation::{LocalFree, HLOCAL};
use windows::Win32::Security::Cryptography::{
    CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
};
use x25519_dalek::{EphemeralSecret, PublicKey as X25519PublicKey, StaticSecret};
use zeroize::Zeroize;

pub const PQC_SUITE_ID: &str = "XWING-X25519-MLKEM1024-V2";
pub const PQC_DISPLAY_NAME: &str = "Pure-Rust X-Wing X25519+ML-KEM-1024 · ML-DSA-87 · AES-256-GCM";

pub const MSG_EVENT_JSON: u8 = 0x04;
pub const MSG_PQ_HANDSHAKE: u8 = 0x05;
pub const ENC_FLAG: u8 = 0x80;

pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
const GCM_TAG_LEN: usize = 16;

const X25519_PK_LEN: usize = 32;
const MLKEM1024_EK_LEN: usize = ml_kem_1024::EK_LEN; // 1568
const MLKEM1024_CT_LEN: usize = ml_kem_1024::CT_LEN; // 1568
const MLDSA87_SIG_LEN: usize = ml_dsa_87::SIG_LEN; // 4627
const HANDSHAKE_SRV_LEN: usize = X25519_PK_LEN + MLKEM1024_EK_LEN; // 1600
const HANDSHAKE_CLI_LEN: usize = X25519_PK_LEN + MLKEM1024_CT_LEN; // 1600

const XWING_LABEL: &[u8] = b"Voice-XWing-MLKEM1024-v2";
const TRANSCRIPT_PREFIX: &[u8] = b"Voice-PQC-v2";
const HKDF_INFO_SESSION: &[u8] = b"voice-pqc-session-keys-v2";
const RATCHET_KEY_LABEL: &[u8] = b"Voice-PQC-Ratchet-Key-v2";
const RATCHET_IV_LABEL: &[u8] = b"Voice-PQC-Ratchet-IV-v2";
const KEY_BLOCK_LEN: usize = 104;
pub const RATCHET_INTERVAL: u64 = 65_536;

const VAULT_MAGIC_V2: &[u8; 4] = b"VPQ2";
const VAULT_DPAPI_ENTROPY: &[u8] = b"Voice-PQC-Vault-Key-v2";
const VAULT_MLDSA_CTX: &[u8] = b"Voice-Vault-MLDSA87-v2";
const VAULT_SEED_LEN: usize = 128; // x25519_sk(32) || mlkem_d(32) || mlkem_z(32) || mldsa_xi(32)
const VAULT_HDR_LEN: usize = 4 + 4 + X25519_PK_LEN + MLKEM1024_CT_LEN + 12; // 1620

/// Generates a 256-bit cryptographically random session token from the OS CSPRNG (64 hex chars).
pub fn generate_session_token() -> String {
    let mut raw = [0u8; 32];
    OsRng.fill_bytes(&mut raw);
    let mut hex = String::with_capacity(64);
    for b in raw {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    raw.zeroize();
    hex
}

/// Constant-time equality check for authentication tags, tokens, and digests.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn write_raw_frame(w: &mut impl Write, msg_type: u8, channel: u8, payload: &[u8]) -> Result<()> {
    let mut buf = Vec::with_capacity(8 + payload.len());
    let mut hdr = [0u8; 8];
    hdr[0] = msg_type;
    hdr[1] = channel;
    let len = payload.len() as u32;
    hdr[4..8].copy_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(payload);
    w.write_all(&buf)?;
    Ok(())
}

fn read_raw_frame(r: &mut impl Read, buf: &mut Vec<u8>) -> Result<(u8, u8)> {
    let mut hdr = [0u8; 8];
    r.read_exact(&mut hdr)?;
    let msg_type = hdr[0];
    let channel = hdr[1];
    let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if len > MAX_FRAME_BYTES {
        bail!("wire frame too large: {len} bytes");
    }
    buf.resize(len, 0);
    if len > 0 {
        r.read_exact(buf)?;
    }
    Ok((msg_type, channel))
}

fn ratchet_key_and_iv(cur_key: &[u8; 32], epoch: u64) -> ([u8; 32], [u8; 4]) {
    let ep = epoch.to_le_bytes();
    let mut hk = Sha3_256::new();
    hk.update(RATCHET_KEY_LABEL);
    hk.update(cur_key);
    hk.update(ep);
    let next_key: [u8; 32] = hk.finalize().into();

    let mut hi = Sha3_256::new();
    hi.update(RATCHET_IV_LABEL);
    hi.update(cur_key);
    hi.update(ep);
    let iv_full = hi.finalize();
    let mut next_iv = [0u8; 4];
    next_iv.copy_from_slice(&iv_full[..4]);
    (next_key, next_iv)
}

struct DerivedSessionKeys {
    key_r2p: [u8; 32],
    key_p2r: [u8; 32],
    iv_r2p: [u8; 4],
    iv_p2r: [u8; 4],
    confirm: [u8; 32],
}

impl Drop for DerivedSessionKeys {
    fn drop(&mut self) {
        self.key_r2p.zeroize();
        self.key_p2r.zeroize();
        self.iv_r2p.zeroize();
        self.iv_p2r.zeroize();
        self.confirm.zeroize();
    }
}

fn derive_session_keys(
    token: &str,
    x_pk_s: &[u8; 32],
    x_pk_c: &[u8; 32],
    pq_ek_s: &[u8],
    pq_ct: &[u8],
    ss_pq: &[u8; 32],
    ss_x: &[u8; 32],
) -> Result<DerivedSessionKeys> {
    if ct_eq(ss_x, &[0u8; 32]) {
        bail!("rejected low-order X25519 shared secret");
    }

    // NIST SP 800-227 / X-Wing IND-CCA SHA3-256 Hybrid Combiner
    let mut comb = Sha3_256::new();
    comb.update(ss_pq);
    comb.update(ss_x);
    comb.update(x_pk_c);
    comb.update(x_pk_s);
    comb.update(XWING_LABEL);
    let mut ss_hybrid: [u8; 32] = comb.finalize().into();

    // Full handshake transcript binding via Keccak SHA3-256
    let mut hasher = Sha3_256::new();
    hasher.update(TRANSCRIPT_PREFIX);
    hasher.update(token.as_bytes());
    hasher.update(x_pk_s);
    hasher.update(x_pk_c);
    hasher.update(pq_ek_s);
    hasher.update(pq_ct);
    let salt = hasher.finalize();

    let hk = Hkdf::<Sha256>::new(Some(&salt), &ss_hybrid);
    ss_hybrid.zeroize();
    let mut okm = [0u8; KEY_BLOCK_LEN];
    hk.expand(HKDF_INFO_SESSION, &mut okm)
        .map_err(|_| anyhow!("HKDF-SHA256 expand failed"))?;

    let mut out = DerivedSessionKeys {
        key_r2p: [0u8; 32],
        key_p2r: [0u8; 32],
        iv_r2p: [0u8; 4],
        iv_p2r: [0u8; 4],
        confirm: [0u8; 32],
    };
    out.key_r2p.copy_from_slice(&okm[0..32]);
    out.key_p2r.copy_from_slice(&okm[32..64]);
    out.iv_r2p.copy_from_slice(&okm[64..68]);
    out.iv_p2r.copy_from_slice(&okm[68..72]);
    out.confirm.copy_from_slice(&okm[72..104]);
    okm.zeroize();
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Encrypted Bidirectional Transport (Zero-Alloc In-Place AES-256-GCM + Forward-Secrecy Ratchet)

pub struct PqWriter<W: Write> {
    inner: W,
    cur_key: [u8; 32],
    cipher: Aes256Gcm,
    iv_prefix: [u8; 4],
    seq: u64,
    epoch: u64,
    ratchet_interval: u64,
    tx_buf: Vec<u8>,
}

impl<W: Write> Drop for PqWriter<W> {
    fn drop(&mut self) {
        self.cur_key.zeroize();
        self.iv_prefix.zeroize();
        self.tx_buf.zeroize();
    }
}

impl<W: Write> PqWriter<W> {
    fn new(inner: W, key: &[u8; 32], iv_prefix: [u8; 4], ratchet_interval: u64) -> Self {
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
        Self {
            inner,
            cur_key: *key,
            cipher,
            iv_prefix,
            seq: 0,
            epoch: 0,
            ratchet_interval: ratchet_interval.max(1),
            tx_buf: Vec::with_capacity(4096),
        }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    fn maybe_ratchet(&mut self) {
        if self.seq >= self.ratchet_interval {
            let (next_key, next_iv) = ratchet_key_and_iv(&self.cur_key, self.epoch);
            self.cur_key.zeroize();
            self.cur_key = next_key;
            self.cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&self.cur_key));
            self.iv_prefix = next_iv;
            self.seq = 0;
            self.epoch += 1;
        }
    }

    pub fn write_frame(&mut self, msg_type: u8, channel: u8, plaintext: &[u8]) -> Result<()> {
        if msg_type & ENC_FLAG != 0 {
            bail!("invalid plaintext frame type 0x{msg_type:02x}");
        }
        let ct_len = plaintext
            .len()
            .checked_add(GCM_TAG_LEN)
            .ok_or_else(|| anyhow!("frame length overflow"))?;
        if plaintext.len() > MAX_FRAME_BYTES {
            bail!("outbound frame too large: {} bytes", plaintext.len());
        }
        self.maybe_ratchet();

        let mut hdr = [0u8; 8];
        hdr[0] = msg_type | ENC_FLAG;
        hdr[1] = channel;
        hdr[4..8].copy_from_slice(&(ct_len as u32).to_le_bytes());

        let mut nonce = [0u8; 12];
        nonce[..4].copy_from_slice(&self.iv_prefix);
        nonce[4..12].copy_from_slice(&self.seq.to_le_bytes());
        self.seq += 1;

        self.tx_buf.clear();
        self.tx_buf.reserve(8 + ct_len);
        self.tx_buf.extend_from_slice(&hdr);
        self.tx_buf.extend_from_slice(plaintext);
        let tag = self
            .cipher
            .encrypt_in_place_detached(Nonce::from_slice(&nonce), &hdr, &mut self.tx_buf[8..])
            .map_err(|_| anyhow!("AES-256-GCM encryption failed"))?;
        self.tx_buf.extend_from_slice(&tag);
        self.inner.write_all(&self.tx_buf)?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()?;
        Ok(())
    }
}

impl PqWriter<TcpStream> {
    pub fn shutdown(&self) {
        let _ = self.inner.shutdown(Shutdown::Both);
    }
}

pub struct PqReader<R: Read> {
    inner: R,
    cur_key: [u8; 32],
    cipher: Aes256Gcm,
    iv_prefix: [u8; 4],
    seq: u64,
    epoch: u64,
    ratchet_interval: u64,
}

impl<R: Read> Drop for PqReader<R> {
    fn drop(&mut self) {
        self.cur_key.zeroize();
        self.iv_prefix.zeroize();
    }
}

impl<R: Read> PqReader<R> {
    fn new(inner: R, key: &[u8; 32], iv_prefix: [u8; 4], ratchet_interval: u64) -> Self {
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
        Self {
            inner,
            cur_key: *key,
            cipher,
            iv_prefix,
            seq: 0,
            epoch: 0,
            ratchet_interval: ratchet_interval.max(1),
        }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    fn maybe_ratchet(&mut self) {
        if self.seq >= self.ratchet_interval {
            let (next_key, next_iv) = ratchet_key_and_iv(&self.cur_key, self.epoch);
            self.cur_key.zeroize();
            self.cur_key = next_key;
            self.cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&self.cur_key));
            self.iv_prefix = next_iv;
            self.seq = 0;
            self.epoch += 1;
        }
    }

    pub fn read_frame(&mut self, out: &mut Vec<u8>) -> Result<(u8, u8)> {
        let mut hdr = [0u8; 8];
        self.inner.read_exact(&mut hdr)?;
        let enc_type = hdr[0];
        let channel = hdr[1];
        if enc_type & ENC_FLAG == 0 {
            bail!("rejected unencrypted wire frame 0x{enc_type:02x} on PQC channel");
        }
        let ct_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if ct_len < GCM_TAG_LEN || ct_len > MAX_FRAME_BYTES + GCM_TAG_LEN {
            bail!("invalid encrypted frame length: {ct_len}");
        }
        let pt_len = ct_len - GCM_TAG_LEN;
        out.resize(ct_len, 0);
        self.inner.read_exact(out)?;

        self.maybe_ratchet();
        let mut nonce = [0u8; 12];
        nonce[..4].copy_from_slice(&self.iv_prefix);
        nonce[4..12].copy_from_slice(&self.seq.to_le_bytes());
        self.seq += 1;

        let mut tag_bytes = [0u8; GCM_TAG_LEN];
        tag_bytes.copy_from_slice(&out[pt_len..]);
        out.truncate(pt_len);
        self.cipher
            .decrypt_in_place_detached(
                Nonce::from_slice(&nonce),
                &hdr,
                out,
                Tag::from_slice(&tag_bytes),
            )
            .map_err(|_| {
                out.clear();
                anyhow!("AES-256-GCM authentication failed (tampered or out-of-order frame)")
            })?;
        Ok((enc_type & 0x7F, channel))
    }
}

impl PqReader<TcpStream> {
    pub fn set_read_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        self.inner.set_read_timeout(dur)
    }
}

// ---------------------------------------------------------------------------------------------
// Server & Client Hybrid X-Wing (X25519 + NIST FIPS 203 ML-KEM-1024) Handshakes

pub fn server_handshake(
    stream: TcpStream,
    token: &str,
) -> Result<(PqWriter<TcpStream>, PqReader<TcpStream>)> {
    server_handshake_with_ratchet(stream, token, RATCHET_INTERVAL)
}

pub fn server_handshake_with_ratchet(
    mut stream: TcpStream,
    token: &str,
    ratchet_interval: u64,
) -> Result<(PqWriter<TcpStream>, PqReader<TcpStream>)> {
    let mut reader_sock = stream.try_clone().context("cloning PQC socket")?;

    let mut buf = Vec::with_capacity(2048);
    let (t, _) = read_raw_frame(&mut reader_sock, &mut buf).context("reading worker auth hello")?;
    if t != MSG_EVENT_JSON {
        bail!("unexpected handshake frame type 0x{t:02x}");
    }
    let auth_val: serde_json::Value = serde_json::from_slice(&buf)?;
    let got_token = auth_val.get("auth").and_then(|v| v.as_str()).unwrap_or("");
    if !ct_eq(got_token.as_bytes(), token.as_bytes()) {
        bail!("translator worker auth token mismatch");
    }
    let got_suite = auth_val.get("pq_hello").and_then(|v| v.as_str()).unwrap_or("");
    if got_suite != PQC_SUITE_ID {
        bail!("translator worker missing required PQC suite {PQC_SUITE_ID} (got '{got_suite}')");
    }

    let x_sk_s = EphemeralSecret::random_from_rng(OsRng);
    let x_pk_s = X25519PublicKey::from(&x_sk_s).to_bytes();

    let (pq_ek_s, pq_dk_s) = ml_kem_1024::KG::try_keygen()
        .map_err(|e| anyhow!("ML-KEM-1024 keygen failed: {e}"))?;
    let pq_ek_bytes = pq_ek_s.into_bytes();

    let mut srv_hello = Vec::with_capacity(HANDSHAKE_SRV_LEN);
    srv_hello.extend_from_slice(&x_pk_s);
    srv_hello.extend_from_slice(&pq_ek_bytes);
    write_raw_frame(&mut stream, MSG_PQ_HANDSHAKE, 0, &srv_hello)?;
    stream.flush()?;

    let (ht, hch) =
        read_raw_frame(&mut reader_sock, &mut buf).context("reading PQC client key exchange")?;
    if ht != MSG_PQ_HANDSHAKE || hch != 1 || buf.len() != HANDSHAKE_CLI_LEN {
        bail!("invalid PQC client handshake frame: type=0x{ht:02x} ch={hch} len={}", buf.len());
    }
    let x_pk_c: [u8; 32] = buf[..X25519_PK_LEN].try_into().unwrap();
    let pq_ct_arr: [u8; MLKEM1024_CT_LEN] = buf[X25519_PK_LEN..].try_into().unwrap();

    let mut ss_x = x_sk_s.diffie_hellman(&X25519PublicKey::from(x_pk_c)).to_bytes();
    let pq_ct = ml_kem_1024::CipherText::try_from_bytes(pq_ct_arr)
        .map_err(|e| anyhow!("invalid ML-KEM-1024 ciphertext: {e}"))?;
    let mut ss_pq = pq_dk_s
        .try_decaps(&pq_ct)
        .map_err(|e| anyhow!("ML-KEM-1024 decaps failed: {e}"))?
        .into_bytes();

    let keys =
        derive_session_keys(token, &x_pk_s, &x_pk_c, &pq_ek_bytes, &pq_ct_arr, &ss_pq, &ss_x);
    ss_x.zeroize();
    ss_pq.zeroize();
    let keys = keys?;

    let mut pq_writer = PqWriter::new(stream, &keys.key_r2p, keys.iv_r2p, ratchet_interval);
    let mut pq_reader = PqReader::new(reader_sock, &keys.key_p2r, keys.iv_p2r, ratchet_interval);

    let (ct_type, ct_ch) = pq_reader
        .read_frame(&mut buf)
        .context("reading encrypted PQC client confirmation")?;
    if ct_type != MSG_PQ_HANDSHAKE || ct_ch != 2 || !ct_eq(&buf, &keys.confirm) {
        bail!("PQC mutual key confirmation mismatch");
    }
    pq_writer.write_frame(MSG_PQ_HANDSHAKE, 3, &keys.confirm)?;
    pq_writer.flush()?;

    Ok((pq_writer, pq_reader))
}

pub fn client_handshake_with_ratchet(
    mut stream: TcpStream,
    token: &str,
    ratchet_interval: u64,
) -> Result<(PqWriter<TcpStream>, PqReader<TcpStream>)> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut reader_sock = stream.try_clone().context("cloning client PQC socket")?;

    // 1. Send auth token + suite announcement
    let hello = serde_json::json!({ "auth": token, "pq_hello": PQC_SUITE_ID }).to_string();
    write_raw_frame(&mut stream, MSG_EVENT_JSON, 0, hello.as_bytes())?;
    stream.flush()?;

    // 2. Receive Server ephemeral X25519 PK || ML-KEM-1024 Encapsulation Key
    let mut buf = Vec::with_capacity(2048);
    let (ht, hch) =
        read_raw_frame(&mut reader_sock, &mut buf).context("reading PQC server key exchange")?;
    if ht != MSG_PQ_HANDSHAKE || hch != 0 || buf.len() != HANDSHAKE_SRV_LEN {
        bail!("unexpected PQC server hello: type=0x{ht:02x} ch={hch} len={}", buf.len());
    }
    let x_pk_s: [u8; 32] = buf[..X25519_PK_LEN].try_into().unwrap();
    let pq_ek_arr: [u8; MLKEM1024_EK_LEN] = buf[X25519_PK_LEN..].try_into().unwrap();

    // 3. Ephemeral X25519 ECDH + NIST FIPS 203 ML-KEM-1024 encapsulation
    let x_sk_c = EphemeralSecret::random_from_rng(OsRng);
    let x_pk_c = X25519PublicKey::from(&x_sk_c).to_bytes();
    let mut ss_x = x_sk_c.diffie_hellman(&X25519PublicKey::from(x_pk_s)).to_bytes();

    let pq_ek = ml_kem_1024::EncapsKey::try_from_bytes(pq_ek_arr)
        .map_err(|e| anyhow!("invalid ML-KEM-1024 public key: {e}"))?;
    let (ss_pq_obj, pq_ct_obj) = pq_ek
        .try_encaps()
        .map_err(|e| anyhow!("ML-KEM-1024 encaps failed: {e}"))?;
    let mut ss_pq = ss_pq_obj.into_bytes();
    let pq_ct_arr = pq_ct_obj.into_bytes();

    let mut cli_hello = Vec::with_capacity(HANDSHAKE_CLI_LEN);
    cli_hello.extend_from_slice(&x_pk_c);
    cli_hello.extend_from_slice(&pq_ct_arr);
    write_raw_frame(&mut stream, MSG_PQ_HANDSHAKE, 1, &cli_hello)?;
    stream.flush()?;

    // 4. Derive bidirectional X-Wing + HKDF-SHA256 keys (client sends on p2r, reads on r2p)
    let keys =
        derive_session_keys(token, &x_pk_s, &x_pk_c, &pq_ek_arr, &pq_ct_arr, &ss_pq, &ss_x);
    ss_x.zeroize();
    ss_pq.zeroize();
    let keys = keys?;

    let mut pq_writer = PqWriter::new(stream, &keys.key_p2r, keys.iv_p2r, ratchet_interval);
    let mut pq_reader = PqReader::new(reader_sock, &keys.key_r2p, keys.iv_r2p, ratchet_interval);

    // 5. Mutual encrypted key confirmation
    pq_writer.write_frame(MSG_PQ_HANDSHAKE, 2, &keys.confirm)?;
    pq_writer.flush()?;
    let (rt, rch) = pq_reader
        .read_frame(&mut buf)
        .context("reading encrypted PQC server confirmation")?;
    if rt != MSG_PQ_HANDSHAKE || rch != 3 || !ct_eq(&buf, &keys.confirm) {
        bail!("PQC mutual key confirmation failed (possible MITM or key mismatch)");
    }

    Ok((pq_writer, pq_reader))
}

// ---------------------------------------------------------------------------------------------
// Safe C-ABI FFI for voice_pqc.dll (Loaded by Python worker via built-in ctypes — zero keys in Python!)

pub struct PqClientHandle {
    writer: Mutex<PqWriter<TcpStream>>,
    reader: Mutex<(PqReader<TcpStream>, Vec<u8>)>,
}

fn write_err(err_buf: *mut u8, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf, n);
        *err_buf.add(n) = 0;
    }
}

#[no_mangle]
pub extern "C" fn voice_pqc_connect(
    port: u16,
    token_ptr: *const u8,
    token_len: usize,
    ratchet_interval: u64,
    err_buf: *mut u8,
    err_cap: usize,
) -> *mut PqClientHandle {
    let res = std::panic::catch_unwind(|| -> Result<*mut PqClientHandle> {
        if token_ptr.is_null() || token_len == 0 || token_len > 256 {
            bail!("invalid PQC token pointer or length");
        }
        let token_bytes = unsafe { std::slice::from_raw_parts(token_ptr, token_len) };
        let token = std::str::from_utf8(token_bytes).context("token is not valid UTF-8")?;
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(10))
            .context("TCP connect to local Voice server failed")?;
        let interval = if ratchet_interval == 0 {
            RATCHET_INTERVAL
        } else {
            ratchet_interval
        };
        let (writer, reader) = client_handshake_with_ratchet(stream, token, interval)?;
        reader.set_read_timeout(Some(Duration::from_millis(500)))?;
        let handle = Box::new(PqClientHandle {
            writer: Mutex::new(writer),
            reader: Mutex::new((reader, Vec::with_capacity(65536))),
        });
        Ok(Box::into_raw(handle))
    });
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            write_err(err_buf, err_cap, &format!("{e:#}"));
            std::ptr::null_mut()
        }
        Err(_) => {
            write_err(err_buf, err_cap, "unexpected panic in voice_pqc_connect");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn voice_pqc_set_read_timeout_ms(h: *mut PqClientHandle, timeout_ms: u32) -> i32 {
    if h.is_null() {
        return -1;
    }
    std::panic::catch_unwind(|| {
        let handle = unsafe { &*h };
        let dur = if timeout_ms == 0 {
            None
        } else {
            Some(Duration::from_millis(timeout_ms as u64))
        };
        match handle.reader.lock() {
            Ok(g) => {
                if g.0.set_read_timeout(dur).is_ok() {
                    0
                } else {
                    -1
                }
            }
            Err(_) => -1,
        }
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn voice_pqc_send_frame(
    h: *mut PqClientHandle,
    msg_type: u8,
    channel: u8,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    if h.is_null() || (data_len > 0 && data_ptr.is_null()) {
        return -1;
    }
    std::panic::catch_unwind(|| {
        let handle = unsafe { &*h };
        let data = if data_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(data_ptr, data_len) }
        };
        match handle.writer.lock() {
            Ok(mut w) => {
                if w.write_frame(msg_type, channel, data).is_ok() {
                    0
                } else {
                    -1
                }
            }
            Err(_) => -1,
        }
    })
    .unwrap_or(-1)
}

/// Reads & decrypts one PQC frame into internal reusable Rust buffer.
/// Returns: `1` = frame ready (`*out_ptr`, `*out_len`), `0` = EOF, `-2` = timeout, `-1` = error/tamper.
#[no_mangle]
pub extern "C" fn voice_pqc_read_frame(
    h: *mut PqClientHandle,
    out_type: *mut u8,
    out_ch: *mut u8,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
) -> i32 {
    if h.is_null()
        || out_type.is_null()
        || out_ch.is_null()
        || out_ptr.is_null()
        || out_len.is_null()
    {
        return -1;
    }
    std::panic::catch_unwind(|| {
        let handle = unsafe { &*h };
        let Ok(mut guard) = handle.reader.lock() else {
            return -1;
        };
        let (ref mut reader, ref mut buf) = *guard;
        match reader.read_frame(buf) {
            Ok((t, ch)) => {
                unsafe {
                    *out_type = t;
                    *out_ch = ch;
                    *out_ptr = buf.as_ptr();
                    *out_len = buf.len();
                }
                1
            }
            Err(e) => {
                if let Some(ioe) = e.downcast_ref::<std::io::Error>() {
                    match ioe.kind() {
                        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => return -2,
                        std::io::ErrorKind::UnexpectedEof
                        | std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::ConnectionAborted => return 0,
                        _ => {}
                    }
                }
                -1
            }
        }
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn voice_pqc_close(h: *mut PqClientHandle) {
    if h.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let handle = unsafe { Box::from_raw(h) };
        if let Ok(w) = handle.writer.lock() {
            w.shutdown();
        }
        drop(handle); // Automatically zeroizes all session keys & buffers!
    });
}

// ---------------------------------------------------------------------------------------------
// Windows DPAPI Helpers (User-Account-Bound Persistent Key Sealing)

fn dpapi_protect(plain: &[u8], entropy: &[u8]) -> Result<Vec<u8>> {
    unsafe {
        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: plain.len() as u32,
            pbData: plain.as_ptr() as *mut u8,
        };
        let ent_blob = CRYPT_INTEGER_BLOB {
            cbData: entropy.len() as u32,
            pbData: entropy.as_ptr() as *mut u8,
        };
        let mut out_blob = CRYPT_INTEGER_BLOB::default();
        CryptProtectData(
            &in_blob,
            windows::core::PCWSTR::null(),
            Some(&ent_blob),
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
        .context("Windows DPAPI CryptProtectData failed")?;
        let slice = std::slice::from_raw_parts_mut(out_blob.pbData, out_blob.cbData as usize);
        let vec = slice.to_vec();
        slice.zeroize();
        let _ = LocalFree(Some(HLOCAL(out_blob.pbData as *mut _)));
        Ok(vec)
    }
}

fn dpapi_unprotect(cipher: &[u8], entropy: &[u8]) -> Result<Vec<u8>> {
    unsafe {
        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: cipher.len() as u32,
            pbData: cipher.as_ptr() as *mut u8,
        };
        let ent_blob = CRYPT_INTEGER_BLOB {
            cbData: entropy.len() as u32,
            pbData: entropy.as_ptr() as *mut u8,
        };
        let mut out_blob = CRYPT_INTEGER_BLOB::default();
        CryptUnprotectData(
            &in_blob,
            None,
            Some(&ent_blob),
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
        .context("Windows DPAPI CryptUnprotectData failed")?;
        let slice = std::slice::from_raw_parts_mut(out_blob.pbData, out_blob.cbData as usize);
        let vec = slice.to_vec();
        // Scrub raw DPAPI plaintext buffer before returning it to the Windows heap.
        slice.zeroize();
        let _ = LocalFree(Some(HLOCAL(out_blob.pbData as *mut _)));
        Ok(vec)
    }
}

/// Process-wide serializer for PQC vault key & ciphertext file I/O so concurrent
/// readers/writers can never race on atomic temp files or key creation.
static VAULT_IO_LOCK: Mutex<()> = Mutex::new(());

fn write_atomic_synced(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(p) = path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("vault");
    let tmp = path.with_file_name(format!("{file_name}.{}.tmp", std::process::id()));
    let write_res = (|| -> Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Hybrid Post-Quantum Encrypted & ML-DSA-87 Signed Biometric Voice Vault (VPQ2)

pub struct PqVoiceVault {
    key_path: PathBuf,
    vault_path: PathBuf,
    legacy_wav_path: PathBuf,
}

impl PqVoiceVault {
    pub fn new(app_dir: &Path) -> Self {
        Self {
            key_path: app_dir.join("voice_pqc_v2.key"),
            vault_path: app_dir.join("voice_clone_ref.pqenc"),
            legacy_wav_path: app_dir.join("voice_clone_ref.wav"),
        }
    }

    pub fn vault_path(&self) -> &Path {
        &self.vault_path
    }

    pub fn probe(&self) -> (bool, f32) {
        let Ok(bytes) = std::fs::read(&self.vault_path) else {
            return (false, 0.0);
        };
        if bytes.len() < VAULT_HDR_LEN + GCM_TAG_LEN + MLDSA87_SIG_LEN
            || &bytes[..4] != VAULT_MAGIC_V2
        {
            return (false, 0.0);
        }
        let dur = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if dur.is_finite() && dur >= 0.0 {
            (true, dur)
        } else {
            (true, 0.0)
        }
    }

    /// Read an existing DPAPI-sealed master seed strictly read-only.
    /// NEVER generates or overwrites `self.key_path` if the file is missing or unreadable!
    fn load_existing_seed(&self) -> Result<[u8; VAULT_SEED_LEN]> {
        let blob = std::fs::read(&self.key_path)
            .with_context(|| format!("failed to read PQC vault key {}", self.key_path.display()))?;
        let mut plain = dpapi_unprotect(&blob, VAULT_DPAPI_ENTROPY)
            .context("failed to unprotect existing PQC vault key via Windows DPAPI")?;
        if plain.len() != VAULT_SEED_LEN {
            let len = plain.len();
            plain.zeroize();
            bail!("corrupt PQC vault key length: expected {VAULT_SEED_LEN}, got {len}");
        }
        let mut seed = [0u8; VAULT_SEED_LEN];
        seed.copy_from_slice(&plain);
        plain.zeroize();
        Ok(seed)
    }

    /// Load existing master seed, or create a fresh one ONLY when `self.key_path` does not exist
    /// (`ErrorKind::NotFound`). Transient I/O / AV lock / DPAPI errors NEVER overwrite an existing key!
    fn load_or_create_seed(&self) -> Result<[u8; VAULT_SEED_LEN]> {
        match std::fs::read(&self.key_path) {
            Ok(blob) => {
                let mut plain = dpapi_unprotect(&blob, VAULT_DPAPI_ENTROPY)
                    .context("existing PQC vault key failed DPAPI unprotect; refusing to overwrite")?;
                if plain.len() != VAULT_SEED_LEN {
                    let len = plain.len();
                    plain.zeroize();
                    bail!("existing PQC vault key has invalid length {len}; refusing to overwrite");
                }
                let mut seed = [0u8; VAULT_SEED_LEN];
                seed.copy_from_slice(&plain);
                plain.zeroize();
                Ok(seed)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut seed = [0u8; VAULT_SEED_LEN];
                OsRng.fill_bytes(&mut seed);
                let blob = dpapi_protect(&seed, VAULT_DPAPI_ENTROPY)?;
                write_atomic_synced(&self.key_path, &blob)?;
                Ok(seed)
            }
            Err(e) => Err(anyhow!(
                "refusing to regenerate PQC vault key after read error on {}: {e}",
                self.key_path.display()
            )),
        }
    }

    fn derive_vault_aead_key(
        x_pk_eph: &[u8; 32],
        x_pk_vault: &[u8; 32],
        pq_ct: &[u8; MLKEM1024_CT_LEN],
        ss_pq: &[u8; 32],
        ss_x: &[u8; 32],
    ) -> Result<[u8; 32]> {
        if ct_eq(ss_x, &[0u8; 32]) {
            bail!("rejected low-order vault X25519 secret");
        }
        let mut comb = Sha3_256::new();
        comb.update(ss_pq);
        comb.update(ss_x);
        comb.update(x_pk_eph);
        comb.update(x_pk_vault);
        comb.update(b"Voice-Vault-XWing-v2");
        let mut ss_hybrid: [u8; 32] = comb.finalize().into();

        let mut h = Sha3_256::new();
        h.update(b"Voice-Vault-Salt-v2");
        h.update(x_pk_eph);
        h.update(pq_ct);
        let salt = h.finalize();

        let hk = Hkdf::<Sha256>::new(Some(&salt), &ss_hybrid);
        ss_hybrid.zeroize();
        let mut key = [0u8; 32];
        hk.expand(b"voice-vault-aes256gcm-v2", &mut key)
            .map_err(|_| anyhow!("vault HKDF failed"))?;
        Ok(key)
    }

    pub fn seal_bytes(&self, audio_bytes: &[u8], duration_s: f32) -> Result<()> {
        let _io_guard = VAULT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        self.seal_bytes_locked(audio_bytes, duration_s)
    }

    fn seal_bytes_locked(&self, audio_bytes: &[u8], duration_s: f32) -> Result<()> {
        let mut seed = self.load_or_create_seed()?;
        let mut x_sk_bytes = [0u8; 32];
        let mut d = [0u8; 32];
        let mut z = [0u8; 32];
        let mut xi = [0u8; 32];
        x_sk_bytes.copy_from_slice(&seed[0..32]);
        d.copy_from_slice(&seed[32..64]);
        z.copy_from_slice(&seed[64..96]);
        xi.copy_from_slice(&seed[96..128]);
        seed.zeroize();

        let x_static = StaticSecret::from(x_sk_bytes);
        x_sk_bytes.zeroize();
        let x_pk_vault = X25519PublicKey::from(&x_static);
        let x_pk_vault_bytes = x_pk_vault.to_bytes();
        let (pq_ek_vault, _pq_dk_vault) = ml_kem_1024::KG::keygen_from_seed(d, z);
        d.zeroize();
        z.zeroize();
        let (_dsa_pk, dsa_sk) = ml_dsa_87::KG::keygen_from_seed(&xi);
        xi.zeroize();

        let x_eph = EphemeralSecret::random_from_rng(OsRng);
        let x_pk_eph = X25519PublicKey::from(&x_eph).to_bytes();
        let mut ss_x = x_eph.diffie_hellman(&x_pk_vault).to_bytes();

        let (ss_pq_obj, pq_ct_obj) = pq_ek_vault
            .try_encaps()
            .map_err(|e| anyhow!("vault ML-KEM-1024 encaps failed: {e}"))?;
        let mut ss_pq = ss_pq_obj.into_bytes();
        let pq_ct = pq_ct_obj.into_bytes();

        let mut file_key =
            Self::derive_vault_aead_key(&x_pk_eph, &x_pk_vault_bytes, &pq_ct, &ss_pq, &ss_x)?;
        ss_x.zeroize();
        ss_pq.zeroize();

        let mut nonce = [0u8; 12];
        OsRng.fill_bytes(&mut nonce);

        let mut out =
            Vec::with_capacity(VAULT_HDR_LEN + audio_bytes.len() + GCM_TAG_LEN + MLDSA87_SIG_LEN);
        out.extend_from_slice(VAULT_MAGIC_V2);
        out.extend_from_slice(&duration_s.to_le_bytes());
        out.extend_from_slice(&x_pk_eph);
        out.extend_from_slice(&pq_ct);
        out.extend_from_slice(&nonce);
        debug_assert_eq!(out.len(), VAULT_HDR_LEN);

        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&file_key));
        file_key.zeroize();
        let ct = cipher
            .encrypt(Nonce::from_slice(&nonce), Payload { msg: audio_bytes, aad: &out })
            .map_err(|_| anyhow!("vault AES-256-GCM encryption failed"))?;
        out.extend_from_slice(&ct);

        let body_digest = Sha3_256::digest(&out);
        let sig = dsa_sk
            .try_sign(&body_digest, VAULT_MLDSA_CTX)
            .map_err(|e| anyhow!("vault ML-DSA-87 sign failed: {e}"))?;
        out.extend_from_slice(&sig);

        write_atomic_synced(&self.vault_path, &out)?;

        if self.legacy_wav_path.is_file() {
            let _ = std::fs::remove_file(&self.legacy_wav_path);
        }
        Ok(())
    }

    pub fn unseal_bytes(&self) -> Result<Option<(Vec<u8>, f32)>> {
        let _io_guard = VAULT_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !self.vault_path.is_file() && self.legacy_wav_path.is_file() {
            let raw = std::fs::read(&self.legacy_wav_path)?;
            let dur = probe_wav_bytes_duration(&raw).unwrap_or(0.0);
            self.seal_bytes_locked(&raw, dur)?;
            log::info!(
                "Migrated legacy voice_clone_ref.wav into PQC Vault ({PQC_DISPLAY_NAME}) & removed plaintext"
            );
            return Ok(Some((raw, dur)));
        }
        if !self.vault_path.is_file() {
            return Ok(None);
        }
        let bytes = std::fs::read(&self.vault_path)?;
        let min_len = VAULT_HDR_LEN + GCM_TAG_LEN + MLDSA87_SIG_LEN;
        if bytes.len() < min_len || &bytes[..4] != VAULT_MAGIC_V2 {
            bail!("corrupt or unrecognized PQC voice vault header");
        }
        let body_len = bytes.len() - MLDSA87_SIG_LEN;
        let body = &bytes[..body_len];
        let sig: [u8; MLDSA87_SIG_LEN] = bytes[body_len..].try_into().unwrap();

        let mut seed = self.load_existing_seed()?;
        let mut x_sk_bytes = [0u8; 32];
        let mut d = [0u8; 32];
        let mut z = [0u8; 32];
        let mut xi = [0u8; 32];
        x_sk_bytes.copy_from_slice(&seed[0..32]);
        d.copy_from_slice(&seed[32..64]);
        z.copy_from_slice(&seed[64..96]);
        xi.copy_from_slice(&seed[96..128]);
        seed.zeroize();

        let (dsa_pk, _dsa_sk) = ml_dsa_87::KG::keygen_from_seed(&xi);
        xi.zeroize();
        let body_digest = Sha3_256::digest(body);
        if !dsa_pk.verify(&body_digest, &sig, VAULT_MLDSA_CTX) {
            x_sk_bytes.zeroize();
            d.zeroize();
            z.zeroize();
            bail!("PQC voice vault ML-DSA-87 post-quantum signature verification FAILED (tampered file)");
        }

        let dur = f32::from_le_bytes([body[4], body[5], body[6], body[7]]);
        let x_pk_eph: [u8; 32] = body[8..40].try_into().unwrap();
        let pq_ct_arr: [u8; MLKEM1024_CT_LEN] = body[40..40 + MLKEM1024_CT_LEN].try_into().unwrap();
        let nonce_off = 40 + MLKEM1024_CT_LEN;
        let nonce: [u8; 12] = body[nonce_off..nonce_off + 12].try_into().unwrap();
        let aad = &body[..VAULT_HDR_LEN];
        let ct = &body[VAULT_HDR_LEN..];

        let x_static = StaticSecret::from(x_sk_bytes);
        x_sk_bytes.zeroize();
        let x_pk_vault_bytes = X25519PublicKey::from(&x_static).to_bytes();
        let mut ss_x = x_static.diffie_hellman(&X25519PublicKey::from(x_pk_eph)).to_bytes();

        let (_pq_ek, pq_dk) = ml_kem_1024::KG::keygen_from_seed(d, z);
        d.zeroize();
        z.zeroize();
        let pq_ct = ml_kem_1024::CipherText::try_from_bytes(pq_ct_arr)
            .map_err(|e| anyhow!("invalid vault ML-KEM-1024 ciphertext: {e}"))?;
        let mut ss_pq = pq_dk
            .try_decaps(&pq_ct)
            .map_err(|e| anyhow!("vault ML-KEM-1024 decaps failed: {e}"))?
            .into_bytes();

        let mut file_key =
            Self::derive_vault_aead_key(&x_pk_eph, &x_pk_vault_bytes, &pq_ct_arr, &ss_pq, &ss_x)?;
        ss_x.zeroize();
        ss_pq.zeroize();

        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&file_key));
        file_key.zeroize();
        let plain = cipher
            .decrypt(Nonce::from_slice(&nonce), Payload { msg: ct, aad })
            .map_err(|_| anyhow!("PQC voice vault AES-256-GCM authentication failed"))?;
        Ok(Some((plain, dur)))
    }

    pub fn clear(&self) {
        let _ = std::fs::remove_file(&self.vault_path);
        let _ = std::fs::remove_file(&self.legacy_wav_path);
    }
}

pub fn probe_wav_bytes_duration(bytes: &[u8]) -> Option<f32> {
    let cur = std::io::Cursor::new(bytes);
    let r = hound::WavReader::new(cur).ok()?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as f32;
    let sr = spec.sample_rate.max(1) as f32;
    Some(r.len() as f32 / (ch * sr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pqc_vault_roundtrip_and_never_overwrites_existing_key() {
        let dir = std::env::temp_dir().join(format!(
            "voice_pqc_vault_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vault = PqVoiceVault::new(&dir);
        let payload = b"RIFF_TEST_BIOMETRIC_VOICE_PAYLOAD_1234567890";
        vault.seal_bytes(payload, 3.25).expect("seal_bytes");

        let (plain, dur) = vault
            .unseal_bytes()
            .expect("unseal_bytes")
            .expect("vault present");
        assert_eq!(plain, payload);
        assert!((dur - 3.25).abs() < 1e-4);

        // Simulate a corrupted/unreadable existing key file: BOTH unseal_bytes and seal_bytes
        // MUST return Err and NEVER overwrite voice_pqc_v2.key!
        let key_path = dir.join("voice_pqc_v2.key");
        let corrupt_marker = b"CORRUPT_KEY_DO_NOT_OVERWRITE";
        std::fs::write(&key_path, corrupt_marker).unwrap();

        assert!(
            vault.unseal_bytes().is_err(),
            "unseal_bytes must fail when key cannot be unprotected"
        );
        assert_eq!(
            std::fs::read(&key_path).unwrap(),
            corrupt_marker,
            "unseal_bytes must NEVER overwrite an existing key file"
        );

        assert!(
            vault.seal_bytes(payload, 3.25).is_err(),
            "seal_bytes must refuse to overwrite an existing unreadable key file"
        );
        assert_eq!(
            std::fs::read(&key_path).unwrap(),
            corrupt_marker,
            "seal_bytes must NEVER overwrite an existing key file"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
