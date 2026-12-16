//! Re-exports the pure-Rust `voice_pqc` Hybrid Post-Quantum Lattice Cryptography crate
//! powering `PqVoiceVault` (X25519 + NIST FIPS 203 ML-KEM-1024 + AES-256-GCM encryption,
//! NIST FIPS 204 ML-DSA-87 lattice signatures, and Windows DPAPI key sealing).

pub use voice_pqc::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_voice_vault_mldsa87_mlkem1024_dpapi_and_tamper_reject() {
        let dir = std::env::temp_dir().join(format!("voice_pq_vault_v2_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vault = PqVoiceVault::new(&dir);
        let secret_audio = b"RIFF....WAVEfmt fake biometric voice data 1234567890";
        vault.seal_bytes(secret_audio, 4.25).unwrap();

        let (exists, dur) = vault.probe();
        assert!(exists && (dur - 4.25).abs() < 1e-4);

        let disk = std::fs::read(vault.vault_path()).unwrap();
        assert!(!disk.windows(9).any(|w| w == b"biometric"));

        let (plain, dur2) = vault.unseal_bytes().unwrap().unwrap();
        assert_eq!(plain, secret_audio);
        assert!((dur2 - 4.25).abs() < 1e-4);

        // Flip 1 bit in ML-DSA-87 signature -> MUST reject before decryption!
        let mut bad_sig = disk.clone();
        let last = bad_sig.len() - 1;
        bad_sig[last] ^= 0x01;
        std::fs::write(vault.vault_path(), &bad_sig).unwrap();
        let err = vault.unseal_bytes().unwrap_err().to_string();
        assert!(err.contains("ML-DSA-87"), "expected ML-DSA-87 reject, got: {err}");

        // Flip 1 bit in header -> MUST reject via ML-DSA-87!
        let mut bad_hdr = disk;
        bad_hdr[12] ^= 0x80;
        std::fs::write(vault.vault_path(), &bad_hdr).unwrap();
        assert!(vault.unseal_bytes().is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
