//! Pure-Rust HuggingFace Model Cache Resolver & Atomic Downloader (`hf_hub`).
//!
//! Zero-Python replacement for `huggingface_hub.snapshot_download` and `hf_hub_download`:
//! 1. First checks the standard local HuggingFace Hub cache
//!    (`%USERPROFILE%\.cache\huggingface\hub\models--<org>--<repo>\snapshots\<hash>\`,
//!    also honoring `HF_HUB_CACHE` and `HF_HOME`) — zero network when weights are already cached!
//! 2. Next checks Voice's standalone local model store (`%APPDATA%\Voice\models\<org>--<repo>\`).
//! 3. Downloads any missing model files (`config.json`, `tokenizer.json`, `model.safetensors`,
//!    `audiovae.pth`, `voxceleb_CAM++_LM.onnx`, etc.) over strict HTTPS via `ureq` with live
//!    byte progress callbacks and atomic `.tmp` -> final rename so interrupted downloads never
//!    corrupt model weights!

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use voice_ai::safetensors::hf_hub_cache_dir;

pub const HF_USER_AGENT: &str = "VoiceLiveTranslator/2.0 (pure-rust-hf-hub)";
pub const HF_BASE_URL: &str = "https://huggingface.co";
const DOWNLOAD_BUF_BYTES: usize = 256 * 1024; // 256 KB streaming chunks
const MAX_REDIRECT_HOPS: usize = 8;

/// Standard file manifests for every Voice AI model repository.
pub struct ModelManifest {
    pub repo_id: &'static str,
    pub files: &'static [&'static str],
}

pub const MANIFEST_COHERE_2B: ModelManifest = ModelManifest {
    repo_id: "CohereLabs/cohere-transcribe-2.0",
    files: &["config.json", "tokenizer.json", "model.safetensors"],
};

pub const MANIFEST_COHERE_NANO: ModelManifest = ModelManifest {
    repo_id: "CohereLabs/cohere-transcribe-2.0-nano",
    files: &["config.json", "tokenizer.json", "model.safetensors"],
};

pub const MANIFEST_QWEN3_ASR_1_7B: ModelManifest = ModelManifest {
    repo_id: "Qwen/Qwen3-ASR-1.7B-hf",
    files: &["config.json", "tokenizer.json", "model.safetensors"],
};

pub const MANIFEST_QWEN3_ASR_0_6B: ModelManifest = ModelManifest {
    repo_id: "Qwen/Qwen3-ASR-0.6B-hf",
    files: &["config.json", "tokenizer.json", "model.safetensors"],
};

pub const MANIFEST_HYMT_1_5: ModelManifest = ModelManifest {
    repo_id: "tencent/HY-MT1.5-1.8B",
    files: &["config.json", "tokenizer.json", "model.safetensors"],
};

pub const MANIFEST_VOXCPM2: ModelManifest = ModelManifest {
    repo_id: "openbmb/VoxCPM2",
    files: &["config.json", "tokenizer.json", "model.safetensors", "audiovae.pth"],
};

pub const MANIFEST_NEMOTRON3: ModelManifest = ModelManifest {
    repo_id: "nvidia/Nemotron-3-Diarization",
    files: &["config.json", "model.safetensors"],
};

pub const MANIFEST_CAMPP_LM: ModelManifest = ModelManifest {
    repo_id: "Wespeaker/wespeaker-voxceleb-campplus-LM",
    files: &["voxceleb_CAM++_LM.onnx"],
};

/// Live download progress snapshot passed to user/UI progress callbacks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownloadProgress {
    pub repo_id: String,
    pub filename: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

impl DownloadProgress {
    /// Completion fraction in `0.0..=1.0` when `Content-Length` is known.
    pub fn fraction(&self) -> Option<f32> {
        let total = self.total_bytes?;
        if total == 0 {
            return Some(1.0);
        }
        Some((self.downloaded_bytes as f64 / total as f64).clamp(0.0, 1.0) as f32)
    }
}

#[derive(Debug)]
pub enum HfHubError {
    InvalidRepo(String),
    InvalidUrl(String),
    Http { url: String, status: u16, detail: String },
    Io(io::Error),
    TooManyRedirects(String),
}

impl fmt::Display for HfHubError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRepo(r) => write!(f, "invalid HuggingFace repo/path: {r}"),
            Self::InvalidUrl(u) => write!(f, "blocked or non-HTTPS download URL: {u}"),
            Self::Http { url, status, detail } => {
                write!(f, "HuggingFace download HTTP {status} for {url}: {detail}")
            }
            Self::Io(e) => write!(f, "I/O error during model cache operation: {e}"),
            Self::TooManyRedirects(u) => write!(f, "too many HTTPS redirects for {u}"),
        }
    }
}

impl std::error::Error for HfHubError {}

impl From<io::Error> for HfHubError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Convert `"org/repo"` -> HuggingFace cache directory name `"models--org--repo"`.
pub fn hf_cache_repo_folder(repo_id: &str) -> Result<String, HfHubError> {
    let (org, repo) = split_repo_id(repo_id)?;
    Ok(format!("models--{org}--{repo}"))
}

/// Convert `"org/repo"` -> Voice standalone directory name `"org--repo"`.
pub fn voice_model_repo_folder(repo_id: &str) -> Result<String, HfHubError> {
    let (org, repo) = split_repo_id(repo_id)?;
    Ok(format!("{org}--{repo}"))
}

fn split_repo_id(repo_id: &str) -> Result<(&str, &str), HfHubError> {
    let trimmed = repo_id.trim();
    let Some((org, repo)) = trimmed.split_once('/') else {
        return Err(HfHubError::InvalidRepo(format!(
            "expected 'org/repo', got {repo_id:?}"
        )));
    };
    let valid_part = |p: &str| {
        !p.is_empty()
            && !p.contains('/')
            && !p.contains('\\')
            && !p.contains("..")
            && p != "."
    };
    if !valid_part(org) || !valid_part(repo) {
        return Err(HfHubError::InvalidRepo(format!(
            "unsafe repo identifier {repo_id:?}"
        )));
    }
    Ok((org, repo))
}

fn validate_rel_filename(filename: &str) -> Result<&str, HfHubError> {
    let f = filename.trim().trim_start_matches('/');
    if f.is_empty()
        || f.contains('\\')
        || f.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(HfHubError::InvalidRepo(format!(
            "unsafe relative model filename {filename:?}"
        )));
    }
    Ok(f)
}

/// Voice's standalone model cache root: `%APPDATA%\Voice\models` (falls back to home/temp).
pub fn default_voice_models_dir() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        if !appdata.is_empty() {
            return PathBuf::from(appdata).join("Voice").join("models");
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        if !home.is_empty() {
            return PathBuf::from(home).join(".voice").join("models");
        }
    }
    std::env::temp_dir().join("Voice").join("models")
}

/// Validate strict HTTPS URL for HuggingFace Hub + official LFS/Xet CDN redirect hosts.
pub fn is_allowed_hf_download_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = authority
        .split('@')
        .next_back()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if host.is_empty() {
        return false;
    }
    host == "huggingface.co"
        || host.ends_with(".huggingface.co")
        || host == "hf.co"
        || host.ends_with(".hf.co")
        || host.ends_with(".xethub.hf.co")
        || host.ends_with(".amazonaws.com")
        || host.ends_with(".cloudfront.net")
        || host.ends_with(".r2.cloudflarestorage.com")
}

fn is_hf_auth_host(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    host == "huggingface.co" || host == "hf.co"
}

fn resolve_redirect_url(base_url: &str, location: &str) -> Option<String> {
    if location.starts_with("https://") {
        return Some(location.to_string());
    }
    if location.starts_with('/') {
        let rest = base_url.strip_prefix("https://")?;
        let authority = rest.split('/').next()?;
        return Some(format!("https://{authority}{location}"));
    }
    None
}

fn encode_url_path_segments(rel_path: &str) -> String {
    rel_path
        .split('/')
        .map(|seg| {
            let mut out = String::with_capacity(seg.len());
            for b in seg.bytes() {
                let keep = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
                if keep {
                    out.push(b as char);
                } else {
                    out.push_str(&format!("%{:02X}", b));
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Pure-Rust HuggingFace cache resolver & atomic HTTPS downloader.
pub struct HfHubClient {
    hf_cache_root: Option<PathBuf>,
    voice_models_root: PathBuf,
    revision: String,
    token: Option<String>,
    agent: ureq::Agent,
}

impl Default for HfHubClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HfHubClient {
    /// Construct a default client inspecting `%USERPROFILE%\.cache\huggingface\hub` first and
    /// storing newly downloaded models in `%APPDATA%\Voice\models`.
    pub fn new() -> Self {
        Self::with_roots(hf_hub_cache_dir(), default_voice_models_dir())
    }

    /// Construct a client with explicit cache roots (ideal for deterministic unit tests).
    pub fn with_roots(hf_cache_root: Option<PathBuf>, voice_models_root: PathBuf) -> Self {
        let token = std::env::var("HF_TOKEN")
            .ok()
            .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(15))
            .timeout_read(Duration::from_secs(120))
            .redirects(0)
            .build();
        Self {
            hf_cache_root,
            voice_models_root,
            revision: "main".to_string(),
            token,
            agent,
        }
    }

    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = revision.into();
        self
    }

    pub fn voice_models_root(&self) -> &Path {
        &self.voice_models_root
    }

    /// Build the canonical HuggingFace `resolve` HTTPS URL for `(repo_id, filename)`.
    pub fn resolve_url(&self, repo_id: &str, filename: &str) -> Result<String, HfHubError> {
        let (org, repo) = split_repo_id(repo_id)?;
        let rel = validate_rel_filename(filename)?;
        let enc_file = encode_url_path_segments(rel);
        Ok(format!(
            "{HF_BASE_URL}/{org}/{repo}/resolve/{}/{enc_file}",
            self.revision
        ))
    }

    /// Target directory inside `%APPDATA%\Voice\models\<org>--<repo>`.
    pub fn voice_repo_dir(&self, repo_id: &str) -> Result<PathBuf, HfHubError> {
        Ok(self.voice_models_root.join(voice_model_repo_folder(repo_id)?))
    }

    /// List candidate local snapshot directories in priority order:
    /// 1. HuggingFace Hub cache (`<hf_cache>/models--<org>--<repo>/snapshots/<hash>`, sorted newest-first)
    /// 2. Voice standalone store (`%APPDATA%\Voice\models\<org>--<repo>`)
    fn candidate_local_dirs(&self, repo_id: &str) -> Result<Vec<PathBuf>, HfHubError> {
        let mut dirs = Vec::new();
        if let Some(ref hf_root) = self.hf_cache_root {
            let snapshots = hf_root.join(hf_cache_repo_folder(repo_id)?).join("snapshots");
            if let Ok(rd) = fs::read_dir(&snapshots) {
                let mut snaps: Vec<PathBuf> = rd
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.is_dir())
                    .collect();
                // Sort descending by modified time (then name) so the newest snapshot wins
                snaps.sort_by(|a, b| {
                    let ma = fs::metadata(a).and_then(|m| m.modified()).ok();
                    let mb = fs::metadata(b).and_then(|m| m.modified()).ok();
                    mb.cmp(&ma).then_with(|| b.cmp(a))
                });
                dirs.extend(snaps);
            }
        }
        let voice_dir = self.voice_repo_dir(repo_id)?;
        if voice_dir.is_dir() {
            dirs.push(voice_dir);
        }
        Ok(dirs)
    }

    /// Zero-network lookup for a single file across local HF cache and `%APPDATA%\Voice\models`.
    pub fn resolve_local_file(&self, repo_id: &str, filename: &str) -> Option<PathBuf> {
        let rel = validate_rel_filename(filename).ok()?;
        let dirs = self.candidate_local_dirs(repo_id).ok()?;
        for dir in dirs {
            let p = dir.join(rel);
            if is_nonempty_file(&p) {
                return Some(p);
            }
        }
        None
    }

    /// Zero-network lookup for a directory containing ALL `required_files` (prefers local HF
    /// snapshot cache first, then `%APPDATA%\Voice\models\<org>--<repo>`).
    pub fn resolve_local_model_dir(
        &self,
        repo_id: &str,
        required_files: &[&str],
    ) -> Option<PathBuf> {
        if required_files.is_empty() {
            return None;
        }
        let rels: Vec<&str> = required_files
            .iter()
            .map(|f| validate_rel_filename(f).ok())
            .collect::<Option<Vec<_>>>()?;
        let dirs = self.candidate_local_dirs(repo_id).ok()?;
        for dir in dirs {
            if rels.iter().all(|rel| is_nonempty_file(&dir.join(rel))) {
                return Some(dir);
            }
        }
        None
    }

    /// Ensure a single file from `repo_id` is available locally (checks HF cache + Voice store
    /// first; downloads atomically to `%APPDATA%\Voice\models\<org>--<repo>\<filename>` only if missing).
    pub fn ensure_model_file<F>(
        &self,
        repo_id: &str,
        filename: &str,
        mut on_progress: F,
    ) -> Result<PathBuf, HfHubError>
    where
        F: FnMut(&DownloadProgress),
    {
        if let Some(existing) = self.resolve_local_file(repo_id, filename) {
            return Ok(existing);
        }
        let rel = validate_rel_filename(filename)?;
        let dest = self.voice_repo_dir(repo_id)?.join(rel);
        let url = self.resolve_url(repo_id, rel)?;
        self.download_https_atomic(&url, repo_id, rel, &dest, &mut on_progress)?;
        Ok(dest)
    }

    /// Ensure EVERY file in `required_files` exists inside one directory and return that directory:
    /// - If local HF cache or `%APPDATA%\Voice\models\<org>--<repo>` already has all files -> 0 network!
    /// - Otherwise populates `%APPDATA%\Voice\models\<org>--<repo>` (copying/reusing any already
    ///   cached files if convenient, or downloading missing ones atomically via `.tmp` rename).
    pub fn ensure_model_files<F>(
        &self,
        repo_id: &str,
        required_files: &[&str],
        mut on_progress: F,
    ) -> Result<PathBuf, HfHubError>
    where
        F: FnMut(&DownloadProgress),
    {
        if let Some(existing_dir) = self.resolve_local_model_dir(repo_id, required_files) {
            return Ok(existing_dir);
        }
        let target_dir = self.voice_repo_dir(repo_id)?;
        fs::create_dir_all(&target_dir)?;

        for &filename in required_files {
            let rel = validate_rel_filename(filename)?;
            let dest = target_dir.join(rel);
            if is_nonempty_file(&dest) {
                continue;
            }
            if let Some(cached) = self.resolve_local_file(repo_id, rel) {
                if cached != dest {
                    if let Some(parent) = dest.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    // Hard-link from local HF snapshot when on same volume (0 extra disk space!),
                    // falling back to atomic copy across volumes.
                    if fs::hard_link(&cached, &dest).is_err() {
                        let tmp = temp_part_path(&dest);
                        fs::copy(&cached, &tmp)?;
                        fs::rename(&tmp, &dest)?;
                    }
                    continue;
                }
            }
            let url = self.resolve_url(repo_id, rel)?;
            self.download_https_atomic(&url, repo_id, rel, &dest, &mut on_progress)?;
        }
        Ok(target_dir)
    }

    /// Convenience wrapper accepting a predefined [`ModelManifest`].
    pub fn ensure_manifest<F>(
        &self,
        manifest: &ModelManifest,
        on_progress: F,
    ) -> Result<PathBuf, HfHubError>
    where
        F: FnMut(&DownloadProgress),
    {
        self.ensure_model_files(manifest.repo_id, manifest.files, on_progress)
    }

    fn download_https_atomic<F>(
        &self,
        initial_url: &str,
        repo_id: &str,
        filename: &str,
        dest: &Path,
        on_progress: &mut F,
    ) -> Result<(), HfHubError>
    where
        F: FnMut(&DownloadProgress),
    {
        let mut cur_url = initial_url.to_string();
        for _hop in 0..=MAX_REDIRECT_HOPS {
            if !is_allowed_hf_download_url(&cur_url) {
                return Err(HfHubError::InvalidUrl(cur_url));
            }
            let mut req = self.agent.get(&cur_url).set("User-Agent", HF_USER_AGENT);
            if is_hf_auth_host(&cur_url) {
                if let Some(ref tok) = self.token {
                    req = req.set("Authorization", &format!("Bearer {tok}"));
                }
            }
            let resp = match req.call() {
                Ok(r) => r,
                Err(ureq::Error::Status(code, r)) => {
                    let detail = r.status_text().to_string();
                    return Err(HfHubError::Http {
                        url: cur_url,
                        status: code,
                        detail,
                    });
                }
                Err(ureq::Error::Transport(t)) => {
                    return Err(HfHubError::Http {
                        url: cur_url,
                        status: 0,
                        detail: t.to_string(),
                    });
                }
            };
            let status = resp.status();
            if (300..400).contains(&status) {
                let loc = resp.header("location").ok_or_else(|| HfHubError::Http {
                    url: cur_url.clone(),
                    status,
                    detail: "redirect missing Location header".into(),
                })?;
                cur_url = resolve_redirect_url(&cur_url, loc)
                    .ok_or_else(|| HfHubError::InvalidUrl(loc.to_string()))?;
                continue;
            }
            if !(200..300).contains(&status) {
                return Err(HfHubError::Http {
                    url: cur_url,
                    status,
                    detail: resp.status_text().to_string(),
                });
            }

            let total_bytes = resp
                .header("content-length")
                .and_then(|v| v.trim().parse::<u64>().ok());
            let mut reader = resp.into_reader();
            return stream_reader_to_file_atomic(
                &mut reader,
                dest,
                repo_id,
                filename,
                total_bytes,
                on_progress,
            );
        }
        Err(HfHubError::TooManyRedirects(initial_url.to_string()))
    }
}

fn is_nonempty_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn temp_part_path(dest: &Path) -> PathBuf {
    let mut name = dest
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| "download".into());
    name.push(".tmp");
    dest.with_file_name(name)
}

/// Stream any `Read` into `dest` via atomic `<dest>.tmp` -> `fs::rename`, invoking `on_progress`
/// periodically and on completion. Removes `.tmp` on error so partial files never pollute disk.
pub fn stream_reader_to_file_atomic<R, F>(
    reader: &mut R,
    dest: &Path,
    repo_id: &str,
    filename: &str,
    total_bytes: Option<u64>,
    on_progress: &mut F,
) -> Result<(), HfHubError>
where
    R: Read + ?Sized,
    F: FnMut(&DownloadProgress),
{
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = temp_part_path(dest);
    let write_res: io::Result<u64> = (|| {
        let mut f = File::create(&tmp)?;
        let mut buf = vec![0u8; DOWNLOAD_BUF_BYTES];
        let mut downloaded = 0u64;
        let mut last_emit = Instant::now();
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            f.write_all(&buf[..n])?;
            downloaded += n as u64;
            if last_emit.elapsed() >= Duration::from_millis(80) {
                last_emit = Instant::now();
                on_progress(&DownloadProgress {
                    repo_id: repo_id.to_string(),
                    filename: filename.to_string(),
                    downloaded_bytes: downloaded,
                    total_bytes,
                });
            }
        }
        f.flush()?;
        f.sync_data()?;
        Ok(downloaded)
    })();

    match write_res {
        Ok(downloaded) => {
            fs::rename(&tmp, dest)?;
            on_progress(&DownloadProgress {
                repo_id: repo_id.to_string(),
                filename: filename.to_string(),
                downloaded_bytes: downloaded,
                total_bytes: total_bytes.or(Some(downloaded)),
            });
            Ok(())
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(HfHubError::Io(e))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "voice_runtime_hfhub_{tag}_{}_{ts}",
            std::process::id()
        ))
    }

    #[test]
    fn repo_naming_url_builder_and_strict_https_allowlist() {
        assert_eq!(
            hf_cache_repo_folder("tencent/HY-MT1.5-1.8B").unwrap(),
            "models--tencent--HY-MT1.5-1.8B"
        );
        assert_eq!(
            voice_model_repo_folder("openbmb/VoxCPM2").unwrap(),
            "openbmb--VoxCPM2"
        );
        assert!(hf_cache_repo_folder("../evil/repo").is_err());
        assert!(hf_cache_repo_folder("missing_slash").is_err());

        let client = HfHubClient::with_roots(None, unique_temp_dir("url"));
        assert_eq!(
            client
                .resolve_url("Wespeaker/wespeaker-voxceleb-campplus-LM", "voxceleb_CAM++_LM.onnx")
                .unwrap(),
            "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus-LM/resolve/main/voxceleb_CAM%2B%2B_LM.onnx"
        );
        assert!(client.resolve_url("openbmb/VoxCPM2", "../secret.txt").is_err());

        assert!(is_allowed_hf_download_url("https://huggingface.co/tencent/HY-MT1.5-1.8B/resolve/main/config.json"));
        assert!(is_allowed_hf_download_url("https://cas-bridge.xethub.hf.co/xet-bridge-us/12345"));
        assert!(is_allowed_hf_download_url("https://cdn-lfs-us-1.hf.co/repos/abc"));
        assert!(!is_allowed_hf_download_url("http://huggingface.co/tencent/HY-MT1.5-1.8B/resolve/main/config.json"));
        assert!(!is_allowed_hf_download_url("https://evil.example.com/model.safetensors"));
    }

    #[test]
    fn local_hf_cache_takes_priority_over_appdata_models_store() {
        let root = unique_temp_dir("cache_prio");
        let hf_root = root.join("hf_hub");
        let voice_root = root.join("voice_models");

        // Populate a synthetic HuggingFace snapshot for nvidia/Nemotron-3-Diarization
        let snap = hf_root
            .join("models--nvidia--Nemotron-3-Diarization")
            .join("snapshots")
            .join("abc123def456");
        fs::create_dir_all(&snap).unwrap();
        fs::write(snap.join("config.json"), b"{}").unwrap();
        fs::write(snap.join("model.safetensors"), b"STUB_WEIGHTS").unwrap();

        // Populate Voice standalone store for Wespeaker CAM++_LM (not in HF cache)
        let cam_dir = voice_root.join("Wespeaker--wespeaker-voxceleb-campplus-LM");
        fs::create_dir_all(&cam_dir).unwrap();
        fs::write(cam_dir.join("voxceleb_CAM++_LM.onnx"), b"ONNX_BYTES").unwrap();

        let client = HfHubClient::with_roots(Some(hf_root), voice_root);

        // 1. Resolves Nemotron-3 directly from HF snapshot (zero network!)
        let resolved_nemo = client
            .ensure_manifest(&MANIFEST_NEMOTRON3, |_| panic!("must not download when HF cache hit"))
            .expect("resolve cached Nemotron-3");
        assert_eq!(resolved_nemo, snap);

        // 2. Resolves CAM++_LM from %APPDATA%\Voice\models\<org>--<repo> fallback (zero network!)
        let resolved_cam = client
            .resolve_local_file("Wespeaker/wespeaker-voxceleb-campplus-LM", "voxceleb_CAM++_LM.onnx")
            .expect("resolve Voice standalone model file");
        assert_eq!(resolved_cam, cam_dir.join("voxceleb_CAM++_LM.onnx"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn atomic_stream_write_reports_progress_and_cleans_tmp_files() {
        let root = unique_temp_dir("atomic");
        let dest = root.join("openbmb--VoxCPM2").join("config.json");
        let payload = vec![b'A'; 512 * 1024 + 137];
        let mut cursor = Cursor::new(&payload);
        let mut updates = Vec::new();

        stream_reader_to_file_atomic(
            &mut cursor,
            &dest,
            "openbmb/VoxCPM2",
            "config.json",
            Some(payload.len() as u64),
            &mut |p| updates.push(p.clone()),
        )
        .expect("atomic write succeeds");

        assert!(dest.is_file());
        assert!(!temp_part_path(&dest).exists(), "atomic rename must remove .tmp file");
        assert_eq!(fs::read(&dest).unwrap(), payload);
        let last = updates.last().expect("final progress update emitted");
        assert_eq!(last.downloaded_bytes, payload.len() as u64);
        assert_eq!(last.fraction(), Some(1.0));

        let _ = fs::remove_dir_all(root);
    }
}
