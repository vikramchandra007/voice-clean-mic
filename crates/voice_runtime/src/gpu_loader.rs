//! Pure-Rust Zero-Python, Zero-NVRTC GPU Model Loader (`gpu_loader`).
//!
//! Loads all Voice Live Translation AI engines directly in-process via `nvcuda.dll` + embedded
//! portable `compute_75` PTX (ZERO Python, ZERO PyTorch, ZERO NVRTC DLL required at runtime!):
//! - ASR: `CohereAsr2GpuEngine` (`cohere_2b` / `cohere_nano`) or `Qwen3AsrGpuEngine` (`accurate` / `balanced`)
//! - MT: `HyMtGpuEngine` (`tencent/HY-MT1.5-1.8B`, W8A16 + W4-MSE `lm_head` + CUDA Graphs)
//! - Diarizer: `CamPlusPlusExtractor` (CPU `tract-onnx`, 0 MB VRAM) + `Nemotron3Diarizer` (GPU BF16 EEND)
//! - TTS (lazy): `VoxCpm2GpuEngine` (loaded only when outgoing translation or incoming dubbing is ON!)
//!
//! Automatically resolves cached weights from `%USERPROFILE%\.cache\huggingface\hub` first,
//! falling back to `%APPDATA%\Voice\models` and strict-HTTPS atomic downloads via [`HfHubClient`]
//! with live download progress updates to the GUI.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use voice_ai::cohere_asr::CohereAsr2GpuEngine;
use voice_ai::cuda_driver::{CudaDevice, CudaDriver};
use voice_ai::hymt::HyMtGpuEngine;
use voice_ai::qwen3_asr::Qwen3AsrGpuEngine;
use voice_ai::vad_diar::CamPlusPlusExtractor;
use voice_nemotron::{Nemotron3Config, Nemotron3Diarizer, WeightPrecision};
use voice_voxcpm::{VoxCpm2GpuEngine, DEFAULT_KV_MAX_LEN};

use crate::engine::{
    AsrEngine, CohereAsrAdapter, HyMtAdapter, ModelLoader, MtEngine, Qwen3AsrAdapter,
    RuntimeEvent, RuntimeOutputs, TtsSynthesizer, ASR_REPO_ACCURATE, ASR_REPO_BALANCED,
    ASR_REPO_COHERE_2B, ASR_REPO_COHERE_NANO,
};
use crate::hf_hub::{
    DownloadProgress, HfHubClient, ModelManifest, MANIFEST_CAMPP_LM, MANIFEST_COHERE_2B,
    MANIFEST_COHERE_NANO, MANIFEST_HYMT_1_5, MANIFEST_NEMOTRON3, MANIFEST_QWEN3_ASR_0_6B,
    MANIFEST_QWEN3_ASR_1_7B, MANIFEST_VOXCPM2,
};
use crate::speakers::{SpeakerTracker, TurnSegmenter, VoiceprintExtractor};

/// Tunable limits for [`GpuModelLoader`].
#[derive(Clone, Debug)]
pub struct GpuLoaderConfig {
    pub device_ordinal: i32,
    pub cohere_max_enc_len: usize,
    pub cohere_max_dec_len: usize,
    pub qwen_max_cache_len: usize,
    pub hymt_max_cache_len: usize,
    pub max_speakers: usize,
    pub load_diarizer: bool,
}

impl Default for GpuLoaderConfig {
    fn default() -> Self {
        Self {
            device_ordinal: 0,
            cohere_max_enc_len: 512,
            cohere_max_dec_len: 512,
            qwen_max_cache_len: 1024,
            hymt_max_cache_len: 1024,
            max_speakers: 8,
            load_diarizer: true,
        }
    }
}

/// Optional custom TTS factory hook (used to inject `VoxCpm2GpuEngine` or a mock TTS in tests).
pub type TtsLoaderFn = Box<
    dyn FnMut(&Arc<CudaDevice>, &HfHubClient, Option<&RuntimeOutputs>) -> Result<Box<dyn TtsSynthesizer>, String>
        + Send,
>;

/// Lazy, zero-NVRTC, pure-Rust CUDA model loader implementing [`ModelLoader`].
///
/// Constructing [`GpuModelLoader`] performs ZERO GPU initialization and ZERO network I/O;
/// `nvcuda.dll` is initialized lazily on the worker thread during the first model load.
pub struct GpuModelLoader {
    cfg: GpuLoaderConfig,
    hub: HfHubClient,
    driver: Option<Arc<CudaDriver>>,
    device: Option<Arc<CudaDevice>>,
    initial_free_bytes: Option<usize>,
    status_sink: Option<RuntimeOutputs>,
    tts_factory: Option<TtsLoaderFn>,
}

impl Default for GpuModelLoader {
    fn default() -> Self {
        Self::new(GpuLoaderConfig::default())
    }
}

impl GpuModelLoader {
    pub fn new(cfg: GpuLoaderConfig) -> Self {
        Self {
            cfg,
            hub: HfHubClient::new(),
            driver: None,
            device: None,
            initial_free_bytes: None,
            status_sink: None,
            tts_factory: None,
        }
    }

    pub fn with_hub(mut self, hub: HfHubClient) -> Self {
        self.hub = hub;
        self
    }

    pub fn with_tts_factory(mut self, factory: TtsLoaderFn) -> Self {
        self.tts_factory = Some(factory);
        self
    }

    /// Resolve `(manifest, display_label, canonical_repo_id)` for a UI `quality_mode`.
    pub fn asr_manifest_for_mode(quality_mode: &str) -> (&'static ModelManifest, &'static str, &'static str) {
        match quality_mode {
            "cohere_nano" => (
                &MANIFEST_COHERE_NANO,
                "Cohere Transcribe 2.0 Nano",
                ASR_REPO_COHERE_NANO,
            ),
            "balanced" => (&MANIFEST_QWEN3_ASR_0_6B, "Qwen3-ASR-0.6B", ASR_REPO_BALANCED),
            "accurate" => (&MANIFEST_QWEN3_ASR_1_7B, "Qwen3-ASR-1.7B", ASR_REPO_ACCURATE),
            _ => (
                &MANIFEST_COHERE_2B,
                "Cohere Transcribe 2.0 (2B)",
                ASR_REPO_COHERE_2B,
            ),
        }
    }

    fn emit_loading(&self, detail: impl Into<String>) {
        if let Some(ref sink) = self.status_sink {
            sink.emit_event(RuntimeEvent::Status {
                state: "loading".to_string(),
                detail: detail.into(),
                vram_mb: self.gpu_vram_used_mb(),
                asr_model: String::new(),
                mt_model: String::new(),
                tts_loaded: false,
                diarizer_loaded: false,
            });
        }
    }

    fn ensure_device(&mut self) -> Result<Arc<CudaDevice>, String> {
        if let Some(ref dev) = self.device {
            return Ok(Arc::clone(dev));
        }
        self.emit_loading("Initializing Pure-Rust CUDA driver (zero Python / zero NVRTC)...");
        let driver = CudaDriver::load_and_init()
            .map_err(|e| format!("NVIDIA CUDA driver (nvcuda.dll) initialization failed: {e}"))?;
        let device = CudaDevice::new(Arc::clone(&driver), self.cfg.device_ordinal)
            .map_err(|e| format!("CUDA device {} initialization failed: {e}", self.cfg.device_ordinal))?;
        self.initial_free_bytes = device.mem_info().ok().map(|(free, _)| free);
        self.driver = Some(driver);
        self.device = Some(Arc::clone(&device));
        Ok(device)
    }

    fn ensure_manifest(&self, manifest: &ModelManifest, label: &str) -> Result<PathBuf, String> {
        if let Some(local_dir) = self
            .hub
            .resolve_local_model_dir(manifest.repo_id, manifest.files)
        {
            return Ok(local_dir);
        }
        self.emit_loading(format!("Downloading {label} from HuggingFace..."));
        let mut last_emit = Instant::now() - Duration::from_secs(1);
        let sink = self.status_sink.clone();
        let vram_mb = self.gpu_vram_used_mb();
        self.hub
            .ensure_model_files(manifest.repo_id, manifest.files, |p: &DownloadProgress| {
                if last_emit.elapsed() < Duration::from_millis(250) {
                    return;
                }
                last_emit = Instant::now();
                if let Some(ref out) = sink {
                    let msg = if let Some(frac) = p.fraction() {
                        let pct = (frac * 100.0).round() as u32;
                        let dl_mb = p.downloaded_bytes as f64 / (1024.0 * 1024.0);
                        let tot_mb = p.total_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0);
                        format!(
                            "Downloading {label} ({} · {pct}% · {dl_mb:.0}/{tot_mb:.0} MB)...",
                            p.filename
                        )
                    } else {
                        let dl_mb = p.downloaded_bytes as f64 / (1024.0 * 1024.0);
                        format!("Downloading {label} ({} · {dl_mb:.0} MB)...", p.filename)
                    };
                    out.emit_event(RuntimeEvent::Status {
                        state: "loading".to_string(),
                        detail: msg,
                        vram_mb,
                        asr_model: String::new(),
                        mt_model: String::new(),
                        tts_loaded: false,
                        diarizer_loaded: false,
                    });
                }
            })
            .map_err(|e| format!("failed to fetch {label} ({}): {e}", manifest.repo_id))
    }
}

impl ModelLoader for GpuModelLoader {
    fn set_status_sink(&mut self, outputs: RuntimeOutputs) {
        self.status_sink = Some(outputs);
    }

    fn gpu_vram_used_mb(&self) -> u32 {
        let Some(ref dev) = self.device else {
            return 0;
        };
        let Ok((free, total)) = dev.mem_info() else {
            return 0;
        };
        // Prefer process-delta VRAM since device init (falls back to total used if other apps freed VRAM).
        let used = match self.initial_free_bytes {
            Some(init) if init > free + (64 * 1024 * 1024) => init - free,
            _ => total.saturating_sub(free),
        };
        (used / (1024 * 1024)) as u32
    }

    fn load_mt(&mut self) -> Result<Box<dyn MtEngine>, String> {
        let device = self.ensure_device()?;
        let dir = self.ensure_manifest(&MANIFEST_HYMT_1_5, "HY-MT1.5-1.8B")?;
        self.emit_loading("Loading HY-MT1.5-1.8B (Pure-Rust CUDA)...");
        let engine =
            HyMtGpuEngine::load_from_snapshot_dir_ptx(device, &dir, self.cfg.hymt_max_cache_len)
                .map_err(|e| format!("HY-MT1.5-1.8B GPU load failed: {e}"))?;
        Ok(Box::new(HyMtAdapter { engine }))
    }

    fn load_asr(&mut self, quality_mode: &str) -> Result<Box<dyn AsrEngine>, String> {
        let device = self.ensure_device()?;
        let (manifest, label, repo_id) = Self::asr_manifest_for_mode(quality_mode);
        let dir = self.ensure_manifest(manifest, label)?;
        self.emit_loading(format!("Loading {label} (Pure-Rust CUDA)..."));
        match quality_mode {
            "balanced" | "accurate" => {
                let engine = Qwen3AsrGpuEngine::load_from_snapshot_dir_ptx(
                    device,
                    &dir,
                    self.cfg.qwen_max_cache_len,
                )
                .map_err(|e| format!("{label} GPU load failed: {e}"))?;
                Ok(Box::new(Qwen3AsrAdapter {
                    engine,
                    model_id: repo_id.to_string(),
                }))
            }
            _ => {
                let engine = CohereAsr2GpuEngine::load_from_snapshot_dir_ptx(
                    device,
                    &dir,
                    self.cfg.cohere_max_enc_len,
                    self.cfg.cohere_max_dec_len,
                )
                .map_err(|e| format!("{label} GPU load failed: {e}"))?;
                Ok(Box::new(CohereAsrAdapter {
                    engine,
                    model_id: repo_id.to_string(),
                }))
            }
        }
    }

    fn load_diarizer(&mut self) -> Option<SpeakerTracker> {
        if !self.cfg.load_diarizer {
            return None;
        }
        let mut extractor: Option<Box<dyn VoiceprintExtractor>> = None;
        let mut segmenter: Option<Box<dyn TurnSegmenter>> = None;

        if let Ok(campp_dir) = self.ensure_manifest(&MANIFEST_CAMPP_LM, "CAM++ Speaker ID") {
            let onnx_path = campp_dir.join("voxceleb_CAM++_LM.onnx");
            self.emit_loading("Loading CAM++ speaker voiceprint model (CPU ONNX)...");
            if let Ok(ext) = CamPlusPlusExtractor::from_onnx_path(&onnx_path) {
                extractor = Some(Box::new(ext));
            }
        }

        if let Ok(device) = self.ensure_device() {
            if let Ok(nem_dir) = self.ensure_manifest(&MANIFEST_NEMOTRON3, "Nemotron-3 Diarizer") {
                self.emit_loading("Loading NVIDIA Nemotron-3 8-speaker diarizer (CUDA)...");
                let cfg_path = nem_dir.join("config.json");
                let weights_path = nem_dir.join("model.safetensors");
                let nem_cfg = if cfg_path.is_file() {
                    Nemotron3Config::from_file(&cfg_path).unwrap_or_default()
                } else {
                    Nemotron3Config::default()
                };
                if let Ok(diar) = Nemotron3Diarizer::load_with_device_ptx(
                    &weights_path,
                    nem_cfg,
                    device,
                    WeightPrecision::Bf16,
                ) {
                    segmenter = Some(Box::new(diar));
                }
            }
        }

        if extractor.is_some() || segmenter.is_some() {
            Some(SpeakerTracker::new(
                self.cfg.max_speakers,
                extractor,
                segmenter,
            ))
        } else {
            None
        }
    }

    fn load_tts(&mut self) -> Result<Box<dyn TtsSynthesizer>, String> {
        let device = self.ensure_device()?;
        if let Some(ref mut factory) = self.tts_factory {
            return factory(&device, &self.hub, self.status_sink.as_ref());
        }
        let dir = self.ensure_manifest(&MANIFEST_VOXCPM2, "VoxCPM 2.0 (48 kHz Voice Clone)")?;
        self.emit_loading("Loading VoxCPM 2.0 48 kHz voice cloning (Pure-Rust CUDA)...");
        let engine = VoxCpm2GpuEngine::load(device, &dir, DEFAULT_KV_MAX_LEN)
            .map_err(|e| format!("VoxCPM2 GPU load failed: {e}"))?;
        Ok(Box::new(engine))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_loader_mode_mapping_and_zero_gpu_construction() {
        let (m2b, l2b, r2b) = GpuModelLoader::asr_manifest_for_mode("cohere_2b");
        assert_eq!(m2b.repo_id, ASR_REPO_COHERE_2B);
        assert_eq!(r2b, ASR_REPO_COHERE_2B);
        assert!(l2b.contains("2B"));

        let (mnano, lnano, rnano) = GpuModelLoader::asr_manifest_for_mode("cohere_nano");
        assert_eq!(mnano.repo_id, ASR_REPO_COHERE_NANO);
        assert_eq!(rnano, ASR_REPO_COHERE_NANO);
        assert!(lnano.contains("Nano"));

        let (mbal, lbal, rbal) = GpuModelLoader::asr_manifest_for_mode("balanced");
        assert_eq!(mbal.repo_id, ASR_REPO_BALANCED);
        assert_eq!(rbal, ASR_REPO_BALANCED);
        assert!(lbal.contains("0.6B"));

        let (macc, lacc, racc) = GpuModelLoader::asr_manifest_for_mode("accurate");
        assert_eq!(macc.repo_id, ASR_REPO_ACCURATE);
        assert_eq!(racc, ASR_REPO_ACCURATE);
        assert!(lacc.contains("1.7B"));

        // Constructing GpuModelLoader must remain strictly CPU-only (zero CUDA init!).
        let loader = GpuModelLoader::default();
        assert_eq!(loader.gpu_vram_used_mb(), 0);
    }
}
