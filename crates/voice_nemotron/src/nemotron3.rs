//! Complete 100% Pure-Rust NVIDIA Nemotron-3-Diarization 8-Speaker EEND Engine.
//!
//! Architecture (`nvidia/Nemotron-3-Diarization`, 417 tensors, 99,226,504 params):
//! - Patch embedder: `8x` frame stacking (`1024 -> 512`, no bias)
//! - Learned `silence_embeds [512]`
//! - `input_layer_norm (512)`
//! - 31 Transformer encoder layers (`d=512`, 8 bidirectional heads, `head_dim=64`, `ffn=2048`,
//!   exact erf GELU, half-split RoPE `theta=10000`, Pre-LN)
//! - Final `layer_norm (512)`
//! - Speaker head: `proj (512 -> 192)` -> `upsampler.conv (192 -> 1536, k=3, pad=1)` -> reshape `[S*8, 192]`
//!   -> `ReLU` -> `classifier.dense (192 -> 192)` -> `ReLU` -> `classifier.out_proj (192 -> 8)`
//! - Arrival-Order [`SpeakerCache`] + FIFO queue with exact frame scoring, strong/weak boosting,
//!   silence slot reservation, and chronological speaker-grouped compression
//! - Streaming `very_low_latency` `[6, 2]` chunking & non-overlapping dominant turn resolver
//!   matching `worker.py`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use voice_ai::cuda_driver::{
    force_nvrtc_enabled, CudaDevice, CudaDriver, CudaError, CudaStream, DeviceBuffer, NvrtcCompiler,
};
use voice_ai::safetensors::{
    f32_to_bf16, find_hf_cached_file, DType, SafeTensorsError, SafeTensorsFile, SafeTensorsHeader,
};

use crate::features::{
    plan_streaming_chunks, NemotronMel128, StreamingMode, NEMOTRON_HOP_LENGTH,
    NEMOTRON_SAMPLE_RATE,
};
use crate::kernels::NemotronKernels;

pub const NEMOTRON3_HF_REPO_FOLDER: &str = "models--nvidia--Nemotron-3-Diarization";
pub const NEMOTRON3_EXPECTED_TENSORS: usize = 417;
pub const NEMOTRON3_EXPECTED_PARAMS: u64 = 99_226_504;
pub const NEMOTRON3_LAYERNORM_EPS: f32 = 1e-5;
pub const NEMOTRON3_DEFAULT_THRESHOLD: f32 = 0.45;

// ---------------------------------------------------------------------------
// Error Type

#[derive(Debug)]
pub enum NemotronError {
    Io(std::io::Error),
    Json(serde_json::Error),
    SafeTensors(SafeTensorsError),
    Cuda(CudaError),
    InvalidConfig(String),
    InvalidInput(String),
    TensorMismatch(String),
    ModelNotFound(String),
}

impl fmt::Display for NemotronError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON parse error: {e}"),
            Self::SafeTensors(e) => write!(f, "safetensors error: {e}"),
            Self::Cuda(e) => write!(f, "CUDA error: {e}"),
            Self::InvalidConfig(msg) => write!(f, "invalid Nemotron-3 config: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid Nemotron-3 input: {msg}"),
            Self::TensorMismatch(msg) => write!(f, "Nemotron-3 checkpoint verification failed: {msg}"),
            Self::ModelNotFound(msg) => write!(f, "Nemotron-3 model not found: {msg}"),
        }
    }
}

impl std::error::Error for NemotronError {}

impl From<std::io::Error> for NemotronError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for NemotronError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl From<SafeTensorsError> for NemotronError {
    fn from(e: SafeTensorsError) -> Self {
        Self::SafeTensors(e)
    }
}

impl From<CudaError> for NemotronError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

// ---------------------------------------------------------------------------
// Model Configuration (`config.json`)

#[derive(Debug, Clone, Deserialize)]
pub struct Nemotron3RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

impl Default for Nemotron3RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary(),
            rope_type: default_rope_type(),
        }
    }
}

fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_partial_rotary() -> f32 {
    1.0
}
fn default_rope_type() -> String {
    "default".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Nemotron3AudioConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default)]
    pub rope_parameters: Option<Nemotron3RopeParameters>,
}

impl Default for Nemotron3AudioConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: Some(default_num_attention_heads()),
            hidden_act: default_hidden_act(),
            max_position_embeddings: default_max_pos(),
            num_mel_bins: default_num_mel_bins(),
            subsampling_factor: default_subsampling_factor(),
            rope_parameters: Some(Nemotron3RopeParameters::default()),
        }
    }
}

impl Nemotron3AudioConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map_or(10_000.0, |r| r.rope_theta)
    }
}

fn default_hidden_size() -> usize {
    512
}
fn default_intermediate_size() -> usize {
    2048
}
fn default_num_hidden_layers() -> usize {
    31
}
fn default_num_attention_heads() -> usize {
    8
}
fn default_hidden_act() -> String {
    "gelu".to_string()
}
fn default_max_pos() -> usize {
    5000
}
fn default_num_mel_bins() -> usize {
    128
}
fn default_subsampling_factor() -> usize {
    8
}

#[derive(Debug, Clone, Deserialize)]
pub struct Nemotron3HeadConfig {
    #[serde(default = "default_head_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_num_speakers")]
    pub num_speakers: usize,
    #[serde(default = "default_hidden_size")]
    pub audio_hidden_size: usize,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
}

impl Default for Nemotron3HeadConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_head_hidden(),
            num_speakers: default_num_speakers(),
            audio_hidden_size: default_hidden_size(),
            subsampling_factor: default_subsampling_factor(),
        }
    }
}

fn default_head_hidden() -> usize {
    192
}
fn default_num_speakers() -> usize {
    8
}

#[derive(Debug, Clone, Deserialize)]
pub struct Nemotron3StreamingConfig {
    #[serde(default = "default_stream_fifo")]
    pub fifo_length: usize,
    #[serde(default = "default_stream_update_period")]
    pub speaker_cache_update_period: usize,
    #[serde(default = "default_cache_len")]
    pub speaker_cache_length: usize,
    #[serde(default = "default_silence_per_spk")]
    pub speaker_cache_silence_frames_per_speaker: usize,
    #[serde(default = "default_pred_thresh")]
    pub prediction_score_threshold: f32,
    #[serde(default = "default_latest_boost")]
    pub latest_frames_score_boost: f32,
    #[serde(default = "default_strong_rate")]
    pub strong_boost_rate: f32,
    #[serde(default = "default_weak_rate")]
    pub weak_boost_rate: f32,
    #[serde(default = "default_min_pos_rate")]
    pub min_positive_scores_rate: f32,
    #[serde(default = "default_num_speakers")]
    pub num_speakers: usize,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
}

impl Default for Nemotron3StreamingConfig {
    fn default() -> Self {
        Self {
            fifo_length: default_stream_fifo(),
            speaker_cache_update_period: default_stream_update_period(),
            speaker_cache_length: default_cache_len(),
            speaker_cache_silence_frames_per_speaker: default_silence_per_spk(),
            prediction_score_threshold: default_pred_thresh(),
            latest_frames_score_boost: default_latest_boost(),
            strong_boost_rate: default_strong_rate(),
            weak_boost_rate: default_weak_rate(),
            min_positive_scores_rate: default_min_pos_rate(),
            num_speakers: default_num_speakers(),
            subsampling_factor: default_subsampling_factor(),
        }
    }
}

fn default_stream_fifo() -> usize {
    264
}
fn default_stream_update_period() -> usize {
    222
}
fn default_cache_len() -> usize {
    264
}
fn default_silence_per_spk() -> usize {
    1
}
fn default_pred_thresh() -> f32 {
    0.25
}
fn default_latest_boost() -> f32 {
    0.05
}
fn default_strong_rate() -> f32 {
    0.75
}
fn default_weak_rate() -> f32 {
    1.5
}
fn default_min_pos_rate() -> f32 {
    0.5
}

#[derive(Debug, Clone, Deserialize)]
pub struct Nemotron3Config {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub audio_config: Nemotron3AudioConfig,
    #[serde(default)]
    pub head_config: Nemotron3HeadConfig,
    #[serde(default)]
    pub streaming_config: Nemotron3StreamingConfig,
    #[serde(default = "default_offline_chunk_len")]
    pub chunk_length: usize,
    #[serde(default = "default_offline_right_ctx")]
    pub chunk_right_context: usize,
    #[serde(default)]
    pub chunk_left_context: usize,
    #[serde(default = "default_offline_fifo")]
    pub fifo_length: usize,
    #[serde(default = "default_offline_update_period")]
    pub speaker_cache_update_period: usize,
}

impl Default for Nemotron3Config {
    fn default() -> Self {
        Self {
            model_type: "nemotron3_diarization".to_string(),
            architectures: vec!["Nemotron3DiarizationForAudioFrameClassification".to_string()],
            audio_config: Nemotron3AudioConfig::default(),
            head_config: Nemotron3HeadConfig::default(),
            streaming_config: Nemotron3StreamingConfig::default(),
            chunk_length: default_offline_chunk_len(),
            chunk_right_context: default_offline_right_ctx(),
            chunk_left_context: 0,
            fifo_length: default_offline_fifo(),
            speaker_cache_update_period: default_offline_update_period(),
        }
    }
}

fn default_offline_chunk_len() -> usize {
    340
}
fn default_offline_right_ctx() -> usize {
    40
}
fn default_offline_fifo() -> usize {
    40
}
fn default_offline_update_period() -> usize {
    300
}

impl Nemotron3Config {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, NemotronError> {
        let text = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), NemotronError> {
        let ac = &self.audio_config;
        let hc = &self.head_config;
        let sc = &self.streaming_config;
        if ac.hidden_size == 0
            || ac.num_attention_heads == 0
            || ac.hidden_size % ac.num_attention_heads != 0
        {
            return Err(NemotronError::InvalidConfig(format!(
                "hidden_size ({}) not divisible by num_attention_heads ({})",
                ac.hidden_size, ac.num_attention_heads
            )));
        }
        if hc.audio_hidden_size != ac.hidden_size {
            return Err(NemotronError::InvalidConfig(format!(
                "head_config.audio_hidden_size ({}) != audio_config.hidden_size ({})",
                hc.audio_hidden_size, ac.hidden_size
            )));
        }
        if hc.subsampling_factor != ac.subsampling_factor || sc.subsampling_factor != ac.subsampling_factor {
            return Err(NemotronError::InvalidConfig("subsampling_factor mismatch across sub-configs".into()));
        }
        if sc.num_speakers != hc.num_speakers {
            return Err(NemotronError::InvalidConfig("num_speakers mismatch across sub-configs".into()));
        }
        let min_cache = (1 + sc.speaker_cache_silence_frames_per_speaker) * sc.num_speakers;
        if sc.speaker_cache_length < min_cache {
            return Err(NemotronError::InvalidConfig(format!(
                "speaker_cache_length ({}) < minimum ({min_cache})",
                sc.speaker_cache_length
            )));
        }
        Ok(())
    }

    /// Expected tensor count in `model.safetensors`: `14 + 13 * num_hidden_layers` (`417` for 31 layers).
    pub fn expected_tensor_count(&self) -> usize {
        14 + 13 * self.audio_config.num_hidden_layers
    }
}

/// Locate the cached HuggingFace snapshot directory for `nvidia/Nemotron-3-Diarization`.
pub fn find_cached_nemotron3_dir() -> Option<PathBuf> {
    let model_path = find_hf_cached_file(NEMOTRON3_HF_REPO_FOLDER, "model.safetensors")?;
    model_path.parent().map(Path::to_path_buf)
}

// ---------------------------------------------------------------------------
// 417-Tensor Safetensors Checkpoint Verifier

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemotronVerificationReport {
    pub total_tensors: usize,
    pub audio_tower_tensors: usize,
    pub head_tensors: usize,
    pub silence_tensors: usize,
    pub dtype_f32_count: usize,
    pub dtype_bf16_count: usize,
    pub total_parameters: u64,
    pub total_payload_bytes: u64,
}

/// Exhaustively verify every tensor key, dtype (`F32` or `BF16`), and shape in `model.safetensors`.
pub fn verify_nemotron3_safetensors(
    cfg: &Nemotron3Config,
    header: &SafeTensorsHeader,
) -> Result<NemotronVerificationReport, NemotronError> {
    cfg.validate()?;

    let d = cfg.audio_config.hidden_size as u64;
    let ffn = cfg.audio_config.intermediate_size as u64;
    let stacked_in = (cfg.audio_config.subsampling_factor * cfg.audio_config.num_mel_bins) as u64;
    let h_dim = cfg.head_config.hidden_size as u64;
    let up_out = (cfg.head_config.hidden_size * cfg.head_config.subsampling_factor) as u64;
    let n_spk = cfg.head_config.num_speakers as u64;

    let mut audio_tower_tensors = 0usize;
    let mut head_tensors = 0usize;
    let mut silence_tensors = 0usize;
    let mut dtype_f32_count = 0usize;
    let mut dtype_bf16_count = 0usize;
    let mut total_parameters = 0u64;
    let mut total_payload_bytes = 0u64;

    let mut check = |name: &str, expected_shape: &[u64]| -> Result<(), NemotronError> {
        let info = header.tensor(name).ok_or_else(|| {
            NemotronError::TensorMismatch(format!("missing expected tensor {name:?}"))
        })?;
        match info.dtype {
            DType::F32 => dtype_f32_count += 1,
            DType::BF16 => dtype_bf16_count += 1,
            other => {
                return Err(NemotronError::TensorMismatch(format!(
                    "tensor {name:?} has unsupported dtype {other} (expected F32 or BF16)"
                )));
            }
        }
        if info.shape.as_slice() != expected_shape {
            return Err(NemotronError::TensorMismatch(format!(
                "tensor {name:?} shape {:?} != expected {:?}",
                info.shape, expected_shape
            )));
        }
        total_parameters += info.num_elements()?;
        total_payload_bytes += info.byte_len();
        Ok(())
    };

    // 1. Audio tower embedder + input/final LayerNorms (5 tensors)
    for (name, shape) in [
        ("model.audio_tower.embedder.projection.weight", vec![d, stacked_in]),
        ("model.audio_tower.input_layer_norm.weight", vec![d]),
        ("model.audio_tower.input_layer_norm.bias", vec![d]),
        ("model.audio_tower.layer_norm.weight", vec![d]),
        ("model.audio_tower.layer_norm.bias", vec![d]),
    ] {
        check(name, &shape)?;
        audio_tower_tensors += 1;
    }

    // 2. 31 Transformer encoder layers (31 * 13 = 403 tensors)
    for i in 0..cfg.audio_config.num_hidden_layers {
        let p = format!("model.audio_tower.layers.{i}");
        for (suffix, shape) in [
            ("layer_norm1.weight", vec![d]),
            ("layer_norm1.bias", vec![d]),
            ("self_attn.q_proj.weight", vec![d, d]),
            ("self_attn.k_proj.weight", vec![d, d]),
            ("self_attn.v_proj.weight", vec![d, d]),
            ("self_attn.o_proj.weight", vec![d, d]),
            ("self_attn.o_proj.bias", vec![d]),
            ("layer_norm2.weight", vec![d]),
            ("layer_norm2.bias", vec![d]),
            ("mlp.fc1.weight", vec![ffn, d]),
            ("mlp.fc1.bias", vec![ffn]),
            ("mlp.fc2.weight", vec![d, ffn]),
            ("mlp.fc2.bias", vec![d]),
        ] {
            let full = format!("{p}.{suffix}");
            check(&full, &shape)?;
            audio_tower_tensors += 1;
        }
    }

    // 3. Projection, sub-pixel upsampler, and classifier head (8 tensors)
    for (name, shape) in [
        ("model.proj.weight", vec![h_dim, d]),
        ("model.proj.bias", vec![h_dim]),
        ("model.upsampler.conv.weight", vec![up_out, h_dim, 3]),
        ("model.upsampler.conv.bias", vec![up_out]),
        ("classifier.dense.weight", vec![h_dim, h_dim]),
        ("classifier.dense.bias", vec![h_dim]),
        ("classifier.out_proj.weight", vec![n_spk, h_dim]),
        ("classifier.out_proj.bias", vec![n_spk]),
    ] {
        check(name, &shape)?;
        head_tensors += 1;
    }

    // 4. Learned silence embedding (1 tensor)
    check("silence_embeds", &[d])?;
    silence_tensors += 1;

    let verified_total = audio_tower_tensors + head_tensors + silence_tensors;
    let expected_total = cfg.expected_tensor_count();
    if verified_total != expected_total || header.len() != expected_total {
        return Err(NemotronError::TensorMismatch(format!(
            "tensor count mismatch: verified {verified_total}, header has {}, expected {expected_total}",
            header.len()
        )));
    }

    Ok(NemotronVerificationReport {
        total_tensors: verified_total,
        audio_tower_tensors,
        head_tensors,
        silence_tensors,
        dtype_f32_count,
        dtype_bf16_count,
        total_parameters,
        total_payload_bytes,
    })
}

// ---------------------------------------------------------------------------
// Arrival-Order Speaker Cache + FIFO Queue (exact Transformers reference math)

/// Streaming state of `Nemotron-3-Diarization`: the Arrival-Order Speaker Cache and FIFO queue
/// of recent encoder frames attended to by every chunk.
#[derive(Debug, Clone)]
pub struct SpeakerCache {
    pub fifo_length: usize,
    pub speaker_cache_update_period: usize,
    pub speaker_cache_length: usize,
    pub num_silence_frames: usize,
    pub prediction_score_threshold: f32,
    pub latest_frames_score_boost: f32,
    pub num_speakers: usize,
    pub subsampling_factor: usize,
    pub hidden_size: usize,
    pub min_positive_scores: usize,
    pub num_strong_boosted_frames: usize,
    pub num_weak_boosted_frames: usize,

    /// Cached encoder embeddings `[num_cache_frames, hidden_size]`.
    pub embeds: Vec<f32>,
    /// Cached per-encoder-frame pooled speaker probabilities `[num_cache_frames, num_speakers]`.
    pub probs: Vec<f32>,
    /// Recent FIFO encoder embeddings `[num_fifo_frames, hidden_size]`.
    pub fifo: Vec<f32>,
    pub num_cache_frames: usize,
    pub num_fifo_frames: usize,
    pub is_compressed: bool,
}

impl SpeakerCache {
    /// Construct a streaming `SpeakerCache` using `streaming_config` defaults (`fifo=264, update=222`).
    pub fn new_streaming(cfg: &Nemotron3StreamingConfig, hidden_size: usize) -> Self {
        Self::with_overrides(cfg, hidden_size, None, None)
    }

    /// Construct an offline `SpeakerCache` using `Nemotron3Config` offline FIFO overrides (`fifo=40, update=300`).
    pub fn new_offline(cfg: &Nemotron3Config) -> Self {
        Self::with_overrides(
            &cfg.streaming_config,
            cfg.audio_config.hidden_size,
            Some(cfg.fifo_length),
            Some(cfg.speaker_cache_update_period),
        )
    }

    pub fn with_overrides(
        cfg: &Nemotron3StreamingConfig,
        hidden_size: usize,
        fifo_length: Option<usize>,
        speaker_cache_update_period: Option<usize>,
    ) -> Self {
        let budget = cfg.speaker_cache_length / cfg.num_speakers
            - cfg.speaker_cache_silence_frames_per_speaker;
        let min_positive_scores = ((budget as f64) * (cfg.min_positive_scores_rate as f64)).floor() as usize;
        let num_strong_boosted_frames = ((budget as f64) * (cfg.strong_boost_rate as f64)).floor() as usize;
        let num_weak_boosted_frames = ((budget as f64) * (cfg.weak_boost_rate as f64)).floor() as usize;

        Self {
            fifo_length: fifo_length.unwrap_or(cfg.fifo_length),
            speaker_cache_update_period: speaker_cache_update_period
                .unwrap_or(cfg.speaker_cache_update_period),
            speaker_cache_length: cfg.speaker_cache_length,
            num_silence_frames: cfg.speaker_cache_silence_frames_per_speaker,
            prediction_score_threshold: cfg.prediction_score_threshold,
            latest_frames_score_boost: cfg.latest_frames_score_boost,
            num_speakers: cfg.num_speakers,
            subsampling_factor: cfg.subsampling_factor,
            hidden_size,
            min_positive_scores,
            num_strong_boosted_frames,
            num_weak_boosted_frames,
            embeds: Vec::new(),
            probs: Vec::new(),
            fifo: Vec::new(),
            num_cache_frames: 0,
            num_fifo_frames: 0,
            is_compressed: false,
        }
    }

    /// Total number of cached + FIFO encoder frames currently stored.
    #[inline]
    pub fn cached_frame_count(&self) -> usize {
        self.num_cache_frames + self.num_fifo_frames
    }

    /// Concatenate `[cache_embeds, fifo_embeds]` -> `[num_cache_frames + num_fifo_frames, hidden_size]`.
    pub fn get_embeds(&self) -> Vec<f32> {
        let total = self.cached_frame_count() * self.hidden_size;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&self.embeds[..self.num_cache_frames * self.hidden_size]);
        out.extend_from_slice(&self.fifo[..self.num_fifo_frames * self.hidden_size]);
        out
    }

    /// Average-pool `sigmoid(logits)` across `subsampling_factor` frames to encoder rate.
    pub fn pool_probs(&self, chunk_logits: &[f32], num_input_frames: usize, mask: Option<&[bool]>) -> Vec<f32> {
        let f = self.subsampling_factor;
        let spk = self.num_speakers;
        let inv_f = 1.0f32 / (f as f32);
        let mut probs = vec![0.0f32; num_input_frames * spk];
        for t in 0..num_input_frames {
            if let Some(m) = mask {
                if !m[t] {
                    continue;
                }
            }
            let out_row = &mut probs[t * spk..(t + 1) * spk];
            for k in 0..f {
                let logit_row = &chunk_logits[(t * f + k) * spk..(t * f + k + 1) * spk];
                for s in 0..spk {
                    out_row[s] += 1.0f32 / (1.0f32 + (-logit_row[s]).exp());
                }
            }
            for v in out_row.iter_mut() {
                *v *= inv_f;
            }
        }
        probs
    }

    /// Number of oldest FIFO frames moved into the speaker cache when FIFO overflows.
    #[inline]
    pub fn num_popped_frames(&self, num_fifo_frames: usize) -> usize {
        if num_fifo_frames <= self.fifo_length {
            return 0;
        }
        let num_popped = self
            .speaker_cache_update_period
            .max(num_fifo_frames - self.fifo_length);
        num_popped.min(num_fifo_frames)
    }

    /// Update FIFO & Arrival-Order Speaker Cache after one chunk forward pass.
    pub fn update(
        &mut self,
        chunk_input_embeds: &[f32],
        chunk_logits: &[f32],
        silence_embeds: &[f32],
        num_chunk_frames: usize,
        mask: Option<&[bool]>,
        num_lookback_frames: usize,
    ) {
        let d = self.hidden_size;
        let spk = self.num_speakers;
        let num_input_frames = chunk_input_embeds.len() / d;
        debug_assert_eq!(chunk_input_embeds.len(), num_input_frames * d);
        debug_assert_eq!(
            chunk_logits.len(),
            num_input_frames * self.subsampling_factor * spk
        );

        let num_cache_frames = self.num_cache_frames;
        let num_fifo_frames = self.num_fifo_frames;
        let probs = self.pool_probs(chunk_logits, num_input_frames, mask);

        let chunk_start = num_cache_frames + num_fifo_frames + num_lookback_frames;
        let chunk_embeds = &chunk_input_embeds[chunk_start * d..(chunk_start + num_chunk_frames) * d];

        let mut fifo_embeds = Vec::with_capacity((num_fifo_frames + num_chunk_frames) * d);
        fifo_embeds.extend_from_slice(&self.fifo[..num_fifo_frames * d]);
        fifo_embeds.extend_from_slice(chunk_embeds);
        let new_fifo_count = num_fifo_frames + num_chunk_frames;

        let num_popped = self.num_popped_frames(new_fifo_count);
        if num_popped > 0 {
            let mut fifo_probs = Vec::with_capacity(new_fifo_count * spk);
            fifo_probs.extend_from_slice(
                &probs[num_cache_frames * spk..(num_cache_frames + num_fifo_frames) * spk],
            );
            fifo_probs.extend_from_slice(
                &probs[chunk_start * spk..(chunk_start + num_chunk_frames) * spk],
            );

            let stored_probs = if self.is_compressed {
                &self.probs[..num_cache_frames * spk]
            } else {
                &probs[..num_cache_frames * spk]
            };

            let mut cache_embeds = Vec::with_capacity((num_cache_frames + num_popped) * d);
            cache_embeds.extend_from_slice(&self.embeds[..num_cache_frames * d]);
            cache_embeds.extend_from_slice(&fifo_embeds[..num_popped * d]);

            let mut cache_probs = Vec::with_capacity((num_cache_frames + num_popped) * spk);
            cache_probs.extend_from_slice(stored_probs);
            cache_probs.extend_from_slice(&fifo_probs[..num_popped * spk]);

            let remaining_fifo = fifo_embeds[num_popped * d..].to_vec();
            fifo_embeds = remaining_fifo;

            let total_cache = num_cache_frames + num_popped;
            if total_cache > self.speaker_cache_length {
                let (comp_embeds, comp_probs) =
                    self.compress(&cache_embeds, &cache_probs, total_cache, silence_embeds);
                self.embeds = comp_embeds;
                self.probs = comp_probs;
                self.num_cache_frames = self.speaker_cache_length;
                self.is_compressed = true;
            } else {
                self.embeds = cache_embeds;
                self.probs = cache_probs;
                self.num_cache_frames = total_cache;
            }
        }

        self.num_fifo_frames = fifo_embeds.len() / d;
        self.fifo = fifo_embeds;
    }

    /// Compute frame importance scores `[num_frames, num_speakers]`.
    fn get_frame_scores(&self, probs: &[f32], num_frames: usize) -> Vec<f32> {
        let spk = self.num_speakers;
        let thresh = self.prediction_score_threshold;
        let ln_half = 0.5f32.ln();
        let mut scores = vec![f32::NEG_INFINITY; num_frames * spk];
        let mut is_speech = vec![false; num_frames * spk];

        for t in 0..num_frames {
            let p_row = &probs[t * spk..(t + 1) * spk];
            let mut sum_lc = 0.0f32;
            let mut lc_buf = [0.0f32; 16];
            debug_assert!(spk <= lc_buf.len());
            for s in 0..spk {
                let lc = (1.0f32 - p_row[s]).max(thresh).ln();
                lc_buf[s] = lc;
                sum_lc += lc;
            }
            for s in 0..spk {
                let idx = t * spk + s;
                let p = p_row[s];
                if p > 0.5 {
                    is_speech[idx] = true;
                    let lp = p.max(thresh).ln();
                    scores[idx] = lp - lc_buf[s] + sum_lc - ln_half;
                }
            }
        }

        for s in 0..spk {
            let mut pos_count = 0usize;
            for t in 0..num_frames {
                if scores[t * spk + s] > 0.0 {
                    pos_count += 1;
                }
            }
            if pos_count >= self.min_positive_scores {
                for t in 0..num_frames {
                    let idx = t * spk + s;
                    if is_speech[idx] && !(scores[idx] > 0.0) {
                        scores[idx] = f32::NEG_INFINITY;
                    }
                }
            }
        }

        scores
    }

    fn boost_scores(&self, scores: &mut [f32], num_frames: usize, num_boosted: usize, boost: f32) {
        let spk = self.num_speakers;
        let k = num_boosted.min(num_frames);
        if k == 0 {
            return;
        }
        let mut col: Vec<(f32, usize)> = Vec::with_capacity(num_frames);
        for s in 0..spk {
            col.clear();
            for t in 0..num_frames {
                col.push((scores[t * spk + s], t));
            }
            col.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, t) in col.iter().take(k) {
                scores[t * spk + s] += boost;
            }
        }
    }

    /// Compress `num_frames > speaker_cache_length` frames down to `speaker_cache_length` frames,
    /// grouped by speaker in chronological order with reserved silence slots.
    fn compress(
        &self,
        embeds: &[f32],
        probs: &[f32],
        num_frames: usize,
        silence_embeds: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.hidden_size;
        let spk = self.num_speakers;
        let mut scores = self.get_frame_scores(probs, num_frames);

        // Bonus for frames newly popped from FIFO beyond cache capacity.
        for t in self.speaker_cache_length..num_frames {
            for s in 0..spk {
                scores[t * spk + s] += self.latest_frames_score_boost;
            }
        }

        let ln_half = 0.5f32.ln();
        self.boost_scores(&mut scores, num_frames, self.num_strong_boosted_frames, -2.0 * ln_half);
        self.boost_scores(&mut scores, num_frames, self.num_weak_boosted_frames, -ln_half);

        // Append `num_silence_frames` rows of +inf per speaker, flattened speaker-major:
        // flat_idx = s * num_scored_frames + t.
        let num_scored_frames = num_frames + self.num_silence_frames;
        let sentinel = num_scored_frames * spk;
        let mut flat: Vec<(f32, usize)> = Vec::with_capacity(sentinel);
        for s in 0..spk {
            for t in 0..num_frames {
                flat.push((scores[t * spk + s], s * num_scored_frames + t));
            }
            for sil in 0..self.num_silence_frames {
                flat.push((f32::INFINITY, s * num_scored_frames + num_frames + sil));
            }
        }

        flat.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut selected: Vec<usize> = flat
            .iter()
            .take(self.speaker_cache_length)
            .map(|&(sc, idx)| if sc == f32::NEG_INFINITY { sentinel } else { idx })
            .collect();
        selected.sort_unstable();

        let mut out_embeds = Vec::with_capacity(self.speaker_cache_length * d);
        let mut out_probs = Vec::with_capacity(self.speaker_cache_length * spk);
        for idx in selected {
            let frame_idx = if idx == sentinel {
                num_frames
            } else {
                (idx % num_scored_frames).min(num_frames)
            };
            if frame_idx == num_frames {
                out_embeds.extend_from_slice(&silence_embeds[..d]);
                out_probs.extend(std::iter::repeat_n(0.0f32, spk));
            } else {
                out_embeds.extend_from_slice(&embeds[frame_idx * d..(frame_idx + 1) * d]);
                out_probs.extend_from_slice(&probs[frame_idx * spk..(frame_idx + 1) * spk]);
            }
        }

        (out_embeds, out_probs)
    }
}

// ---------------------------------------------------------------------------
// Speaker Segments & Non-Overlapping Turn Resolver (matching worker.py)

/// Diarized speaker activity span in seconds (arrival-ordered `speaker` index `0..8`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerSpan {
    pub start: f32,
    pub end: f32,
    pub speaker: usize,
}

impl SpeakerSpan {
    #[inline]
    pub fn duration(&self) -> f32 {
        (self.end - self.start).max(0.0)
    }
}

/// Convert `[num_frames, num_speakers]` logits (10 ms / frame) to arrival-ordered speaker spans,
/// matching `Nemotron3DiarizationProcessor.extract_speaker_dict`.
pub fn extract_raw_speaker_spans(
    logits: &[f32],
    num_frames: usize,
    num_speakers: usize,
    threshold: f32,
) -> Vec<SpeakerSpan> {
    if num_frames == 0 || num_speakers == 0 {
        return Vec::new();
    }
    let frame_duration = (NEMOTRON_HOP_LENGTH as f64) / (NEMOTRON_SAMPLE_RATE as f64); // 0.01 s
    let round2 = |frames: usize| -> f32 { (((frames as f64) * frame_duration) * 100.0).round() as f32 / 100.0 };

    let mut segments = Vec::new();
    for spk in 0..num_speakers {
        let mut active = false;
        let mut start_frame = 0usize;
        for t in 0..num_frames {
            let logit = logits[t * num_speakers + spk];
            let prob = 1.0f32 / (1.0f32 + (-logit).exp());
            let is_on = prob > threshold;
            if is_on && !active {
                start_frame = t;
                active = true;
            } else if !is_on && active {
                segments.push(SpeakerSpan {
                    start: round2(start_frame),
                    end: round2(t),
                    speaker: spk,
                });
                active = false;
            }
        }
        if active {
            segments.push(SpeakerSpan {
                start: round2(start_frame),
                end: round2(num_frames),
                speaker: spk,
            });
        }
    }

    segments.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.speaker.cmp(&b.speaker)));
    segments
}

/// Merge brief micro-pauses (`<= max_gap_s`, default `0.45 s`) within the same speaker track
/// and discard spans shorter than `min_dur_s` (default `0.48 s`), matching `worker.py::_run_nemotron_segments`.
pub fn merge_speaker_spans(
    raw_spans: &[SpeakerSpan],
    max_gap_s: f32,
    min_dur_s: f32,
) -> Vec<SpeakerSpan> {
    let mut by_spk: BTreeMap<usize, Vec<(f32, f32)>> = BTreeMap::new();
    for sg in raw_spans {
        let entry = by_spk.entry(sg.speaker).or_default();
        if let Some(last) = entry.last_mut() {
            if sg.start - last.1 <= max_gap_s + 1e-4 {
                last.1 = last.1.max(sg.end);
                continue;
            }
        }
        entry.push((sg.start, sg.end));
    }

    let mut merged = Vec::new();
    for (speaker, spans) in by_spk {
        for (start, end) in spans {
            if end - start >= min_dur_s {
                merged.push(SpeakerSpan { start, end, speaker });
            }
        }
    }
    merged.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.speaker.cmp(&b.speaker)));
    merged
}

/// Resolve overlapping speaker intervals into clean non-overlapping dominant turns,
/// matching `worker.py::MultiSpeakerDiarizer::split_by_speaker_change` lines 559-593.
pub fn resolve_non_overlapping_turns(merged_spans: &[SpeakerSpan]) -> Vec<SpeakerSpan> {
    let mut ranked = merged_spans.to_vec();
    ranked.sort_by(|a, b| {
        b.duration()
            .total_cmp(&a.duration())
            .then_with(|| a.start.total_cmp(&b.start))
            .then_with(|| a.speaker.cmp(&b.speaker))
    });

    let mut claimed: Vec<(f32, f32)> = Vec::new();
    let mut resolved: Vec<SpeakerSpan> = Vec::new();

    for sg in ranked {
        let mut st = sg.start;
        let mut en = sg.end;
        let seg_len = en - st;
        if seg_len < 0.48 {
            continue;
        }

        let mut ov = 0.0f32;
        for &(cst, cen) in &claimed {
            ov += (en.min(cen) - st.max(cst)).max(0.0);
        }

        if ov / seg_len > 0.45 {
            let mut pieces = vec![(st, en)];
            for &(cst, cen) in &claimed {
                let mut nxt = Vec::new();
                for (p0, p1) in pieces {
                    if cen <= p0 || cst >= p1 {
                        nxt.push((p0, p1));
                    } else {
                        if p0 < cst {
                            nxt.push((p0, cst));
                        }
                        if cen < p1 {
                            nxt.push((cen, p1));
                        }
                    }
                }
                pieces = nxt;
            }
            pieces.retain(|&(p0, p1)| (p1 - p0) >= 0.42);
            let Some(&(best_st, best_en)) = pieces
                .iter()
                .max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)))
            else {
                continue;
            };
            st = best_st;
            en = best_en;
        }

        claimed.push((st, en));
        resolved.push(SpeakerSpan {
            start: st,
            end: en,
            speaker: sg.speaker,
        });
    }

    resolved.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.speaker.cmp(&b.speaker)));
    resolved
}

// ---------------------------------------------------------------------------
// GPU-Resident Weight Structures & Scratch Arena

/// GPU weight storage precision for linear and conv weights (norms/biases/activations remain F32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPrecision {
    /// BF16 weights on GPU (`~189 MiB` VRAM, matches official PyTorch BF16 footprint) with F32 activations.
    Bf16,
    /// Full F32 weights on GPU (`~378 MiB` VRAM).
    F32,
}

impl Default for WeightPrecision {
    fn default() -> Self {
        Self::Bf16
    }
}

struct LinearGpu {
    weight: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    out_features: usize,
    in_features: usize,
}

impl LinearGpu {
    fn bias_ptr(&self) -> u64 {
        self.bias.as_ref().map_or(0, DeviceBuffer::device_ptr)
    }
}

struct LayerNormGpu {
    weight: DeviceBuffer,
    bias: DeviceBuffer,
}

struct EncoderLayerGpu {
    ln1: LayerNormGpu,
    q_proj: LinearGpu,
    k_proj: LinearGpu,
    v_proj: LinearGpu,
    o_proj: LinearGpu,
    ln2: LayerNormGpu,
    fc1: LinearGpu,
    fc2: LinearGpu,
}

struct Conv1dK3Gpu {
    weight: DeviceBuffer,
    bias: DeviceBuffer,
    c_in: usize,
    c_out: usize,
}

struct ScratchBuffers {
    cap_seq: usize,
    embed_in: DeviceBuffer,  // [cap, subsampling * num_mels] = [cap, 1024]
    embed_out: DeviceBuffer, // [cap, d]
    hidden: DeviceBuffer,    // [cap, d]
    norm: DeviceBuffer,      // [cap, d]
    q: DeviceBuffer,         // [cap, d]
    k: DeviceBuffer,         // [cap, d]
    v: DeviceBuffer,         // [cap, d]
    attn_out: DeviceBuffer,  // [cap, d]
    proj_out: DeviceBuffer,  // [cap, max(d, head_hidden)]
    ffn: DeviceBuffer,       // [cap, ffn]
    up: DeviceBuffer,        // [cap * subsampling, head_hidden] = [cap, 1536]
    cls: DeviceBuffer,       // [cap * subsampling, head_hidden]
    logits: DeviceBuffer,    // [cap * subsampling, num_speakers]
}

impl ScratchBuffers {
    fn alloc(dev: &CudaDevice, cfg: &Nemotron3Config, cap_seq: usize) -> Result<Self, CudaError> {
        let cap = cap_seq.max(16);
        let d = cfg.audio_config.hidden_size;
        let ffn = cfg.audio_config.intermediate_size;
        let sub = cfg.audio_config.subsampling_factor;
        let mels = cfg.audio_config.num_mel_bins;
        let h_dim = cfg.head_config.hidden_size;
        let n_spk = cfg.head_config.num_speakers;

        Ok(Self {
            cap_seq: cap,
            embed_in: dev.alloc_bytes(cap * sub * mels * 4)?,
            embed_out: dev.alloc_bytes(cap * d * 4)?,
            hidden: dev.alloc_bytes(cap * d * 4)?,
            norm: dev.alloc_bytes(cap * d * 4)?,
            q: dev.alloc_bytes(cap * d * 4)?,
            k: dev.alloc_bytes(cap * d * 4)?,
            v: dev.alloc_bytes(cap * d * 4)?,
            attn_out: dev.alloc_bytes(cap * d * 4)?,
            proj_out: dev.alloc_bytes(cap * d.max(h_dim) * 4)?,
            ffn: dev.alloc_bytes(cap * ffn * 4)?,
            up: dev.alloc_bytes(cap * sub * h_dim * 4)?,
            cls: dev.alloc_bytes(cap * sub * h_dim * 4)?,
            logits: dev.alloc_bytes(cap * sub * n_spk * 4)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Complete GPU Runtime: Nemotron3Diarizer

/// End-to-end pure-Rust GPU runtime for NVIDIA `Nemotron-3-Diarization` (8-speaker EEND).
pub struct Nemotron3Diarizer {
    pub config: Nemotron3Config,
    pub precision: WeightPrecision,
    pub streaming_mode: StreamingMode,
    pub feature_extractor: NemotronMel128,

    embedder_proj: LinearGpu,
    input_ln: LayerNormGpu,
    layers: Vec<EncoderLayerGpu>,
    final_ln: LayerNormGpu,
    head_proj: LinearGpu,
    upsampler_conv: Conv1dK3Gpu,
    cls_dense: LinearGpu,
    cls_out_proj: LinearGpu,
    silence_embeds: Vec<f32>,

    scratch: ScratchBuffers,
    kernels: NemotronKernels,
    stream: CudaStream,
    // Drop order: keep `device` LAST so the CUDA primary context outlives all buffers,
    // modules, and streams during Drop!
    device: Arc<CudaDevice>,
    pub total_weight_vram_bytes: usize,
}

impl Nemotron3Diarizer {
    /// Load `nvidia/Nemotron-3-Diarization` from the local HuggingFace Hub cache on GPU `device_ordinal`.
    pub fn load_from_hf_cache(
        device_ordinal: i32,
        precision: WeightPrecision,
    ) -> Result<Self, NemotronError> {
        let dir = find_cached_nemotron3_dir().ok_or_else(|| {
            NemotronError::ModelNotFound(
                "nvidia/Nemotron-3-Diarization not found in HuggingFace cache".into(),
            )
        })?;
        Self::load_from_dir(dir, device_ordinal, precision)
    }

    /// Load `Nemotron-3-Diarization` from a directory containing `config.json` and `model.safetensors`
    /// using the embedded portable `compute_75` PTX directly via `nvcuda.dll` (ZERO NVRTC DLL
    /// required at runtime unless `VOICE_FORCE_NVRTC=1`!).
    pub fn load_from_dir<P: AsRef<Path>>(
        dir: P,
        device_ordinal: i32,
        precision: WeightPrecision,
    ) -> Result<Self, NemotronError> {
        let dir = dir.as_ref();
        let config_path = dir.join("config.json");
        let weights_path = dir.join("model.safetensors");
        let config = if config_path.is_file() {
            Nemotron3Config::from_file(&config_path)?
        } else {
            Nemotron3Config::default()
        };

        let driver = CudaDriver::load_and_init()?;
        let device = CudaDevice::new(driver, device_ordinal)?;
        if force_nvrtc_enabled() {
            let nvrtc_path = NvrtcCompiler::discover_dll_path().ok_or_else(|| {
                NemotronError::Cuda(CudaError::LibraryLoadFailed {
                    library: "nvrtc64_*.dll".into(),
                    message: "VOICE_FORCE_NVRTC=1 set, but NVRTC DLL not found in VOICE_NVRTC_DLL, CUDA_PATH\\bin, or PATH".into(),
                })
            })?;
            let nvrtc = NvrtcCompiler::load(nvrtc_path)?;
            Self::load_with_device(&weights_path, config, device, &nvrtc, precision)
        } else {
            Self::load_with_device_ptx(&weights_path, config, device, precision)
        }
    }

    /// Load all 417 tensors onto an already-initialized [`CudaDevice`] using embedded portable
    /// `compute_75` PTX directly via `nvcuda.dll` (ZERO NVRTC DLL required at runtime!).
    pub fn load_with_device_ptx<P: AsRef<Path>>(
        safetensors_path: P,
        config: Nemotron3Config,
        device: Arc<CudaDevice>,
        precision: WeightPrecision,
    ) -> Result<Self, NemotronError> {
        Self::load_with_device_internal(safetensors_path, config, device, None, precision)
    }

    /// Load all 417 tensors onto an already-initialized [`CudaDevice`] using embedded portable
    /// PTX first (falling back to `nvrtc` only when `VOICE_FORCE_NVRTC=1`).
    pub fn load_with_device<P: AsRef<Path>>(
        safetensors_path: P,
        config: Nemotron3Config,
        device: Arc<CudaDevice>,
        nvrtc: &NvrtcCompiler,
        precision: WeightPrecision,
    ) -> Result<Self, NemotronError> {
        Self::load_with_device_internal(safetensors_path, config, device, Some(nvrtc), precision)
    }

    fn load_with_device_internal<P: AsRef<Path>>(
        safetensors_path: P,
        config: Nemotron3Config,
        device: Arc<CudaDevice>,
        nvrtc: Option<&NvrtcCompiler>,
        precision: WeightPrecision,
    ) -> Result<Self, NemotronError> {
        device.bind_to_thread()?;
        let st = SafeTensorsFile::open(safetensors_path)?;
        let _report = verify_nemotron3_safetensors(&config, st.header())?;

        let kernels = NemotronKernels::load_auto(&device, nvrtc)?;
        let stream = device.create_stream()?;

        let mut total_vram = 0usize;
        let d = config.audio_config.hidden_size;
        let ffn = config.audio_config.intermediate_size;
        let stacked_in = config.audio_config.subsampling_factor * config.audio_config.num_mel_bins;
        let h_dim = config.head_config.hidden_size;
        let up_out = h_dim * config.head_config.subsampling_factor;
        let n_spk = config.head_config.num_speakers;

        let upload_matrix = |name: &str, vram: &mut usize| -> Result<DeviceBuffer, NemotronError> {
            let buf = upload_weight_tensor(&device, &st, name, precision)?;
            *vram += buf.byte_len();
            Ok(buf)
        };
        let upload_vec_f32 = |name: &str, vram: &mut usize| -> Result<DeviceBuffer, NemotronError> {
            let vals = read_tensor_as_f32(&st, name)?;
            let buf = device.upload_bytes(f32_slice_as_bytes(&vals))?;
            *vram += buf.byte_len();
            Ok(buf)
        };
        let load_ln = |prefix: &str, vram: &mut usize| -> Result<LayerNormGpu, NemotronError> {
            Ok(LayerNormGpu {
                weight: upload_vec_f32(&format!("{prefix}.weight"), vram)?,
                bias: upload_vec_f32(&format!("{prefix}.bias"), vram)?,
            })
        };
        let load_linear = |prefix: &str,
                           out_f: usize,
                           in_f: usize,
                           has_bias: bool,
                           vram: &mut usize|
         -> Result<LinearGpu, NemotronError> {
            let weight = upload_matrix(&format!("{prefix}.weight"), vram)?;
            let bias = if has_bias {
                Some(upload_vec_f32(&format!("{prefix}.bias"), vram)?)
            } else {
                None
            };
            Ok(LinearGpu {
                weight,
                bias,
                out_features: out_f,
                in_features: in_f,
            })
        };

        let embedder_proj = load_linear(
            "model.audio_tower.embedder.projection",
            d,
            stacked_in,
            false,
            &mut total_vram,
        )?;
        let input_ln = load_ln("model.audio_tower.input_layer_norm", &mut total_vram)?;

        let mut layers = Vec::with_capacity(config.audio_config.num_hidden_layers);
        for i in 0..config.audio_config.num_hidden_layers {
            let p = format!("model.audio_tower.layers.{i}");
            layers.push(EncoderLayerGpu {
                ln1: load_ln(&format!("{p}.layer_norm1"), &mut total_vram)?,
                q_proj: load_linear(&format!("{p}.self_attn.q_proj"), d, d, false, &mut total_vram)?,
                k_proj: load_linear(&format!("{p}.self_attn.k_proj"), d, d, false, &mut total_vram)?,
                v_proj: load_linear(&format!("{p}.self_attn.v_proj"), d, d, false, &mut total_vram)?,
                o_proj: load_linear(&format!("{p}.self_attn.o_proj"), d, d, true, &mut total_vram)?,
                ln2: load_ln(&format!("{p}.layer_norm2"), &mut total_vram)?,
                fc1: load_linear(&format!("{p}.mlp.fc1"), ffn, d, true, &mut total_vram)?,
                fc2: load_linear(&format!("{p}.mlp.fc2"), d, ffn, true, &mut total_vram)?,
            });
        }

        let final_ln = load_ln("model.audio_tower.layer_norm", &mut total_vram)?;
        let head_proj = load_linear("model.proj", h_dim, d, true, &mut total_vram)?;
        let upsampler_conv = Conv1dK3Gpu {
            weight: upload_matrix("model.upsampler.conv.weight", &mut total_vram)?,
            bias: upload_vec_f32("model.upsampler.conv.bias", &mut total_vram)?,
            c_in: h_dim,
            c_out: up_out,
        };
        let cls_dense = load_linear("classifier.dense", h_dim, h_dim, true, &mut total_vram)?;
        let cls_out_proj = load_linear("classifier.out_proj", n_spk, h_dim, true, &mut total_vram)?;
        let silence_embeds = read_tensor_as_f32(&st, "silence_embeds")?;

        // Default scratch capacity covers full streaming cache (264) + FIFO (264) + chunk (<=72) = 600.
        let initial_cap = config.streaming_config.speaker_cache_length
            + config.streaming_config.fifo_length
            + 72;
        let scratch = ScratchBuffers::alloc(&device, &config, initial_cap)?;

        Ok(Self {
            config,
            precision,
            streaming_mode: StreamingMode::VeryLowLatency,
            feature_extractor: NemotronMel128::default(),
            device,
            stream,
            kernels,
            embedder_proj,
            input_ln,
            layers,
            final_ln,
            head_proj,
            upsampler_conv,
            cls_dense,
            cls_out_proj,
            silence_embeds,
            scratch,
            total_weight_vram_bytes: total_vram,
        })
    }

    /// Compiled CUDA target arch string (e.g. `"sm_120"` or `"compute_80"`).
    pub fn cuda_arch_target(&self) -> &str {
        &self.kernels.arch_target
    }

    /// Change streaming mode (`VeryLowLatency` `[6, 2]` by default).
    pub fn set_streaming_mode(&mut self, mode: StreamingMode) {
        self.streaming_mode = mode;
    }

    /// Learned silence embedding (`[512]`).
    pub fn silence_embeds(&self) -> &[f32] {
        &self.silence_embeds
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<(), CudaError> {
        if seq_len > self.scratch.cap_seq {
            let new_cap = seq_len.next_power_of_two().max(seq_len);
            self.scratch = ScratchBuffers::alloc(&self.device, &self.config, new_cap)?;
        }
        Ok(())
    }

    #[inline]
    fn use_bf16_weights(&self) -> bool {
        self.precision == WeightPrecision::Bf16
    }

    /// Stack `8` consecutive 128-bin mel frames (zero-padding trailing partial group) and project `1024 -> 512`.
    pub fn embed_mel_features(
        &mut self,
        features: &[f32],
        num_frames: usize,
    ) -> Result<(Vec<f32>, usize), NemotronError> {
        let sub = self.config.audio_config.subsampling_factor;
        let mels = self.config.audio_config.num_mel_bins;
        let d = self.config.audio_config.hidden_size;
        if num_frames == 0 {
            return Ok((Vec::new(), 0));
        }
        if features.len() < num_frames * mels {
            return Err(NemotronError::InvalidInput(format!(
                "mel buffer len {} < num_frames({num_frames}) * num_mels({mels})",
                features.len()
            )));
        }

        let rem = num_frames % sub;
        let pad_frames = if rem == 0 { 0 } else { sub - rem };
        let padded_frames = num_frames + pad_frames;
        let num_embeds = padded_frames / sub;

        let mut stacked = vec![0.0f32; padded_frames * mels];
        stacked[..num_frames * mels].copy_from_slice(&features[..num_frames * mels]);

        self.device.bind_to_thread()?;
        self.ensure_scratch(num_embeds)?;

        self.scratch
            .embed_in
            .copy_from_host_async(f32_slice_as_bytes(&stacked), &self.stream)?;
        self.kernels.launch_gemm_f32(
            self.scratch.embed_in.device_ptr(),
            self.embedder_proj.weight.device_ptr(),
            self.embedder_proj.bias_ptr(),
            self.scratch.embed_out.device_ptr(),
            num_embeds as i32,
            self.embedder_proj.out_features as i32,
            self.embedder_proj.in_features as i32,
            self.use_bf16_weights(),
            &self.stream,
        )?;

        let mut out = vec![0.0f32; num_embeds * d];
        self.scratch
            .embed_out
            .copy_to_host_async(f32_slice_as_bytes_mut(&mut out), &self.stream)?;
        self.stream.synchronize()?;
        Ok((out, num_embeds))
    }

    /// Run `input_layer_norm` -> 31 encoder layers -> `layer_norm` -> `proj` -> `upsampler` -> `classifier`
    /// on `[seq_len, 512]` encoder embeddings and return `[seq_len * 8, 8]` speaker logits.
    pub fn forward_chunk_embeds(
        &mut self,
        chunk_input_embeds: &[f32],
        seq_len: usize,
    ) -> Result<Vec<f32>, NemotronError> {
        let d = self.config.audio_config.hidden_size;
        let ffn = self.config.audio_config.intermediate_size;
        let n_heads = self.config.audio_config.num_attention_heads;
        let head_dim = self.config.audio_config.head_dim();
        let theta = self.config.audio_config.rope_theta();
        let sub = self.config.audio_config.subsampling_factor;
        let h_dim = self.config.head_config.hidden_size;
        let n_spk = self.config.head_config.num_speakers;

        if seq_len == 0 {
            return Ok(Vec::new());
        }
        if chunk_input_embeds.len() != seq_len * d {
            return Err(NemotronError::InvalidInput(format!(
                "chunk_input_embeds len {} != seq_len({seq_len}) * hidden({d})",
                chunk_input_embeds.len()
            )));
        }

        self.device.bind_to_thread()?;
        self.ensure_scratch(seq_len)?;

        let bf16w = self.use_bf16_weights();
        let s_i32 = seq_len as i32;
        let d_i32 = d as i32;
        let ffn_i32 = ffn as i32;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        // Upload inputs_embeds into `norm`, apply `input_layer_norm` -> `hidden`.
        self.scratch
            .norm
            .copy_from_host_async(f32_slice_as_bytes(chunk_input_embeds), &self.stream)?;
        self.kernels.launch_layernorm_f32(
            self.scratch.norm.device_ptr(),
            self.input_ln.weight.device_ptr(),
            self.input_ln.bias.device_ptr(),
            self.scratch.hidden.device_ptr(),
            s_i32,
            d_i32,
            NEMOTRON3_LAYERNORM_EPS,
            &self.stream,
        )?;

        // 31 Transformer encoder layers (Pre-LN, bidirectional RoPE attention, GELU MLP).
        for layer in &self.layers {
            self.kernels.launch_layernorm_f32(
                self.scratch.hidden.device_ptr(),
                layer.ln1.weight.device_ptr(),
                layer.ln1.bias.device_ptr(),
                self.scratch.norm.device_ptr(),
                s_i32,
                d_i32,
                NEMOTRON3_LAYERNORM_EPS,
                &self.stream,
            )?;

            self.kernels.launch_gemm_f32(
                self.scratch.norm.device_ptr(),
                layer.q_proj.weight.device_ptr(),
                0,
                self.scratch.q.device_ptr(),
                s_i32,
                d_i32,
                d_i32,
                bf16w,
                &self.stream,
            )?;
            self.kernels.launch_gemm_f32(
                self.scratch.norm.device_ptr(),
                layer.k_proj.weight.device_ptr(),
                0,
                self.scratch.k.device_ptr(),
                s_i32,
                d_i32,
                d_i32,
                bf16w,
                &self.stream,
            )?;
            self.kernels.launch_gemm_f32(
                self.scratch.norm.device_ptr(),
                layer.v_proj.weight.device_ptr(),
                0,
                self.scratch.v.device_ptr(),
                s_i32,
                d_i32,
                d_i32,
                bf16w,
                &self.stream,
            )?;

            // Positions restart at 0 for every chunk.
            self.kernels.launch_rope_f32(
                self.scratch.q.device_ptr(),
                self.scratch.k.device_ptr(),
                s_i32,
                n_heads as i32,
                head_dim as i32,
                theta,
                0,
                &self.stream,
            )?;
            self.kernels.launch_mha_bidir_f32(
                self.scratch.q.device_ptr(),
                self.scratch.k.device_ptr(),
                self.scratch.v.device_ptr(),
                self.scratch.attn_out.device_ptr(),
                s_i32,
                n_heads as i32,
                head_dim as i32,
                attn_scale,
                &self.stream,
            )?;

            self.kernels.launch_gemm_f32(
                self.scratch.attn_out.device_ptr(),
                layer.o_proj.weight.device_ptr(),
                layer.o_proj.bias_ptr(),
                self.scratch.proj_out.device_ptr(),
                s_i32,
                d_i32,
                d_i32,
                bf16w,
                &self.stream,
            )?;
            self.kernels.launch_residual_add_f32(
                self.scratch.hidden.device_ptr(),
                self.scratch.proj_out.device_ptr(),
                s_i32 * d_i32,
                &self.stream,
            )?;

            self.kernels.launch_layernorm_f32(
                self.scratch.hidden.device_ptr(),
                layer.ln2.weight.device_ptr(),
                layer.ln2.bias.device_ptr(),
                self.scratch.norm.device_ptr(),
                s_i32,
                d_i32,
                NEMOTRON3_LAYERNORM_EPS,
                &self.stream,
            )?;

            self.kernels.launch_gemm_f32(
                self.scratch.norm.device_ptr(),
                layer.fc1.weight.device_ptr(),
                layer.fc1.bias_ptr(),
                self.scratch.ffn.device_ptr(),
                s_i32,
                ffn_i32,
                d_i32,
                bf16w,
                &self.stream,
            )?;
            self.kernels.launch_gelu_f32(
                self.scratch.ffn.device_ptr(),
                self.scratch.ffn.device_ptr(),
                s_i32 * ffn_i32,
                &self.stream,
            )?;
            self.kernels.launch_gemm_f32(
                self.scratch.ffn.device_ptr(),
                layer.fc2.weight.device_ptr(),
                layer.fc2.bias_ptr(),
                self.scratch.proj_out.device_ptr(),
                s_i32,
                d_i32,
                ffn_i32,
                bf16w,
                &self.stream,
            )?;
            self.kernels.launch_residual_add_f32(
                self.scratch.hidden.device_ptr(),
                self.scratch.proj_out.device_ptr(),
                s_i32 * d_i32,
                &self.stream,
            )?;
        }

        // Final encoder LayerNorm -> head proj (512 -> 192).
        self.kernels.launch_layernorm_f32(
            self.scratch.hidden.device_ptr(),
            self.final_ln.weight.device_ptr(),
            self.final_ln.bias.device_ptr(),
            self.scratch.norm.device_ptr(),
            s_i32,
            d_i32,
            NEMOTRON3_LAYERNORM_EPS,
            &self.stream,
        )?;
        self.kernels.launch_gemm_f32(
            self.scratch.norm.device_ptr(),
            self.head_proj.weight.device_ptr(),
            self.head_proj.bias_ptr(),
            self.scratch.proj_out.device_ptr(),
            s_i32,
            h_dim as i32,
            d_i32,
            bf16w,
            &self.stream,
        )?;

        // Sub-pixel upsampler Conv1d(192 -> 1536, k=3, pad=1): [S, 1536] == [S * 8, 192].
        self.kernels.launch_conv1d_k3_f32(
            self.scratch.proj_out.device_ptr(),
            self.upsampler_conv.weight.device_ptr(),
            self.upsampler_conv.bias.device_ptr(),
            self.scratch.up.device_ptr(),
            s_i32,
            self.upsampler_conv.c_in as i32,
            self.upsampler_conv.c_out as i32,
            bf16w,
            &self.stream,
        )?;

        // Classifier head: ReLU -> dense(192 -> 192) -> ReLU -> out_proj(192 -> 8).
        let up_frames = seq_len * sub;
        self.kernels.launch_relu_f32(
            self.scratch.up.device_ptr(),
            self.scratch.up.device_ptr(),
            (up_frames * h_dim) as i32,
            &self.stream,
        )?;
        self.kernels.launch_gemm_f32(
            self.scratch.up.device_ptr(),
            self.cls_dense.weight.device_ptr(),
            self.cls_dense.bias_ptr(),
            self.scratch.cls.device_ptr(),
            up_frames as i32,
            h_dim as i32,
            h_dim as i32,
            bf16w,
            &self.stream,
        )?;
        self.kernels.launch_relu_f32(
            self.scratch.cls.device_ptr(),
            self.scratch.cls.device_ptr(),
            (up_frames * h_dim) as i32,
            &self.stream,
        )?;
        self.kernels.launch_gemm_f32(
            self.scratch.cls.device_ptr(),
            self.cls_out_proj.weight.device_ptr(),
            self.cls_out_proj.bias_ptr(),
            self.scratch.logits.device_ptr(),
            up_frames as i32,
            n_spk as i32,
            h_dim as i32,
            bf16w,
            &self.stream,
        )?;

        let mut logits = vec![0.0f32; up_frames * n_spk];
        self.scratch
            .logits
            .copy_to_host_async(f32_slice_as_bytes_mut(&mut logits), &self.stream)?;
        self.stream.synchronize()?;
        Ok(logits)
    }

    /// Execute one streaming step, updating `cache` in-place and returning scored mel-frame logits
    /// (`[scored_frames, 8]`). Matches `Nemotron3DiarizationForAudioFrameClassification.forward`.
    pub fn streaming_step(
        &mut self,
        features: &[f32],
        num_frames: usize,
        num_lookahead_frames: usize,
        num_lookback_frames: usize,
        cache: &mut SpeakerCache,
    ) -> Result<(Vec<f32>, usize), NemotronError> {
        let sub = self.config.audio_config.subsampling_factor;
        let d = self.config.audio_config.hidden_size;
        let n_spk = self.config.head_config.num_speakers;

        let (inputs_embeds, num_embeds) = self.embed_mel_features(features, num_frames)?;
        if num_embeds == 0 {
            return Ok((Vec::new(), 0));
        }

        let end_chunk_idx = num_embeds.saturating_sub(num_lookahead_frames);
        if end_chunk_idx <= num_lookback_frames {
            return Err(NemotronError::InvalidInput(format!(
                "num_lookback_frames ({num_lookback_frames}) + num_lookahead_frames ({num_lookahead_frames}) leave no frames to score out of {num_embeds}"
            )));
        }
        let num_chunk_frames = end_chunk_idx - num_lookback_frames;

        let cached_embeds = cache.get_embeds();
        let cached_len = cache.cached_frame_count();
        let total_seq = cached_len + num_embeds;

        let mut chunk_input_embeds = Vec::with_capacity(total_seq * d);
        chunk_input_embeds.extend_from_slice(&cached_embeds);
        chunk_input_embeds.extend_from_slice(&inputs_embeds);

        let chunk_logits = self.forward_chunk_embeds(&chunk_input_embeds, total_seq)?;

        cache.update(
            &chunk_input_embeds,
            &chunk_logits,
            &self.silence_embeds,
            num_chunk_frames,
            None,
            num_lookback_frames,
        );

        let start_logit_frame = (cached_len + num_lookback_frames) * sub;
        let raw_chunk_logit_frames = num_chunk_frames * sub;
        let max_valid_frames = num_frames.saturating_sub(num_lookback_frames * sub);
        let out_frames = raw_chunk_logit_frames.min(max_valid_frames);
        let out_logits = chunk_logits
            [start_logit_frame * n_spk..(start_logit_frame + out_frames) * n_spk]
            .to_vec();
        Ok((out_logits, out_frames))
    }

    /// Run full streaming diarization over a 16 kHz mono waveform in `mode` (`very_low_latency` `[6, 2]`),
    /// returning concatenated `[total_frames, 8]` speaker logits.
    pub fn infer_streaming_logits(
        &mut self,
        audio_16k: &[f32],
        mode: StreamingMode,
    ) -> Result<(Vec<f32>, usize), NemotronError> {
        let chunks = plan_streaming_chunks(audio_16k.len(), mode);
        if chunks.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let mut cache = SpeakerCache::new_streaming(
            &self.config.streaming_config,
            self.config.audio_config.hidden_size,
        );
        let mut all_logits = Vec::new();
        let mut total_frames = 0usize;

        for ch in chunks {
            let feat = self.feature_extractor.extract_streaming_chunk(
                &audio_16k[ch.sample_start..ch.sample_end],
                ch.is_first,
                ch.is_last,
            );
            if feat.num_frames == 0 {
                continue;
            }
            let (step_logits, step_frames) = self.streaming_step(
                &feat.data,
                feat.num_frames,
                ch.num_lookahead_frames,
                0,
                &mut cache,
            )?;
            all_logits.extend_from_slice(&step_logits);
            total_frames += step_frames;
        }

        Ok((all_logits, total_frames))
    }

    /// Run offline full-recording diarization (`chunk_length=340, right_context=40, fifo=40`),
    /// returning `[valid_frames, 8]` speaker logits.
    pub fn infer_offline_logits(&mut self, audio_16k: &[f32]) -> Result<(Vec<f32>, usize), NemotronError> {
        let feat = self.feature_extractor.extract_offline(audio_16k).trimmed_to_valid();
        if feat.num_frames == 0 {
            return Ok((Vec::new(), 0));
        }

        let d = self.config.audio_config.hidden_size;
        let sub = self.config.audio_config.subsampling_factor;
        let n_spk = self.config.head_config.num_speakers;
        let chunk_len = self.config.chunk_length;
        let left_ctx = self.config.chunk_left_context;
        let right_ctx = self.config.chunk_right_context;

        let (inputs_embeds, num_embeds) = self.embed_mel_features(&feat.data, feat.num_frames)?;
        let mut cache = SpeakerCache::new_offline(&self.config);
        let mut all_logits = Vec::new();

        let mut start_idx = 0usize;
        while start_idx < num_embeds {
            let end_idx = (start_idx + chunk_len).min(num_embeds);
            let num_chunk_frames = end_idx - start_idx;
            let ctx_start = start_idx.saturating_sub(left_ctx);
            let step_lookback = start_idx - ctx_start;
            let ctx_end = (end_idx + right_ctx).min(num_embeds);
            let chunk_embeds = &inputs_embeds[ctx_start * d..ctx_end * d];

            let cached_embeds = cache.get_embeds();
            let cached_len = cache.cached_frame_count();
            let total_seq = cached_len + (ctx_end - ctx_start);

            let mut chunk_input_embeds = Vec::with_capacity(total_seq * d);
            chunk_input_embeds.extend_from_slice(&cached_embeds);
            chunk_input_embeds.extend_from_slice(chunk_embeds);

            let chunk_logits = self.forward_chunk_embeds(&chunk_input_embeds, total_seq)?;
            cache.update(
                &chunk_input_embeds,
                &chunk_logits,
                &self.silence_embeds,
                num_chunk_frames,
                None,
                step_lookback,
            );

            let s_f = (cached_len + step_lookback) * sub;
            let e_f = s_f + num_chunk_frames * sub;
            all_logits.extend_from_slice(&chunk_logits[s_f * n_spk..e_f * n_spk]);
            start_idx += chunk_len;
        }

        let out_frames = feat.num_frames.min(all_logits.len() / n_spk);
        all_logits.truncate(out_frames * n_spk);
        Ok((all_logits, out_frames))
    }

    /// Run streaming Nemotron-3-Diarization (`very_low_latency` `[6, 2]`), merge micro-pauses,
    /// and resolve overlapping speech into clean non-overlapping dominant speaker turns
    /// matching `worker.py` (`threshold = 0.45` default).
    pub fn extract_speaker_segments(
        &mut self,
        audio_16k: &[f32],
        threshold: f32,
    ) -> Result<Vec<SpeakerSpan>, NemotronError> {
        if audio_16k.len() < NEMOTRON_SAMPLE_RATE / 2 {
            return Ok(Vec::new());
        }
        let mode = self.streaming_mode;
        let (logits, total_frames) = self.infer_streaming_logits(audio_16k, mode)?;
        if total_frames == 0 {
            return Ok(Vec::new());
        }
        let raw = extract_raw_speaker_spans(
            &logits,
            total_frames,
            self.config.head_config.num_speakers,
            threshold,
        );
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        let merged = merge_speaker_spans(&raw, 0.45, 0.48);
        Ok(resolve_non_overlapping_turns(&merged))
    }
}

// ---------------------------------------------------------------------------
// Internal Byte & Weight Conversion Helpers

fn read_tensor_as_f32(st: &SafeTensorsFile, name: &str) -> Result<Vec<f32>, NemotronError> {
    let info = st
        .tensor_info(name)
        .ok_or_else(|| NemotronError::TensorMismatch(format!("missing tensor {name:?}")))?;
    match info.dtype {
        DType::F32 => Ok(st.tensor_f32(name)?),
        DType::BF16 => Ok(st.tensor_bf16_to_f32(name)?),
        other => Err(NemotronError::TensorMismatch(format!(
            "tensor {name:?} has unsupported dtype {other}"
        ))),
    }
}

fn upload_weight_tensor(
    dev: &CudaDevice,
    st: &SafeTensorsFile,
    name: &str,
    precision: WeightPrecision,
) -> Result<DeviceBuffer, NemotronError> {
    let info = st
        .tensor_info(name)
        .ok_or_else(|| NemotronError::TensorMismatch(format!("missing tensor {name:?}")))?;
    match (precision, info.dtype) {
        (WeightPrecision::F32, DType::F32) => Ok(dev.upload_bytes(st.tensor_bytes(name)?)?),
        (WeightPrecision::F32, DType::BF16) => {
            let vals = st.tensor_bf16_to_f32(name)?;
            Ok(dev.upload_bytes(f32_slice_as_bytes(&vals))?)
        }
        (WeightPrecision::Bf16, DType::BF16) => Ok(dev.upload_bytes(st.tensor_bytes(name)?)?),
        (WeightPrecision::Bf16, DType::F32) => {
            let vals = st.tensor_f32(name)?;
            let bf16: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
            let bytes = unsafe {
                std::slice::from_raw_parts(bf16.as_ptr() as *const u8, bf16.len() * 2)
            };
            Ok(dev.upload_bytes(bytes)?)
        }
        (_, other) => Err(NemotronError::TensorMismatch(format!(
            "tensor {name:?} has unsupported dtype {other}"
        ))),
    }
}

#[inline]
fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

#[inline]
fn f32_slice_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) }
}

// ---------------------------------------------------------------------------
// Comprehensive CPU Unit Tests + Ignored Live GPU E2E Test

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_all_417_cached_nemotron3_safetensors_and_config() {
        let dir = find_cached_nemotron3_dir()
            .expect("nvidia/Nemotron-3-Diarization must be present in HF cache");
        let cfg_path = dir.join("config.json");
        let st_path = dir.join("model.safetensors");
        assert!(cfg_path.is_file(), "missing config.json at {:?}", cfg_path);
        assert!(st_path.is_file(), "missing model.safetensors at {:?}", st_path);

        let cfg = Nemotron3Config::from_file(&cfg_path).expect("parse config.json");
        assert_eq!(cfg.audio_config.hidden_size, 512);
        assert_eq!(cfg.audio_config.intermediate_size, 2048);
        assert_eq!(cfg.audio_config.num_hidden_layers, 31);
        assert_eq!(cfg.audio_config.num_attention_heads, 8);
        assert_eq!(cfg.audio_config.head_dim(), 64);
        assert_eq!(cfg.audio_config.num_mel_bins, 128);
        assert_eq!(cfg.audio_config.subsampling_factor, 8);
        assert_eq!(cfg.audio_config.rope_theta(), 10_000.0);
        assert_eq!(cfg.head_config.hidden_size, 192);
        assert_eq!(cfg.head_config.num_speakers, 8);
        assert_eq!(cfg.streaming_config.fifo_length, 264);
        assert_eq!(cfg.streaming_config.speaker_cache_length, 264);
        assert_eq!(cfg.streaming_config.speaker_cache_update_period, 222);

        let header = SafeTensorsHeader::read_header_only(&st_path).expect("read safetensors header");
        let report = verify_nemotron3_safetensors(&cfg, &header).expect("verify all 417 tensors");
        assert_eq!(report.total_tensors, NEMOTRON3_EXPECTED_TENSORS);
        assert_eq!(report.audio_tower_tensors, 408);
        assert_eq!(report.head_tensors, 8);
        assert_eq!(report.silence_tensors, 1);
        assert_eq!(report.dtype_f32_count, 417);
        assert_eq!(report.dtype_bf16_count, 0);
        assert_eq!(report.total_parameters, NEMOTRON3_EXPECTED_PARAMS);
        assert_eq!(report.total_payload_bytes, NEMOTRON3_EXPECTED_PARAMS * 4);

        // Also validate mmap opening & reading `silence_embeds` and `classifier.out_proj.weight`
        let st = SafeTensorsFile::open(&st_path).expect("mmap model.safetensors");
        let sil = st.tensor_f32("silence_embeds").expect("read silence_embeds");
        assert_eq!(sil.len(), 512);
        assert!(sil.iter().all(|v| v.is_finite()));
        let out_w = st
            .tensor_f32("classifier.out_proj.weight")
            .expect("read classifier.out_proj.weight");
        assert_eq!(out_w.len(), 8 * 192);
        assert!(out_w.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn speaker_cache_fifo_overflow_and_compression_exact_behavior() {
        // Small synthetic streaming config to exercise FIFO fill -> pop -> cache overflow -> compress.
        let sc = Nemotron3StreamingConfig {
            fifo_length: 4,
            speaker_cache_update_period: 3,
            speaker_cache_length: 8, // 2 speakers * (3 budget + 1 silence)
            speaker_cache_silence_frames_per_speaker: 1,
            prediction_score_threshold: 0.25,
            latest_frames_score_boost: 0.05,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
            min_positive_scores_rate: 0.5,
            num_speakers: 2,
            subsampling_factor: 2,
        };
        let d = 4usize;
        let mut cache = SpeakerCache::new_streaming(&sc, d);
        assert_eq!(cache.cached_frame_count(), 0);
        assert_eq!(cache.min_positive_scores, 1); // floor(3 * 0.5)
        assert_eq!(cache.num_strong_boosted_frames, 2); // floor(3 * 0.75)
        assert_eq!(cache.num_weak_boosted_frames, 4); // floor(3 * 1.5)

        let silence = vec![-9.0f32; d];

        // Step 1: push 3 frames -> stays in FIFO (<= 4), cache remains 0.
        let mut step1_embeds = Vec::new();
        for f in 0..3 {
            step1_embeds.extend_from_slice(&[f as f32 + 1.0, 0.0, 0.0, 0.0]);
        }
        // Speaker 0 strong on frames 0..3 (logit +4.0, spk 1 logit -4.0)
        let mut step1_logits = Vec::new();
        for _ in 0..3 * sc.subsampling_factor {
            step1_logits.extend_from_slice(&[4.0f32, -4.0f32]);
        }
        cache.update(&step1_embeds, &step1_logits, &silence, 3, None, 0);
        assert_eq!(cache.num_cache_frames, 0);
        assert_eq!(cache.num_fifo_frames, 3);
        assert!(!cache.is_compressed);

        // Step 2: push 3 more frames (total FIFO 6 > 4 -> pop 3 to cache, 3 remain in FIFO).
        let mut step2_in = cache.get_embeds();
        for f in 3..6 {
            step2_in.extend_from_slice(&[f as f32 + 1.0, 0.0, 0.0, 0.0]);
        }
        let mut step2_logits = Vec::new();
        for f in 0..6 {
            for _ in 0..sc.subsampling_factor {
                if f < 3 {
                    step2_logits.extend_from_slice(&[4.0, -4.0]); // spk 0
                } else {
                    step2_logits.extend_from_slice(&[-4.0, 4.0]); // spk 1
                }
            }
        }
        cache.update(&step2_in, &step2_logits, &silence, 3, None, 0);
        assert_eq!(cache.num_cache_frames, 3);
        assert_eq!(cache.num_fifo_frames, 3);
        assert!(!cache.is_compressed);

        // Step 3 & Step 4: push 4 frames each to trigger cache compression (> 8 frames -> compressed to 8).
        for round in 0..2 {
            let cached = cache.get_embeds();
            let base_id = 10 + round * 10;
            let mut inp = cached;
            for f in 0..4 {
                inp.extend_from_slice(&[(base_id + f) as f32, 1.0, 0.0, 0.0]);
            }
            let total_f = inp.len() / d;
            let mut logits = Vec::with_capacity(total_f * sc.subsampling_factor * 2);
            for f in 0..total_f {
                for _ in 0..sc.subsampling_factor {
                    if f % 2 == 0 {
                        logits.extend_from_slice(&[3.5, -3.5]);
                    } else {
                        logits.extend_from_slice(&[-3.5, 3.5]);
                    }
                }
            }
            cache.update(&inp, &logits, &silence, 4, None, 0);
        }

        assert!(cache.is_compressed);
        assert_eq!(cache.num_cache_frames, sc.speaker_cache_length);
        assert_eq!(cache.embeds.len(), sc.speaker_cache_length * d);
        assert_eq!(cache.probs.len(), sc.speaker_cache_length * sc.num_speakers);

        // Verify reserved silence slots (1 per speaker => at least 2 silence_embeds rows present).
        let silence_rows = (0..cache.num_cache_frames)
            .filter(|&i| &cache.embeds[i * d..(i + 1) * d] == silence.as_slice())
            .count();
        assert!(
            silence_rows >= 2,
            "expected >= 2 silence slots after compression, got {silence_rows}"
        );
    }

    #[test]
    fn segment_extraction_merge_and_non_overlapping_turn_resolver() {
        // Construct 600 frames (6.00 s at 10 ms/frame), 8 speakers:
        // - Speaker 0: active 0.00..2.00 and 2.30..3.50 (0.30s micro-pause <= 0.45s -> merges to 0.00..3.50!)
        // - Speaker 1: active 1.00..1.70 (100% overlapped with Spk 0 -> dropped by turn resolver!)
        // - Speaker 2: active 2.80..5.80 (0.70s overlap with Spk 0 = 23.3% <= 45% -> kept; wait:
        //   also test >45% overlap with surviving non-overlapping tail >= 0.42s!)
        // - Speaker 3: active 2.00..4.50 -> overlaps Spk 0 (2.00..3.50 = 1.50s) + Spk 2 (3.50..4.50 = 1.00s) -> fully covered -> dropped.
        // - Speaker 4: active 0.10..0.30 (0.20s < 0.48s -> dropped by min_dur filter!)
        let num_frames = 600usize;
        let mut logits = vec![-5.0f32; num_frames * 8];
        let mut mark = |spk: usize, t0: usize, t1: usize| {
            for t in t0..t1 {
                logits[t * 8 + spk] = 5.0;
            }
        };
        mark(0, 0, 200);
        mark(0, 230, 350);
        mark(1, 100, 170);
        mark(2, 340, 580);
        mark(4, 10, 30);

        let raw = extract_raw_speaker_spans(&logits, num_frames, 8, 0.45);
        assert_eq!(raw.len(), 5);

        let merged = merge_speaker_spans(&raw, 0.45, 0.48);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0], SpeakerSpan { start: 0.0, end: 3.5, speaker: 0 });
        assert_eq!(merged[1], SpeakerSpan { start: 1.0, end: 1.7, speaker: 1 });
        assert_eq!(merged[2], SpeakerSpan { start: 3.4, end: 5.8, speaker: 2 });

        let resolved = resolve_non_overlapping_turns(&merged);
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0], SpeakerSpan { start: 0.0, end: 3.5, speaker: 0 });
        assert_eq!(resolved[1], SpeakerSpan { start: 3.4, end: 5.8, speaker: 2 });

        // Explicitly test >45% overlap trimming that preserves a distinct >= 0.42s tail:
        let overlap_case = vec![
            SpeakerSpan { start: 0.0, end: 3.0, speaker: 0 },
            SpeakerSpan { start: 1.0, end: 4.0, speaker: 1 }, // 2.0s / 3.0s = 66.7% overlap -> trimmed to 3.0..4.0!
        ];
        let trimmed = resolve_non_overlapping_turns(&overlap_case);
        assert_eq!(trimmed.len(), 2);
        assert_eq!(trimmed[0], SpeakerSpan { start: 0.0, end: 3.0, speaker: 0 });
        assert_eq!(trimmed[1], SpeakerSpan { start: 3.0, end: 4.0, speaker: 1 });
    }

    #[test]
    fn streaming_chunk_slicing_covers_boundary_lengths_cleanly() {
        let mode = StreamingMode::VeryLowLatency;
        assert!(plan_streaming_chunks(0, mode).is_empty());

        // Short clip <= first chunk (10_280 samples) -> single chunk (first=true, last=true, lookahead=0)
        let short = plan_streaming_chunks(8_000, mode);
        assert_eq!(short.len(), 1);
        assert!(short[0].is_first && short[0].is_last);
        assert_eq!(short[0].num_lookahead_frames, 0);

        // Exact first chunk length -> single chunk
        let exact = plan_streaming_chunks(10_280, mode);
        assert_eq!(exact.len(), 1);
        assert!(exact[0].is_last);

        // 10-second recording (160_000 samples)
        let long = plan_streaming_chunks(160_000, mode);
        assert!(long.len() > 15);
        assert!(long.first().unwrap().is_first);
        assert!(!long.first().unwrap().is_last);
        assert_eq!(long.first().unwrap().num_lookahead_frames, 2);
        assert!(!long.last().unwrap().is_first);
        assert!(long.last().unwrap().is_last);
        assert_eq!(long.last().unwrap().num_lookahead_frames, 0);
        assert_eq!(long.last().unwrap().sample_end, 160_000);
    }

    #[test]
    #[ignore = "Requires CUDA GPU and VOICE_TEST_AUDIO_DIR with accent_clips/*.wav"]
    fn gpu_live_two_speaker_diarization_on_accent_clips() {
        let audio_dir = std::env::var_os("VOICE_TEST_AUDIO_DIR")
            .expect("set VOICE_TEST_AUDIO_DIR to a directory containing accent_clips/*.wav");
        let base = std::path::PathBuf::from(audio_dir).join("accent_clips");
        let clip_a_path = base.join("09a_multi_indian.wav");
        let clip_b_path = base.join("09c_multi_japanese.wav");
        let (wav_a, sr_a) = voice_ai::qwen3_asr::read_wav_mono_resampled(&clip_a_path, 16_000)
            .expect("read speaker A WAV");
        let (wav_b, sr_b) = voice_ai::qwen3_asr::read_wav_mono_resampled(&clip_b_path, 16_000)
            .expect("read speaker B WAV");
        assert_eq!(sr_a, 16_000);
        assert_eq!(sr_b, 16_000);

        let handoff_s = wav_a.len() as f32 / 16_000.0;
        let mut combined = Vec::with_capacity(wav_a.len() + wav_b.len());
        combined.extend_from_slice(&wav_a);
        combined.extend_from_slice(&wav_b);

        let mut diarizer = Nemotron3Diarizer::load_from_hf_cache(0, WeightPrecision::Bf16)
            .expect("load Nemotron-3-Diarization on GPU");
        let t0 = std::time::Instant::now();
        let spans = diarizer
            .extract_speaker_segments(&combined, NEMOTRON3_DEFAULT_THRESHOLD)
            .expect("run live streaming GPU diarization");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "Nemotron-3 GPU ({}, {:.1} MiB weights) diarized {:.2}s 2-speaker clip (handoff @ {:.2}s) in {:.1} ms -> {:?}",
            diarizer.cuda_arch_target(),
            diarizer.total_weight_vram_bytes as f64 / (1024.0 * 1024.0),
            combined.len() as f32 / 16_000.0,
            handoff_s,
            elapsed_ms,
            spans,
        );

        let distinct: std::collections::BTreeSet<usize> = spans.iter().map(|s| s.speaker).collect();
        assert!(
            distinct.len() >= 2,
            "expected >= 2 distinct speakers on 2-speaker concatenated clip, got {:?}",
            spans
        );
        assert!(
            spans[0].start < 1.0 && spans.last().unwrap().end > handoff_s + 1.0,
            "expected turns spanning both clips across handoff {:.2}s, got {:?}",
            handoff_s,
            spans
        );
    }
}
