//! Pure-Rust `Qwen/Qwen3-ASR-1.7B-hf` foundation (zero Python / zero PyTorch).
//!
//! Provides:
//! - [`Qwen3MelExtractor`]: Exact 128-bin Slaney log-Mel spectrogram matching HuggingFace's
//!   `Qwen3ASRFeatureExtractor` (`sampling_rate=16000`, `n_fft=400`, `hop_length=160`,
//!   `feature_size=128`, `min_length=8000`, `n_window=50`, periodic Hann window, reflect padding,
//!   Slaney mel scale & area normalization, `(max(log10(mel), max - 8.0) + 4.0) / 4.0`).
//! - [`Qwen3AsrConfig`]: `config.json` parser (`audio_config` + `text_config`) and audio-token
//!   length calculator matching `Qwen3ASRProcessor._get_audio_token_length`.
//! - Exact `<|im_start|>` audio prompt formatter & `<asr_text>` output parser.
//! - [`verify_qwen3_asr_safetensors`]: Exhaustive 707-tensor key/dtype/shape verifier for
//!   `Qwen3-ASR-1.7B-hf/model.safetensors`.
//! - Zero-dependency PCM/Float WAV reader + 16 kHz mono resampler for CPU tests and audio ingestion.

use std::f64::consts::PI;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::cuda_driver::{
    CudaDevice, CudaError, CudaGraphExec, CudaStream, DeviceBuffer, NvrtcCompiler,
    StreamCaptureMode,
};
use crate::kernels::{
    f32_slice_as_bytes, pack_bf16_batch_parallel, pack_bf16_to_w4a16_g128, pack_bf16_to_w8a16,
    transpose_conv2d_3x3_oihw_to_ohwi_bf16, Bf16LinearGpu, CoreKernels, PackedQuantLinear,
    QuantLinearGpu, QuantPackJob, W4LinearGpu, W8LinearGpu,
};
use crate::safetensors::{f32_to_bf16, DType, SafeTensorsError, SafeTensorsFile, SafeTensorsHeader};

// ---------------------------------------------------------------------------
// Constants & Special Tokens

pub const QWEN3_ASR_SAMPLE_RATE: usize = 16_000;
pub const QWEN3_ASR_N_FFT: usize = 400;
pub const QWEN3_ASR_HOP_LENGTH: usize = 160;
pub const QWEN3_ASR_NUM_MELS: usize = 128;
pub const QWEN3_ASR_MIN_SAMPLES: usize = 8_000;
pub const QWEN3_ASR_N_WINDOW: usize = 50;

pub const IM_START_TOKEN: &str = "<|im_start|>";
pub const IM_END_TOKEN: &str = "<|im_end|>";
pub const AUDIO_START_TOKEN: &str = "<|audio_start|>";
pub const AUDIO_PAD_TOKEN: &str = "<|audio_pad|>";
pub const AUDIO_END_TOKEN: &str = "<|audio_end|>";
pub const ASR_TEXT_MARKER: &str = "<asr_text>";

// ---------------------------------------------------------------------------
// Errors

#[derive(Debug)]
pub enum Qwen3AsrError {
    Io(std::io::Error),
    Json(serde_json::Error),
    SafeTensors(SafeTensorsError),
    Cuda(CudaError),
    Tokenizer(String),
    InvalidConfig(String),
    InvalidWav(String),
    TensorMismatch(String),
}

impl fmt::Display for Qwen3AsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON parse error: {e}"),
            Self::SafeTensors(e) => write!(f, "safetensors error: {e}"),
            Self::Cuda(e) => write!(f, "CUDA error: {e}"),
            Self::Tokenizer(msg) => write!(f, "tokenizer error: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid Qwen3-ASR config: {msg}"),
            Self::InvalidWav(msg) => write!(f, "invalid WAV file: {msg}"),
            Self::TensorMismatch(msg) => write!(f, "Qwen3-ASR checkpoint verification failed: {msg}"),
        }
    }
}

impl std::error::Error for Qwen3AsrError {}

impl From<std::io::Error> for Qwen3AsrError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for Qwen3AsrError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl From<SafeTensorsError> for Qwen3AsrError {
    fn from(e: SafeTensorsError) -> Self {
        Self::SafeTensors(e)
    }
}

impl From<CudaError> for Qwen3AsrError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

// ---------------------------------------------------------------------------
// Qwen3-ASR Config Parser (`config.json`)

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3AudioConfig {
    pub d_model: usize,
    pub downsample_hidden_size: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub encoder_layers: usize,
    pub num_mel_bins: usize,
    pub output_dim: usize,
    #[serde(default = "default_n_window")]
    pub n_window: usize,
    #[serde(default = "default_n_window_infer")]
    pub n_window_infer: usize,
    #[serde(default = "default_conv_chunksize")]
    pub conv_chunksize: usize,
    #[serde(default = "default_max_audio_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub activation_function: String,
}

fn default_n_window() -> usize {
    50
}
fn default_n_window_infer() -> usize {
    800
}
fn default_conv_chunksize() -> usize {
    500
}
fn default_max_audio_pos() -> usize {
    13
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3RopeParameters {
    #[serde(default = "default_qwen3_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: String,
}

fn default_qwen3_rope_theta() -> f64 {
    1_000_000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_qwen3_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: Option<Qwen3RopeParameters>,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

fn default_qwen3_eps() -> f32 {
    1e-6
}

/// Deserialized `config.json` for `Qwen/Qwen3-ASR-1.7B-hf` (and `0.6B-hf`).
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3AsrConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub audio_config: Qwen3AudioConfig,
    pub text_config: Qwen3TextConfig,
    pub audio_token_id: u32,
    #[serde(default)]
    pub eos_token_id: Vec<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub timestamp_token_id: Option<u32>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl Qwen3AsrConfig {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, Qwen3AsrError> {
        let txt = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&txt)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), Qwen3AsrError> {
        if self.audio_config.num_mel_bins == 0 || self.audio_config.encoder_layers == 0 {
            return Err(Qwen3AsrError::InvalidConfig("invalid audio_config dims".into()));
        }
        if self.text_config.num_hidden_layers == 0
            || self.text_config.num_key_value_heads == 0
            || self.text_config.num_attention_heads % self.text_config.num_key_value_heads != 0
        {
            return Err(Qwen3AsrError::InvalidConfig("invalid text_config GQA dims".into()));
        }
        if self.audio_config.output_dim != self.text_config.hidden_size {
            return Err(Qwen3AsrError::InvalidConfig(format!(
                "audio_config.output_dim ({}) != text_config.hidden_size ({})",
                self.audio_config.output_dim, self.text_config.hidden_size
            )));
        }
        Ok(())
    }

    /// Exact number of `<|audio_pad|>` tokens produced by the 3-layer stride-2 conv stem for
    /// `valid_mel_frames`, matching `Qwen3ASRProcessor._get_audio_token_length`.
    pub fn audio_token_length(&self, valid_mel_frames: usize) -> usize {
        compute_audio_token_length(valid_mel_frames, self.audio_config.n_window)
    }

    /// Expected number of safetensors entries in `model.safetensors`:
    /// `9 + 16 * encoder_layers + 4 + 2 + 11 * text_layers` (`707` for Qwen3-ASR-1.7B-hf).
    pub fn expected_tensor_count(&self) -> usize {
        let audio_tower = 9 + 16 * self.audio_config.encoder_layers;
        let projector = 4;
        let text_lm = 2 + 11 * self.text_config.num_hidden_layers;
        audio_tower + projector + text_lm
    }
}

/// Exact match to `Qwen3ASRProcessor._get_audio_token_length(mel_frames, n_window)`.
pub fn compute_audio_token_length(valid_mel_frames: usize, n_window: usize) -> usize {
    let chunk_len = n_window.max(1) * 2;
    let full_chunks = valid_mel_frames / chunk_len;
    let rem = valid_mel_frames % chunk_len;
    let rem_tokens = if rem == 0 {
        0
    } else {
        let after_c1 = (rem - 1) / 2 + 1;
        let after_c2 = (after_c1 - 1) / 2 + 1;
        (after_c2 - 1) / 2 + 1
    };
    full_chunks * 13 + rem_tokens
}

// ---------------------------------------------------------------------------
// 707-Tensor Safetensors Verifier

/// Summary returned by [`verify_qwen3_asr_safetensors`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3AsrVerificationReport {
    pub total_tensors: usize,
    pub audio_tower_tensors: usize,
    pub projector_tensors: usize,
    pub language_model_tensors: usize,
    pub total_parameters: u64,
}

/// Exhaustively verify every tensor key, dtype (`BF16`), and shape in `Qwen3-ASR` `model.safetensors`.
pub fn verify_qwen3_asr_safetensors(
    cfg: &Qwen3AsrConfig,
    header: &SafeTensorsHeader,
) -> Result<Qwen3AsrVerificationReport, Qwen3AsrError> {
    let mut audio_tower_tensors = 0usize;
    let mut projector_tensors = 0usize;
    let mut language_model_tensors = 0usize;
    let mut total_params = 0u64;

    let check_tensor = |name: &str, expected_shape: &[u64]| -> Result<u64, Qwen3AsrError> {
        let info = header.tensor(name).ok_or_else(|| {
            Qwen3AsrError::TensorMismatch(format!("missing expected tensor {name:?}"))
        })?;
        if info.dtype != DType::BF16 {
            return Err(Qwen3AsrError::TensorMismatch(format!(
                "tensor {name:?} expected BF16, got {}",
                info.dtype
            )));
        }
        if info.shape.as_slice() != expected_shape {
            return Err(Qwen3AsrError::TensorMismatch(format!(
                "tensor {name:?} shape {:?} != expected {:?}",
                info.shape, expected_shape
            )));
        }
        Ok(info.num_elements()?)
    };

    // 1. Audio tower conv stem & post-LN (9 tensors)
    let c_hid = cfg.audio_config.downsample_hidden_size as u64;
    let d_model = cfg.audio_config.d_model as u64;
    let ffn = cfg.audio_config.encoder_ffn_dim as u64;
    let mel_after_3_stride2 = (((cfg.audio_config.num_mel_bins + 1) / 2 + 1) / 2 + 1) / 2;
    let conv_out_in = c_hid * mel_after_3_stride2 as u64; // 480 * 16 = 7680

    for (name, shape) in [
        ("model.audio_tower.conv2d1.weight", vec![c_hid, 1, 3, 3]),
        ("model.audio_tower.conv2d1.bias", vec![c_hid]),
        ("model.audio_tower.conv2d2.weight", vec![c_hid, c_hid, 3, 3]),
        ("model.audio_tower.conv2d2.bias", vec![c_hid]),
        ("model.audio_tower.conv2d3.weight", vec![c_hid, c_hid, 3, 3]),
        ("model.audio_tower.conv2d3.bias", vec![c_hid]),
        ("model.audio_tower.conv_out.weight", vec![d_model, conv_out_in]),
        ("model.audio_tower.ln_post.weight", vec![d_model]),
        ("model.audio_tower.ln_post.bias", vec![d_model]),
    ] {
        total_params += check_tensor(name, &shape)?;
        audio_tower_tensors += 1;
    }

    // 2. Audio tower transformer layers (24 * 16 = 384 tensors)
    for i in 0..cfg.audio_config.encoder_layers {
        let p = format!("model.audio_tower.layers.{i}");
        for (suffix, shape) in [
            ("self_attn_layer_norm.weight", vec![d_model]),
            ("self_attn_layer_norm.bias", vec![d_model]),
            ("self_attn.q_proj.weight", vec![d_model, d_model]),
            ("self_attn.q_proj.bias", vec![d_model]),
            ("self_attn.k_proj.weight", vec![d_model, d_model]),
            ("self_attn.k_proj.bias", vec![d_model]),
            ("self_attn.v_proj.weight", vec![d_model, d_model]),
            ("self_attn.v_proj.bias", vec![d_model]),
            ("self_attn.out_proj.weight", vec![d_model, d_model]),
            ("self_attn.out_proj.bias", vec![d_model]),
            ("final_layer_norm.weight", vec![d_model]),
            ("final_layer_norm.bias", vec![d_model]),
            ("fc1.weight", vec![ffn, d_model]),
            ("fc1.bias", vec![ffn]),
            ("fc2.weight", vec![d_model, ffn]),
            ("fc2.bias", vec![d_model]),
        ] {
            total_params += check_tensor(&format!("{p}.{suffix}"), &shape)?;
            audio_tower_tensors += 1;
        }
    }

    // 3. Multimodal projector (4 tensors)
    let lm_h = cfg.text_config.hidden_size as u64;
    for (name, shape) in [
        ("model.multi_modal_projector.linear_1.weight", vec![d_model, d_model]),
        ("model.multi_modal_projector.linear_1.bias", vec![d_model]),
        ("model.multi_modal_projector.linear_2.weight", vec![lm_h, d_model]),
        ("model.multi_modal_projector.linear_2.bias", vec![lm_h]),
    ] {
        total_params += check_tensor(name, &shape)?;
        projector_tensors += 1;
    }

    // 4. Qwen3 language model backbone (2 + 28 * 11 = 310 tensors)
    let vocab = cfg.text_config.vocab_size as u64;
    let inter = cfg.text_config.intermediate_size as u64;
    let hd = cfg.text_config.head_dim as u64;
    let q_dim = cfg.text_config.num_attention_heads as u64 * hd;
    let kv_dim = cfg.text_config.num_key_value_heads as u64 * hd;

    total_params += check_tensor("model.language_model.embed_tokens.weight", &[vocab, lm_h])?;
    total_params += check_tensor("model.language_model.norm.weight", &[lm_h])?;
    language_model_tensors += 2;

    for i in 0..cfg.text_config.num_hidden_layers {
        let p = format!("model.language_model.layers.{i}");
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![lm_h]),
            ("self_attn.q_proj.weight", vec![q_dim, lm_h]),
            ("self_attn.k_proj.weight", vec![kv_dim, lm_h]),
            ("self_attn.v_proj.weight", vec![kv_dim, lm_h]),
            ("self_attn.o_proj.weight", vec![lm_h, q_dim]),
            ("self_attn.q_norm.weight", vec![hd]),
            ("self_attn.k_norm.weight", vec![hd]),
            ("post_attention_layernorm.weight", vec![lm_h]),
            ("mlp.gate_proj.weight", vec![inter, lm_h]),
            ("mlp.up_proj.weight", vec![inter, lm_h]),
            ("mlp.down_proj.weight", vec![lm_h, inter]),
        ] {
            total_params += check_tensor(&format!("{p}.{suffix}"), &shape)?;
            language_model_tensors += 1;
        }
    }

    let verified_count = audio_tower_tensors + projector_tensors + language_model_tensors;

    if verified_count != header.len() {
        return Err(Qwen3AsrError::TensorMismatch(format!(
            "verified {verified_count} tensors, but safetensors header contains {}",
            header.len()
        )));
    }

    Ok(Qwen3AsrVerificationReport {
        total_tensors: verified_count,
        audio_tower_tensors,
        projector_tensors,
        language_model_tensors,
        total_parameters: total_params,
    })
}

// ---------------------------------------------------------------------------
// Exact `<|im_start|>` Qwen3-ASR Audio Prompt Formatter & Output Parser

/// Map ISO-639 language codes or names to Qwen3-ASR's canonical full language name.
pub fn normalize_qwen_asr_language(lang: &str) -> &str {
    match lang.trim().to_ascii_lowercase().as_str() {
        "ar" | "arabic" => "Arabic",
        "yue" | "cantonese" => "Cantonese",
        "zh" | "chinese" => "Chinese",
        "cs" | "czech" => "Czech",
        "da" | "danish" => "Danish",
        "nl" | "dutch" => "Dutch",
        "en" | "english" => "English",
        "fil" | "filipino" | "tl" | "tagalog" => "Filipino",
        "fi" | "finnish" => "Finnish",
        "fr" | "french" => "French",
        "de" | "german" => "German",
        "el" | "greek" => "Greek",
        "hi" | "hindi" => "Hindi",
        "hu" | "hungarian" => "Hungarian",
        "id" | "indonesian" => "Indonesian",
        "it" | "italian" => "Italian",
        "ja" | "japanese" => "Japanese",
        "ko" | "korean" => "Korean",
        "mk" | "macedonian" => "Macedonian",
        "ms" | "malay" => "Malay",
        "fa" | "persian" => "Persian",
        "pl" | "polish" => "Polish",
        "pt" | "portuguese" => "Portuguese",
        "ro" | "romanian" => "Romanian",
        "ru" | "russian" => "Russian",
        "es" | "spanish" => "Spanish",
        "sv" | "swedish" => "Swedish",
        "th" | "thai" => "Thai",
        "tr" | "turkish" => "Turkish",
        "vi" | "vietnamese" => "Vietnamese",
        _ => lang.trim(),
    }
}

/// Format the exact Qwen3-ASR `<|im_start|>` prompt matching `chat_template.jinja` and
/// `Qwen3ASRProcessor.apply_transcription_request`.
///
/// - `system_prompt`: optional context/hotword text (empty string by default).
/// - `num_audio_tokens`: number of `<|audio_pad|>` placeholders (`1` for template form, or
///   [`compute_audio_token_length`] for expanded prefill tokenization).
/// - `forced_language`: when `Some("English")` or `Some("en")`, appends `language English<asr_text>`
///   after `<|im_start|>assistant\n` so the decoder emits only the transcript.
pub fn format_qwen3_asr_prompt(
    system_prompt: &str,
    num_audio_tokens: usize,
    forced_language: Option<&str>,
) -> String {
    let pad_count = num_audio_tokens.max(1);
    let mut out = String::with_capacity(
        128 + system_prompt.len() + pad_count * AUDIO_PAD_TOKEN.len(),
    );
    out.push_str(IM_START_TOKEN);
    out.push_str("system\n");
    out.push_str(system_prompt);
    out.push_str(IM_END_TOKEN);
    out.push('\n');

    out.push_str(IM_START_TOKEN);
    out.push_str("user\n");
    out.push_str(AUDIO_START_TOKEN);
    for _ in 0..pad_count {
        out.push_str(AUDIO_PAD_TOKEN);
    }
    out.push_str(AUDIO_END_TOKEN);
    out.push_str(IM_END_TOKEN);
    out.push('\n');

    out.push_str(IM_START_TOKEN);
    out.push_str("assistant\n");
    if let Some(lang) = forced_language.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) {
        out.push_str("language ");
        out.push_str(normalize_qwen_asr_language(lang));
        out.push_str(ASR_TEXT_MARKER);
    }
    out
}

/// Parsed language + transcription from Qwen3-ASR output (`language <LANG><asr_text>...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsrTranscript {
    pub language: Option<String>,
    pub text: String,
}

/// Parse raw decoded Qwen3-ASR output into `(language, transcription)`.
pub fn parse_qwen3_asr_output(raw: &str, forced_language: Option<&str>) -> AsrTranscript {
    let mut s = raw.trim();
    if let Some((_, after)) = s.split_once("assistant\n") {
        s = after.trim();
    }
    if let Some((prefix, body)) = s.split_once(ASR_TEXT_MARKER) {
        let lang = prefix
            .trim()
            .strip_prefix("language ")
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .or_else(|| forced_language.map(|l| normalize_qwen_asr_language(l).to_string()));
        AsrTranscript {
            language: lang,
            text: body.trim().to_string(),
        }
    } else {
        AsrTranscript {
            language: forced_language.map(|l| normalize_qwen_asr_language(l).to_string()),
            text: s.to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust 128-bin Slaney Log-Mel Spectrogram (`Qwen3ASRFeatureExtractor`)

/// Extracted 128-bin log-Mel spectrogram in row-major `[num_mels, num_frames]` layout.
#[derive(Debug, Clone)]
pub struct MelSpectrogram {
    /// Flattened `[num_mels, num_frames]` values (`data[mel * num_frames + t]`).
    pub data: Vec<f32>,
    pub num_mels: usize,
    /// Total time frames (right-padded to a multiple of `2 * n_window` when padding is enabled).
    pub num_frames: usize,
    /// Unpadded valid mel frames before right-padding.
    pub valid_frames: usize,
    /// Attention mask of length `num_frames` (`1` for valid frames, `0` for right-padded frames).
    pub attention_mask: Vec<u8>,
}

impl MelSpectrogram {
    #[inline]
    pub fn get(&self, mel: usize, frame: usize) -> f32 {
        self.data[mel * self.num_frames + frame]
    }
}

/// Precomputed pure-Rust 128-bin Slaney log-Mel extractor matching `Qwen3ASRFeatureExtractor`.
pub struct Qwen3MelExtractor {
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub num_mels: usize,
    pub min_length: usize,
    pub n_window: usize,
    num_freq_bins: usize,
    /// Periodic Hann window (`[n_fft]`).
    hann: Vec<f32>,
    /// Precomputed 25-point DFT tables (`[13 * 25]`) + 16x25 twiddles (`[16 * 25]`) for fast 400-pt FFT.
    dft25_cos: Vec<f32>,
    dft25_sin: Vec<f32>,
    tw400_re: Vec<f32>,
    tw400_im: Vec<f32>,
    /// Fused periodic Hann window * DFT cosine/sine basis for non-400 `n_fft` fallback.
    win_cos: Vec<f32>,
    win_sin: Vec<f32>,
    /// Slaney-normalized triangular mel filter bank: `[num_mels * num_freq_bins]` (transposed for fast dot).
    mel_filters_t: Vec<f32>,
}

impl Default for Qwen3MelExtractor {
    fn default() -> Self {
        Self::new(
            QWEN3_ASR_SAMPLE_RATE,
            QWEN3_ASR_N_FFT,
            QWEN3_ASR_HOP_LENGTH,
            QWEN3_ASR_NUM_MELS,
            QWEN3_ASR_MIN_SAMPLES,
            QWEN3_ASR_N_WINDOW,
        )
    }
}

impl Qwen3MelExtractor {
    pub fn new(
        sampling_rate: usize,
        n_fft: usize,
        hop_length: usize,
        num_mels: usize,
        min_length: usize,
        n_window: usize,
    ) -> Self {
        let num_freq_bins = n_fft / 2 + 1;
        // Periodic Hann window matching `torch.hann_window(n_fft, periodic=True)`
        let hann_f64: Vec<f64> = (0..n_fft)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f64 / n_fft as f64).cos()))
            .collect();
        let hann: Vec<f32> = hann_f64.iter().map(|&v| v as f32).collect();

        // Precompute 25-pt DFT basis (k2 = 0..=12) + 400-pt twiddles for fast 16x25 mixed-radix FFT
        let mut dft25_cos = Vec::with_capacity(13 * 25);
        let mut dft25_sin = Vec::with_capacity(13 * 25);
        for k2 in 0..13 {
            let omega = 2.0 * PI * (k2 as f64) / 25.0;
            for n2 in 0..25 {
                let a = omega * (n2 as f64);
                dft25_cos.push(a.cos() as f32);
                dft25_sin.push((-a.sin()) as f32);
            }
        }
        let mut tw400_re = Vec::with_capacity(16 * 25);
        let mut tw400_im = Vec::with_capacity(16 * 25);
        for n1 in 0..16 {
            for k2 in 0..25 {
                let a = 2.0 * PI * ((n1 * k2) as f64) / 400.0;
                tw400_re.push(a.cos() as f32);
                tw400_im.push((-a.sin()) as f32);
            }
        }

        let mut win_cos = Vec::new();
        let mut win_sin = Vec::new();
        if n_fft != 400 {
            win_cos.reserve(num_freq_bins * n_fft);
            win_sin.reserve(num_freq_bins * n_fft);
            for k in 0..num_freq_bins {
                let omega = 2.0 * PI * k as f64 / n_fft as f64;
                for (n, &w) in hann_f64.iter().enumerate() {
                    let angle = omega * n as f64;
                    win_cos.push((w * angle.cos()) as f32);
                    win_sin.push((-w * angle.sin()) as f32);
                }
            }
        }

        let mel_filters_t = build_slaney_mel_filter_bank_t(
            num_freq_bins,
            num_mels,
            0.0,
            (sampling_rate / 2) as f64,
            sampling_rate as f64,
        );

        Self {
            sampling_rate,
            n_fft,
            hop_length,
            num_mels,
            min_length,
            n_window,
            num_freq_bins,
            hann,
            dft25_cos,
            dft25_sin,
            tw400_re,
            tw400_im,
            win_cos,
            win_sin,
            mel_filters_t,
        }
    }

    /// Compute the 128-bin log-Mel spectrogram for a mono 16 kHz `f32` waveform.
    ///
    /// When `pad_to_window == true`, right-pads the time axis to a multiple of `2 * n_window`
    /// (`100` frames), matching `Qwen3ASRFeatureExtractor.__call__`.
    pub fn extract(&self, waveform: &[f32], pad_to_window: bool) -> MelSpectrogram {
        // 1. Minimum length zero-padding (8000 samples = 0.5s at 16 kHz)
        let mut wav = if waveform.len() < self.min_length {
            let mut v = Vec::with_capacity(self.min_length);
            v.extend_from_slice(waveform);
            v.resize(self.min_length, 0.0f32);
            v
        } else {
            waveform.to_vec()
        };
        if wav.is_empty() {
            wav.resize(self.n_fft, 0.0);
        }

        // 2. Reflect padding of `n_fft / 2` on both ends (`torch.stft(..., center=True, pad_mode="reflect")`)
        let pad = self.n_fft / 2;
        let padded = reflect_pad(&wav, pad);

        // Total centered STFT frames = (padded.len() - n_fft) / hop_length + 1;
        // Qwen3ASR drops the final frame (`stft[..., :-1]`), leaving `wav.len() / hop_length` frames.
        let total_stft_frames = (padded.len() - self.n_fft) / self.hop_length + 1;
        let valid_frames = total_stft_frames.saturating_sub(1).max(1);

        let multiple = if pad_to_window && self.n_window > 0 {
            self.n_window * 2
        } else {
            1
        };
        let num_frames = if multiple > 1 {
            let rem = valid_frames % multiple;
            if rem == 0 {
                valid_frames
            } else {
                valid_frames + (multiple - rem)
            }
        } else {
            valid_frames
        };

        let mut data = vec![0.0f32; self.num_mels * num_frames];
        let mut power = vec![0.0f32; self.num_freq_bins];
        let mut global_max = f32::NEG_INFINITY;

        let mut g_re = [0.0f32; 16 * 25];
        let mut g_im = [0.0f32; 16 * 25];
        let mut col_re = [0.0f32; 16];
        let mut col_im = [0.0f32; 16];
        let mut r25 = [0.0f32; 25];

        for t in 0..valid_frames {
            let frame = &padded[t * self.hop_length..t * self.hop_length + self.n_fft];
            // Compute onesided power spectrum |STFT|^2
            if self.n_fft == 400 {
                // Fast exact 16 x 25 Cooley-Tukey mixed-radix FFT (~26x faster than direct DFT)
                for n1 in 0..16 {
                    for n2 in 0..25 {
                        let idx = (n2 << 4) + n1;
                        r25[n2] = frame[idx] * self.hann[idx];
                    }
                    let base = n1 * 25;
                    for k2 in 0..13 {
                        let c_row = &self.dft25_cos[k2 * 25..(k2 + 1) * 25];
                        let s_row = &self.dft25_sin[k2 * 25..(k2 + 1) * 25];
                        let mut re = 0.0f32;
                        let mut im = 0.0f32;
                        for n2 in 0..25 {
                            let v = r25[n2];
                            re += v * c_row[n2];
                            im += v * s_row[n2];
                        }
                        let tw_r = self.tw400_re[base + k2];
                        let tw_i = self.tw400_im[base + k2];
                        g_re[base + k2] = re * tw_r - im * tw_i;
                        g_im[base + k2] = re * tw_i + im * tw_r;
                        if k2 > 0 {
                            let mk2 = 25 - k2;
                            // Real-input conjugate symmetry: G(n1, 25 - k2) = conj(G(n1, k2))
                            let tw_mr = self.tw400_re[base + mk2];
                            let tw_mi = self.tw400_im[base + mk2];
                            g_re[base + mk2] = re * tw_mr + im * tw_mi;
                            g_im[base + mk2] = re * tw_mi - im * tw_mr;
                        }
                    }
                }
                for k2 in 0..25 {
                    for n1 in 0..16 {
                        col_re[n1] = g_re[n1 * 25 + k2];
                        col_im[n1] = g_im[n1 * 25 + k2];
                    }
                    fft16_inplace(&mut col_re, &mut col_im);
                    for k1 in 0..16 {
                        let k = k1 * 25 + k2;
                        if k <= 200 {
                            power[k] = col_re[k1] * col_re[k1] + col_im[k1] * col_im[k1];
                        }
                    }
                }
            } else {
                for k in 0..self.num_freq_bins {
                    let row_off = k * self.n_fft;
                    let cos_row = &self.win_cos[row_off..row_off + self.n_fft];
                    let sin_row = &self.win_sin[row_off..row_off + self.n_fft];
                    let mut re = 0.0f32;
                    let mut im = 0.0f32;
                    for n in 0..self.n_fft {
                        let s = frame[n];
                        re += s * cos_row[n];
                        im += s * sin_row[n];
                    }
                    power[k] = re * re + im * im;
                }
            }

            // Apply Slaney mel filterbank + log10(clamp(x, 1e-10))
            for m in 0..self.num_mels {
                let filt = &self.mel_filters_t[m * self.num_freq_bins..(m + 1) * self.num_freq_bins];
                let mut acc = 0.0f32;
                for k in 0..self.num_freq_bins {
                    acc += filt[k] * power[k];
                }
                let lv = acc.max(1e-10f32).log10();
                if lv > global_max {
                    global_max = lv;
                }
                data[m * num_frames + t] = lv;
            }
        }

        // Dynamic range floor (max - 8.0) and Whisper/Qwen3 normalization `(x + 4.0) / 4.0`
        let floor_val = global_max - 8.0f32;
        for m in 0..self.num_mels {
            let row = &mut data[m * num_frames..m * num_frames + valid_frames];
            for v in row.iter_mut() {
                *v = (v.max(floor_val) + 4.0f32) * 0.25f32;
            }
        }

        let mut attention_mask = vec![0u8; num_frames];
        for m in attention_mask.iter_mut().take(valid_frames) {
            *m = 1;
        }

        MelSpectrogram {
            data,
            num_mels: self.num_mels,
            num_frames,
            valid_frames,
            attention_mask,
        }
    }
}

fn fft16_inplace(re: &mut [f32; 16], im: &mut [f32; 16]) {
    // Bit-reversal permutation for N = 16
    const BITREV: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
    let mut tr = [0.0f32; 16];
    let mut ti = [0.0f32; 16];
    for i in 0..16 {
        tr[i] = re[BITREV[i]];
        ti[i] = im[BITREV[i]];
    }
    *re = tr;
    *im = ti;

    // 4 radix-2 butterfly stages (sizes 2, 4, 8, 16)
    const W16_RE: [f32; 8] = [
        1.0,
        0.92387953,
        0.70710678,
        0.38268343,
        0.0,
        -0.38268343,
        -0.70710678,
        -0.92387953,
    ];
    const W16_IM: [f32; 8] = [
        0.0,
        -0.38268343,
        -0.70710678,
        -0.92387953,
        -1.0,
        -0.92387953,
        -0.70710678,
        -0.38268343,
    ];

    for &(half, step) in &[(1usize, 8usize), (2, 4), (4, 2), (8, 1)] {
        let len = half * 2;
        let mut start = 0;
        while start < 16 {
            for j in 0..half {
                let wr = W16_RE[j * step];
                let wi = W16_IM[j * step];
                let u = start + j;
                let v = u + half;
                let vr = re[v] * wr - im[v] * wi;
                let vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
            start += len;
        }
    }
}

fn hertz_to_mel_slaney(freq: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 27.0 / 6.4_f64.ln();
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() * logstep
    } else {
        3.0 * freq / 200.0
    }
}

fn mel_to_hertz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Build Slaney-scaled, Slaney-area-normalized triangular mel filterbank in `[num_mels, num_freq_bins]`.
fn build_slaney_mel_filter_bank_t(
    num_freq_bins: usize,
    num_mels: usize,
    min_freq: f64,
    max_freq: f64,
    sampling_rate: f64,
) -> Vec<f32> {
    let mel_min = hertz_to_mel_slaney(min_freq);
    let mel_max = hertz_to_mel_slaney(max_freq);
    let n_pts = num_mels + 2;
    let filter_freqs: Vec<f64> = (0..n_pts)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64);
            mel_to_hertz_slaney(mel)
        })
        .collect();

    let nyquist = sampling_rate * 0.5;
    let fft_freqs: Vec<f64> = (0..num_freq_bins)
        .map(|k| nyquist * (k as f64) / ((num_freq_bins - 1) as f64))
        .collect();

    let mut out = vec![0.0f32; num_mels * num_freq_bins];
    for m in 0..num_mels {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        let row = &mut out[m * num_freq_bins..(m + 1) * num_freq_bins];
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = (f - f_left) / (f_center - f_left);
            let up = (f_right - f) / (f_right - f_center);
            let tri = down.min(up).max(0.0);
            row[k] = (tri * enorm) as f32;
        }
    }
    out
}

fn reflect_pad(src: &[f32], pad: usize) -> Vec<f32> {
    let n = src.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    if n <= 1 {
        let v = src.first().copied().unwrap_or(0.0);
        out.resize(n + 2 * pad, v);
        return out;
    }
    for i in (1..=pad).rev() {
        let idx = reflect_index(i, n);
        out.push(src[idx]);
    }
    out.extend_from_slice(src);
    for i in 1..=pad {
        out.push(src[reflect_index(n - 1 + i, n)]);
    }
    out
}

fn reflect_index(mut idx: usize, len: usize) -> usize {
    let period = 2 * (len - 1);
    idx %= period;
    if idx >= len {
        period - idx
    } else {
        idx
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency Pure-Rust WAV Reader + 16 kHz Mono Resampler

/// Read a RIFF WAV file (PCM 16/24/32-bit or IEEE float 32-bit, mono or multi-channel)
/// and return mono `f32` samples in `[-1.0, 1.0]` resampled to `target_sr` Hz.
pub fn read_wav_mono_resampled<P: AsRef<Path>>(
    path: P,
    target_sr: u32,
) -> Result<(Vec<f32>, u32), Qwen3AsrError> {
    let bytes = fs::read(path)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Qwen3AsrError::InvalidWav("missing RIFF/WAVE header".into()));
    }

    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + sz > bytes.len() {
            break;
        }
        let chunk = &bytes[pos..pos + sz];
        if id == b"fmt " && sz >= 16 {
            audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
        } else if id == b"data" {
            data_slice = Some(chunk);
        }
        pos += sz + (sz & 1); // RIFF chunks are word-aligned
    }

    let data = data_slice.ok_or_else(|| Qwen3AsrError::InvalidWav("missing data chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(Qwen3AsrError::InvalidWav("missing fmt chunk".into()));
    }

    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frames = data.len() / (2 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([data[off], data[off + 1]]);
                    sum += s as f32 / 32768.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (1, 24) => {
            let frames = data.len() / (3 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 3;
                    let raw = ((data[off + 2] as i32) << 24
                        | (data[off + 1] as i32) << 16
                        | (data[off] as i32) << 8)
                        >> 8;
                    sum += raw as f32 / 8_388_608.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (1, 32) => {
            let frames = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    let s = i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    sum += s as f32 / 2_147_483_648.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (3, 32) => {
            let frames = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    let s = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    sum += s;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (fmt_code, bps) => {
            return Err(Qwen3AsrError::InvalidWav(format!(
                "unsupported WAV format={fmt_code}, bits_per_sample={bps}"
            )));
        }
    };

    if sample_rate == target_sr || mono.is_empty() {
        return Ok((mono, sample_rate));
    }

    // Fast high-quality anti-aliased decimation when integer ratio (e.g. 48 kHz -> 16 kHz = 3:1),
    // otherwise linear interpolation.
    let resampled = if sample_rate % target_sr == 0 {
        let factor = (sample_rate / target_sr) as usize;
        let out_len = mono.len() / factor;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let mut acc = 0.0f32;
            for j in 0..factor {
                acc += mono[i * factor + j];
            }
            out.push(acc / factor as f32);
        }
        out
    } else {
        let ratio = sample_rate as f64 / target_sr as f64;
        let out_len = ((mono.len() as f64) / ratio).floor() as usize;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src_pos = i as f64 * ratio;
            let idx = (src_pos as usize).min(mono.len() - 1);
            let next = (idx + 1).min(mono.len() - 1);
            let frac = (src_pos - idx as f64) as f32;
            out.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
        }
        out
    };
    Ok((resampled, sample_rate))
}

// ---------------------------------------------------------------------------
// Full Pure-Rust GPU `Qwen3-ASR-1.7B` Engine (`audio_tower` + `projector` + Qwen3 LM)

/// Canonical Qwen3-ASR EOS token IDs (`<|endoftext|>` and `<|im_end|>`).
pub const QWEN3_EOS_ID_0: u32 = 151643;
pub const QWEN3_EOS_ID_1: u32 = 151645;

/// Quantization policy for [`Qwen3AsrGpuEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen3AsrQuantPolicy {
    /// Lossless BF16 Conv2d stem + `conv_out` + `multi_modal_projector`, W8A16 audio encoder &
    /// Qwen3 LM backbone, and W4-MSE fused `lm_head` argmax.
    W8BackboneW4MseHead,
    /// Lossless BF16 Conv2d stem + `conv_out` + `multi_modal_projector`, W8A16 across audio
    /// encoder, Qwen3 LM backbone, and `lm_head`.
    AllW8,
}

impl Default for Qwen3AsrQuantPolicy {
    fn default() -> Self {
        Self::W8BackboneW4MseHead
    }
}

/// Detailed timing and metadata breakdown returned by [`Qwen3AsrGpuEngine::transcribe_detailed`].
#[derive(Debug, Clone)]
pub struct Qwen3AsrOutput {
    pub language: String,
    pub text: String,
    pub mel_ms: f64,
    pub encoder_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub gpu_ms: f64,
    pub total_ms: f64,
    pub audio_tokens: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

/// GPU weights for one `Qwen3ASRAudioEncoderLayer`.
pub struct Qwen3AudioEncoderLayerGpu {
    pub self_attn_ln_w: DeviceBuffer,
    pub self_attn_ln_b: DeviceBuffer,
    pub q_proj: QuantLinearGpu,
    pub k_proj: QuantLinearGpu,
    pub v_proj: QuantLinearGpu,
    pub out_proj: QuantLinearGpu,
    pub final_ln_w: DeviceBuffer,
    pub final_ln_b: DeviceBuffer,
    pub fc1: QuantLinearGpu,
    pub fc2: QuantLinearGpu,
}

/// GPU-resident `Qwen3ASREncoder` (`conv2d1/2/3`, `conv_out`, sinusoidal pos table, 24 layers, `ln_post`).
pub struct Qwen3AudioTowerGpu {
    pub conv2d1: Bf16LinearGpu,
    pub conv2d2: Bf16LinearGpu,
    pub conv2d3: Bf16LinearGpu,
    pub conv_out: Bf16LinearGpu,
    pub sin_pos_table: DeviceBuffer,
    pub layers: Vec<Qwen3AudioEncoderLayerGpu>,
    pub ln_post_w: DeviceBuffer,
    pub ln_post_b: DeviceBuffer,
}

/// GPU-resident `Qwen3ASRMultiModalProjector` (`linear_1` + GELU -> `linear_2`).
pub struct Qwen3ProjectorGpu {
    pub linear_1: Bf16LinearGpu,
    pub linear_2: Bf16LinearGpu,
}

/// GPU weights for one `Qwen3DecoderLayer` (pre-RoPE QK-norm, GQA 16Q/8KV, SwiGLU MLP).
pub struct Qwen3LmLayerWeightsGpu {
    pub input_layernorm: DeviceBuffer,
    pub q_proj: QuantLinearGpu,
    pub k_proj: QuantLinearGpu,
    pub v_proj: QuantLinearGpu,
    pub o_proj: QuantLinearGpu,
    pub q_norm: DeviceBuffer,
    pub k_norm: DeviceBuffer,
    pub post_attention_layernorm: DeviceBuffer,
    pub gate_proj: QuantLinearGpu,
    pub up_proj: QuantLinearGpu,
    pub down_proj: QuantLinearGpu,
}

/// Static preallocated GPU KV cache for zero-allocation CUDA-Graph decode.
pub struct Qwen3KvCacheGpu {
    pub max_cache_len: usize,
    pub layers: Vec<(DeviceBuffer, DeviceBuffer)>,
}

impl Qwen3KvCacheGpu {
    pub fn allocate(
        device: &CudaDevice,
        cfg: &Qwen3TextConfig,
        max_cache_len: usize,
    ) -> Result<Self, Qwen3AsrError> {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let per_tensor_bytes = kv_dim * max_cache_len * 2;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layers.push((
                device.alloc_bytes(per_tensor_bytes)?,
                device.alloc_bytes(per_tensor_bytes)?,
            ));
        }
        Ok(Self {
            max_cache_len,
            layers,
        })
    }

    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<(), Qwen3AsrError> {
        for (k, v) in &mut self.layers {
            k.zero_async(stream)?;
            v.zero_async(stream)?;
        }
        Ok(())
    }
}

/// Preallocated single-token decode scratchpad & GPU step-control registers for `step4_graph`.
pub struct Qwen3DecodeScratchGpu {
    pub hidden: DeviceBuffer,
    pub normed: DeviceBuffer,
    pub q: DeviceBuffer,
    pub k: DeviceBuffer,
    pub v: DeviceBuffer,
    pub attn_out: DeviceBuffer,
    pub proj_out: DeviceBuffer,
    pub mlp_mid: DeviceBuffer,
    pub lm_blk_vals: DeviceBuffer,
    pub lm_blk_idxs: DeviceBuffer,
    pub dec_tok: DeviceBuffer,
    pub dec_pos: DeviceBuffer,
    pub dec_next: DeviceBuffer,
    pub unroll_out: DeviceBuffer,
}

impl Qwen3DecodeScratchGpu {
    pub fn allocate(device: &CudaDevice, cfg: &Qwen3TextConfig) -> Result<Self, Qwen3AsrError> {
        let h_bytes = cfg.hidden_size * 2;
        let kv_bytes = cfg.num_key_value_heads * cfg.head_dim * 2;
        let inter_bytes = cfg.intermediate_size * 2;
        let lm_blks = (cfg.vocab_size + 15) / 16;
        Ok(Self {
            hidden: device.alloc_bytes(h_bytes)?,
            normed: device.alloc_bytes(h_bytes)?,
            q: device.alloc_bytes(h_bytes)?,
            k: device.alloc_bytes(kv_bytes)?,
            v: device.alloc_bytes(kv_bytes)?,
            attn_out: device.alloc_bytes(h_bytes)?,
            proj_out: device.alloc_bytes(h_bytes)?,
            mlp_mid: device.alloc_bytes(inter_bytes)?,
            lm_blk_vals: device.alloc_bytes(lm_blks * 4)?,
            lm_blk_idxs: device.alloc_bytes(lm_blks * 4)?,
            dec_tok: device.alloc_bytes(8)?,
            dec_pos: device.alloc_bytes(8)?,
            dec_next: device.alloc_bytes(8)?,
            unroll_out: device.alloc_bytes(4 * 8)?,
        })
    }
}

/// Grow-on-demand scratch buffers for the audio Conv2d stem & 24-layer encoder.
pub struct Qwen3AudioScratchGpu {
    pub max_chunks: usize,
    pub mel_nhwc: DeviceBuffer,
    pub im2col: DeviceBuffer,
    pub conv_a: DeviceBuffer,
    pub conv_b: DeviceBuffer,
    pub conv_packed: DeviceBuffer,
    pub enc_hidden: DeviceBuffer,
    pub enc_normed: DeviceBuffer,
    pub enc_q: DeviceBuffer,
    pub enc_k: DeviceBuffer,
    pub enc_v: DeviceBuffer,
    pub enc_attn: DeviceBuffer,
    pub enc_proj: DeviceBuffer,
    pub enc_ffn: DeviceBuffer,
    pub audio_embeds: DeviceBuffer,
}

impl Qwen3AudioScratchGpu {
    pub fn allocate(
        device: &CudaDevice,
        cfg: &Qwen3AsrConfig,
        max_chunks: usize,
    ) -> Result<Self, Qwen3AsrError> {
        let chunks = max_chunks.max(1);
        let ac = &cfg.audio_config;
        let chunk_len = ac.n_window * 2; // 100
        let n_mels = ac.num_mel_bins; // 128
        let c_hid = ac.downsample_hidden_size; // 480
        let h1 = (n_mels + 1) / 2; // 64
        let w1 = (chunk_len + 1) / 2; // 50
        let h2 = (h1 + 1) / 2; // 32
        let w2 = (w1 + 1) / 2; // 25
        let h3 = (h2 + 1) / 2; // 16
        let w3 = (w2 + 1) / 2; // 13
        let max_toks = chunks * w3;

        let mel_bytes = chunks * n_mels * chunk_len * 2;
        // Max im2col across conv1/conv2/conv3 is conv2: [chunks * h2 * w2, 9 * c_hid]
        let im2col_elems = (chunks * h1 * w1 * 9)
            .max(chunks * h2 * w2 * 9 * c_hid)
            .max(chunks * h3 * w3 * 9 * c_hid);
        let conv_a_elems = (chunks * h1 * w1 * c_hid).max(chunks * h3 * w3 * c_hid);
        let conv_b_elems = chunks * h2 * w2 * c_hid;
        let conv_packed_bytes = max_toks * (c_hid * h3) * 2;
        let d_bytes = max_toks * ac.d_model * 2;
        let ffn_bytes = max_toks * ac.encoder_ffn_dim * 2;
        let out_bytes = max_toks * ac.output_dim * 2;

        Ok(Self {
            max_chunks: chunks,
            mel_nhwc: device.alloc_bytes(mel_bytes)?,
            im2col: device.alloc_bytes(im2col_elems * 2)?,
            conv_a: device.alloc_bytes(conv_a_elems * 2)?,
            conv_b: device.alloc_bytes(conv_b_elems * 2)?,
            conv_packed: device.alloc_bytes(conv_packed_bytes)?,
            enc_hidden: device.alloc_bytes(d_bytes)?,
            enc_normed: device.alloc_bytes(d_bytes)?,
            enc_q: device.alloc_bytes(d_bytes)?,
            enc_k: device.alloc_bytes(d_bytes)?,
            enc_v: device.alloc_bytes(d_bytes)?,
            enc_attn: device.alloc_bytes(d_bytes)?,
            enc_proj: device.alloc_bytes(d_bytes)?,
            enc_ffn: device.alloc_bytes(ffn_bytes)?,
            audio_embeds: device.alloc_bytes(out_bytes)?,
        })
    }

    pub fn ensure_chunks(
        &mut self,
        device: &CudaDevice,
        cfg: &Qwen3AsrConfig,
        required_chunks: usize,
    ) -> Result<(), Qwen3AsrError> {
        if required_chunks <= self.max_chunks {
            return Ok(());
        }
        let next = required_chunks.next_power_of_two().max(required_chunks);
        *self = Self::allocate(device, cfg, next)?;
        Ok(())
    }
}

/// Grow-on-demand scratch buffers for batched Qwen3 LM prompt prefill.
pub struct Qwen3LmPrefillScratchGpu {
    pub capacity: usize,
    pub tok_ids: DeviceBuffer,
    pub hidden: DeviceBuffer,
    pub normed: DeviceBuffer,
    pub q: DeviceBuffer,
    pub k: DeviceBuffer,
    pub v: DeviceBuffer,
    pub attn_out: DeviceBuffer,
    pub proj_out: DeviceBuffer,
    pub gate: DeviceBuffer,
    pub up: DeviceBuffer,
}

impl Qwen3LmPrefillScratchGpu {
    pub fn allocate(
        device: &CudaDevice,
        cfg: &Qwen3TextConfig,
        capacity: usize,
    ) -> Result<Self, Qwen3AsrError> {
        let cap = capacity.max(1);
        let h_bytes = cap * cfg.hidden_size * 2;
        let kv_bytes = cap * cfg.num_key_value_heads * cfg.head_dim * 2;
        let inter_bytes = cap * cfg.intermediate_size * 2;
        Ok(Self {
            capacity: cap,
            tok_ids: device.alloc_bytes(cap * 8)?,
            hidden: device.alloc_bytes(h_bytes)?,
            normed: device.alloc_bytes(h_bytes)?,
            q: device.alloc_bytes(h_bytes)?,
            k: device.alloc_bytes(kv_bytes)?,
            v: device.alloc_bytes(kv_bytes)?,
            attn_out: device.alloc_bytes(h_bytes)?,
            proj_out: device.alloc_bytes(h_bytes)?,
            gate: device.alloc_bytes(inter_bytes)?,
            up: device.alloc_bytes(inter_bytes)?,
        })
    }

    pub fn ensure_capacity(
        &mut self,
        device: &CudaDevice,
        cfg: &Qwen3TextConfig,
        required: usize,
    ) -> Result<(), Qwen3AsrError> {
        if required <= self.capacity {
            return Ok(());
        }
        let next = required.next_power_of_two().max(required);
        *self = Self::allocate(device, cfg, next)?;
        Ok(())
    }
}

fn compute_sinusoidal_pos_embedding(length: usize, channels: usize, max_timescale: f64) -> Vec<f32> {
    let half = channels / 2;
    let log_inc = max_timescale.ln() / ((half.saturating_sub(1)).max(1) as f64);
    let mut table = vec![0.0f32; length * channels];
    for pos in 0..length {
        for i in 0..half {
            let inv_ts = (-log_inc * (i as f64)).exp();
            let angle = (pos as f64) * inv_ts;
            table[pos * channels + i] = angle.sin() as f32;
            table[pos * channels + half + i] = angle.cos() as f32;
        }
    }
    table
}

fn precompute_qwen3_rope_cos_sin(
    max_seq_len: usize,
    head_dim: usize,
    rope_theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let exp = (2 * i) as f64 / (head_dim as f64);
            (1.0 / rope_theta.powf(exp)) as f32
        })
        .collect();
    let mut cos = Vec::with_capacity(max_seq_len * half);
    let mut sin = Vec::with_capacity(max_seq_len * half);
    for pos in 0..max_seq_len {
        let p = pos as f32;
        for &freq in &inv_freq {
            let angle = p * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

/// Preprocess mono 16 kHz audio identically to Voice's production `worker.py._transcribe`:
/// - Auto-gain boost quiet clips (`0.001 < peak < 0.35`, gain `min(0.65 / peak, 24.0)`, clamp `[-0.98, 0.98]`).
/// - Pad `1280` zero samples (80 ms) on both left and right edges so edge syllables are never clipped.
pub fn preprocess_qwen3_asr_audio(audio_16k: &[f32]) -> Vec<f32> {
    let pk = audio_16k
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let gain = if pk > 0.001 && pk < 0.35 {
        Some((0.65 / pk).min(24.0))
    } else {
        None
    };
    const EDGE_PAD: usize = 1280;
    let mut out = Vec::with_capacity(audio_16k.len() + EDGE_PAD * 2);
    out.resize(EDGE_PAD, 0.0f32);
    if let Some(g) = gain {
        out.extend(audio_16k.iter().map(|&v| (v * g).clamp(-0.98, 0.98)));
    } else {
        out.extend_from_slice(audio_16k);
    }
    out.resize(out.len() + EDGE_PAD, 0.0f32);
    out
}

/// Complete 100% pure-Rust GPU `Qwen3-ASR-1.7B` speech recognition engine (zero Python / PyTorch / cuBLAS).
pub struct Qwen3AsrGpuEngine {
    pub config: Qwen3AsrConfig,
    pub policy: Qwen3AsrQuantPolicy,
    pub mel_extractor: Qwen3MelExtractor,
    pub tokenizer: Tokenizer,
    pub device: Arc<CudaDevice>,
    pub stream: CudaStream,
    pub kernels: CoreKernels,
    pub audio_tower: Qwen3AudioTowerGpu,
    pub projector: Qwen3ProjectorGpu,
    pub embed_tokens: DeviceBuffer,
    pub lm_layers: Vec<Qwen3LmLayerWeightsGpu>,
    pub lm_final_norm: DeviceBuffer,
    pub lm_head: QuantLinearGpu,
    pub rope_cos: DeviceBuffer,
    pub rope_sin: DeviceBuffer,
    pub kv_cache: Qwen3KvCacheGpu,
    pub decode_scratch: Qwen3DecodeScratchGpu,
    pub audio_scratch: Qwen3AudioScratchGpu,
    pub prefill_scratch: Qwen3LmPrefillScratchGpu,
    pub step4_graph: Option<CudaGraphExec>,
}

impl Qwen3AsrGpuEngine {
    /// Load `Qwen3-ASR` directly from a local snapshot directory using embedded portable
    /// `compute_75` PTX (ZERO NVRTC DLL required at runtime!).
    pub fn load_from_snapshot_dir_ptx<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        snapshot_dir: P,
        max_cache_len: usize,
    ) -> Result<Self, Qwen3AsrError> {
        Self::load_with_policy_internal(
            device,
            None,
            snapshot_dir,
            max_cache_len,
            Qwen3AsrQuantPolicy::default(),
        )
    }

    /// Load `Qwen3-ASR` with an explicit [`Qwen3AsrQuantPolicy`] using embedded portable PTX
    /// (ZERO NVRTC DLL required at runtime!).
    pub fn load_with_policy_ptx<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        snapshot_dir: P,
        max_cache_len: usize,
        policy: Qwen3AsrQuantPolicy,
    ) -> Result<Self, Qwen3AsrError> {
        Self::load_with_policy_internal(device, None, snapshot_dir, max_cache_len, policy)
    }

    /// Load `Qwen3-ASR-1.7B-hf` from a local HuggingFace snapshot directory using the default
    /// precision policy (lossless BF16 Conv2d + projector, W8A16 encoder & LM backbone,
    /// W4-MSE fused `lm_head` argmax + `step4_graph` decode).
    pub fn load_from_snapshot_dir<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: &NvrtcCompiler,
        snapshot_dir: P,
        max_cache_len: usize,
    ) -> Result<Self, Qwen3AsrError> {
        Self::load_with_policy(
            device,
            nvrtc,
            snapshot_dir,
            max_cache_len,
            Qwen3AsrQuantPolicy::default(),
        )
    }

    /// Load `Qwen3-ASR-1.7B-hf` with an explicit [`Qwen3AsrQuantPolicy`], load embedded portable
    /// PTX (falling back to `nvrtc` only when `VOICE_FORCE_NVRTC=1`), upload all weights, and
    /// capture the 4-token unrolled LM `step4_graph`.
    pub fn load_with_policy<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: &NvrtcCompiler,
        snapshot_dir: P,
        max_cache_len: usize,
        policy: Qwen3AsrQuantPolicy,
    ) -> Result<Self, Qwen3AsrError> {
        Self::load_with_policy_internal(device, Some(nvrtc), snapshot_dir, max_cache_len, policy)
    }

    fn load_with_policy_internal<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: Option<&NvrtcCompiler>,
        snapshot_dir: P,
        max_cache_len: usize,
        policy: Qwen3AsrQuantPolicy,
    ) -> Result<Self, Qwen3AsrError> {
        device.bind_to_thread()?;
        let dir = snapshot_dir.as_ref();
        let config = Qwen3AsrConfig::from_file(dir.join("config.json"))?;
        let ac = &config.audio_config;
        let tc = &config.text_config;

        if ac.encoder_attention_heads * 64 != ac.d_model {
            return Err(Qwen3AsrError::InvalidConfig(format!(
                "audio encoder head_dim must be 64 (got d_model={}, heads={})",
                ac.d_model, ac.encoder_attention_heads
            )));
        }
        if tc.head_dim != 128 {
            return Err(Qwen3AsrError::InvalidConfig(format!(
                "Qwen3 LM head_dim must be 128 (got {})",
                tc.head_dim
            )));
        }

        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| Qwen3AsrError::Tokenizer(e.to_string()))?;
        let st = SafeTensorsFile::open(dir.join("model.safetensors"))?;
        let kernels = CoreKernels::load_auto(&device, nvrtc)?;
        let stream = device.create_stream()?;

        let load_bf16 = |name: &str| -> Result<DeviceBuffer, Qwen3AsrError> {
            let info = st
                .tensor_info(name)
                .ok_or_else(|| SafeTensorsError::TensorNotFound(name.to_string()))?;
            if info.dtype != DType::BF16 {
                return Err(SafeTensorsError::DTypeMismatch {
                    tensor: name.to_string(),
                    expected: DType::BF16,
                    actual: info.dtype,
                }
                .into());
            }
            Ok(device.upload_bytes(st.tensor_bytes(name)?)?)
        };

        let upload_w8 = |p: PackedQuantLinear, b_name: Option<&str>| -> Result<QuantLinearGpu, Qwen3AsrError> {
            let PackedQuantLinear::W8(w) = p else {
                unreachable!("expected W8 packed linear");
            };
            let bias_bytes = match b_name {
                Some(bn) => Some(st.tensor_bytes(bn)?),
                None => None,
            };
            Ok(QuantLinearGpu::W8(W8LinearGpu::upload(&device, &w, bias_bytes)?))
        };

        // 1. Audio Tower (lossless BF16 Conv2d1/2/3 + conv_out + W8A16 24-layer Transformer)
        let c_hid = ac.downsample_hidden_size;
        let d_model = ac.d_model;
        let ffn = ac.encoder_ffn_dim;
        let mel_after3 = (((ac.num_mel_bins + 1) / 2 + 1) / 2 + 1) / 2;
        let conv_out_in = c_hid * mel_after3;

        let conv2d1_t = transpose_conv2d_3x3_oihw_to_ohwi_bf16(
            st.tensor_bytes("model.audio_tower.conv2d1.weight")?,
            c_hid,
            1,
        )
        .map_err(Qwen3AsrError::InvalidConfig)?;
        let conv2d1 = Bf16LinearGpu::upload(
            &device,
            &conv2d1_t,
            Some(st.tensor_bytes("model.audio_tower.conv2d1.bias")?),
            c_hid,
            9,
        )?;

        let conv2d2_t = transpose_conv2d_3x3_oihw_to_ohwi_bf16(
            st.tensor_bytes("model.audio_tower.conv2d2.weight")?,
            c_hid,
            c_hid,
        )
        .map_err(Qwen3AsrError::InvalidConfig)?;
        let conv2d2 = Bf16LinearGpu::upload(
            &device,
            &conv2d2_t,
            Some(st.tensor_bytes("model.audio_tower.conv2d2.bias")?),
            c_hid,
            9 * c_hid,
        )?;

        let conv2d3_t = transpose_conv2d_3x3_oihw_to_ohwi_bf16(
            st.tensor_bytes("model.audio_tower.conv2d3.weight")?,
            c_hid,
            c_hid,
        )
        .map_err(Qwen3AsrError::InvalidConfig)?;
        let conv2d3 = Bf16LinearGpu::upload(
            &device,
            &conv2d3_t,
            Some(st.tensor_bytes("model.audio_tower.conv2d3.bias")?),
            c_hid,
            9 * c_hid,
        )?;

        let conv_out = Bf16LinearGpu::upload(
            &device,
            st.tensor_bytes("model.audio_tower.conv_out.weight")?,
            None,
            d_model,
            conv_out_in,
        )?;

        let sin_pos_host =
            compute_sinusoidal_pos_embedding(ac.max_position_embeddings.max(13), d_model, 10_000.0);
        let sin_pos_table = device.upload_bytes(f32_slice_as_bytes(&sin_pos_host))?;

        let mut enc_layers = Vec::with_capacity(ac.encoder_layers);
        let mut wave_start = 0usize;
        while wave_start < ac.encoder_layers {
            let wave_end = (wave_start + 8).min(ac.encoder_layers);
            let mut jobs = Vec::with_capacity((wave_end - wave_start) * 6);
            for i in wave_start..wave_end {
                let p = format!("model.audio_tower.layers.{i}");
                for (suffix, out_f, in_f) in [
                    ("self_attn.q_proj.weight", d_model, d_model),
                    ("self_attn.k_proj.weight", d_model, d_model),
                    ("self_attn.v_proj.weight", d_model, d_model),
                    ("self_attn.out_proj.weight", d_model, d_model),
                    ("fc1.weight", ffn, d_model),
                    ("fc2.weight", d_model, ffn),
                ] {
                    jobs.push(QuantPackJob {
                        bf16_bytes: st.tensor_bytes(&format!("{p}.{suffix}"))?,
                        out_features: out_f,
                        in_features: in_f,
                        use_w4_mse: false,
                    });
                }
            }
            let mut packed = pack_bf16_batch_parallel(&jobs)
                .map_err(Qwen3AsrError::InvalidConfig)?
                .into_iter();
            for i in wave_start..wave_end {
                let p = format!("model.audio_tower.layers.{i}");
                enc_layers.push(Qwen3AudioEncoderLayerGpu {
                    self_attn_ln_w: load_bf16(&format!("{p}.self_attn_layer_norm.weight"))?,
                    self_attn_ln_b: load_bf16(&format!("{p}.self_attn_layer_norm.bias"))?,
                    q_proj: upload_w8(packed.next().unwrap(), Some(&format!("{p}.self_attn.q_proj.bias")))?,
                    k_proj: upload_w8(packed.next().unwrap(), Some(&format!("{p}.self_attn.k_proj.bias")))?,
                    v_proj: upload_w8(packed.next().unwrap(), Some(&format!("{p}.self_attn.v_proj.bias")))?,
                    out_proj: upload_w8(packed.next().unwrap(), Some(&format!("{p}.self_attn.out_proj.bias")))?,
                    final_ln_w: load_bf16(&format!("{p}.final_layer_norm.weight"))?,
                    final_ln_b: load_bf16(&format!("{p}.final_layer_norm.bias"))?,
                    fc1: upload_w8(packed.next().unwrap(), Some(&format!("{p}.fc1.bias")))?,
                    fc2: upload_w8(packed.next().unwrap(), Some(&format!("{p}.fc2.bias")))?,
                });
            }
            wave_start = wave_end;
        }

        let audio_tower = Qwen3AudioTowerGpu {
            conv2d1,
            conv2d2,
            conv2d3,
            conv_out,
            sin_pos_table,
            layers: enc_layers,
            ln_post_w: load_bf16("model.audio_tower.ln_post.weight")?,
            ln_post_b: load_bf16("model.audio_tower.ln_post.bias")?,
        };

        // 2. Multimodal Projector (lossless BF16)
        let projector = Qwen3ProjectorGpu {
            linear_1: Bf16LinearGpu::upload(
                &device,
                st.tensor_bytes("model.multi_modal_projector.linear_1.weight")?,
                Some(st.tensor_bytes("model.multi_modal_projector.linear_1.bias")?),
                d_model,
                d_model,
            )?,
            linear_2: Bf16LinearGpu::upload(
                &device,
                st.tensor_bytes("model.multi_modal_projector.linear_2.weight")?,
                Some(st.tensor_bytes("model.multi_modal_projector.linear_2.bias")?),
                ac.output_dim,
                d_model,
            )?,
        };

        // 3. Qwen3 Language Model (BF16 embeddings, tied W4-MSE or W8 lm_head, W8A16 28-layer backbone)
        let h = tc.hidden_size;
        let kv = tc.num_key_value_heads * tc.head_dim;
        let inter = tc.intermediate_size;
        let embed_bytes = st.tensor_bytes("model.language_model.embed_tokens.weight")?;
        let embed_tokens = device.upload_bytes(embed_bytes)?;
        let lm_final_norm = load_bf16("model.language_model.norm.weight")?;

        let lm_head_bytes = if st.tensor_info("lm_head.weight").is_some() {
            st.tensor_bytes("lm_head.weight")?
        } else {
            embed_bytes
        };
        let lm_head = match policy {
            Qwen3AsrQuantPolicy::W8BackboneW4MseHead => {
                let packed = pack_bf16_to_w4a16_g128(lm_head_bytes, tc.vocab_size, h, true)
                    .map_err(Qwen3AsrError::InvalidConfig)?;
                QuantLinearGpu::W4(W4LinearGpu::upload(&device, &packed, None)?)
            }
            Qwen3AsrQuantPolicy::AllW8 => {
                let packed = pack_bf16_to_w8a16(lm_head_bytes, tc.vocab_size, h)
                    .map_err(Qwen3AsrError::InvalidConfig)?;
                QuantLinearGpu::W8(W8LinearGpu::upload(&device, &packed, None)?)
            }
        };

        let mut lm_layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut lm_wave = 0usize;
        while lm_wave < tc.num_hidden_layers {
            let lm_end = (lm_wave + 8).min(tc.num_hidden_layers);
            let mut jobs = Vec::with_capacity((lm_end - lm_wave) * 7);
            for i in lm_wave..lm_end {
                let p = format!("model.language_model.layers.{i}");
                for (suffix, out_f, in_f) in [
                    ("self_attn.q_proj.weight", h, h),
                    ("self_attn.k_proj.weight", kv, h),
                    ("self_attn.v_proj.weight", kv, h),
                    ("self_attn.o_proj.weight", h, h),
                    ("mlp.gate_proj.weight", inter, h),
                    ("mlp.up_proj.weight", inter, h),
                    ("mlp.down_proj.weight", h, inter),
                ] {
                    jobs.push(QuantPackJob {
                        bf16_bytes: st.tensor_bytes(&format!("{p}.{suffix}"))?,
                        out_features: out_f,
                        in_features: in_f,
                        use_w4_mse: false,
                    });
                }
            }
            let mut packed = pack_bf16_batch_parallel(&jobs)
                .map_err(Qwen3AsrError::InvalidConfig)?
                .into_iter();
            for i in lm_wave..lm_end {
                let p = format!("model.language_model.layers.{i}");
                lm_layers.push(Qwen3LmLayerWeightsGpu {
                    input_layernorm: load_bf16(&format!("{p}.input_layernorm.weight"))?,
                    q_proj: upload_w8(packed.next().unwrap(), None)?,
                    k_proj: upload_w8(packed.next().unwrap(), None)?,
                    v_proj: upload_w8(packed.next().unwrap(), None)?,
                    o_proj: upload_w8(packed.next().unwrap(), None)?,
                    q_norm: load_bf16(&format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: load_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
                    post_attention_layernorm: load_bf16(&format!(
                        "{p}.post_attention_layernorm.weight"
                    ))?,
                    gate_proj: upload_w8(packed.next().unwrap(), None)?,
                    up_proj: upload_w8(packed.next().unwrap(), None)?,
                    down_proj: upload_w8(packed.next().unwrap(), None)?,
                });
            }
            lm_wave = lm_end;
        }

        let rope_theta = tc
            .rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(1_000_000.0);
        let (cos_host, sin_host) = precompute_qwen3_rope_cos_sin(max_cache_len, tc.head_dim, rope_theta);
        let rope_cos = device.upload_bytes(f32_slice_as_bytes(&cos_host))?;
        let rope_sin = device.upload_bytes(f32_slice_as_bytes(&sin_host))?;

        let kv_cache = Qwen3KvCacheGpu::allocate(&device, tc, max_cache_len)?;
        let decode_scratch = Qwen3DecodeScratchGpu::allocate(&device, tc)?;
        // Default scratch handles up to 12 chunks (~12 s audio) and 256 prompt tokens without realloc
        let audio_scratch = Qwen3AudioScratchGpu::allocate(&device, &config, 12)?;
        let prefill_scratch =
            Qwen3LmPrefillScratchGpu::allocate(&device, tc, max_cache_len.min(256))?;

        let mel_extractor = Qwen3MelExtractor::new(
            QWEN3_ASR_SAMPLE_RATE,
            QWEN3_ASR_N_FFT,
            QWEN3_ASR_HOP_LENGTH,
            ac.num_mel_bins,
            QWEN3_ASR_MIN_SAMPLES,
            ac.n_window,
        );

        let mut engine = Self {
            config,
            policy,
            mel_extractor,
            tokenizer,
            device,
            stream,
            kernels,
            audio_tower,
            projector,
            embed_tokens,
            lm_layers,
            lm_final_norm,
            lm_head,
            rope_cos,
            rope_sin,
            kv_cache,
            decode_scratch,
            audio_scratch,
            prefill_scratch,
            step4_graph: None,
        };
        engine.capture_step4_graph()?;
        Ok(engine)
    }

    /// Enqueue one Qwen3 LM autoregressive decode step (**pre-RoPE QK-norm** + GQA + SwiGLU +
    /// fused `lm_head` 2-stage GPU argmax).
    fn enqueue_lm_decode_step(&self, stream: &CudaStream) -> Result<(), Qwen3AsrError> {
        let tc = &self.config.text_config;
        let h = tc.hidden_size as i32;
        let n_heads = tc.num_attention_heads as u32;
        let n_kv_heads = tc.num_key_value_heads as u32;
        let hd = tc.head_dim as i32;
        let n_kv_groups = (tc.num_attention_heads / tc.num_key_value_heads) as i32;
        let max_len = self.kv_cache.max_cache_len as i32;
        let eps = tc.rms_norm_eps;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
        let sc = &self.decode_scratch;

        self.kernels.launch_embed_lookup(
            sc.dec_tok.device_ptr(),
            self.embed_tokens.device_ptr(),
            sc.hidden.device_ptr(),
            h,
            stream,
        )?;

        for (layer_idx, layer) in self.lm_layers.iter().enumerate() {
            self.kernels.launch_rmsnorm(
                sc.hidden.device_ptr(),
                layer.input_layernorm.device_ptr(),
                sc.normed.device_ptr(),
                1,
                h,
                eps,
                stream,
            )?;

            self.kernels
                .launch_gemv_m1(sc.normed.device_ptr(), &layer.q_proj, sc.q.device_ptr(), stream)?;
            self.kernels
                .launch_gemv_m1(sc.normed.device_ptr(), &layer.k_proj, sc.k.device_ptr(), stream)?;
            self.kernels
                .launch_gemv_m1(sc.normed.device_ptr(), &layer.v_proj, sc.v.device_ptr(), stream)?;

            // Qwen3Attention exact order: QK-Norm FIRST, THEN RoPE!
            self.kernels.launch_rmsnorm(
                sc.q.device_ptr(),
                layer.q_norm.device_ptr(),
                sc.q.device_ptr(),
                n_heads as i32,
                hd,
                eps,
                stream,
            )?;
            self.kernels.launch_rmsnorm(
                sc.k.device_ptr(),
                layer.k_norm.device_ptr(),
                sc.k.device_ptr(),
                n_kv_heads as i32,
                hd,
                eps,
                stream,
            )?;
            self.kernels.launch_rope_inplace(
                sc.q.device_ptr(),
                self.rope_cos.device_ptr(),
                self.rope_sin.device_ptr(),
                sc.dec_pos.device_ptr(),
                n_heads,
                hd,
                stream,
            )?;
            self.kernels.launch_rope_inplace(
                sc.k.device_ptr(),
                self.rope_cos.device_ptr(),
                self.rope_sin.device_ptr(),
                sc.dec_pos.device_ptr(),
                n_kv_heads,
                hd,
                stream,
            )?;

            let (ref k_cache, ref v_cache) = self.kv_cache.layers[layer_idx];
            self.kernels.launch_kv_write(
                sc.k.device_ptr(),
                sc.v.device_ptr(),
                k_cache.device_ptr(),
                v_cache.device_ptr(),
                sc.dec_pos.device_ptr(),
                n_kv_heads,
                max_len,
                hd,
                stream,
            )?;
            self.kernels.launch_gqa_decode(
                sc.q.device_ptr(),
                k_cache.device_ptr(),
                v_cache.device_ptr(),
                sc.attn_out.device_ptr(),
                sc.dec_pos.device_ptr(),
                n_heads,
                n_kv_groups,
                max_len,
                hd as u32,
                inv_sqrt_d,
                stream,
            )?;

            self.kernels.launch_gemv_m1(
                sc.attn_out.device_ptr(),
                &layer.o_proj,
                sc.proj_out.device_ptr(),
                stream,
            )?;
            self.kernels.launch_residual_add(
                sc.hidden.device_ptr(),
                sc.proj_out.device_ptr(),
                sc.hidden.device_ptr(),
                h,
                stream,
            )?;

            self.kernels.launch_rmsnorm(
                sc.hidden.device_ptr(),
                layer.post_attention_layernorm.device_ptr(),
                sc.normed.device_ptr(),
                1,
                h,
                eps,
                stream,
            )?;
            self.kernels.launch_swiglu_m1(
                sc.normed.device_ptr(),
                &layer.gate_proj,
                &layer.up_proj,
                sc.mlp_mid.device_ptr(),
                stream,
            )?;
            self.kernels.launch_gemv_m1(
                sc.mlp_mid.device_ptr(),
                &layer.down_proj,
                sc.proj_out.device_ptr(),
                stream,
            )?;
            self.kernels.launch_residual_add(
                sc.hidden.device_ptr(),
                sc.proj_out.device_ptr(),
                sc.hidden.device_ptr(),
                h,
                stream,
            )?;
        }

        self.kernels.launch_rmsnorm(
            sc.hidden.device_ptr(),
            self.lm_final_norm.device_ptr(),
            sc.normed.device_ptr(),
            1,
            h,
            eps,
            stream,
        )?;
        self.kernels.launch_lmhead_argmax(
            sc.normed.device_ptr(),
            &self.lm_head,
            sc.lm_blk_vals.device_ptr(),
            sc.lm_blk_idxs.device_ptr(),
            sc.dec_next.device_ptr(),
            stream,
        )?;
        Ok(())
    }

    /// Capture the 4-token unrolled Qwen3 LM decode CUDA Graph (`step4_graph`).
    pub fn capture_step4_graph(&mut self) -> Result<(), Qwen3AsrError> {
        self.device.bind_to_thread()?;
        let zero = 0i64.to_le_bytes();
        self.decode_scratch.dec_tok.copy_from_host(&zero)?;
        self.decode_scratch.dec_pos.copy_from_host(&zero)?;
        self.enqueue_lm_decode_step(&self.stream)?;
        self.stream.synchronize()?;

        self.stream.begin_capture(StreamCaptureMode::ThreadLocal)?;
        let cap_res = (|| -> Result<(), Qwen3AsrError> {
            for slot in 0..4i32 {
                self.enqueue_lm_decode_step(&self.stream)?;
                self.kernels.launch_decode_advance(
                    self.decode_scratch.dec_next.device_ptr(),
                    self.decode_scratch.dec_tok.device_ptr(),
                    self.decode_scratch.dec_pos.device_ptr(),
                    self.decode_scratch.unroll_out.device_ptr(),
                    slot,
                    &self.stream,
                )?;
            }
            Ok(())
        })();
        let graph = self.stream.end_capture()?;
        cap_res?;
        self.step4_graph = Some(graph.instantiate(0)?);
        self.kv_cache.zero_async(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Run `audio_tower` (3x Conv2d + GELU + `conv_out` + sinusoidal pos + 24 W8 layers + `ln_post`)
    /// + `multi_modal_projector` (`linear_1` + GELU + `linear_2`) onto `self.audio_scratch.audio_embeds`.
    fn run_audio_encoder_and_projector(
        &mut self,
        mel: &MelSpectrogram,
    ) -> Result<usize, Qwen3AsrError> {
        let ac = &self.config.audio_config;
        let chunk_len = ac.n_window * 2; // 100
        let num_chunks = mel.num_frames / chunk_len;
        let n_audio = compute_audio_token_length(mel.valid_frames, ac.n_window);
        if num_chunks == 0 || n_audio == 0 {
            return Err(Qwen3AsrError::InvalidConfig(
                "empty mel spectrogram for audio encoder".into(),
            ));
        }

        self.audio_scratch
            .ensure_chunks(&self.device, &self.config, num_chunks)?;

        // Pack [128, num_chunks * 100] FP32 -> [num_chunks, 128, 100, 1] BF16 NHWC
        let n_mels = ac.num_mel_bins;
        let mut mel_nhwc_bf16 = vec![0u16; num_chunks * n_mels * chunk_len];
        for c in 0..num_chunks {
            for f in 0..n_mels {
                let src_row = f * mel.num_frames + c * chunk_len;
                let dst_row = (c * n_mels + f) * chunk_len;
                for t in 0..chunk_len {
                    mel_nhwc_bf16[dst_row + t] = f32_to_bf16(mel.data[src_row + t]);
                }
            }
        }
        let mel_bytes = unsafe {
            std::slice::from_raw_parts(
                mel_nhwc_bf16.as_ptr() as *const u8,
                mel_nhwc_bf16.len() * 2,
            )
        };
        self.audio_scratch
            .mel_nhwc
            .copy_from_host_async(mel_bytes, &self.stream)?;

        let sc = &self.audio_scratch;
        let c_hid = ac.downsample_hidden_size as i32;
        let d_model = ac.d_model as i32;
        let enc_heads = ac.encoder_attention_heads as u32;
        let enc_ffn = ac.encoder_ffn_dim as i32;
        let h1 = ((n_mels + 1) / 2) as i32; // 64
        let w1 = ((chunk_len + 1) / 2) as i32; // 50
        let h2 = ((h1 + 1) / 2) as i32; // 32
        let w2 = ((w1 + 1) / 2) as i32; // 25
        let h3 = ((h2 + 1) / 2) as i32; // 16
        let w3 = ((w2 + 1) / 2) as i32; // 13

        // Conv2d1: [B, 128, 100, 1] -> [B, 64, 50, 480] + GELU
        self.kernels.launch_im2col_3x3_s2(
            sc.mel_nhwc.device_ptr(),
            sc.im2col.device_ptr(),
            num_chunks as u32,
            n_mels as i32,
            chunk_len as i32,
            1,
            h1,
            w1,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm(
            sc.im2col.device_ptr(),
            &self.audio_tower.conv2d1,
            sc.conv_a.device_ptr(),
            (num_chunks as i32) * h1 * w1,
            true,
            &self.stream,
        )?;

        // Conv2d2: [B, 64, 50, 480] -> [B, 32, 25, 480] + GELU
        self.kernels.launch_im2col_3x3_s2(
            sc.conv_a.device_ptr(),
            sc.im2col.device_ptr(),
            num_chunks as u32,
            h1,
            w1,
            c_hid,
            h2,
            w2,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm(
            sc.im2col.device_ptr(),
            &self.audio_tower.conv2d2,
            sc.conv_b.device_ptr(),
            (num_chunks as i32) * h2 * w2,
            true,
            &self.stream,
        )?;

        // Conv2d3: [B, 32, 25, 480] -> [B, 16, 13, 480] + GELU
        self.kernels.launch_im2col_3x3_s2(
            sc.conv_b.device_ptr(),
            sc.im2col.device_ptr(),
            num_chunks as u32,
            h2,
            w2,
            c_hid,
            h3,
            w3,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm(
            sc.im2col.device_ptr(),
            &self.audio_tower.conv2d3,
            sc.conv_a.device_ptr(),
            (num_chunks as i32) * h3 * w3,
            true,
            &self.stream,
        )?;

        // Pack valid tokens [N_audio, 7680] -> conv_out -> [N_audio, 1024] + sinusoidal pos mod 13
        self.kernels.launch_conv3_pack_valid(
            sc.conv_a.device_ptr(),
            sc.conv_packed.device_ptr(),
            n_audio as u32,
            h3,
            w3,
            c_hid,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm(
            sc.conv_packed.device_ptr(),
            &self.audio_tower.conv_out,
            sc.enc_hidden.device_ptr(),
            n_audio as i32,
            false,
            &self.stream,
        )?;
        self.kernels.launch_add_sin_pos(
            sc.enc_hidden.device_ptr(),
            self.audio_tower.sin_pos_table.device_ptr(),
            n_audio as i32,
            d_model,
            w3,
            &self.stream,
        )?;

        // Windowed bidirectional attention size matching `get_audio_cu_seqlens`
        let max_chunk_mel = mel.valid_frames.min(chunk_len);
        let max_len_after_cnn = compute_audio_token_length(max_chunk_mel, ac.n_window);
        let window_ratio = (ac.n_window_infer / chunk_len).max(1);
        let window_aftercnn = (max_len_after_cnn * window_ratio).max(1) as i32;
        let inv_sqrt_enc_hd = 1.0f32 / 8.0f32; // head_dim = 64 -> 1/sqrt(64) = 0.125
        let ln_eps = 1e-5f32;

        // 24 Audio Encoder Layers
        for layer in &self.audio_tower.layers {
            self.kernels.launch_layernorm(
                sc.enc_hidden.device_ptr(),
                layer.self_attn_ln_w.device_ptr(),
                layer.self_attn_ln_b.device_ptr(),
                sc.enc_normed.device_ptr(),
                n_audio as u32,
                d_model,
                ln_eps,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                sc.enc_normed.device_ptr(),
                &layer.q_proj,
                sc.enc_q.device_ptr(),
                n_audio as i32,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                sc.enc_normed.device_ptr(),
                &layer.k_proj,
                sc.enc_k.device_ptr(),
                n_audio as i32,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                sc.enc_normed.device_ptr(),
                &layer.v_proj,
                sc.enc_v.device_ptr(),
                n_audio as i32,
                &self.stream,
            )?;
            self.kernels.launch_windowed_bidir_mha(
                sc.enc_q.device_ptr(),
                sc.enc_k.device_ptr(),
                sc.enc_v.device_ptr(),
                sc.enc_attn.device_ptr(),
                n_audio as i32,
                enc_heads,
                window_aftercnn,
                inv_sqrt_enc_hd,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                sc.enc_attn.device_ptr(),
                &layer.out_proj,
                sc.enc_proj.device_ptr(),
                n_audio as i32,
                &self.stream,
            )?;
            self.kernels.launch_residual_add(
                sc.enc_hidden.device_ptr(),
                sc.enc_proj.device_ptr(),
                sc.enc_hidden.device_ptr(),
                (n_audio as i32) * d_model,
                &self.stream,
            )?;

            self.kernels.launch_layernorm(
                sc.enc_hidden.device_ptr(),
                layer.final_ln_w.device_ptr(),
                layer.final_ln_b.device_ptr(),
                sc.enc_normed.device_ptr(),
                n_audio as u32,
                d_model,
                ln_eps,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                sc.enc_normed.device_ptr(),
                &layer.fc1,
                sc.enc_ffn.device_ptr(),
                n_audio as i32,
                &self.stream,
            )?;
            self.kernels.launch_gelu_inplace(
                sc.enc_ffn.device_ptr(),
                (n_audio as i32) * enc_ffn,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                sc.enc_ffn.device_ptr(),
                &layer.fc2,
                sc.enc_proj.device_ptr(),
                n_audio as i32,
                &self.stream,
            )?;
            self.kernels.launch_residual_add(
                sc.enc_hidden.device_ptr(),
                sc.enc_proj.device_ptr(),
                sc.enc_hidden.device_ptr(),
                (n_audio as i32) * d_model,
                &self.stream,
            )?;
        }

        // ln_post + multi_modal_projector (linear_1 + GELU -> linear_2)
        self.kernels.launch_layernorm(
            sc.enc_hidden.device_ptr(),
            self.audio_tower.ln_post_w.device_ptr(),
            self.audio_tower.ln_post_b.device_ptr(),
            sc.enc_normed.device_ptr(),
            n_audio as u32,
            d_model,
            ln_eps,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm(
            sc.enc_normed.device_ptr(),
            &self.projector.linear_1,
            sc.enc_proj.device_ptr(),
            n_audio as i32,
            true,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm(
            sc.enc_proj.device_ptr(),
            &self.projector.linear_2,
            sc.audio_embeds.device_ptr(),
            n_audio as i32,
            false,
            &self.stream,
        )?;

        // Sync before dropping host mel_nhwc_bf16 (and allows clean encoder timing)
        self.stream.synchronize()?;
        drop(mel_nhwc_bf16);
        Ok(n_audio)
    }

    /// Scatter projected audio embeddings into the tokenized prompt embeddings, run batched
    /// 28-layer Qwen3 LM prefill (**pre-RoPE QK-norm**), and return the first decoded token ID.
    fn prefill_lm_multimodal(
        &mut self,
        prompt_ids: &[u32],
        audio_start_pos: usize,
        n_audio: usize,
    ) -> Result<u32, Qwen3AsrError> {
        let tc = &self.config.text_config;
        let m = prompt_ids.len();
        self.prefill_scratch
            .ensure_capacity(&self.device, tc, m)?;

        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let n_heads = tc.num_attention_heads as u32;
        let n_kv_heads = tc.num_key_value_heads as u32;
        let hd = tc.head_dim as i32;
        let n_kv_groups = (tc.num_attention_heads / tc.num_key_value_heads) as i32;
        let max_len = self.kv_cache.max_cache_len as i32;
        let eps = tc.rms_norm_eps;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        let tok_host: Vec<i64> = prompt_ids.iter().map(|&t| t as i64).collect();
        let tok_bytes = unsafe {
            std::slice::from_raw_parts(tok_host.as_ptr() as *const u8, tok_host.len() * 8)
        };
        self.prefill_scratch
            .tok_ids
            .copy_from_host_async(tok_bytes, &self.stream)?;

        let pf = &self.prefill_scratch;
        let m_i32 = m as i32;
        let m_u32 = m as u32;

        // 1. Batched text embedding lookup + overwrite `<|audio_pad|>` span with audio_embeds
        self.kernels.launch_embed_lookup_batch(
            pf.tok_ids.device_ptr(),
            self.embed_tokens.device_ptr(),
            pf.hidden.device_ptr(),
            m_u32,
            h as i32,
            &self.stream,
        )?;
        self.kernels.launch_scatter_audio(
            self.audio_scratch.audio_embeds.device_ptr(),
            pf.hidden.device_ptr(),
            audio_start_pos as i32,
            n_audio as i32,
            h as i32,
            &self.stream,
        )?;

        // 2. 28 Qwen3 LM Decoder Layers (PRE-RoPE QK-norm + GQA + SwiGLU)
        for (layer_idx, layer) in self.lm_layers.iter().enumerate() {
            self.kernels.launch_rmsnorm(
                pf.hidden.device_ptr(),
                layer.input_layernorm.device_ptr(),
                pf.normed.device_ptr(),
                m_i32,
                h as i32,
                eps,
                &self.stream,
            )?;

            self.kernels.launch_w8_gemm(
                pf.normed.device_ptr(),
                &layer.q_proj,
                pf.q.device_ptr(),
                m_i32,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                pf.normed.device_ptr(),
                &layer.k_proj,
                pf.k.device_ptr(),
                m_i32,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                pf.normed.device_ptr(),
                &layer.v_proj,
                pf.v.device_ptr(),
                m_i32,
                &self.stream,
            )?;

            // Qwen3Attention exact order: QK-Norm FIRST, THEN RoPE!
            self.kernels.launch_rmsnorm(
                pf.q.device_ptr(),
                layer.q_norm.device_ptr(),
                pf.q.device_ptr(),
                (m * n_heads as usize) as i32,
                hd,
                eps,
                &self.stream,
            )?;
            self.kernels.launch_rmsnorm(
                pf.k.device_ptr(),
                layer.k_norm.device_ptr(),
                pf.k.device_ptr(),
                (m * n_kv_heads as usize) as i32,
                hd,
                eps,
                &self.stream,
            )?;
            self.kernels.launch_rope_batch_inplace(
                pf.q.device_ptr(),
                self.rope_cos.device_ptr(),
                self.rope_sin.device_ptr(),
                0,
                m_u32,
                n_heads,
                hd,
                &self.stream,
            )?;
            self.kernels.launch_rope_batch_inplace(
                pf.k.device_ptr(),
                self.rope_cos.device_ptr(),
                self.rope_sin.device_ptr(),
                0,
                m_u32,
                n_kv_heads,
                hd,
                &self.stream,
            )?;

            let (ref k_cache, ref v_cache) = self.kv_cache.layers[layer_idx];
            self.kernels.launch_kv_write_batch(
                pf.k.device_ptr(),
                pf.v.device_ptr(),
                k_cache.device_ptr(),
                v_cache.device_ptr(),
                0,
                m_u32,
                n_kv_heads,
                max_len,
                hd,
                &self.stream,
            )?;
            self.kernels.launch_causal_prefill_gqa(
                pf.q.device_ptr(),
                k_cache.device_ptr(),
                v_cache.device_ptr(),
                pf.attn_out.device_ptr(),
                0,
                m_u32,
                n_heads,
                n_kv_groups,
                max_len,
                hd as u32,
                inv_sqrt_d,
                &self.stream,
            )?;

            self.kernels.launch_w8_gemm(
                pf.attn_out.device_ptr(),
                &layer.o_proj,
                pf.proj_out.device_ptr(),
                m_i32,
                &self.stream,
            )?;
            self.kernels.launch_residual_add(
                pf.hidden.device_ptr(),
                pf.proj_out.device_ptr(),
                pf.hidden.device_ptr(),
                (m * h) as i32,
                &self.stream,
            )?;

            self.kernels.launch_rmsnorm(
                pf.hidden.device_ptr(),
                layer.post_attention_layernorm.device_ptr(),
                pf.normed.device_ptr(),
                m_i32,
                h as i32,
                eps,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                pf.normed.device_ptr(),
                &layer.gate_proj,
                pf.gate.device_ptr(),
                m_i32,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                pf.normed.device_ptr(),
                &layer.up_proj,
                pf.up.device_ptr(),
                m_i32,
                &self.stream,
            )?;
            self.kernels.launch_silu_mul(
                pf.gate.device_ptr(),
                pf.up.device_ptr(),
                pf.gate.device_ptr(),
                (m * inter) as i32,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(
                pf.gate.device_ptr(),
                &layer.down_proj,
                pf.proj_out.device_ptr(),
                m_i32,
                &self.stream,
            )?;
            self.kernels.launch_residual_add(
                pf.hidden.device_ptr(),
                pf.proj_out.device_ptr(),
                pf.hidden.device_ptr(),
                (m * h) as i32,
                &self.stream,
            )?;
        }

        // 3. Final RMSNorm on last prompt row + fused lm_head argmax
        let last_hidden_ptr = pf.hidden.device_ptr() + ((m - 1) * h * 2) as u64;
        self.kernels.launch_rmsnorm(
            last_hidden_ptr,
            self.lm_final_norm.device_ptr(),
            self.decode_scratch.normed.device_ptr(),
            1,
            h as i32,
            eps,
            &self.stream,
        )?;
        self.kernels.launch_lmhead_argmax(
            self.decode_scratch.normed.device_ptr(),
            &self.lm_head,
            self.decode_scratch.lm_blk_vals.device_ptr(),
            self.decode_scratch.lm_blk_idxs.device_ptr(),
            self.decode_scratch.dec_next.device_ptr(),
            &self.stream,
        )?;

        let mut first_buf = [0u8; 8];
        self.decode_scratch
            .dec_next
            .copy_to_host_async(&mut first_buf, &self.stream)?;
        self.stream.synchronize()?;
        drop(tok_host);
        Ok(i64::from_le_bytes(first_buf) as u32)
    }

    /// Transcribe a mono 16 kHz `f32` audio waveform directly on GPU with full phase timing.
    pub fn transcribe_detailed(
        &mut self,
        audio_16k: &[f32],
        lang_hint: Option<&str>,
        max_new_tokens: usize,
    ) -> Result<Qwen3AsrOutput, Qwen3AsrError> {
        self.device.bind_to_thread()?;
        if self.step4_graph.is_none() {
            self.capture_step4_graph()?;
        }

        let t_total = Instant::now();

        // 1. Audio preprocessing (auto-gain + 80 ms zero-pad on both edges) + 128-bin log-Mel
        let t_mel = Instant::now();
        let pre = preprocess_qwen3_asr_audio(audio_16k);
        let mel = self.mel_extractor.extract(&pre, true);
        let mel_ms = t_mel.elapsed().as_secs_f64() * 1000.0;

        // 2. GPU Audio Tower + Multimodal Projector
        let t_gpu = Instant::now();
        let t_enc = Instant::now();
        let n_audio = self.run_audio_encoder_and_projector(&mel)?;
        let encoder_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        // 3. Tokenize prompt with `n_audio` `<|audio_pad|>` slots
        let forced = lang_hint
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
        let prompt = format_qwen3_asr_prompt("", n_audio, forced);
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Qwen3AsrError::Tokenizer(e.to_string()))?;
        let prompt_ids = enc.get_ids();

        let audio_tok_id = self.config.audio_token_id;
        let audio_start_pos = prompt_ids
            .iter()
            .position(|&id| id == audio_tok_id)
            .ok_or_else(|| {
                Qwen3AsrError::Tokenizer(format!(
                    "tokenized prompt missing audio_token_id ({audio_tok_id})"
                ))
            })?;
        let audio_tok_count = prompt_ids
            .iter()
            .filter(|&&id| id == audio_tok_id)
            .count();
        if audio_tok_count != n_audio {
            return Err(Qwen3AsrError::Tokenizer(format!(
                "prompt audio_pad count ({audio_tok_count}) != n_audio ({n_audio})"
            )));
        }
        if prompt_ids.len() + max_new_tokens + 4 > self.kv_cache.max_cache_len {
            return Err(Qwen3AsrError::InvalidConfig(format!(
                "prompt ({}) + max_new_tokens ({max_new_tokens}) + 4 exceeds max_cache_len ({})",
                prompt_ids.len(),
                self.kv_cache.max_cache_len
            )));
        }

        // 4. Batched Multimodal Qwen3 LM Prefill
        let t_pf = Instant::now();
        let first_tok = self.prefill_lm_multimodal(prompt_ids, audio_start_pos, n_audio)?;
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let is_eos = |tok: u32| -> bool {
            tok == QWEN3_EOS_ID_0
                || tok == QWEN3_EOS_ID_1
                || self.config.eos_token_id.contains(&tok)
        };

        // 5. 4-token unrolled `step4_graph` autoregressive decode
        let t_dec = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens > 0 && !is_eos(first_tok) {
            generated.push(first_tok);
            if generated.len() < max_new_tokens {
                let seed_tok = first_tok as i64;
                let seed_pos = prompt_ids.len() as i64;
                let i64_bytes = |v: &i64| -> &[u8] {
                    unsafe { std::slice::from_raw_parts(v as *const i64 as *const u8, 8) }
                };
                self.decode_scratch
                    .dec_tok
                    .copy_from_host_async(i64_bytes(&seed_tok), &self.stream)?;
                self.decode_scratch
                    .dec_pos
                    .copy_from_host_async(i64_bytes(&seed_pos), &self.stream)?;

                let mut burst_bytes = [0u8; 32];
                while generated.len() < max_new_tokens {
                    let Some(ref exec) = self.step4_graph else {
                        break;
                    };
                    exec.launch(&self.stream)?;
                    self.decode_scratch
                        .unroll_out
                        .copy_to_host_async(&mut burst_bytes, &self.stream)?;
                    self.stream.synchronize()?;

                    let mut hit_eos = false;
                    for slot in 0..4 {
                        let off = slot * 8;
                        let tok = i64::from_le_bytes(
                            burst_bytes[off..off + 8].try_into().unwrap(),
                        ) as u32;
                        if is_eos(tok) {
                            hit_eos = true;
                            break;
                        }
                        generated.push(tok);
                        if generated.len() >= max_new_tokens {
                            break;
                        }
                    }
                    if hit_eos {
                        break;
                    }
                }
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        let raw = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| Qwen3AsrError::Tokenizer(e.to_string()))?;
        let parsed = parse_qwen3_asr_output(&raw, forced);
        let language = parsed
            .language
            .unwrap_or_else(|| "Unknown".to_string());

        Ok(Qwen3AsrOutput {
            language,
            text: parsed.text,
            mel_ms,
            encoder_ms,
            prefill_ms,
            decode_ms,
            gpu_ms,
            total_ms,
            audio_tokens: n_audio,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
        })
    }

    /// Transcribe a mono 16 kHz `f32` waveform directly on GPU, returning `(language, text, elapsed_ms)`
    /// matching Voice's production `worker.py._transcribe` contract (`max_new_tokens = 112`).
    pub fn transcribe(
        &mut self,
        audio_16k: &[f32],
        lang_hint: Option<&str>,
    ) -> Result<(String, String, f64), Qwen3AsrError> {
        let out = self.transcribe_detailed(audio_16k, lang_hint, 112)?;
        Ok((out.language, out.text, out.total_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::find_hf_cached_file;
    use std::path::PathBuf;

    fn locate_sample_wav() -> Option<PathBuf> {
        // Resolve relative to `crates/voice_ai` -> repo root `before-after-samples/`
        let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let samples_dir = crate_dir.parent()?.parent()?.join("before-after-samples");
        let preferred = samples_dir.join("6 DeepFilterNet demo clip - B after Voice.wav");
        if preferred.is_file() {
            return Some(preferred);
        }
        let mut wavs: Vec<PathBuf> = fs::read_dir(&samples_dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
            .collect();
        wavs.sort();
        wavs.into_iter().next()
    }

    #[test]
    fn parses_real_qwen3_asr_1_7b_config_and_verifies_all_707_tensors() {
        let Some(cfg_path) =
            find_hf_cached_file("models--Qwen--Qwen3-ASR-1.7B-hf", "config.json")
        else {
            eprintln!("Skipping Qwen3-ASR-1.7B-hf test: config.json not in HF cache");
            return;
        };
        let Some(st_path) =
            find_hf_cached_file("models--Qwen--Qwen3-ASR-1.7B-hf", "model.safetensors")
        else {
            return;
        };

        let cfg = Qwen3AsrConfig::from_file(&cfg_path).expect("parse Qwen3-ASR-1.7B config.json");
        assert_eq!(cfg.model_type, "qwen3_asr");
        assert_eq!(cfg.audio_config.num_mel_bins, 128);
        assert_eq!(cfg.audio_config.encoder_layers, 24);
        assert_eq!(cfg.audio_config.d_model, 1024);
        assert_eq!(cfg.audio_config.output_dim, 2048);
        assert_eq!(cfg.text_config.num_hidden_layers, 28);
        assert_eq!(cfg.text_config.hidden_size, 2048);
        assert_eq!(cfg.text_config.num_attention_heads, 16);
        assert_eq!(cfg.text_config.num_key_value_heads, 8);
        assert_eq!(cfg.text_config.vocab_size, 151936);
        assert_eq!(cfg.audio_token_id, 151676);
        assert_eq!(cfg.expected_tensor_count(), 707);

        let hdr = SafeTensorsHeader::read_header_only(&st_path).expect("read Qwen3-ASR header");
        let report = verify_qwen3_asr_safetensors(&cfg, &hdr).expect("verify all 707 tensors");
        assert_eq!(report.total_tensors, 707);
        assert_eq!(report.audio_tower_tensors, 393);
        assert_eq!(report.projector_tensors, 4);
        assert_eq!(report.language_model_tensors, 310);
        assert!(report.total_parameters > 1_600_000_000);
    }

    #[test]
    fn qwen3_asr_prompt_formatting_and_audio_token_lengths() {
        assert_eq!(compute_audio_token_length(100, 50), 13);
        assert_eq!(compute_audio_token_length(200, 50), 26);
        assert_eq!(compute_audio_token_length(50, 50), 7);
        assert_eq!(compute_audio_token_length(150, 50), 20);

        let auto_prompt = format_qwen3_asr_prompt("", 1, None);
        assert_eq!(
            auto_prompt,
            "<|im_start|>system\n<|im_end|>\n\
             <|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n\
             <|im_start|>assistant\n"
        );

        let forced_prompt = format_qwen3_asr_prompt("Voice CleanMic", 3, Some("ja"));
        assert_eq!(
            forced_prompt,
            "<|im_start|>system\nVoice CleanMic<|im_end|>\n\
             <|im_start|>user\n<|audio_start|><|audio_pad|><|audio_pad|><|audio_pad|><|audio_end|><|im_end|>\n\
             <|im_start|>assistant\nlanguage Japanese<asr_text>"
        );

        let parsed = parse_qwen3_asr_output("language Thai<asr_text>สวัสดีครับ", None);
        assert_eq!(parsed.language.as_deref(), Some("Thai"));
        assert_eq!(parsed.text, "สวัสดีครับ");
    }

    #[test]
    fn extracts_128_bin_log_mel_from_real_wav_and_sine_wave() {
        let mel = Qwen3MelExtractor::default();

        // 1. Pure 440 Hz tone at 16 kHz (0.5 s = 8000 samples -> 50 valid frames -> padded to 100)
        let tone: Vec<f32> = (0..8000)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
            .collect();
        let spec_tone = mel.extract(&tone, true);
        assert_eq!(spec_tone.num_mels, 128);
        assert_eq!(spec_tone.valid_frames, 50);
        assert_eq!(spec_tone.num_frames, 100);
        assert_eq!(spec_tone.attention_mask.iter().filter(|&&m| m == 1).count(), 50);
        assert!(spec_tone.data.iter().all(|v| v.is_finite()));
        // 440 Hz falls in lower mel bins (~mel 10..20) and should strongly exceed high-freq bin 120
        let low_band: f32 = (8..22).map(|m| spec_tone.get(m, 25)).fold(f32::NEG_INFINITY, f32::max);
        let high_band = spec_tone.get(120, 25);
        assert!(
            low_band > high_band + 0.5,
            "440 Hz tone energy ({low_band:.3}) should clearly exceed high-bin ({high_band:.3})"
        );

        // 2. Real WAV file from repository `before-after-samples/`
        let Some(wav_path) = locate_sample_wav() else {
            eprintln!("Skipping real WAV mel test: no WAV in before-after-samples/");
            return;
        };
        let (pcm_16k, orig_sr) =
            read_wav_mono_resampled(&wav_path, 16_000).expect("decode real WAV to 16k mono");
        assert!(orig_sr >= 8_000 && !pcm_16k.is_empty());
        // Extract first 2.0 seconds (32,000 samples -> 200 valid frames)
        let clip_len = pcm_16k.len().min(32_000);
        let spec = mel.extract(&pcm_16k[..clip_len], true);
        assert_eq!(spec.num_mels, 128);
        assert_eq!(spec.num_frames % 100, 0);
        assert_eq!(spec.valid_frames, clip_len.max(QWEN3_ASR_MIN_SAMPLES) / QWEN3_ASR_HOP_LENGTH);
        assert!(spec.data.iter().all(|v| v.is_finite()));
        let min_v = spec.data.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = spec.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_v > min_v + 0.5,
            "real WAV mel spectrogram must have non-trivial dynamic range (min={min_v:.3}, max={max_v:.3})"
        );
    }

    fn is_non_spaced_script(s: &str) -> bool {
        s.chars().any(|c| {
            let o = c as u32;
            (0x3040..=0x30FF).contains(&o)
                || (0x3400..=0x9FFF).contains(&o)
                || (0x0E00..=0x0E7F).contains(&o)
        })
    }

    fn levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        let mut curr = vec![0usize; b.len() + 1];
        for (i, ca) in a.iter().enumerate() {
            curr[0] = i + 1;
            for (j, cb) in b.iter().enumerate() {
                let cost = usize::from(ca != cb);
                curr[j + 1] = (prev[j + 1] + 1)
                    .min(curr[j] + 1)
                    .min(prev[j] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        prev[b.len()]
    }

    fn transcript_accuracy_pct(reference: &str, hypothesis: &str) -> f64 {
        if is_non_spaced_script(reference) {
            let norm = |s: &str| -> Vec<char> {
                s.chars()
                    .filter(|c| c.is_alphanumeric())
                    .flat_map(|c| c.to_lowercase())
                    .collect()
            };
            let r = norm(reference);
            let h = norm(hypothesis);
            if r.is_empty() {
                return 100.0;
            }
            let d = levenshtein(&r, &h);
            ((1.0 - (d as f64) / (r.len() as f64)).max(0.0)) * 100.0
        } else {
            let norm = |s: &str| -> Vec<String> {
                s.to_lowercase()
                    .chars()
                    .map(|c| if c.is_alphanumeric() || c.is_whitespace() { c } else { ' ' })
                    .collect::<String>()
                    .split_whitespace()
                    .map(String::from)
                    .collect()
            };
            let r = norm(reference);
            let h = norm(hypothesis);
            if r.is_empty() {
                return 100.0;
            }
            let d = levenshtein(&r, &h);
            ((1.0 - (d as f64) / (r.len() as f64)).max(0.0)) * 100.0
        }
    }

    fn discover_bench_scratch_dir() -> Option<PathBuf> {
        let override_dir = std::env::var_os("VOICE_ASR_BENCH_DIR")?;
        let p = PathBuf::from(override_dir);
        p.is_dir().then_some(p)
    }

    #[test]
    #[ignore = "GPU E2E Qwen3-ASR-1.7B 6-song + 12-accent benchmark: run only with GPU token"]
    fn gpu_e2e_qwen3_asr_songs_and_accents_bench() {
        use crate::cuda_driver::CudaDriver;
        use std::collections::BTreeMap;

        #[derive(Deserialize)]
        struct AccentMetaEntry {
            text: String,
        }

        let cfg_path = find_hf_cached_file("models--Qwen--Qwen3-ASR-1.7B-hf", "config.json")
            .expect("Qwen3-ASR-1.7B-hf not cached in HF hub");
        let snap_dir = cfg_path.parent().unwrap();
        let driver = CudaDriver::load_and_init().expect("load nvcuda.dll");
        let device = CudaDevice::new(driver, 0).expect("retain CUDA primary context");
        let props = device.properties().clone();
        let (free_before, total_vram) = device.mem_info().expect("cuMemGetInfo_v2 before load");

        let t_load = Instant::now();
        let mut engine =
            Qwen3AsrGpuEngine::load_from_snapshot_dir_ptx(Arc::clone(&device), snap_dir, 1024)
                .expect("load pure-Rust Qwen3-ASR-1.7B GPU engine");
        let load_s = t_load.elapsed().as_secs_f64();
        let (free_after, _) = device.mem_info().expect("cuMemGetInfo_v2 after load");
        let vram_used_mb = free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
        let total_vram_mb = total_vram as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[Pure-Rust Qwen3-ASR-1.7B GPU] Device: {} ({}, {}), loaded in {:.2}s, VRAM delta: {:.1} MB / {:.0} MB total",
            props.name,
            engine.kernels.arch_target,
            if engine.kernels.is_cubin { "native SASS CUBIN" } else { "PTX JIT" },
            load_s,
            vram_used_mb,
            total_vram_mb
        );

        let bench_root =
            discover_bench_scratch_dir().expect("benchmark scratch dir with songs + accents not found");

        let songs: &[(&str, &str, &str)] = &[
            (
                "song1_en_ballad_+3dB",
                "proc_loopback_test/captured_dfn16/song1_en_ballad_plus3db.wav",
                "Under neon city lights we chase the midnight rain, dancing through the shadows till the morning comes again.",
            ),
            (
                "song2_en_chorus_0dB",
                "proc_loopback_test/captured_dfn16/song2_en_chorus_0db.wav",
                "Turn the radio up until the whole room shakes, we are burning like a firework that never breaks.",
            ),
            (
                "song3_jp_jpop_+2dB",
                "proc_loopback_test/captured_dfn16/song3_jp_jpop_plus2db.wav",
                "夜空の星を見上げて、君の名前を呼んでいる、どんなに遠く離れても、この声はきっと届くから。",
            ),
            (
                "song4_es_en_latin_+2dB",
                "proc_loopback_test/captured_dfn16/song4_es_en_latin_plus2db.wav",
                "Baila conmigo bajo la luna llena tonight, every heartbeat feels so bright, no quiero que termine esta noche.",
            ),
            (
                "rock_snr_-3dB",
                "proc_loopback_test/stress_dfn16/rock_snr_-3db.wav",
                "Running through the thunder while the bass drops loud, chasing every dream above the electric crowd.",
            ),
            (
                "rock_snr_-6dB",
                "proc_loopback_test/stress_dfn16/rock_snr_-6db.wav",
                "Running through the thunder while the bass drops loud, chasing every dream above the electric crowd.",
            ),
        ];

        // Warmup on song1 (untimed)
        let (warm_wav, _) =
            read_wav_mono_resampled(bench_root.join(songs[0].1), 16_000).expect("read warmup wav");
        let _ = engine.transcribe(&warm_wav, None).expect("warmup transcribe");

        // 1. Live-Captured 6 Songs Benchmark
        eprintln!("\n=== Pure-Rust Qwen3-ASR-1.7B: 6 Live-Captured Songs (incl. -3/-6 dB Rock) ===");
        let mut song_accs = Vec::with_capacity(songs.len());
        let mut all_gpu_ms = Vec::with_capacity(18);
        let mut all_total_ms = Vec::with_capacity(18);
        for &(tag, rel_path, reference) in songs {
            let (wav, _) =
                read_wav_mono_resampled(bench_root.join(rel_path), 16_000).expect("read song wav");
            let out = engine
                .transcribe_detailed(&wav, None, 112)
                .unwrap_or_else(|e| panic!("transcribe {tag} failed: {e}"));
            let acc = transcript_accuracy_pct(reference, &out.text);
            song_accs.push(acc);
            all_gpu_ms.push(out.gpu_ms);
            all_total_ms.push(out.total_ms);
            eprintln!(
                "  [{tag:22}] acc={acc:5.1}% | lang={:10} | gpu={:5.1}ms (enc={:5.1}, pf={:5.1}, dec={:5.1}) mel={:4.1}ms tot={:5.1}ms | tok={}/{} | {:?}",
                out.language,
                out.gpu_ms,
                out.encoder_ms,
                out.prefill_ms,
                out.decode_ms,
                out.mel_ms,
                out.total_ms,
                out.audio_tokens,
                out.generated_tokens,
                out.text
            );
        }

        // 2. 12 Heavy Accents Benchmark
        eprintln!("\n=== Pure-Rust Qwen3-ASR-1.7B: 12 Heavy Accents & Multilingual Clips ===");
        let meta_txt = fs::read_to_string(bench_root.join("accent_clips/meta.json"))
            .expect("read accent_clips/meta.json");
        let meta: BTreeMap<String, AccentMetaEntry> =
            serde_json::from_str(&meta_txt).expect("parse accent_clips/meta.json");
        let mut accent_accs = Vec::with_capacity(meta.len());
        for (name, entry) in &meta {
            let wav_path = bench_root.join("accent_clips").join(format!("{name}.wav"));
            let (wav, _) = read_wav_mono_resampled(&wav_path, 16_000)
                .unwrap_or_else(|e| panic!("read {wav_path:?}: {e}"));
            let out = engine
                .transcribe_detailed(&wav, None, 112)
                .unwrap_or_else(|e| panic!("transcribe {name} failed: {e}"));
            let acc = transcript_accuracy_pct(&entry.text, &out.text);
            accent_accs.push(acc);
            all_gpu_ms.push(out.gpu_ms);
            all_total_ms.push(out.total_ms);
            eprintln!(
                "  [{name:22}] acc={acc:5.1}% | lang={:10} | gpu={:5.1}ms (enc={:5.1}, pf={:5.1}, dec={:5.1}) mel={:4.1}ms tot={:5.1}ms | tok={}/{} | {:?}",
                out.language,
                out.gpu_ms,
                out.encoder_ms,
                out.prefill_ms,
                out.decode_ms,
                out.mel_ms,
                out.total_ms,
                out.audio_tokens,
                out.generated_tokens,
                out.text
            );
        }

        let song_avg = song_accs.iter().sum::<f64>() / song_accs.len() as f64;
        let accent_avg = accent_accs.iter().sum::<f64>() / accent_accs.len() as f64;
        all_gpu_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        all_total_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50_gpu = all_gpu_ms[all_gpu_ms.len() / 2];
        let p50_total = all_total_ms[all_total_ms.len() / 2];

        let (free_peak, _) = device.mem_info().expect("cuMemGetInfo_v2 post-bench");
        let vram_peak_mb = free_before.saturating_sub(free_peak) as f64 / (1024.0 * 1024.0);

        eprintln!(
            "\n[Pure-Rust Qwen3-ASR-1.7B GPU Summary] 6-song avg={song_avg:.2}% | 12-accent avg={accent_avg:.2}% | p50_gpu={p50_gpu:.1} ms | p50_total={p50_total:.1} ms | VRAM={vram_used_mb:.1} MB (post-bench {vram_peak_mb:.1} MB)"
        );
        assert!(
            song_avg >= 95.0,
            "6-song accuracy {song_avg:.2}% below threshold"
        );
        assert!(
            accent_avg >= 95.0,
            "12-accent accuracy {accent_avg:.2}% below threshold"
        );
    }
}
