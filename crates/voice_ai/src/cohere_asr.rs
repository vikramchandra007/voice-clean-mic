//! Pure-Rust `CohereLabs/cohere-transcribe-2.0` (2B) and `cohere-transcribe-2.0-nano` (450M)
//! end-to-end GPU speech recognition runtime (zero Python / zero PyTorch / zero cuBLAS).
//!
//! Provides:
//! - [`CohereAsr2Config`]: Exact `config.json` parser & validator for both 2B (48-layer
//!   FastConformer `H=1280` + 8-layer GQA decoder `H=1024`) and Nano (24-layer FastConformer
//!   `H=768` + 4-layer GQA decoder `H=1024`).
//! - [`CohereMelExtractor`]: Exact 128-bin Slaney log-Mel extractor matching
//!   `CohereAsrFeatureExtractor` (`16 kHz`, `preemphasis=0.97`, symmetric Hann `win=400`,
//!   radix-2 `n_fft=512`, `hop=160`, `pad_mode="constant"`, `ln(mel + 2^-24)`, per-feature
//!   unbiased standardization across valid frames).
//! - [`verify_cohere_asr_safetensors`]: Exhaustive safetensors key/dtype/shape verifier for
//!   ALL `1,827` tensors in `cohere-transcribe-2.0` and ALL `939` tensors in `cohere-transcribe-2.0-nano`.
//! - [`CohereTranscriptMode`] & [`build_cohere_prompt_tokens`]: Clean/Verbatim + 14-language /
//!   `<|unklang|>` prompt token builder matching `CohereAsrV2Processor`.
//! - [`CohereAsr2GpuEngine`]: Complete pure-Rust GPU FastConformer encoder (BF16 Conv2d
//!   subsampler + W8A16 Macaron SwiGLU + pre-RoPE QK-norm bidirectional MHA + BN-folded
//!   depthwise Conv1d k=9) + BF16 `encoder_bridge` + precomputed cross-attention KV cache +
//!   GQA Transformer decoder (`W8A16` + fused `SwiGLU` + `W8` fused `lm_head` 2-stage GPU
//!   argmax + 4-token unrolled `step4_graph`).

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
    f32_slice_as_bytes, pack_bf16_batch_parallel, pack_bf16_to_w8a16,
    transpose_conv2d_3x3_oihw_to_ohwi_bf16, Bf16LinearGpu, CoreKernels, PackedQuantLinear,
    QuantLinearGpu, QuantPackJob, W8LinearGpu,
};
use crate::safetensors::{
    bf16_to_f32, f32_to_bf16, DType, SafeTensorsError, SafeTensorsFile, SafeTensorsHeader,
};

// ---------------------------------------------------------------------------
// Constants & Language / Transcript Mode Contract

pub const COHERE_SAMPLE_RATE: usize = 16_000;
pub const COHERE_N_FFT: usize = 512;
pub const COHERE_WIN_LENGTH: usize = 400;
pub const COHERE_HOP_LENGTH: usize = 160;
pub const COHERE_NUM_MELS: usize = 128;
pub const COHERE_PREEMPHASIS: f32 = 0.97;
pub const COHERE_LOG_ZERO_GUARD: f32 = 5.960_464_5e-8; // 2^-24
pub const COHERE_NORM_EPS: f32 = 1e-5;

/// All 14 ISO-639-1 languages natively supported by Cohere Transcribe 2.0 & Nano.
pub const COHERE_SUPPORTED_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Native Cohere Transcribe 2.0 transcript formatting style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CohereTranscriptMode {
    /// Removes fillers/disfluencies (`<|clean|>`).
    Clean,
    /// Preserves fillers/disfluencies (`<|verbatim|>`).
    Verbatim,
}

impl Default for CohereTranscriptMode {
    fn default() -> Self {
        Self::Clean
    }
}

impl CohereTranscriptMode {
    pub fn from_str_lossy(s: &str) -> Self {
        if s.trim().eq_ignore_ascii_case("verbatim") {
            Self::Verbatim
        } else {
            Self::Clean
        }
    }

    pub fn token_str(self) -> &'static str {
        match self {
            Self::Clean => "<|clean|>",
            Self::Verbatim => "<|verbatim|>",
        }
    }
}

/// Map a Voice language display name or ISO-639-1 code to one of Cohere's 14 ISO codes
/// (or `None` for `"Auto"` / unsupported languages, which maps to `<|unklang|>`).
pub fn normalize_cohere_language(lang: Option<&str>) -> Option<&'static str> {
    let raw = lang?.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        return None;
    }
    match raw.to_ascii_lowercase().as_str() {
        "ar" | "arabic" => Some("ar"),
        "de" | "german" => Some("de"),
        "el" | "greek" => Some("el"),
        "en" | "english" => Some("en"),
        "es" | "spanish" => Some("es"),
        "fr" | "french" => Some("fr"),
        "it" | "italian" => Some("it"),
        "ja" | "japanese" => Some("ja"),
        "ko" | "korean" => Some("ko"),
        "nl" | "dutch" => Some("nl"),
        "pl" | "polish" => Some("pl"),
        "pt" | "portuguese" => Some("pt"),
        "vi" | "vietnamese" => Some("vi"),
        "zh" | "chinese" | "mandarin" => Some("zh"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Errors

#[derive(Debug)]
pub enum CohereAsrError {
    Io(std::io::Error),
    Json(serde_json::Error),
    SafeTensors(SafeTensorsError),
    Cuda(CudaError),
    Tokenizer(String),
    InvalidConfig(String),
    TensorMismatch(String),
}

impl fmt::Display for CohereAsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON parse error: {e}"),
            Self::SafeTensors(e) => write!(f, "safetensors error: {e}"),
            Self::Cuda(e) => write!(f, "CUDA error: {e}"),
            Self::Tokenizer(msg) => write!(f, "tokenizer error: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid Cohere-ASR-2.0 config: {msg}"),
            Self::TensorMismatch(msg) => write!(f, "Cohere-ASR-2.0 checkpoint verification failed: {msg}"),
        }
    }
}

impl std::error::Error for CohereAsrError {}

impl From<std::io::Error> for CohereAsrError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for CohereAsrError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl From<SafeTensorsError> for CohereAsrError {
    fn from(e: SafeTensorsError) -> Self {
        Self::SafeTensors(e)
    }
}

impl From<CudaError> for CohereAsrError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

// ---------------------------------------------------------------------------
// Config Parser (`config.json` for 2B and Nano)

#[derive(Debug, Clone, Deserialize)]
pub struct CohereRopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: String,
}

fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_rms_eps() -> f32 {
    2.44140625e-10
}
fn default_ffn_scale() -> f32 {
    0.5
}
fn default_subsampling_factor() -> usize {
    8
}
fn default_subsampling_channels() -> usize {
    256
}
fn default_conv_k() -> usize {
    9
}
fn default_num_mels() -> usize {
    128
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereAsr2EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: Option<CohereRopeParameters>,
    #[serde(default = "default_conv_k")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default = "default_subsampling_channels")]
    pub subsampling_conv_channels: usize,
    #[serde(default = "default_num_mels")]
    pub num_mel_bins: usize,
    #[serde(default = "default_ffn_scale")]
    pub feed_forward_residual_scale: f32,
}

impl CohereAsr2EncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(10_000.0)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereAsr2DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_parameters: Option<CohereRopeParameters>,
    #[serde(default)]
    pub max_position_embeddings: usize,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub encoder_hidden_size: usize,
}

impl CohereAsr2DecoderConfig {
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn num_kv_groups(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads.max(1)
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(10_000.0)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereAlignmentHeadConfig {
    pub word_timestamp_layer: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub kernel_size: usize,
    #[serde(default)]
    pub word_boundary_dilations: Vec<usize>,
}

/// Deserialized `config.json` for `CohereLabs/cohere-transcribe-2.0` (2B) & `cohere-transcribe-2.0-nano`.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereAsr2Config {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub encoder_config: CohereAsr2EncoderConfig,
    pub decoder_config: CohereAsr2DecoderConfig,
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub decoder_start_token_id: u32,
    #[serde(default)]
    pub alignment_head_config: Option<CohereAlignmentHeadConfig>,
}

impl CohereAsr2Config {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, CohereAsrError> {
        let txt = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&txt)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), CohereAsrError> {
        let ec = &self.encoder_config;
        let dc = &self.decoder_config;
        if ec.hidden_size == 0 || ec.num_hidden_layers == 0 || ec.num_attention_heads == 0 {
            return Err(CohereAsrError::InvalidConfig("zero encoder dims".into()));
        }
        if ec.hidden_size % ec.num_attention_heads != 0 {
            return Err(CohereAsrError::InvalidConfig(
                "encoder hidden_size not divisible by num_attention_heads".into(),
            ));
        }
        if ec.head_dim() > 256 || ec.head_dim() % 2 != 0 {
            return Err(CohereAsrError::InvalidConfig(format!(
                "unsupported encoder head_dim {}",
                ec.head_dim()
            )));
        }
        if dc.num_hidden_layers == 0
            || dc.num_key_value_heads == 0
            || dc.num_attention_heads % dc.num_key_value_heads != 0
        {
            return Err(CohereAsrError::InvalidConfig("invalid decoder GQA dims".into()));
        }
        if dc.encoder_hidden_size != ec.hidden_size {
            return Err(CohereAsrError::InvalidConfig(format!(
                "decoder encoder_hidden_size ({}) != encoder hidden_size ({})",
                dc.encoder_hidden_size, ec.hidden_size
            )));
        }
        Ok(())
    }

    /// Exact post-subsampler frame count after three stride-2 Conv2d layers (`k=3, s=2, p=1`).
    pub fn subsampled_length(&self, mel_frames: usize) -> usize {
        let mut len = mel_frames;
        let layers = (self.encoder_config.subsampling_factor as f64).log2().round() as usize;
        for _ in 0..layers {
            if len == 0 {
                return 0;
            }
            len = (len - 1) / 2 + 1;
        }
        len
    }

    /// Expected total tensor count in `model.safetensors` (`1827` for 2B, `939` for Nano).
    pub fn expected_tensor_count(&self) -> usize {
        let aux_blocks = self
            .alignment_head_config
            .as_ref()
            .map(|a| a.word_boundary_dilations.len())
            .unwrap_or(4);
        let aux_tensors = if self.alignment_head_config.is_some() {
            9 + aux_blocks * 6
        } else {
            0
        };
        let non_layer = 2 + 12 + 1 + 3 + aux_tensors; // 51 when aux_blocks=4
        non_layer
            + self.encoder_config.num_hidden_layers * 34
            + self.decoder_config.num_hidden_layers * 18
    }
}

// ---------------------------------------------------------------------------
// Exhaustive Safetensors Verifier (All 1,827 2B & All 939 Nano Tensors)

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohereAsr2VerificationReport {
    pub total_tensors: usize,
    pub encoder_tensors: usize,
    pub decoder_tensors: usize,
    pub aux_tensors: usize,
    pub total_parameters: u64,
}

/// Exhaustively verify EVERY tensor key, dtype, and shape in `CohereLabs/cohere-transcribe-2.0`
/// (2B: 1,827 tensors) or `cohere-transcribe-2.0-nano` (450M: 939 tensors).
pub fn verify_cohere_asr_safetensors(
    cfg: &CohereAsr2Config,
    header: &SafeTensorsHeader,
) -> Result<CohereAsr2VerificationReport, CohereAsrError> {
    let mut encoder_tensors = 0usize;
    let mut decoder_tensors = 0usize;
    let mut aux_tensors = 0usize;
    let mut total_params = 0u64;

    let check = |name: &str, dtype: DType, shape: &[u64]| -> Result<u64, CohereAsrError> {
        let info = header
            .tensor(name)
            .ok_or_else(|| CohereAsrError::TensorMismatch(format!("missing tensor {name:?}")))?;
        if info.dtype != dtype {
            return Err(CohereAsrError::TensorMismatch(format!(
                "tensor {name:?} expected {dtype}, got {}",
                info.dtype
            )));
        }
        if info.shape.as_slice() != shape {
            return Err(CohereAsrError::TensorMismatch(format!(
                "tensor {name:?} shape {:?} != expected {:?}",
                info.shape, shape
            )));
        }
        Ok(info.num_elements()?)
    };

    let ec = &cfg.encoder_config;
    let dc = &cfg.decoder_config;
    let h_enc = ec.hidden_size as u64;
    let inter_enc = ec.intermediate_size as u64;
    let hd_enc = ec.head_dim() as u64;
    let c_sub = ec.subsampling_conv_channels as u64;
    let conv_k = ec.conv_kernel_size as u64;
    let f_out = (ec.num_mel_bins / ec.subsampling_factor) as u64; // 16

    // 1. Preprocessor featurizer buffers (2)
    total_params += check("preprocessor.featurizer.fb", DType::BF16, &[1, ec.num_mel_bins as u64, 257])?;
    total_params += check("preprocessor.featurizer.window", DType::BF16, &[400])?;
    aux_tensors += 2;

    // 2. Encoder Conv2d subsampler + final_norm (13)
    for (name, shape) in [
        ("encoder.pre_encode.conv.0.weight", vec![c_sub, 1, 3, 3]),
        ("encoder.pre_encode.conv.0.bias", vec![c_sub]),
        ("encoder.pre_encode.conv.2.weight", vec![c_sub, 1, 3, 3]),
        ("encoder.pre_encode.conv.2.bias", vec![c_sub]),
        ("encoder.pre_encode.conv.3.weight", vec![c_sub, c_sub, 1, 1]),
        ("encoder.pre_encode.conv.3.bias", vec![c_sub]),
        ("encoder.pre_encode.conv.5.weight", vec![c_sub, 1, 3, 3]),
        ("encoder.pre_encode.conv.5.bias", vec![c_sub]),
        ("encoder.pre_encode.conv.6.weight", vec![c_sub, c_sub, 1, 1]),
        ("encoder.pre_encode.conv.6.bias", vec![c_sub]),
        ("encoder.pre_encode.out.weight", vec![h_enc, c_sub * f_out]),
        ("encoder.pre_encode.out.bias", vec![h_enc]),
        ("encoder.final_norm.weight", vec![h_enc]),
    ] {
        total_params += check(name, DType::BF16, &shape)?;
        encoder_tensors += 1;
    }

    // 3. FastConformer Encoder Layers (34 tensors / layer)
    for i in 0..ec.num_hidden_layers {
        let p = format!("encoder.layers.{i}");
        for (suffix, dtype, shape) in [
            ("norm_feed_forward1.weight", DType::BF16, vec![h_enc]),
            ("feed_forward1.gate_proj.weight", DType::BF16, vec![inter_enc, h_enc]),
            ("feed_forward1.gate_proj.bias", DType::BF16, vec![inter_enc]),
            ("feed_forward1.up_proj.weight", DType::BF16, vec![inter_enc, h_enc]),
            ("feed_forward1.up_proj.bias", DType::BF16, vec![inter_enc]),
            ("feed_forward1.down_proj.weight", DType::BF16, vec![h_enc, inter_enc]),
            ("feed_forward1.down_proj.bias", DType::BF16, vec![h_enc]),
            ("norm_self_att.weight", DType::BF16, vec![h_enc]),
            ("self_attn.linear_q.weight", DType::BF16, vec![h_enc, h_enc]),
            ("self_attn.linear_k.weight", DType::BF16, vec![h_enc, h_enc]),
            ("self_attn.linear_v.weight", DType::BF16, vec![h_enc, h_enc]),
            ("self_attn.linear_out.weight", DType::BF16, vec![h_enc, h_enc]),
            ("self_attn.linear_out.bias", DType::BF16, vec![h_enc]),
            ("self_attn.q_norm.weight", DType::BF16, vec![hd_enc]),
            ("self_attn.k_norm.weight", DType::BF16, vec![hd_enc]),
            ("norm_conv.weight", DType::BF16, vec![h_enc]),
            ("conv.pointwise_conv1.weight", DType::BF16, vec![2 * h_enc, h_enc, 1]),
            ("conv.pointwise_conv1.bias", DType::BF16, vec![2 * h_enc]),
            ("conv.depthwise_conv.weight", DType::BF16, vec![h_enc, 1, conv_k]),
            ("conv.depthwise_conv.bias", DType::BF16, vec![h_enc]),
            ("conv.batch_norm.weight", DType::BF16, vec![h_enc]),
            ("conv.batch_norm.bias", DType::BF16, vec![h_enc]),
            ("conv.batch_norm.running_mean", DType::BF16, vec![h_enc]),
            ("conv.batch_norm.running_var", DType::BF16, vec![h_enc]),
            ("conv.batch_norm.num_batches_tracked", DType::I64, vec![]),
            ("conv.pointwise_conv2.weight", DType::BF16, vec![h_enc, h_enc, 1]),
            ("conv.pointwise_conv2.bias", DType::BF16, vec![h_enc]),
            ("norm_feed_forward2.weight", DType::BF16, vec![h_enc]),
            ("feed_forward2.gate_proj.weight", DType::BF16, vec![inter_enc, h_enc]),
            ("feed_forward2.gate_proj.bias", DType::BF16, vec![inter_enc]),
            ("feed_forward2.up_proj.weight", DType::BF16, vec![inter_enc, h_enc]),
            ("feed_forward2.up_proj.bias", DType::BF16, vec![inter_enc]),
            ("feed_forward2.down_proj.weight", DType::BF16, vec![h_enc, inter_enc]),
            ("feed_forward2.down_proj.bias", DType::BF16, vec![h_enc]),
        ] {
            total_params += check(&format!("{p}.{suffix}"), dtype, &shape)?;
            encoder_tensors += 1;
        }
    }

    // 4. Decoder top-level + GQA/Cross-Attention layers (3 + 18 * N_dec)
    let h_dec = dc.hidden_size as u64;
    let kv_dec = dc.kv_dim() as u64;
    let inter_dec = dc.intermediate_size as u64;
    let hd_dec = dc.head_dim as u64;
    let vocab = dc.vocab_size as u64;

    total_params += check(
        "transf_decoder._decoder.embedding.token_embedding.weight",
        DType::BF16,
        &[vocab, h_dec],
    )?;
    total_params += check(
        "transf_decoder._decoder.encoder_bridge.weight",
        DType::BF16,
        &[h_dec, h_enc],
    )?;
    total_params += check(
        "transf_decoder._decoder.final_norm.weight",
        DType::BF16,
        &[h_dec],
    )?;
    decoder_tensors += 3;

    for i in 0..dc.num_hidden_layers {
        let p = format!("transf_decoder._decoder.layers.{i}");
        for (suffix, shape) in [
            ("self_norm.weight", vec![h_dec]),
            ("self_attention.q_proj.weight", vec![h_dec, h_dec]),
            ("self_attention.k_proj.weight", vec![kv_dec, h_dec]),
            ("self_attention.v_proj.weight", vec![kv_dec, h_dec]),
            ("self_attention.o_proj.weight", vec![h_dec, h_dec]),
            ("self_attention.q_norm.weight", vec![hd_dec]),
            ("self_attention.k_norm.weight", vec![hd_dec]),
            ("cross_norm.weight", vec![h_dec]),
            ("cross_attention.q_proj.weight", vec![h_dec, h_dec]),
            ("cross_attention.k_proj.weight", vec![h_dec, h_dec]),
            ("cross_attention.v_proj.weight", vec![h_dec, h_dec]),
            ("cross_attention.o_proj.weight", vec![h_dec, h_dec]),
            ("cross_attention.q_norm.weight", vec![hd_dec]),
            ("cross_attention.k_norm.weight", vec![hd_dec]),
            ("ffn_norm.weight", vec![h_dec]),
            ("ffn.gate_proj.weight", vec![inter_dec, h_dec]),
            ("ffn.up_proj.weight", vec![inter_dec, h_dec]),
            ("ffn.down_proj.weight", vec![h_dec, inter_dec]),
        ] {
            total_params += check(&format!("{p}.{suffix}"), DType::BF16, &shape)?;
            decoder_tensors += 1;
        }
    }

    // 5. Aux CTC / Word-Boundary alignment heads (33 tensors)
    if let Some(ref ah) = cfg.alignment_head_config {
        let ah_h = ah.hidden_size as u64;
        let ah_k = ah.kernel_size as u64;
        let ah_v = ah.vocab_size as u64;
        let ts_layer = ah.word_timestamp_layer;
        for (name, shape) in [
            (format!("aux_ctc.heads.{ts_layer}.net.1.weight"), vec![ah_v, h_enc, 1]),
            (format!("aux_ctc.heads.{ts_layer}.net.1.bias"), vec![ah_v]),
            ("aux_ctc.boundary_head.enc_proj.weight".to_string(), vec![ah_h, h_enc]),
            ("aux_ctc.boundary_head.enc_proj.bias".to_string(), vec![ah_h]),
            ("aux_ctc.boundary_head.mel_proj.weight".to_string(), vec![ah_h, ec.num_mel_bins as u64, ah_k]),
            ("aux_ctc.boundary_head.mel_proj.bias".to_string(), vec![ah_h]),
            ("aux_ctc.boundary_head.out.weight".to_string(), vec![2, ah_h, 1]),
            ("aux_ctc.boundary_head.out.bias".to_string(), vec![2]),
            ("aux_ctc.boundary_head.sub".to_string(), vec![ec.subsampling_factor as u64, ah_h]),
        ] {
            total_params += check(&name, DType::BF16, &shape)?;
            aux_tensors += 1;
        }
        for b in 0..ah.word_boundary_dilations.len() {
            let bp = format!("aux_ctc.boundary_head.blocks.{b}");
            for (suffix, shape) in [
                ("conv.weight", vec![ah_h, ah_h, ah_k]),
                ("conv.bias", vec![ah_h]),
                ("norm.weight", vec![ah_h]),
                ("norm.bias", vec![ah_h]),
                ("pw.weight", vec![ah_h, ah_h, 1]),
                ("pw.bias", vec![ah_h]),
            ] {
                total_params += check(&format!("{bp}.{suffix}"), DType::BF16, &shape)?;
                aux_tensors += 1;
            }
        }
    }

    let total_tensors = encoder_tensors + decoder_tensors + aux_tensors;
    if total_tensors != header.len() {
        return Err(CohereAsrError::TensorMismatch(format!(
            "verified {total_tensors} tensors, but safetensors header has {}",
            header.len()
        )));
    }

    Ok(CohereAsr2VerificationReport {
        total_tensors,
        encoder_tensors,
        decoder_tensors,
        aux_tensors,
        total_parameters: total_params,
    })
}

// ---------------------------------------------------------------------------
// Prompt Token Builder (`CohereAsrV2Processor` Clean / Verbatim + Language)

/// Build the exact 6-token decoder prompt matching `CohereAsrV2Processor.apply_transcription_request`:
/// `["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|clean|>"|"<|verbatim|>", "<|lang|>"|"<|unklang|>"]`.
pub fn build_cohere_prompt_tokens(
    tokenizer: &Tokenizer,
    lang_hint: Option<&str>,
    mode: CohereTranscriptMode,
) -> Result<Vec<u32>, CohereAsrError> {
    let lang_tok = match normalize_cohere_language(lang_hint) {
        Some(iso) => format!("<|{iso}|>"),
        None => "<|unklang|>".to_string(),
    };
    let tokens = [
        "\u{2581}",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        mode.token_str(),
        lang_tok.as_str(),
    ];
    let mut ids = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let id = tokenizer.token_to_id(tok).ok_or_else(|| {
            CohereAsrError::Tokenizer(format!("missing Cohere prompt special token {tok:?}"))
        })?;
        ids.push(id);
    }
    Ok(ids)
}

// ---------------------------------------------------------------------------
// Exact 128-bin Slaney Log-Mel Extractor (`CohereAsrFeatureExtractor`)

/// Extracted `[num_frames, num_mels]` standardized log-Mel spectrogram.
#[derive(Debug, Clone)]
pub struct CohereMelFeatures {
    /// Row-major `[num_frames, num_mels]` (`data[t * num_mels + m]`).
    pub data: Vec<f32>,
    pub num_frames: usize,
    pub num_mels: usize,
}

/// Fast pure-Rust 128-bin Slaney log-Mel extractor matching `CohereAsrFeatureExtractor`
/// (`n_fft=512` radix-2 FFT, `win_length=400` symmetric Hann, `hop=160`, `preemphasis=0.97`,
/// `pad_mode="constant"`, `ln(mel + 2^-24)`, per-feature unbiased normalization).
pub struct CohereMelExtractor {
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub num_mels: usize,
    pub preemphasis: f32,
    num_freq_bins: usize,
    /// Symmetric Hann window of length `win_length` (`periodic=False`).
    window: Vec<f32>,
    /// Slaney-normalized triangular mel filter bank: `[num_mels * num_freq_bins]`.
    mel_filters_t: Vec<f32>,
    /// Precomputed radix-2 512-point FFT twiddles (`[256]`).
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl Default for CohereMelExtractor {
    fn default() -> Self {
        Self::new(
            COHERE_SAMPLE_RATE,
            COHERE_N_FFT,
            COHERE_WIN_LENGTH,
            COHERE_HOP_LENGTH,
            COHERE_NUM_MELS,
            COHERE_PREEMPHASIS,
        )
    }
}

impl CohereMelExtractor {
    pub fn new(
        sampling_rate: usize,
        n_fft: usize,
        win_length: usize,
        hop_length: usize,
        num_mels: usize,
        preemphasis: f32,
    ) -> Self {
        let num_freq_bins = n_fft / 2 + 1;
        // Symmetric Hann window matching `torch.hann_window(win_length, periodic=False)`
        let denom = (win_length.saturating_sub(1)).max(1) as f64;
        let window: Vec<f32> = (0..win_length)
            .map(|n| (0.5 * (1.0 - (2.0 * PI * (n as f64) / denom).cos())) as f32)
            .collect();

        let mel_filters_t = build_slaney_mel_filter_bank_t(
            num_freq_bins,
            num_mels,
            0.0,
            (sampling_rate / 2) as f64,
            sampling_rate as f64,
        );

        let half = n_fft / 2;
        let mut tw_re = Vec::with_capacity(half);
        let mut tw_im = Vec::with_capacity(half);
        for k in 0..half {
            let a = 2.0 * PI * (k as f64) / (n_fft as f64);
            tw_re.push(a.cos() as f32);
            tw_im.push((-a.sin()) as f32);
        }

        Self {
            sampling_rate,
            n_fft,
            win_length,
            hop_length,
            num_mels,
            preemphasis,
            num_freq_bins,
            window,
            mel_filters_t,
            tw_re,
            tw_im,
        }
    }

    /// Extract standardized `[num_frames, 128]` log-Mel features from mono 16 kHz PCM.
    pub fn extract(&self, waveform: &[f32]) -> CohereMelFeatures {
        let n = waveform.len();
        let num_frames = (n / self.hop_length).max(1);
        if n == 0 {
            return CohereMelFeatures {
                data: vec![0.0f32; num_frames * self.num_mels],
                num_frames,
                num_mels: self.num_mels,
            };
        }

        // 1. Preemphasis: y[0] = x[0], y[t] = x[t] - preemphasis * x[t-1]
        // Centered zero padding (`pad_mode="constant"`, pad = n_fft / 2 on both sides)
        let pad = self.n_fft / 2;
        let mut padded = vec![0.0f32; n + 2 * pad];
        padded[pad] = waveform[0];
        if self.preemphasis != 0.0 {
            for t in 1..n {
                padded[pad + t] = waveform[t] - self.preemphasis * waveform[t - 1];
            }
        } else {
            padded[pad..pad + n].copy_from_slice(waveform);
        }

        // Window centering inside n_fft (for win=400 in n_fft=512: left_off=56)
        let win_left = (self.n_fft - self.win_length) / 2;
        let mut data = vec![0.0f32; num_frames * self.num_mels];
        let mut fft_re = vec![0.0f32; self.n_fft];
        let mut fft_im = vec![0.0f32; self.n_fft];
        let mut power = vec![0.0f32; self.num_freq_bins];

        for t in 0..num_frames {
            let frame_start = t * self.hop_length;
            fft_re.fill(0.0);
            fft_im.fill(0.0);
            for i in 0..self.win_length {
                let src_idx = frame_start + win_left + i;
                if src_idx < padded.len() {
                    fft_re[win_left + i] = padded[src_idx] * self.window[i];
                }
            }

            radix2_fft_inplace(&mut fft_re, &mut fft_im, &self.tw_re, &self.tw_im);

            for k in 0..self.num_freq_bins {
                power[k] = fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
            }

            let out_row = &mut data[t * self.num_mels..(t + 1) * self.num_mels];
            for m in 0..self.num_mels {
                let filt = &self.mel_filters_t[m * self.num_freq_bins..(m + 1) * self.num_freq_bins];
                let mut acc = 0.0f32;
                for k in 0..self.num_freq_bins {
                    acc += filt[k] * power[k];
                }
                out_row[m] = (acc + COHERE_LOG_ZERO_GUARD).ln();
            }
        }

        // 2. Per-mel-bin standardization across valid frames (unbiased variance: / (L - 1))
        if num_frames > 1 {
            let inv_l = 1.0 / (num_frames as f64);
            let inv_lm1 = 1.0 / ((num_frames - 1) as f64);
            for m in 0..self.num_mels {
                let mut sum = 0.0f64;
                for t in 0..num_frames {
                    sum += data[t * self.num_mels + m] as f64;
                }
                let mean = sum * inv_l;
                let mut var_sum = 0.0f64;
                for t in 0..num_frames {
                    let d = (data[t * self.num_mels + m] as f64) - mean;
                    var_sum += d * d;
                }
                let inv_std = 1.0 / ((var_sum * inv_lm1).sqrt() + (COHERE_NORM_EPS as f64));
                for t in 0..num_frames {
                    let v = ((data[t * self.num_mels + m] as f64) - mean) * inv_std;
                    data[t * self.num_mels + m] = v as f32;
                }
            }
        }

        CohereMelFeatures {
            data,
            num_frames,
            num_mels: self.num_mels,
        }
    }
}

fn radix2_fft_inplace(re: &mut [f32], im: &mut [f32], tw_re: &[f32], tw_im: &[f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step = n / len;
        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let wr = tw_re[k * step];
                let wi = tw_im[k * step];
                let u = start + k;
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
        len <<= 1;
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
            row[k] = (down.min(up).max(0.0) * enorm) as f32;
        }
    }
    out
}

fn precompute_rope_cos_sin(max_seq_len: usize, head_dim: usize, rope_theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0 / rope_theta.powf((2 * i) as f64 / (head_dim as f64))) as f32)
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

/// Fold `BatchNorm1d` (`eps=1e-5`) into `depthwise_conv` (`[C, 1, K]`, `[C]`) in FP32 at load time.
fn fold_dw_conv1d_bn_f32(
    dw_w_bf16: &[u8],
    dw_b_bf16: &[u8],
    bn_w_bf16: &[u8],
    bn_b_bf16: &[u8],
    bn_mean_bf16: &[u8],
    bn_var_bf16: &[u8],
    channels: usize,
    kernel_size: usize,
) -> (Vec<f32>, Vec<f32>) {
    let read_bf16 = |buf: &[u8], idx: usize| -> f32 {
        bf16_to_f32(u16::from_le_bytes([buf[idx * 2], buf[idx * 2 + 1]]))
    };
    let mut w_out = vec![0.0f32; channels * kernel_size];
    let mut b_out = vec![0.0f32; channels];
    for c in 0..channels {
        let gamma = read_bf16(bn_w_bf16, c);
        let beta = read_bf16(bn_b_bf16, c);
        let mean = read_bf16(bn_mean_bf16, c);
        let var = read_bf16(bn_var_bf16, c);
        let scale = gamma / (var + 1e-5f32).sqrt();
        for k in 0..kernel_size {
            w_out[c * kernel_size + k] = read_bf16(dw_w_bf16, c * kernel_size + k) * scale;
        }
        b_out[c] = (read_bf16(dw_b_bf16, c) - mean) * scale + beta;
    }
    (w_out, b_out)
}

// ---------------------------------------------------------------------------
// Full Pure-Rust GPU `CohereAsr2GpuEngine` (2B & Nano)

/// Detailed timing and metadata breakdown returned by [`CohereAsr2GpuEngine::transcribe_detailed`].
#[derive(Debug, Clone)]
pub struct CohereAsr2Output {
    pub text: String,
    pub mel_ms: f64,
    pub encoder_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub gpu_ms: f64,
    pub total_ms: f64,
    pub encoder_frames: usize,
    pub generated_tokens: usize,
}

/// GPU-resident FastConformer Conv2d subsampler (lossless BF16).
pub struct CohereSubsamplerGpu {
    pub conv0: Bf16LinearGpu,
    pub conv2_dw_w: DeviceBuffer,
    pub conv2_dw_b: DeviceBuffer,
    pub conv3_pw: Bf16LinearGpu,
    pub conv5_dw_w: DeviceBuffer,
    pub conv5_dw_b: DeviceBuffer,
    pub conv6_pw: Bf16LinearGpu,
    pub out_proj: Bf16LinearGpu,
}

/// GPU-resident weights for one `CohereAsrV2EncoderBlock` (W8A16 + BN-folded FP32 DW-Conv1d).
pub struct CohereEncoderLayerGpu {
    pub norm_ff1: DeviceBuffer,
    pub ff1_gate: QuantLinearGpu,
    pub ff1_up: QuantLinearGpu,
    pub ff1_down: QuantLinearGpu,
    pub norm_attn: DeviceBuffer,
    pub q_proj: QuantLinearGpu,
    pub k_proj: QuantLinearGpu,
    pub v_proj: QuantLinearGpu,
    pub o_proj: QuantLinearGpu,
    pub q_norm: DeviceBuffer,
    pub k_norm: DeviceBuffer,
    pub norm_conv: DeviceBuffer,
    pub conv_pw1: QuantLinearGpu,
    pub conv_dw_w_f32: DeviceBuffer,
    pub conv_dw_b_f32: DeviceBuffer,
    pub conv_pw2: QuantLinearGpu,
    pub norm_ff2: DeviceBuffer,
    pub ff2_gate: QuantLinearGpu,
    pub ff2_up: QuantLinearGpu,
    pub ff2_down: QuantLinearGpu,
}

/// GPU-resident weights for one `CohereAsrV2DecoderLayer` (W8A16 self-attn + cross-attn + SwiGLU).
pub struct CohereDecoderLayerGpu {
    pub self_norm: DeviceBuffer,
    pub self_q: QuantLinearGpu,
    pub self_k: QuantLinearGpu,
    pub self_v: QuantLinearGpu,
    pub self_o: QuantLinearGpu,
    pub self_q_norm: DeviceBuffer,
    pub self_k_norm: DeviceBuffer,
    pub cross_norm: DeviceBuffer,
    pub cross_q: QuantLinearGpu,
    pub cross_k: QuantLinearGpu,
    pub cross_v: QuantLinearGpu,
    pub cross_o: QuantLinearGpu,
    pub cross_q_norm: DeviceBuffer,
    pub cross_k_norm: DeviceBuffer,
    pub ffn_norm: DeviceBuffer,
    pub ffn_gate: QuantLinearGpu,
    pub ffn_up: QuantLinearGpu,
    pub ffn_down: QuantLinearGpu,
}

/// Static preallocated decoder self-attention & cross-attention KV caches.
pub struct CohereDecoderCachesGpu {
    pub max_dec_len: usize,
    pub max_enc_len: usize,
    pub self_kv: Vec<(DeviceBuffer, DeviceBuffer)>,
    pub cross_kv: Vec<(DeviceBuffer, DeviceBuffer)>,
}

impl CohereDecoderCachesGpu {
    pub fn allocate(
        device: &CudaDevice,
        dc: &CohereAsr2DecoderConfig,
        max_dec_len: usize,
        max_enc_len: usize,
    ) -> Result<Self, CohereAsrError> {
        let self_bytes = dc.kv_dim() * max_dec_len * 2;
        let cross_bytes = dc.hidden_size * max_enc_len * 2;
        let mut self_kv = Vec::with_capacity(dc.num_hidden_layers);
        let mut cross_kv = Vec::with_capacity(dc.num_hidden_layers);
        for _ in 0..dc.num_hidden_layers {
            self_kv.push((device.alloc_bytes(self_bytes)?, device.alloc_bytes(self_bytes)?));
            cross_kv.push((device.alloc_bytes(cross_bytes)?, device.alloc_bytes(cross_bytes)?));
        }
        Ok(Self {
            max_dec_len,
            max_enc_len,
            self_kv,
            cross_kv,
        })
    }

    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<(), CohereAsrError> {
        for (k, v) in &mut self.self_kv {
            k.zero_async(stream)?;
            v.zero_async(stream)?;
        }
        for (k, v) in &mut self.cross_kv {
            k.zero_async(stream)?;
            v.zero_async(stream)?;
        }
        Ok(())
    }
}

/// Grow-on-demand scratch buffers for the FastConformer subsampler & encoder.
pub struct CohereEncoderScratchGpu {
    pub max_mel_frames: usize,
    pub mel_bf16: DeviceBuffer,
    pub im2col: DeviceBuffer,
    pub conv_a: DeviceBuffer,
    pub conv_b: DeviceBuffer,
    pub sub_flat: DeviceBuffer,
    pub enc_hidden: DeviceBuffer,
    pub enc_normed: DeviceBuffer,
    pub enc_q: DeviceBuffer,
    pub enc_k: DeviceBuffer,
    pub enc_v: DeviceBuffer,
    pub enc_attn: DeviceBuffer,
    pub enc_proj: DeviceBuffer,
    pub enc_gate: DeviceBuffer,
    pub enc_up: DeviceBuffer,
    pub enc_conv_pw1: DeviceBuffer,
    pub enc_conv_glu: DeviceBuffer,
    pub enc_conv_dw: DeviceBuffer,
    pub enc_bridge_out: DeviceBuffer,
    pub cross_tmp_k: DeviceBuffer,
    pub cross_tmp_v: DeviceBuffer,
}

impl CohereEncoderScratchGpu {
    pub fn allocate(
        device: &CudaDevice,
        cfg: &CohereAsr2Config,
        max_mel_frames: usize,
    ) -> Result<Self, CohereAsrError> {
        let t_mel = max_mel_frames.max(64);
        let ec = &cfg.encoder_config;
        let dc = &cfg.decoder_config;
        let h1 = (t_mel - 1) / 2 + 1;
        let h2 = (h1 - 1) / 2 + 1;
        let h3 = (h2 - 1) / 2 + 1;
        let c_sub = ec.subsampling_conv_channels; // 256
        let h_enc = ec.hidden_size;
        let inter_enc = ec.intermediate_size;
        let h_dec = dc.hidden_size;

        let conv_a_elems = (h1 * 64 * c_sub).max(h3 * 16 * c_sub);
        let conv_b_elems = (h2 * 32 * c_sub).max(h3 * 16 * c_sub);

        Ok(Self {
            max_mel_frames: t_mel,
            mel_bf16: device.alloc_bytes(t_mel * ec.num_mel_bins * 2)?,
            im2col: device.alloc_bytes(h1 * 64 * 9 * 2)?,
            conv_a: device.alloc_bytes(conv_a_elems * 2)?,
            conv_b: device.alloc_bytes(conv_b_elems * 2)?,
            sub_flat: device.alloc_bytes(h3 * c_sub * 16 * 2)?,
            enc_hidden: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_normed: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_q: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_k: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_v: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_attn: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_proj: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_gate: device.alloc_bytes(h3 * inter_enc * 2)?,
            enc_up: device.alloc_bytes(h3 * inter_enc * 2)?,
            enc_conv_pw1: device.alloc_bytes(h3 * 2 * h_enc * 2)?,
            enc_conv_glu: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_conv_dw: device.alloc_bytes(h3 * h_enc * 2)?,
            enc_bridge_out: device.alloc_bytes(h3 * h_dec * 2)?,
            cross_tmp_k: device.alloc_bytes(h3 * h_dec * 2)?,
            cross_tmp_v: device.alloc_bytes(h3 * h_dec * 2)?,
        })
    }

    pub fn ensure_mel_frames(
        &mut self,
        device: &CudaDevice,
        cfg: &CohereAsr2Config,
        required: usize,
    ) -> Result<(), CohereAsrError> {
        if required <= self.max_mel_frames {
            return Ok(());
        }
        let next = required.next_power_of_two().max(required);
        *self = Self::allocate(device, cfg, next)?;
        Ok(())
    }
}

/// Preallocated scratchpad for 6-token decoder prompt prefill & 4-token unrolled `step4_graph` decode.
pub struct CohereDecoderScratchGpu {
    pub pf_cap: usize,
    pub pf_tok_ids: DeviceBuffer,
    pub pf_hidden: DeviceBuffer,
    pub pf_normed: DeviceBuffer,
    pub pf_q: DeviceBuffer,
    pub pf_k: DeviceBuffer,
    pub pf_v: DeviceBuffer,
    pub pf_attn: DeviceBuffer,
    pub pf_proj: DeviceBuffer,
    pub pf_gate: DeviceBuffer,
    pub pf_up: DeviceBuffer,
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
    pub enc_len_dev: DeviceBuffer,
    pub dec_tok: DeviceBuffer,
    pub dec_pos: DeviceBuffer,
    pub dec_next: DeviceBuffer,
    pub unroll_out: DeviceBuffer,
}

impl CohereDecoderScratchGpu {
    pub fn allocate(device: &CudaDevice, dc: &CohereAsr2DecoderConfig) -> Result<Self, CohereAsrError> {
        let pf_cap = 32usize;
        let h_b = dc.hidden_size * 2;
        let kv_b = dc.kv_dim() * 2;
        let inter_b = dc.intermediate_size * 2;
        let lm_blks = (dc.vocab_size + 15) / 16;
        Ok(Self {
            pf_cap,
            pf_tok_ids: device.alloc_bytes(pf_cap * 8)?,
            pf_hidden: device.alloc_bytes(pf_cap * h_b)?,
            pf_normed: device.alloc_bytes(pf_cap * h_b)?,
            pf_q: device.alloc_bytes(pf_cap * h_b)?,
            pf_k: device.alloc_bytes(pf_cap * kv_b)?,
            pf_v: device.alloc_bytes(pf_cap * kv_b)?,
            pf_attn: device.alloc_bytes(pf_cap * h_b)?,
            pf_proj: device.alloc_bytes(pf_cap * h_b)?,
            pf_gate: device.alloc_bytes(pf_cap * inter_b)?,
            pf_up: device.alloc_bytes(pf_cap * inter_b)?,
            hidden: device.alloc_bytes(h_b)?,
            normed: device.alloc_bytes(h_b)?,
            q: device.alloc_bytes(h_b)?,
            k: device.alloc_bytes(kv_b)?,
            v: device.alloc_bytes(kv_b)?,
            attn_out: device.alloc_bytes(h_b)?,
            proj_out: device.alloc_bytes(h_b)?,
            mlp_mid: device.alloc_bytes(inter_b)?,
            lm_blk_vals: device.alloc_bytes(lm_blks * 4)?,
            lm_blk_idxs: device.alloc_bytes(lm_blks * 4)?,
            enc_len_dev: device.alloc_bytes(8)?,
            dec_tok: device.alloc_bytes(8)?,
            dec_pos: device.alloc_bytes(8)?,
            dec_next: device.alloc_bytes(8)?,
            unroll_out: device.alloc_bytes(4 * 8)?,
        })
    }
}

/// Complete 100% pure-Rust GPU `Cohere Transcribe 2.0` (2B & Nano) engine.
pub struct CohereAsr2GpuEngine {
    pub config: CohereAsr2Config,
    pub mel_extractor: CohereMelExtractor,
    pub tokenizer: Tokenizer,
    pub device: Arc<CudaDevice>,
    pub stream: CudaStream,
    pub kernels: CoreKernels,
    pub subsampler: CohereSubsamplerGpu,
    pub enc_layers: Vec<CohereEncoderLayerGpu>,
    pub enc_final_norm: DeviceBuffer,
    pub enc_rope_cos: DeviceBuffer,
    pub enc_rope_sin: DeviceBuffer,
    pub encoder_bridge: Bf16LinearGpu,
    pub dec_embed_tokens: DeviceBuffer,
    pub dec_layers: Vec<CohereDecoderLayerGpu>,
    pub dec_final_norm: DeviceBuffer,
    pub dec_lm_head: QuantLinearGpu,
    pub dec_rope_cos: DeviceBuffer,
    pub dec_rope_sin: DeviceBuffer,
    pub caches: CohereDecoderCachesGpu,
    pub enc_scratch: CohereEncoderScratchGpu,
    pub dec_scratch: CohereDecoderScratchGpu,
    pub step4_graph: Option<CudaGraphExec>,
}

impl CohereAsr2GpuEngine {
    /// Load `CohereLabs/cohere-transcribe-2.0` (2B or Nano) from a local snapshot directory using
    /// embedded portable `compute_75` PTX (ZERO NVRTC DLL required at runtime!).
    pub fn load_from_snapshot_dir_ptx<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        snapshot_dir: P,
        max_enc_len: usize,
        max_dec_len: usize,
    ) -> Result<Self, CohereAsrError> {
        Self::load_internal(device, None, snapshot_dir, max_enc_len, max_dec_len)
    }

    /// Load `CohereLabs/cohere-transcribe-2.0` (2B) or `cohere-transcribe-2.0-nano` (450M) from
    /// a local HuggingFace snapshot directory, load embedded portable PTX (falling back to `nvrtc`
    /// only when `VOICE_FORCE_NVRTC=1`), upload weights (`W8A16` encoder/decoder + lossless BF16
    /// subsampler/bridge + `W8` tied `lm_head`), and capture the reusable 4-token unrolled
    /// `step4_graph`.
    pub fn load_from_snapshot_dir<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: &NvrtcCompiler,
        snapshot_dir: P,
        max_enc_len: usize,
        max_dec_len: usize,
    ) -> Result<Self, CohereAsrError> {
        Self::load_internal(device, Some(nvrtc), snapshot_dir, max_enc_len, max_dec_len)
    }

    fn load_internal<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: Option<&NvrtcCompiler>,
        snapshot_dir: P,
        max_enc_len: usize,
        max_dec_len: usize,
    ) -> Result<Self, CohereAsrError> {
        device.bind_to_thread()?;
        let dir = snapshot_dir.as_ref();
        let config = CohereAsr2Config::from_file(dir.join("config.json"))?;
        let ec = &config.encoder_config;
        let dc = &config.decoder_config;

        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| CohereAsrError::Tokenizer(e.to_string()))?;
        let st = SafeTensorsFile::open(dir.join("model.safetensors"))?;
        let kernels = CoreKernels::load_auto(&device, nvrtc)?;
        let stream = device.create_stream()?;

        let load_bf16 = |name: &str| -> Result<DeviceBuffer, CohereAsrError> {
            Ok(device.upload_bytes(st.tensor_bytes(name)?)?)
        };
        let upload_w8 = |p: PackedQuantLinear, b_name: Option<&str>| -> Result<QuantLinearGpu, CohereAsrError> {
            let PackedQuantLinear::W8(w) = p else {
                unreachable!("expected W8 packed linear");
            };
            let bias = match b_name {
                Some(bn) => Some(st.tensor_bytes(bn)?),
                None => None,
            };
            Ok(QuantLinearGpu::W8(W8LinearGpu::upload(&device, &w, bias)?))
        };

        // 1. Subsampler (lossless BF16)
        let c_sub = ec.subsampling_conv_channels;
        let h_enc = ec.hidden_size;
        let conv0_t = transpose_conv2d_3x3_oihw_to_ohwi_bf16(
            st.tensor_bytes("encoder.pre_encode.conv.0.weight")?,
            c_sub,
            1,
        )
        .map_err(CohereAsrError::InvalidConfig)?;
        let subsampler = CohereSubsamplerGpu {
            conv0: Bf16LinearGpu::upload(
                &device,
                &conv0_t,
                Some(st.tensor_bytes("encoder.pre_encode.conv.0.bias")?),
                c_sub,
                9,
            )?,
            conv2_dw_w: load_bf16("encoder.pre_encode.conv.2.weight")?,
            conv2_dw_b: load_bf16("encoder.pre_encode.conv.2.bias")?,
            conv3_pw: Bf16LinearGpu::upload(
                &device,
                st.tensor_bytes("encoder.pre_encode.conv.3.weight")?,
                Some(st.tensor_bytes("encoder.pre_encode.conv.3.bias")?),
                c_sub,
                c_sub,
            )?,
            conv5_dw_w: load_bf16("encoder.pre_encode.conv.5.weight")?,
            conv5_dw_b: load_bf16("encoder.pre_encode.conv.5.bias")?,
            conv6_pw: Bf16LinearGpu::upload(
                &device,
                st.tensor_bytes("encoder.pre_encode.conv.6.weight")?,
                Some(st.tensor_bytes("encoder.pre_encode.conv.6.bias")?),
                c_sub,
                c_sub,
            )?,
            out_proj: Bf16LinearGpu::upload(
                &device,
                st.tensor_bytes("encoder.pre_encode.out.weight")?,
                Some(st.tensor_bytes("encoder.pre_encode.out.bias")?),
                h_enc,
                c_sub * (ec.num_mel_bins / ec.subsampling_factor),
            )?,
        };

        // 2. FastConformer Encoder Layers (W8A16 + BN-folded FP32 DW-Conv1d k=9, packed in parallel)
        let inter_enc = ec.intermediate_size;
        let conv_k = ec.conv_kernel_size;
        let mut enc_layers = Vec::with_capacity(ec.num_hidden_layers);
        let mut enc_wave = 0usize;
        while enc_wave < ec.num_hidden_layers {
            let enc_end = (enc_wave + 8).min(ec.num_hidden_layers);
            let mut jobs = Vec::with_capacity((enc_end - enc_wave) * 12);
            for i in enc_wave..enc_end {
                let p = format!("encoder.layers.{i}");
                for (suffix, out_f, in_f) in [
                    ("feed_forward1.gate_proj.weight", inter_enc, h_enc),
                    ("feed_forward1.up_proj.weight", inter_enc, h_enc),
                    ("feed_forward1.down_proj.weight", h_enc, inter_enc),
                    ("self_attn.linear_q.weight", h_enc, h_enc),
                    ("self_attn.linear_k.weight", h_enc, h_enc),
                    ("self_attn.linear_v.weight", h_enc, h_enc),
                    ("self_attn.linear_out.weight", h_enc, h_enc),
                    ("conv.pointwise_conv1.weight", 2 * h_enc, h_enc),
                    ("conv.pointwise_conv2.weight", h_enc, h_enc),
                    ("feed_forward2.gate_proj.weight", inter_enc, h_enc),
                    ("feed_forward2.up_proj.weight", inter_enc, h_enc),
                    ("feed_forward2.down_proj.weight", h_enc, inter_enc),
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
                .map_err(CohereAsrError::InvalidConfig)?
                .into_iter();
            for i in enc_wave..enc_end {
                let p = format!("encoder.layers.{i}");
                let (dw_w_f32, dw_b_f32) = fold_dw_conv1d_bn_f32(
                    st.tensor_bytes(&format!("{p}.conv.depthwise_conv.weight"))?,
                    st.tensor_bytes(&format!("{p}.conv.depthwise_conv.bias"))?,
                    st.tensor_bytes(&format!("{p}.conv.batch_norm.weight"))?,
                    st.tensor_bytes(&format!("{p}.conv.batch_norm.bias"))?,
                    st.tensor_bytes(&format!("{p}.conv.batch_norm.running_mean"))?,
                    st.tensor_bytes(&format!("{p}.conv.batch_norm.running_var"))?,
                    h_enc,
                    conv_k,
                );
                enc_layers.push(CohereEncoderLayerGpu {
                    norm_ff1: load_bf16(&format!("{p}.norm_feed_forward1.weight"))?,
                    ff1_gate: upload_w8(packed.next().unwrap(), Some(&format!("{p}.feed_forward1.gate_proj.bias")))?,
                    ff1_up: upload_w8(packed.next().unwrap(), Some(&format!("{p}.feed_forward1.up_proj.bias")))?,
                    ff1_down: upload_w8(packed.next().unwrap(), Some(&format!("{p}.feed_forward1.down_proj.bias")))?,
                    norm_attn: load_bf16(&format!("{p}.norm_self_att.weight"))?,
                    q_proj: upload_w8(packed.next().unwrap(), None)?,
                    k_proj: upload_w8(packed.next().unwrap(), None)?,
                    v_proj: upload_w8(packed.next().unwrap(), None)?,
                    o_proj: upload_w8(packed.next().unwrap(), Some(&format!("{p}.self_attn.linear_out.bias")))?,
                    q_norm: load_bf16(&format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: load_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
                    norm_conv: load_bf16(&format!("{p}.norm_conv.weight"))?,
                    conv_pw1: upload_w8(packed.next().unwrap(), Some(&format!("{p}.conv.pointwise_conv1.bias")))?,
                    conv_dw_w_f32: device.upload_bytes(f32_slice_as_bytes(&dw_w_f32))?,
                    conv_dw_b_f32: device.upload_bytes(f32_slice_as_bytes(&dw_b_f32))?,
                    conv_pw2: upload_w8(packed.next().unwrap(), Some(&format!("{p}.conv.pointwise_conv2.bias")))?,
                    norm_ff2: load_bf16(&format!("{p}.norm_feed_forward2.weight"))?,
                    ff2_gate: upload_w8(packed.next().unwrap(), Some(&format!("{p}.feed_forward2.gate_proj.bias")))?,
                    ff2_up: upload_w8(packed.next().unwrap(), Some(&format!("{p}.feed_forward2.up_proj.bias")))?,
                    ff2_down: upload_w8(packed.next().unwrap(), Some(&format!("{p}.feed_forward2.down_proj.bias")))?,
                });
            }
            enc_wave = enc_end;
        }

        let enc_final_norm = load_bf16("encoder.final_norm.weight")?;
        let (enc_cos_h, enc_sin_h) =
            precompute_rope_cos_sin(max_enc_len, ec.head_dim(), ec.rope_theta());
        let enc_rope_cos = device.upload_bytes(f32_slice_as_bytes(&enc_cos_h))?;
        let enc_rope_sin = device.upload_bytes(f32_slice_as_bytes(&enc_sin_h))?;

        // 3. Encoder Bridge + Decoder (W8A16 backbone + W8 tied lm_head)
        let h_dec = dc.hidden_size;
        let kv_dec = dc.kv_dim();
        let inter_dec = dc.intermediate_size;
        let encoder_bridge = Bf16LinearGpu::upload(
            &device,
            st.tensor_bytes("transf_decoder._decoder.encoder_bridge.weight")?,
            None,
            h_dec,
            h_enc,
        )?;
        let embed_bytes =
            st.tensor_bytes("transf_decoder._decoder.embedding.token_embedding.weight")?;
        let dec_embed_tokens = device.upload_bytes(embed_bytes)?;
        let dec_final_norm = load_bf16("transf_decoder._decoder.final_norm.weight")?;
        let lm_packed = pack_bf16_to_w8a16(embed_bytes, dc.vocab_size, h_dec)
            .map_err(CohereAsrError::InvalidConfig)?;
        let dec_lm_head = QuantLinearGpu::W8(W8LinearGpu::upload(&device, &lm_packed, None)?);

        let mut dec_layers = Vec::with_capacity(dc.num_hidden_layers);
        let mut dec_jobs = Vec::with_capacity(dc.num_hidden_layers * 11);
        for i in 0..dc.num_hidden_layers {
            let p = format!("transf_decoder._decoder.layers.{i}");
            for (suffix, out_f, in_f) in [
                ("self_attention.q_proj.weight", h_dec, h_dec),
                ("self_attention.k_proj.weight", kv_dec, h_dec),
                ("self_attention.v_proj.weight", kv_dec, h_dec),
                ("self_attention.o_proj.weight", h_dec, h_dec),
                ("cross_attention.q_proj.weight", h_dec, h_dec),
                ("cross_attention.k_proj.weight", h_dec, h_dec),
                ("cross_attention.v_proj.weight", h_dec, h_dec),
                ("cross_attention.o_proj.weight", h_dec, h_dec),
                ("ffn.gate_proj.weight", inter_dec, h_dec),
                ("ffn.up_proj.weight", inter_dec, h_dec),
                ("ffn.down_proj.weight", h_dec, inter_dec),
            ] {
                dec_jobs.push(QuantPackJob {
                    bf16_bytes: st.tensor_bytes(&format!("{p}.{suffix}"))?,
                    out_features: out_f,
                    in_features: in_f,
                    use_w4_mse: false,
                });
            }
        }
        let mut dec_packed = pack_bf16_batch_parallel(&dec_jobs)
            .map_err(CohereAsrError::InvalidConfig)?
            .into_iter();
        for i in 0..dc.num_hidden_layers {
            let p = format!("transf_decoder._decoder.layers.{i}");
            dec_layers.push(CohereDecoderLayerGpu {
                self_norm: load_bf16(&format!("{p}.self_norm.weight"))?,
                self_q: upload_w8(dec_packed.next().unwrap(), None)?,
                self_k: upload_w8(dec_packed.next().unwrap(), None)?,
                self_v: upload_w8(dec_packed.next().unwrap(), None)?,
                self_o: upload_w8(dec_packed.next().unwrap(), None)?,
                self_q_norm: load_bf16(&format!("{p}.self_attention.q_norm.weight"))?,
                self_k_norm: load_bf16(&format!("{p}.self_attention.k_norm.weight"))?,
                cross_norm: load_bf16(&format!("{p}.cross_norm.weight"))?,
                cross_q: upload_w8(dec_packed.next().unwrap(), None)?,
                cross_k: upload_w8(dec_packed.next().unwrap(), None)?,
                cross_v: upload_w8(dec_packed.next().unwrap(), None)?,
                cross_o: upload_w8(dec_packed.next().unwrap(), None)?,
                cross_q_norm: load_bf16(&format!("{p}.cross_attention.q_norm.weight"))?,
                cross_k_norm: load_bf16(&format!("{p}.cross_attention.k_norm.weight"))?,
                ffn_norm: load_bf16(&format!("{p}.ffn_norm.weight"))?,
                ffn_gate: upload_w8(dec_packed.next().unwrap(), None)?,
                ffn_up: upload_w8(dec_packed.next().unwrap(), None)?,
                ffn_down: upload_w8(dec_packed.next().unwrap(), None)?,
            });
        }

        let (dec_cos_h, dec_sin_h) =
            precompute_rope_cos_sin(max_dec_len, dc.head_dim, dc.rope_theta());
        let dec_rope_cos = device.upload_bytes(f32_slice_as_bytes(&dec_cos_h))?;
        let dec_rope_sin = device.upload_bytes(f32_slice_as_bytes(&dec_sin_h))?;

        let caches = CohereDecoderCachesGpu::allocate(&device, dc, max_dec_len, max_enc_len)?;
        let enc_scratch = CohereEncoderScratchGpu::allocate(&device, &config, 1024)?;
        let dec_scratch = CohereDecoderScratchGpu::allocate(&device, dc)?;

        let mut engine = Self {
            config,
            mel_extractor: CohereMelExtractor::default(),
            tokenizer,
            device,
            stream,
            kernels,
            subsampler,
            enc_layers,
            enc_final_norm,
            enc_rope_cos,
            enc_rope_sin,
            encoder_bridge,
            dec_embed_tokens,
            dec_layers,
            dec_final_norm,
            dec_lm_head,
            dec_rope_cos,
            dec_rope_sin,
            caches,
            enc_scratch,
            dec_scratch,
            step4_graph: None,
        };
        engine.capture_step4_graph()?;
        Ok(engine)
    }

    /// Encode one single-token decoder step (self-attn GQA + cross-attn over cached encoder KV +
    /// fused W8 SwiGLU + W8 fused `lm_head` argmax).
    fn enqueue_decoder_step(&self, stream: &CudaStream) -> Result<(), CohereAsrError> {
        let dc = &self.config.decoder_config;
        let h = dc.hidden_size as i32;
        let n_heads = dc.num_attention_heads as u32;
        let n_kv_heads = dc.num_key_value_heads as u32;
        let hd = dc.head_dim as i32;
        let n_kv_groups = dc.num_kv_groups() as i32;
        let max_dec = self.caches.max_dec_len as i32;
        let max_enc = self.caches.max_enc_len as i32;
        let eps = dc.rms_norm_eps;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
        let sc = &self.dec_scratch;

        self.kernels.launch_embed_lookup(
            sc.dec_tok.device_ptr(),
            self.dec_embed_tokens.device_ptr(),
            sc.hidden.device_ptr(),
            h,
            stream,
        )?;

        for (i, layer) in self.dec_layers.iter().enumerate() {
            // 1. Causal GQA Self-Attention (PRE-RoPE QK-norm)
            self.kernels.launch_rmsnorm(
                sc.hidden.device_ptr(),
                layer.self_norm.device_ptr(),
                sc.normed.device_ptr(),
                1,
                h,
                eps,
                stream,
            )?;
            self.kernels.launch_gemv_m1(sc.normed.device_ptr(), &layer.self_q, sc.q.device_ptr(), stream)?;
            self.kernels.launch_gemv_m1(sc.normed.device_ptr(), &layer.self_k, sc.k.device_ptr(), stream)?;
            self.kernels.launch_gemv_m1(sc.normed.device_ptr(), &layer.self_v, sc.v.device_ptr(), stream)?;

            self.kernels.launch_rmsnorm(sc.q.device_ptr(), layer.self_q_norm.device_ptr(), sc.q.device_ptr(), n_heads as i32, hd, eps, stream)?;
            self.kernels.launch_rmsnorm(sc.k.device_ptr(), layer.self_k_norm.device_ptr(), sc.k.device_ptr(), n_kv_heads as i32, hd, eps, stream)?;
            self.kernels.launch_rope_inplace(sc.q.device_ptr(), self.dec_rope_cos.device_ptr(), self.dec_rope_sin.device_ptr(), sc.dec_pos.device_ptr(), n_heads, hd, stream)?;
            self.kernels.launch_rope_inplace(sc.k.device_ptr(), self.dec_rope_cos.device_ptr(), self.dec_rope_sin.device_ptr(), sc.dec_pos.device_ptr(), n_kv_heads, hd, stream)?;

            let (ref sk_c, ref sv_c) = self.caches.self_kv[i];
            self.kernels.launch_kv_write(sc.k.device_ptr(), sc.v.device_ptr(), sk_c.device_ptr(), sv_c.device_ptr(), sc.dec_pos.device_ptr(), n_kv_heads, max_dec, hd, stream)?;
            self.kernels.launch_gqa_decode(sc.q.device_ptr(), sk_c.device_ptr(), sv_c.device_ptr(), sc.attn_out.device_ptr(), sc.dec_pos.device_ptr(), n_heads, n_kv_groups, max_dec, hd as u32, inv_sqrt_d, stream)?;
            self.kernels.launch_gemv_m1(sc.attn_out.device_ptr(), &layer.self_o, sc.proj_out.device_ptr(), stream)?;
            self.kernels.launch_residual_add(sc.hidden.device_ptr(), sc.proj_out.device_ptr(), sc.hidden.device_ptr(), h, stream)?;

            // 2. Cross-Attention over precomputed encoder KV cache (QK-norm, NO RoPE)
            self.kernels.launch_rmsnorm(sc.hidden.device_ptr(), layer.cross_norm.device_ptr(), sc.normed.device_ptr(), 1, h, eps, stream)?;
            self.kernels.launch_gemv_m1(sc.normed.device_ptr(), &layer.cross_q, sc.q.device_ptr(), stream)?;
            self.kernels.launch_rmsnorm(sc.q.device_ptr(), layer.cross_q_norm.device_ptr(), sc.q.device_ptr(), n_heads as i32, hd, eps, stream)?;
            let (ref ck_c, ref cv_c) = self.caches.cross_kv[i];
            self.kernels.launch_cross_attn(
                sc.q.device_ptr(),
                ck_c.device_ptr(),
                cv_c.device_ptr(),
                sc.attn_out.device_ptr(),
                sc.enc_len_dev.device_ptr(),
                1,
                n_heads,
                max_enc,
                inv_sqrt_d,
                stream,
            )?;
            self.kernels.launch_gemv_m1(sc.attn_out.device_ptr(), &layer.cross_o, sc.proj_out.device_ptr(), stream)?;
            self.kernels.launch_residual_add(sc.hidden.device_ptr(), sc.proj_out.device_ptr(), sc.hidden.device_ptr(), h, stream)?;

            // 3. Fused W8 SwiGLU MLP
            self.kernels.launch_rmsnorm(sc.hidden.device_ptr(), layer.ffn_norm.device_ptr(), sc.normed.device_ptr(), 1, h, eps, stream)?;
            self.kernels.launch_swiglu_m1(sc.normed.device_ptr(), &layer.ffn_gate, &layer.ffn_up, sc.mlp_mid.device_ptr(), stream)?;
            self.kernels.launch_gemv_m1(sc.mlp_mid.device_ptr(), &layer.ffn_down, sc.proj_out.device_ptr(), stream)?;
            self.kernels.launch_residual_add(sc.hidden.device_ptr(), sc.proj_out.device_ptr(), sc.hidden.device_ptr(), h, stream)?;
        }

        self.kernels.launch_rmsnorm(sc.hidden.device_ptr(), self.dec_final_norm.device_ptr(), sc.normed.device_ptr(), 1, h, eps, stream)?;
        self.kernels.launch_lmhead_argmax(
            sc.normed.device_ptr(),
            &self.dec_lm_head,
            sc.lm_blk_vals.device_ptr(),
            sc.lm_blk_idxs.device_ptr(),
            sc.dec_next.device_ptr(),
            stream,
        )?;
        Ok(())
    }

    pub fn capture_step4_graph(&mut self) -> Result<(), CohereAsrError> {
        self.device.bind_to_thread()?;
        let zero = 0i64.to_le_bytes();
        let one = 1i64.to_le_bytes();
        self.dec_scratch.dec_tok.copy_from_host(&zero)?;
        self.dec_scratch.dec_pos.copy_from_host(&zero)?;
        self.dec_scratch.enc_len_dev.copy_from_host(&one)?;
        self.enqueue_decoder_step(&self.stream)?;
        self.stream.synchronize()?;

        self.stream.begin_capture(StreamCaptureMode::ThreadLocal)?;
        let cap_res = (|| -> Result<(), CohereAsrError> {
            for slot in 0..4i32 {
                self.enqueue_decoder_step(&self.stream)?;
                self.kernels.launch_decode_advance(
                    self.dec_scratch.dec_next.device_ptr(),
                    self.dec_scratch.dec_tok.device_ptr(),
                    self.dec_scratch.dec_pos.device_ptr(),
                    self.dec_scratch.unroll_out.device_ptr(),
                    slot,
                    &self.stream,
                )?;
            }
            Ok(())
        })();
        let graph = self.stream.end_capture()?;
        cap_res?;
        self.step4_graph = Some(graph.instantiate(0)?);
        self.caches.zero_async(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Run FastConformer subsampler + encoder + `encoder_bridge` + populate cross-KV caches for
    /// all decoder layers. Returns `T_enc`.
    fn run_encoder_and_cross_kv(&mut self, mel: &CohereMelFeatures) -> Result<usize, CohereAsrError> {
        let ec = &self.config.encoder_config;
        let dc = &self.config.decoder_config;
        let t_mel = mel.num_frames;
        let t_enc = self.config.subsampled_length(t_mel);
        if t_enc == 0 || t_enc > self.caches.max_enc_len {
            return Err(CohereAsrError::InvalidConfig(format!(
                "encoder length {t_enc} out of range (max_enc_len={})",
                self.caches.max_enc_len
            )));
        }

        self.enc_scratch
            .ensure_mel_frames(&self.device, &self.config, t_mel)?;

        // Convert [T_mel, 128] FP32 -> BF16 and upload async
        let mel_bf16_host: Vec<u16> = mel.data.iter().map(|&v| f32_to_bf16(v)).collect();
        let mel_bytes = unsafe {
            std::slice::from_raw_parts(mel_bf16_host.as_ptr() as *const u8, mel_bf16_host.len() * 2)
        };
        self.enc_scratch
            .mel_bf16
            .copy_from_host_async(mel_bytes, &self.stream)?;

        let sc = &self.enc_scratch;
        let c_sub = ec.subsampling_conv_channels as i32; // 256
        let h1 = ((t_mel - 1) / 2 + 1) as i32;
        let h2 = ((h1 as usize - 1) / 2 + 1) as i32;
        let h3 = t_enc as i32;

        // 1. Subsampler: conv0 (s=2 + SiLU) -> dw conv2 (s=2) + pw conv3 (SiLU) -> dw conv5 (s=2) + pw conv6 (SiLU) -> out
        self.kernels.launch_im2col_3x3_s2(
            sc.mel_bf16.device_ptr(),
            sc.im2col.device_ptr(),
            1,
            t_mel as i32,
            ec.num_mel_bins as i32,
            1,
            h1,
            64,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm_silu(
            sc.im2col.device_ptr(),
            &self.subsampler.conv0,
            sc.conv_a.device_ptr(),
            h1 * 64,
            &self.stream,
        )?;

        self.kernels.launch_dw_conv2d_3x3_s2(
            sc.conv_a.device_ptr(),
            self.subsampler.conv2_dw_w.device_ptr(),
            self.subsampler.conv2_dw_b.device_ptr(),
            sc.conv_b.device_ptr(),
            h1,
            64,
            c_sub,
            h2,
            32,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm_silu(
            sc.conv_b.device_ptr(),
            &self.subsampler.conv3_pw,
            sc.conv_a.device_ptr(),
            h2 * 32,
            &self.stream,
        )?;

        self.kernels.launch_dw_conv2d_3x3_s2(
            sc.conv_a.device_ptr(),
            self.subsampler.conv5_dw_w.device_ptr(),
            self.subsampler.conv5_dw_b.device_ptr(),
            sc.conv_b.device_ptr(),
            h2,
            32,
            c_sub,
            h3,
            16,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm_silu(
            sc.conv_b.device_ptr(),
            &self.subsampler.conv6_pw,
            sc.conv_a.device_ptr(),
            h3 * 16,
            &self.stream,
        )?;

        self.kernels.launch_nhwc_to_tc_f(
            sc.conv_a.device_ptr(),
            sc.sub_flat.device_ptr(),
            t_enc as u32,
            16,
            c_sub,
            &self.stream,
        )?;
        self.kernels.launch_bf16_gemm(
            sc.sub_flat.device_ptr(),
            &self.subsampler.out_proj,
            sc.enc_hidden.device_ptr(),
            h3,
            false,
            &self.stream,
        )?;

        // 2. FastConformer Blocks (48 for 2B, 24 for Nano)
        let h_enc = ec.hidden_size as i32;
        let inter_enc = ec.intermediate_size as i32;
        let enc_heads = ec.num_attention_heads as u32;
        let hd_enc = ec.head_dim() as i32;
        let eps = ec.rms_norm_eps;
        let ff_scale = ec.feed_forward_residual_scale;
        let inv_sqrt_enc = 1.0f32 / (hd_enc as f32).sqrt();
        let n_enc_elems = h3 * h_enc;
        let n_inter_elems = h3 * inter_enc;

        for layer in &self.enc_layers {
            // Macaron FFN1 (0.5x residual)
            self.kernels.launch_rmsnorm(sc.enc_hidden.device_ptr(), layer.norm_ff1.device_ptr(), sc.enc_normed.device_ptr(), h3, h_enc, eps, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_normed.device_ptr(), &layer.ff1_gate, sc.enc_gate.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_normed.device_ptr(), &layer.ff1_up, sc.enc_up.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_silu_mul(sc.enc_gate.device_ptr(), sc.enc_up.device_ptr(), sc.enc_gate.device_ptr(), n_inter_elems, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_gate.device_ptr(), &layer.ff1_down, sc.enc_proj.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_residual_add_scaled(sc.enc_hidden.device_ptr(), sc.enc_proj.device_ptr(), sc.enc_hidden.device_ptr(), n_enc_elems, ff_scale, &self.stream)?;

            // Bidirectional Self-Attention (PRE-RoPE QK-norm + RoPE)
            self.kernels.launch_rmsnorm(sc.enc_hidden.device_ptr(), layer.norm_attn.device_ptr(), sc.enc_normed.device_ptr(), h3, h_enc, eps, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_normed.device_ptr(), &layer.q_proj, sc.enc_q.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_normed.device_ptr(), &layer.k_proj, sc.enc_k.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_normed.device_ptr(), &layer.v_proj, sc.enc_v.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_rmsnorm(sc.enc_q.device_ptr(), layer.q_norm.device_ptr(), sc.enc_q.device_ptr(), h3 * (enc_heads as i32), hd_enc, eps, &self.stream)?;
            self.kernels.launch_rmsnorm(sc.enc_k.device_ptr(), layer.k_norm.device_ptr(), sc.enc_k.device_ptr(), h3 * (enc_heads as i32), hd_enc, eps, &self.stream)?;
            self.kernels.launch_rope_batch_inplace(sc.enc_q.device_ptr(), self.enc_rope_cos.device_ptr(), self.enc_rope_sin.device_ptr(), 0, t_enc as u32, enc_heads, hd_enc, &self.stream)?;
            self.kernels.launch_rope_batch_inplace(sc.enc_k.device_ptr(), self.enc_rope_cos.device_ptr(), self.enc_rope_sin.device_ptr(), 0, t_enc as u32, enc_heads, hd_enc, &self.stream)?;
            self.kernels.launch_bidir_mha_general(sc.enc_q.device_ptr(), sc.enc_k.device_ptr(), sc.enc_v.device_ptr(), sc.enc_attn.device_ptr(), h3, enc_heads, hd_enc, inv_sqrt_enc, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_attn.device_ptr(), &layer.o_proj, sc.enc_proj.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_residual_add(sc.enc_hidden.device_ptr(), sc.enc_proj.device_ptr(), sc.enc_hidden.device_ptr(), n_enc_elems, &self.stream)?;

            // Conformer Conv Module (PW1 -> GLU -> BN-folded DW-Conv1d k=9 + SiLU -> PW2)
            self.kernels.launch_rmsnorm(sc.enc_hidden.device_ptr(), layer.norm_conv.device_ptr(), sc.enc_normed.device_ptr(), h3, h_enc, eps, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_normed.device_ptr(), &layer.conv_pw1, sc.enc_conv_pw1.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_glu_channel(sc.enc_conv_pw1.device_ptr(), sc.enc_conv_glu.device_ptr(), t_enc as u32, h_enc, &self.stream)?;
            self.kernels.launch_dw_conv1d_k9_silu(
                sc.enc_conv_glu.device_ptr(),
                layer.conv_dw_w_f32.device_ptr(),
                layer.conv_dw_b_f32.device_ptr(),
                sc.enc_conv_dw.device_ptr(),
                h3,
                h_enc,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(sc.enc_conv_dw.device_ptr(), &layer.conv_pw2, sc.enc_proj.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_residual_add(sc.enc_hidden.device_ptr(), sc.enc_proj.device_ptr(), sc.enc_hidden.device_ptr(), n_enc_elems, &self.stream)?;

            // Macaron FFN2 (0.5x residual)
            self.kernels.launch_rmsnorm(sc.enc_hidden.device_ptr(), layer.norm_ff2.device_ptr(), sc.enc_normed.device_ptr(), h3, h_enc, eps, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_normed.device_ptr(), &layer.ff2_gate, sc.enc_gate.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_normed.device_ptr(), &layer.ff2_up, sc.enc_up.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_silu_mul(sc.enc_gate.device_ptr(), sc.enc_up.device_ptr(), sc.enc_gate.device_ptr(), n_inter_elems, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_gate.device_ptr(), &layer.ff2_down, sc.enc_proj.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_residual_add_scaled(sc.enc_hidden.device_ptr(), sc.enc_proj.device_ptr(), sc.enc_hidden.device_ptr(), n_enc_elems, ff_scale, &self.stream)?;
        }

        // 3. Final Encoder RMSNorm + Encoder Bridge -> [T_enc, 1024]
        self.kernels.launch_rmsnorm(sc.enc_hidden.device_ptr(), self.enc_final_norm.device_ptr(), sc.enc_normed.device_ptr(), h3, h_enc, eps, &self.stream)?;
        self.kernels.launch_bf16_gemm(sc.enc_normed.device_ptr(), &self.encoder_bridge, sc.enc_bridge_out.device_ptr(), h3, false, &self.stream)?;

        // 4. Precompute cross-attention K (with k_norm!) & V for all decoder layers
        let dec_heads = dc.num_attention_heads as u32;
        let dec_hd = dc.head_dim as i32;
        let dec_eps = dc.rms_norm_eps;
        let max_enc = self.caches.max_enc_len as i32;
        let enc_len_i64 = t_enc as i64;
        self.dec_scratch
            .enc_len_dev
            .copy_from_host_async(&enc_len_i64.to_le_bytes(), &self.stream)?;

        for (i, layer) in self.dec_layers.iter().enumerate() {
            self.kernels.launch_w8_gemm(sc.enc_bridge_out.device_ptr(), &layer.cross_k, sc.cross_tmp_k.device_ptr(), h3, &self.stream)?;
            self.kernels.launch_rmsnorm(sc.cross_tmp_k.device_ptr(), layer.cross_k_norm.device_ptr(), sc.cross_tmp_k.device_ptr(), h3 * (dec_heads as i32), dec_hd, dec_eps, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.enc_bridge_out.device_ptr(), &layer.cross_v, sc.cross_tmp_v.device_ptr(), h3, &self.stream)?;
            let (ref ck_c, ref cv_c) = self.caches.cross_kv[i];
            self.kernels.launch_kv_write_batch(
                sc.cross_tmp_k.device_ptr(),
                sc.cross_tmp_v.device_ptr(),
                ck_c.device_ptr(),
                cv_c.device_ptr(),
                0,
                t_enc as u32,
                dec_heads,
                max_enc,
                dec_hd,
                &self.stream,
            )?;
        }

        self.stream.synchronize()?;
        drop(mel_bf16_host);
        Ok(t_enc)
    }

    /// Batched 6-token decoder prompt prefill -> returns first generated token ID.
    fn prefill_decoder_prompt(&mut self, prompt_ids: &[u32]) -> Result<u32, CohereAsrError> {
        let dc = &self.config.decoder_config;
        let m = prompt_ids.len();
        if m == 0 || m > self.dec_scratch.pf_cap {
            return Err(CohereAsrError::InvalidConfig(format!(
                "invalid decoder prompt length {m}"
            )));
        }
        let h = dc.hidden_size;
        let inter = dc.intermediate_size;
        let n_heads = dc.num_attention_heads as u32;
        let n_kv_heads = dc.num_key_value_heads as u32;
        let hd = dc.head_dim as i32;
        let n_kv_groups = dc.num_kv_groups() as i32;
        let max_dec = self.caches.max_dec_len as i32;
        let max_enc = self.caches.max_enc_len as i32;
        let eps = dc.rms_norm_eps;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        let tok_host: Vec<i64> = prompt_ids.iter().map(|&t| t as i64).collect();
        let tok_bytes = unsafe {
            std::slice::from_raw_parts(tok_host.as_ptr() as *const u8, tok_host.len() * 8)
        };
        self.dec_scratch
            .pf_tok_ids
            .copy_from_host_async(tok_bytes, &self.stream)?;

        let sc = &self.dec_scratch;
        let m_i32 = m as i32;
        let m_u32 = m as u32;

        self.kernels.launch_embed_lookup_batch(
            sc.pf_tok_ids.device_ptr(),
            self.dec_embed_tokens.device_ptr(),
            sc.pf_hidden.device_ptr(),
            m_u32,
            h as i32,
            &self.stream,
        )?;

        for (i, layer) in self.dec_layers.iter().enumerate() {
            // Self-Attention (PRE-RoPE QK-norm + RoPE + causal GQA)
            self.kernels.launch_rmsnorm(sc.pf_hidden.device_ptr(), layer.self_norm.device_ptr(), sc.pf_normed.device_ptr(), m_i32, h as i32, eps, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.pf_normed.device_ptr(), &layer.self_q, sc.pf_q.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.pf_normed.device_ptr(), &layer.self_k, sc.pf_k.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.pf_normed.device_ptr(), &layer.self_v, sc.pf_v.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_rmsnorm(sc.pf_q.device_ptr(), layer.self_q_norm.device_ptr(), sc.pf_q.device_ptr(), (m * n_heads as usize) as i32, hd, eps, &self.stream)?;
            self.kernels.launch_rmsnorm(sc.pf_k.device_ptr(), layer.self_k_norm.device_ptr(), sc.pf_k.device_ptr(), (m * n_kv_heads as usize) as i32, hd, eps, &self.stream)?;
            self.kernels.launch_rope_batch_inplace(sc.pf_q.device_ptr(), self.dec_rope_cos.device_ptr(), self.dec_rope_sin.device_ptr(), 0, m_u32, n_heads, hd, &self.stream)?;
            self.kernels.launch_rope_batch_inplace(sc.pf_k.device_ptr(), self.dec_rope_cos.device_ptr(), self.dec_rope_sin.device_ptr(), 0, m_u32, n_kv_heads, hd, &self.stream)?;

            let (ref sk_c, ref sv_c) = self.caches.self_kv[i];
            self.kernels.launch_kv_write_batch(sc.pf_k.device_ptr(), sc.pf_v.device_ptr(), sk_c.device_ptr(), sv_c.device_ptr(), 0, m_u32, n_kv_heads, max_dec, hd, &self.stream)?;
            self.kernels.launch_causal_prefill_gqa(sc.pf_q.device_ptr(), sk_c.device_ptr(), sv_c.device_ptr(), sc.pf_attn.device_ptr(), 0, m_u32, n_heads, n_kv_groups, max_dec, hd as u32, inv_sqrt_d, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.pf_attn.device_ptr(), &layer.self_o, sc.pf_proj.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_residual_add(sc.pf_hidden.device_ptr(), sc.pf_proj.device_ptr(), sc.pf_hidden.device_ptr(), (m * h) as i32, &self.stream)?;

            // Cross-Attention over precomputed encoder KV cache
            self.kernels.launch_rmsnorm(sc.pf_hidden.device_ptr(), layer.cross_norm.device_ptr(), sc.pf_normed.device_ptr(), m_i32, h as i32, eps, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.pf_normed.device_ptr(), &layer.cross_q, sc.pf_q.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_rmsnorm(sc.pf_q.device_ptr(), layer.cross_q_norm.device_ptr(), sc.pf_q.device_ptr(), (m * n_heads as usize) as i32, hd, eps, &self.stream)?;
            let (ref ck_c, ref cv_c) = self.caches.cross_kv[i];
            self.kernels.launch_cross_attn(
                sc.pf_q.device_ptr(),
                ck_c.device_ptr(),
                cv_c.device_ptr(),
                sc.pf_attn.device_ptr(),
                sc.enc_len_dev.device_ptr(),
                m_u32,
                n_heads,
                max_enc,
                inv_sqrt_d,
                &self.stream,
            )?;
            self.kernels.launch_w8_gemm(sc.pf_attn.device_ptr(), &layer.cross_o, sc.pf_proj.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_residual_add(sc.pf_hidden.device_ptr(), sc.pf_proj.device_ptr(), sc.pf_hidden.device_ptr(), (m * h) as i32, &self.stream)?;

            // SwiGLU FFN
            self.kernels.launch_rmsnorm(sc.pf_hidden.device_ptr(), layer.ffn_norm.device_ptr(), sc.pf_normed.device_ptr(), m_i32, h as i32, eps, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.pf_normed.device_ptr(), &layer.ffn_gate, sc.pf_gate.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.pf_normed.device_ptr(), &layer.ffn_up, sc.pf_up.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_silu_mul(sc.pf_gate.device_ptr(), sc.pf_up.device_ptr(), sc.pf_gate.device_ptr(), (m * inter) as i32, &self.stream)?;
            self.kernels.launch_w8_gemm(sc.pf_gate.device_ptr(), &layer.ffn_down, sc.pf_proj.device_ptr(), m_i32, &self.stream)?;
            self.kernels.launch_residual_add(sc.pf_hidden.device_ptr(), sc.pf_proj.device_ptr(), sc.pf_hidden.device_ptr(), (m * h) as i32, &self.stream)?;
        }

        let last_hidden_ptr = sc.pf_hidden.device_ptr() + ((m - 1) * h * 2) as u64;
        self.kernels.launch_rmsnorm(last_hidden_ptr, self.dec_final_norm.device_ptr(), sc.normed.device_ptr(), 1, h as i32, eps, &self.stream)?;
        self.kernels.launch_lmhead_argmax(
            sc.normed.device_ptr(),
            &self.dec_lm_head,
            sc.lm_blk_vals.device_ptr(),
            sc.lm_blk_idxs.device_ptr(),
            sc.dec_next.device_ptr(),
            &self.stream,
        )?;

        let mut first_buf = [0u8; 8];
        sc.dec_next.copy_to_host_async(&mut first_buf, &self.stream)?;
        self.stream.synchronize()?;
        drop(tok_host);
        Ok(i64::from_le_bytes(first_buf) as u32)
    }

    /// Transcribe mono 16 kHz audio with full phase timing (`mel / encoder / prefill / decode`).
    pub fn transcribe_detailed(
        &mut self,
        audio_16k: &[f32],
        lang_hint: Option<&str>,
        mode: CohereTranscriptMode,
        max_new_tokens: usize,
    ) -> Result<CohereAsr2Output, CohereAsrError> {
        self.device.bind_to_thread()?;
        if self.step4_graph.is_none() {
            self.capture_step4_graph()?;
        }

        let t_total = Instant::now();
        let t_mel = Instant::now();
        let mel = self.mel_extractor.extract(audio_16k);
        let mel_ms = t_mel.elapsed().as_secs_f64() * 1000.0;

        let t_gpu = Instant::now();
        let t_enc = Instant::now();
        let t_enc_frames = self.run_encoder_and_cross_kv(&mel)?;
        let encoder_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let prompt_ids = build_cohere_prompt_tokens(&self.tokenizer, lang_hint, mode)?;
        if prompt_ids.len() + max_new_tokens + 4 > self.caches.max_dec_len {
            return Err(CohereAsrError::InvalidConfig(format!(
                "prompt ({}) + max_new_tokens ({max_new_tokens}) + 4 exceeds max_dec_len ({})",
                prompt_ids.len(),
                self.caches.max_dec_len
            )));
        }

        let t_pf = Instant::now();
        let first_tok = self.prefill_decoder_prompt(&prompt_ids)?;
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let eos_id = self.config.eos_token_id;
        let t_dec = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens > 0 && first_tok != eos_id {
            generated.push(first_tok);
            if generated.len() < max_new_tokens {
                let seed_tok = first_tok as i64;
                let seed_pos = prompt_ids.len() as i64;
                let i64_bytes = |v: &i64| -> &[u8] {
                    unsafe { std::slice::from_raw_parts(v as *const i64 as *const u8, 8) }
                };
                self.dec_scratch
                    .dec_tok
                    .copy_from_host_async(i64_bytes(&seed_tok), &self.stream)?;
                self.dec_scratch
                    .dec_pos
                    .copy_from_host_async(i64_bytes(&seed_pos), &self.stream)?;

                let mut burst_bytes = [0u8; 32];
                while generated.len() < max_new_tokens {
                    let Some(ref exec) = self.step4_graph else {
                        break;
                    };
                    exec.launch(&self.stream)?;
                    self.dec_scratch
                        .unroll_out
                        .copy_to_host_async(&mut burst_bytes, &self.stream)?;
                    self.stream.synchronize()?;

                    let mut hit_eos = false;
                    for slot in 0..4 {
                        let off = slot * 8;
                        let tok =
                            i64::from_le_bytes(burst_bytes[off..off + 8].try_into().unwrap()) as u32;
                        if tok == eos_id {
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

        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| CohereAsrError::Tokenizer(e.to_string()))?
            .trim()
            .to_string();

        Ok(CohereAsr2Output {
            text,
            mel_ms,
            encoder_ms,
            prefill_ms,
            decode_ms,
            gpu_ms,
            total_ms,
            encoder_frames: t_enc_frames,
            generated_tokens: generated.len(),
        })
    }

    /// Transcribe mono 16 kHz audio, returning `(text, total_ms)`.
    pub fn transcribe(
        &mut self,
        audio_16k: &[f32],
        lang_hint: Option<&str>,
        mode: CohereTranscriptMode,
    ) -> Result<(String, f64), CohereAsrError> {
        let out = self.transcribe_detailed(audio_16k, lang_hint, mode, 160)?;
        Ok((out.text, out.total_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3_asr::read_wav_mono_resampled;
    use crate::safetensors::find_hf_cached_file;
    use std::path::PathBuf;

    #[test]
    fn verifies_all_tensors_for_both_cohere_2b_and_nano_and_prompt_tokens() {
        for (repo, exp_enc_layers, exp_dec_layers, exp_enc_h, exp_tensors) in [
            ("models--CohereLabs--cohere-transcribe-2.0", 48usize, 8usize, 1280usize, 1827usize),
            ("models--CohereLabs--cohere-transcribe-2.0-nano", 24usize, 4usize, 768usize, 939usize),
        ] {
            let Some(cfg_path) = find_hf_cached_file(repo, "config.json") else {
                eprintln!("Skipping {repo}: config.json not in HF cache");
                continue;
            };
            let Some(st_path) = find_hf_cached_file(repo, "model.safetensors") else {
                continue;
            };
            let Some(tok_path) = find_hf_cached_file(repo, "tokenizer.json") else {
                continue;
            };

            let cfg = CohereAsr2Config::from_file(&cfg_path).expect("parse Cohere 2.0 config");
            assert_eq!(cfg.model_type, "cohere_asr_v2");
            assert_eq!(cfg.encoder_config.num_hidden_layers, exp_enc_layers);
            assert_eq!(cfg.encoder_config.hidden_size, exp_enc_h);
            assert_eq!(cfg.decoder_config.num_hidden_layers, exp_dec_layers);
            assert_eq!(cfg.decoder_config.hidden_size, 1024);
            assert_eq!(cfg.decoder_config.num_attention_heads, 8);
            assert_eq!(cfg.decoder_config.num_key_value_heads, 4);
            assert_eq!(cfg.eos_token_id, 3);
            assert_eq!(cfg.expected_tensor_count(), exp_tensors);

            let hdr = SafeTensorsHeader::read_header_only(&st_path).expect("read safetensors header");
            let report = verify_cohere_asr_safetensors(&cfg, &hdr).expect("verify all tensors");
            assert_eq!(report.total_tensors, exp_tensors);
            assert!(report.total_parameters > 300_000_000);

            // Verify exact Clean & Verbatim English prompt token IDs match CohereAsrV2Processor
            let tok = Tokenizer::from_file(&tok_path).expect("load Cohere tokenizer.json");
            let clean_en = build_cohere_prompt_tokens(&tok, Some("English"), CohereTranscriptMode::Clean)
                .expect("build clean en prompt");
            let verb_en = build_cohere_prompt_tokens(&tok, Some("en"), CohereTranscriptMode::Verbatim)
                .expect("build verbatim en prompt");
            let auto_clean = build_cohere_prompt_tokens(&tok, Some("Auto"), CohereTranscriptMode::Clean)
                .expect("build auto clean prompt");
            assert_eq!(clean_en, vec![13764, 7, 4, 5, 222, 62]);
            assert_eq!(verb_en, vec![13764, 7, 4, 5, 221, 62]);
            assert_eq!(auto_clean, vec![13764, 7, 4, 5, 222, 21]);
        }
    }

    #[test]
    fn cohere_mel_extractor_produces_standardized_128_bin_features() {
        let ext = CohereMelExtractor::default();
        // 1.0 s 440 Hz tone + harmonic -> 100 frames x 128 bins
        let wav: Vec<f32> = (0..16_000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * 1320.0 * t).sin()
            })
            .collect();
        let feat = ext.extract(&wav);
        assert_eq!(feat.num_frames, 100);
        assert_eq!(feat.num_mels, 128);
        assert_eq!(feat.data.len(), 12_800);
        assert!(feat.data.iter().all(|v| v.is_finite()));

        // Each mel bin must be approximately zero-mean after standardization
        for m in 0..128 {
            let mean: f32 =
                (0..feat.num_frames).map(|t| feat.data[t * 128 + m]).sum::<f32>() / feat.num_frames as f32;
            assert!(mean.abs() < 1e-4, "mel bin {m} mean {mean} not zero");
        }
    }

    fn discover_rock_minus6db_wav() -> Option<PathBuf> {
        let override_dir = std::env::var_os("VOICE_ASR_BENCH_DIR")?;
        let p = PathBuf::from(override_dir).join("proc_loopback_test/stress_dfn16/rock_snr_-6db.wav");
        p.is_file().then_some(p)
    }

    #[test]
    #[ignore = "GPU E2E Cohere Transcribe 2.0 (2B & Nano) rock -6dB benchmark: run only with GPU token"]
    fn gpu_e2e_cohere_transcribe_2_and_nano_rock_minus6db() {
        use crate::cuda_driver::CudaDriver;

        let wav_path = discover_rock_minus6db_wav().expect("rock_snr_-6db.wav not found");
        let (wav, _) = read_wav_mono_resampled(&wav_path, 16_000).expect("read rock_snr_-6db.wav");
        let driver = CudaDriver::load_and_init().expect("load nvcuda.dll");
        let device = CudaDevice::new(driver, 0).expect("retain CUDA primary context");
        let props = device.properties().clone();

        for (label, repo) in [
            ("Cohere-2.0-Nano", "models--CohereLabs--cohere-transcribe-2.0-nano"),
            ("Cohere-2.0-2B", "models--CohereLabs--cohere-transcribe-2.0"),
        ] {
            let Some(cfg_path) = find_hf_cached_file(repo, "config.json") else {
                eprintln!("Skipping {label}: not cached");
                continue;
            };
            let snap_dir = cfg_path.parent().unwrap();
            let (free_before, total_vram) = device.mem_info().expect("cuMemGetInfo_v2 before load");

            let t_load = Instant::now();
            let mut engine = CohereAsr2GpuEngine::load_from_snapshot_dir_ptx(
                Arc::clone(&device),
                snap_dir,
                512,
                512,
            )
            .unwrap_or_else(|e| panic!("load {label} failed: {e}"));
            let load_s = t_load.elapsed().as_secs_f64();
            let (free_after, _) = device.mem_info().expect("cuMemGetInfo_v2 after load");
            let vram_mb = free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
            let total_mb = total_vram as f64 / (1024.0 * 1024.0);

            // Warmup (untimed)
            let _ = engine
                .transcribe_detailed(&wav, Some("en"), CohereTranscriptMode::Clean, 128)
                .expect("warmup");

            let clean = engine
                .transcribe_detailed(&wav, Some("en"), CohereTranscriptMode::Clean, 128)
                .expect("transcribe clean");
            let verb = engine
                .transcribe_detailed(&wav, Some("en"), CohereTranscriptMode::Verbatim, 128)
                .expect("transcribe verbatim");
            let auto_out = engine
                .transcribe_detailed(&wav, None, CohereTranscriptMode::Clean, 128)
                .expect("transcribe auto");

            eprintln!(
                "[Pure-Rust {label} GPU] Device: {} ({}), loaded in {:.2}s, VRAM={:.1} MB / {:.0} MB",
                props.name, engine.kernels.arch_target, load_s, vram_mb, total_mb
            );
            eprintln!(
                "  [rock_-6dB clean   ] gpu={:5.1}ms (enc={:5.1}, pf={:4.1}, dec={:5.1}) mel={:4.1}ms tot={:5.1}ms | tok={}/{} | {:?}",
                clean.gpu_ms, clean.encoder_ms, clean.prefill_ms, clean.decode_ms, clean.mel_ms, clean.total_ms,
                clean.encoder_frames, clean.generated_tokens, clean.text
            );
            eprintln!(
                "  [rock_-6dB verbatim] gpu={:5.1}ms (enc={:5.1}, pf={:4.1}, dec={:5.1}) mel={:4.1}ms tot={:5.1}ms | tok={}/{} | {:?}",
                verb.gpu_ms, verb.encoder_ms, verb.prefill_ms, verb.decode_ms, verb.mel_ms, verb.total_ms,
                verb.encoder_frames, verb.generated_tokens, verb.text
            );
            eprintln!(
                "  [rock_-6dB auto    ] gpu={:5.1}ms (enc={:5.1}, pf={:4.1}, dec={:5.1}) mel={:4.1}ms tot={:5.1}ms | tok={}/{} | {:?}",
                auto_out.gpu_ms, auto_out.encoder_ms, auto_out.prefill_ms, auto_out.decode_ms, auto_out.mel_ms, auto_out.total_ms,
                auto_out.encoder_frames, auto_out.generated_tokens, auto_out.text
            );

            let lower = clean.text.to_lowercase();
            assert!(
                lower.contains("thunder") && lower.contains("electric crowd"),
                "{label} rock_-6dB transcript mismatch: {:?}",
                clean.text
            );
            drop(engine);
        }
    }
}
