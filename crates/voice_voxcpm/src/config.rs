//! Configuration structures, error types, and pure-Rust tokenizer for `openbmb/VoxCPM2`.
//!
//! Parses real cached `models--openbmb--VoxCPM2/config.json` and `tokenizer.json` with exact
//! `mask_multichar_chinese_tokens` single-character CJK splitting.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use tokenizers::Tokenizer;

use voice_ai::cuda_driver::CudaError;
use voice_ai::pth_reader::PthError;
use voice_ai::safetensors::SafeTensorsError;

use crate::weights::precompute_minicpm4_longrope;

// ---------------------------------------------------------------------------
// VoxCPM2 Special Tokens & Defaults

pub const AUDIO_START_TOKEN: i32 = 101;
pub const AUDIO_END_TOKEN: i32 = 102;
pub const REF_AUDIO_START_TOKEN: i32 = 103;
pub const REF_AUDIO_END_TOKEN: i32 = 104;

/// Winning `#78` KV cache length (saves 252 MB VRAM & 8x faster attention scan vs 8192).
pub const DEFAULT_KV_MAX_LEN: usize = 1024;

// ---------------------------------------------------------------------------
// Errors

#[derive(Debug)]
pub enum AudioVaeError {
    Pth(PthError),
    Cuda(CudaError),
    InvalidWeights(String),
    InvalidArgument(String),
}

impl fmt::Display for AudioVaeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pth(e) => write!(f, "AudioVAE pth error: {e}"),
            Self::Cuda(e) => write!(f, "AudioVAE CUDA error: {e}"),
            Self::InvalidWeights(msg) => write!(f, "AudioVAE invalid weights: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "AudioVAE invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for AudioVaeError {}

impl From<PthError> for AudioVaeError {
    fn from(e: PthError) -> Self {
        Self::Pth(e)
    }
}

impl From<CudaError> for AudioVaeError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

#[derive(Debug)]
pub enum VoxCpm2Error {
    Io(std::io::Error),
    Json(serde_json::Error),
    ConfigInvalid(String),
    Tokenizer(String),
    SafeTensors(SafeTensorsError),
    AudioVae(AudioVaeError),
    Cuda(CudaError),
}

impl fmt::Display for VoxCpm2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "VoxCPM2 I/O error: {e}"),
            Self::Json(e) => write!(f, "VoxCPM2 JSON error: {e}"),
            Self::ConfigInvalid(msg) => write!(f, "VoxCPM2 invalid config: {msg}"),
            Self::Tokenizer(msg) => write!(f, "VoxCPM2 tokenizer error: {msg}"),
            Self::SafeTensors(e) => write!(f, "VoxCPM2 safetensors error: {e}"),
            Self::AudioVae(e) => write!(f, "VoxCPM2 AudioVAE error: {e}"),
            Self::Cuda(e) => write!(f, "VoxCPM2 CUDA error: {e}"),
        }
    }
}

impl std::error::Error for VoxCpm2Error {}

impl From<std::io::Error> for VoxCpm2Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for VoxCpm2Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
impl From<SafeTensorsError> for VoxCpm2Error {
    fn from(e: SafeTensorsError) -> Self {
        Self::SafeTensors(e)
    }
}
impl From<AudioVaeError> for VoxCpm2Error {
    fn from(e: AudioVaeError) -> Self {
        Self::AudioVae(e)
    }
}
impl From<CudaError> for VoxCpm2Error {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

// ---------------------------------------------------------------------------
// AudioVAEV2 Config

#[derive(Debug, Clone, Deserialize)]
pub struct AudioVaeConfig {
    #[serde(default = "default_encoder_dim")]
    pub encoder_dim: usize,
    #[serde(default = "default_encoder_rates")]
    pub encoder_rates: Vec<usize>,
    #[serde(default = "default_latent_dim")]
    pub latent_dim: usize,
    #[serde(default = "default_decoder_dim")]
    pub decoder_dim: usize,
    #[serde(default = "default_decoder_rates")]
    pub decoder_rates: Vec<usize>,
    #[serde(default = "default_true")]
    pub depthwise: bool,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    #[serde(default = "default_out_sample_rate")]
    pub out_sample_rate: usize,
    #[serde(default = "default_sr_bins")]
    pub sr_bin_boundaries: Option<Vec<i32>>,
}

fn default_encoder_dim() -> usize {
    128
}
fn default_encoder_rates() -> Vec<usize> {
    vec![2, 5, 8, 8]
}
fn default_latent_dim() -> usize {
    64
}
fn default_decoder_dim() -> usize {
    2048
}
fn default_decoder_rates() -> Vec<usize> {
    vec![8, 6, 5, 2, 2, 2]
}
fn default_true() -> bool {
    true
}
fn default_sample_rate() -> usize {
    16000
}
fn default_out_sample_rate() -> usize {
    48000
}
fn default_sr_bins() -> Option<Vec<i32>> {
    Some(vec![20000, 30000, 40000])
}

impl Default for AudioVaeConfig {
    fn default() -> Self {
        Self {
            encoder_dim: default_encoder_dim(),
            encoder_rates: default_encoder_rates(),
            latent_dim: default_latent_dim(),
            decoder_dim: default_decoder_dim(),
            decoder_rates: default_decoder_rates(),
            depthwise: true,
            sample_rate: default_sample_rate(),
            out_sample_rate: default_out_sample_rate(),
            sr_bin_boundaries: default_sr_bins(),
        }
    }
}

impl AudioVaeConfig {
    /// Encoder downsampling factor (`2 * 5 * 8 * 8 = 640` samples @ 16 kHz = 40 ms/frame).
    pub fn hop_length(&self) -> usize {
        self.encoder_rates.iter().copied().product::<usize>().max(1)
    }

    /// Decoder upsampling factor (`8 * 6 * 5 * 2 * 2 * 2 = 1920` samples @ 48 kHz = 40 ms/frame).
    pub fn decode_chunk_size(&self) -> usize {
        self.decoder_rates.iter().copied().product::<usize>().max(1)
    }

    /// Exact PyTorch `torch.bucketize(sr, boundaries, right=False)` bucket index.
    pub fn sr_bucket_index(sr: i32, boundaries: &[i32]) -> usize {
        boundaries.partition_point(|&b| b < sr)
    }
}

// ---------------------------------------------------------------------------
// VoxCPM2 Model Config (`openbmb/VoxCPM2/config.json`)

#[derive(Debug, Clone, Deserialize)]
pub struct LongRopeScalingConfig {
    #[serde(rename = "type", default)]
    pub rope_type: String,
    pub long_factor: Vec<f64>,
    pub short_factor: Vec<f64>,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MiniCpm4Config {
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    #[serde(default)]
    pub kv_channels: Option<usize>,
    pub rope_scaling: LongRopeScalingConfig,
    pub vocab_size: usize,
    #[serde(default = "default_true")]
    pub use_mup: bool,
    #[serde(default = "default_one_f32")]
    pub scale_emb: f32,
    #[serde(default = "default_dim_model_base")]
    pub dim_model_base: usize,
    #[serde(default = "default_scale_depth")]
    pub scale_depth: f32,
}

fn default_one_f32() -> f32 {
    1.0
}
fn default_dim_model_base() -> usize {
    256
}
fn default_scale_depth() -> f32 {
    1.4
}

impl MiniCpm4Config {
    pub fn head_dim(&self) -> usize {
        self.kv_channels
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim()
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim()
    }

    pub fn num_kv_groups(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads.max(1)
    }

    pub fn mup_residual_scale(&self, num_layers: usize) -> f32 {
        if self.use_mup {
            self.scale_depth / (num_layers as f32).sqrt()
        } else {
            1.0
        }
    }

    pub fn precompute_longrope(&self, table_len: usize) -> Result<(Vec<f32>, Vec<f32>), VoxCpm2Error> {
        precompute_minicpm4_longrope(
            self.head_dim(),
            self.rope_theta,
            self.max_position_embeddings,
            self.rope_scaling.original_max_position_embeddings,
            &self.rope_scaling.short_factor,
            &self.rope_scaling.long_factor,
            table_len,
        )
        .map_err(VoxCpm2Error::ConfigInvalid)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoxCpmEncoderConfig {
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub kv_channels: Option<usize>,
}

impl VoxCpmEncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.kv_channels
            .unwrap_or_else(|| self.hidden_dim / self.num_heads.max(1))
    }
    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CfmConfig {
    #[serde(default = "default_sigma_min")]
    pub sigma_min: f32,
    #[serde(default = "default_euler")]
    pub solver: String,
    #[serde(default = "default_log_norm")]
    pub t_scheduler: String,
    #[serde(default = "default_cfg_rate")]
    pub inference_cfg_rate: f32,
}

fn default_sigma_min() -> f32 {
    1e-6
}
fn default_euler() -> String {
    "euler".to_string()
}
fn default_log_norm() -> String {
    "log-norm".to_string()
}
fn default_cfg_rate() -> f32 {
    2.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct VoxCpmDitConfig {
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub kv_channels: Option<usize>,
    #[serde(default, alias = "mean_mode")]
    pub dit_mean_mode: bool,
    pub cfm_config: CfmConfig,
}

impl VoxCpmDitConfig {
    pub fn head_dim(&self) -> usize {
        self.kv_channels
            .unwrap_or_else(|| self.hidden_dim / self.num_heads.max(1))
    }
    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim()
    }
}

/// Complete deserialized `openbmb/VoxCPM2/config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct VoxCpm2Config {
    #[serde(default)]
    pub architecture: String,
    pub lm_config: MiniCpm4Config,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_feat_dim")]
    pub feat_dim: usize,
    #[serde(default = "default_sq_latent_dim")]
    pub scalar_quantization_latent_dim: usize,
    #[serde(default = "default_sq_scale")]
    pub scalar_quantization_scale: usize,
    #[serde(default = "default_res_layers")]
    pub residual_lm_num_layers: usize,
    #[serde(default)]
    pub residual_lm_no_rope: bool,
    pub encoder_config: VoxCpmEncoderConfig,
    pub dit_config: VoxCpmDitConfig,
    #[serde(default)]
    pub audio_vae_config: Option<AudioVaeConfig>,
    #[serde(default = "default_max_length")]
    pub max_length: usize,
}

fn default_patch_size() -> usize {
    4
}
fn default_feat_dim() -> usize {
    64
}
fn default_sq_latent_dim() -> usize {
    512
}
fn default_sq_scale() -> usize {
    9
}
fn default_res_layers() -> usize {
    8
}
fn default_max_length() -> usize {
    8192
}

impl VoxCpm2Config {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, VoxCpm2Error> {
        let txt = fs::read_to_string(path)?;
        Self::from_json_str(&txt)
    }

    pub fn from_json_str(json: &str) -> Result<Self, VoxCpm2Error> {
        let cfg: Self = serde_json::from_str(json)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn audio_vae(&self) -> AudioVaeConfig {
        self.audio_vae_config.clone().unwrap_or_default()
    }

    pub fn validate(&self) -> Result<(), VoxCpm2Error> {
        if self.lm_config.hidden_size == 0 || self.lm_config.num_hidden_layers == 0 {
            return Err(VoxCpm2Error::ConfigInvalid("zero lm hidden/layers".into()));
        }
        if self.lm_config.num_attention_heads % self.lm_config.num_key_value_heads != 0 {
            return Err(VoxCpm2Error::ConfigInvalid(
                "lm num_attention_heads not divisible by num_key_value_heads".into(),
            ));
        }
        if self.encoder_config.num_heads % self.lm_config.num_key_value_heads != 0
            || self.dit_config.num_heads % self.lm_config.num_key_value_heads != 0
        {
            return Err(VoxCpm2Error::ConfigInvalid(
                "encoder/dit num_heads not divisible by num_key_value_heads".into(),
            ));
        }
        if self.lm_config.hidden_size % 128 != 0
            || self.lm_config.intermediate_size % 128 != 0
            || self.encoder_config.hidden_dim % 128 != 0
            || self.encoder_config.ffn_dim % 128 != 0
        {
            return Err(VoxCpm2Error::ConfigInvalid(
                "LM & LocEnc transformer dims must be multiples of 128 for W4-MSE kernels".into(),
            ));
        }
        if self.patch_size == 0 || self.feat_dim == 0 {
            return Err(VoxCpm2Error::ConfigInvalid("zero patch_size or feat_dim".into()));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust VoxCPM2 Tokenizer (`mask_multichar_chinese_tokens`)

/// Pure-Rust tokenizer matching `VoxCPM2`'s `mask_multichar_chinese_tokens(LlamaTokenizerFast)`
/// token-for-token across English, Chinese (single-char split), Thai, Japanese, and 30 languages.
pub struct VoxCpm2Tokenizer {
    inner: Tokenizer,
    multichar_chinese: HashSet<String>,
    unk_id: i32,
}

impl VoxCpm2Tokenizer {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, VoxCpm2Error> {
        let inner = Tokenizer::from_file(path).map_err(|e| VoxCpm2Error::Tokenizer(e.to_string()))?;
        let vocab = inner.get_vocab(true);
        let mut multichar_chinese = HashSet::new();
        for token in vocab.keys() {
            if token.chars().count() >= 2
                && token.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
            {
                multichar_chinese.insert(token.clone());
            }
        }
        let unk_id = inner.token_to_id("<unk>").unwrap_or(0) as i32;
        Ok(Self {
            inner,
            multichar_chinese,
            unk_id,
        })
    }

    /// Encode text into VoxCPM2 token IDs without BOS/EOS, splitting any multi-character pure CJK
    /// token into single-character IDs (matching `mask_multichar_chinese_tokens`).
    pub fn encode_text(&self, text: &str) -> Result<Vec<i32>, VoxCpm2Error> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| VoxCpm2Error::Tokenizer(e.to_string()))?;
        let tokens = enc.get_tokens();
        let ids = enc.get_ids();
        let mut out = Vec::with_capacity(ids.len() + 8);
        let mut char_buf = [0u8; 4];
        for (tok, &id) in tokens.iter().zip(ids.iter()) {
            let clean = tok.replace('\u{2581}', "");
            if self.multichar_chinese.contains(&clean) {
                for ch in clean.chars() {
                    let s = ch.encode_utf8(&mut char_buf);
                    let cid = self.inner.token_to_id(s).map(|v| v as i32).unwrap_or(self.unk_id);
                    out.push(cid);
                }
            } else {
                out.push(id as i32);
            }
        }
        Ok(out)
    }

    /// Decode token IDs back into a UTF-8 string (useful for tokenizer round-trip checks).
    pub fn decode_ids(&self, ids: &[i32]) -> Result<String, VoxCpm2Error> {
        let u32_ids: Vec<u32> = ids.iter().map(|&v| v as u32).collect();
        self.inner
            .decode(&u32_ids, true)
            .map_err(|e| VoxCpm2Error::Tokenizer(e.to_string()))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn multichar_chinese_count(&self) -> usize {
        self.multichar_chinese.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_ai::safetensors::find_hf_cached_file;

    #[test]
    fn audiovae_config_and_sr_bucketize() {
        let cfg = AudioVaeConfig::default();
        assert_eq!(cfg.hop_length(), 640);
        assert_eq!(cfg.decode_chunk_size(), 1920);
        assert_eq!(cfg.sample_rate, 16000);
        assert_eq!(cfg.out_sample_rate, 48000);

        let bins = [20000, 30000, 40000];
        assert_eq!(AudioVaeConfig::sr_bucket_index(16000, &bins), 0);
        assert_eq!(AudioVaeConfig::sr_bucket_index(20000, &bins), 0);
        assert_eq!(AudioVaeConfig::sr_bucket_index(24000, &bins), 1);
        assert_eq!(AudioVaeConfig::sr_bucket_index(32000, &bins), 2);
        assert_eq!(AudioVaeConfig::sr_bucket_index(48000, &bins), 3);
    }

    #[test]
    fn parses_real_voxcpm2_config_and_longrope_tables() {
        let Some(cfg_path) = find_hf_cached_file("models--openbmb--VoxCPM2", "config.json") else {
            eprintln!("Skipping VoxCPM2 config test: config.json not found in HF cache");
            return;
        };
        let cfg = VoxCpm2Config::from_file(&cfg_path).expect("parse real VoxCPM2 config.json");
        assert_eq!(cfg.architecture, "voxcpm2");
        assert_eq!(cfg.lm_config.hidden_size, 2048);
        assert_eq!(cfg.lm_config.intermediate_size, 6144);
        assert_eq!(cfg.lm_config.num_hidden_layers, 28);
        assert_eq!(cfg.lm_config.num_attention_heads, 16);
        assert_eq!(cfg.lm_config.num_key_value_heads, 2);
        assert_eq!(cfg.lm_config.head_dim(), 128);
        assert_eq!(cfg.lm_config.q_dim(), 2048);
        assert_eq!(cfg.lm_config.kv_dim(), 256);
        assert_eq!(cfg.lm_config.vocab_size, 73448);
        assert!(!cfg.lm_config.use_mup);
        assert_eq!(cfg.residual_lm_num_layers, 8);
        assert!(cfg.residual_lm_no_rope);
        assert_eq!(cfg.patch_size, 4);
        assert_eq!(cfg.feat_dim, 64);
        assert_eq!(cfg.scalar_quantization_latent_dim, 512);
        assert_eq!(cfg.scalar_quantization_scale, 9);
        assert_eq!(cfg.encoder_config.hidden_dim, 1024);
        assert_eq!(cfg.encoder_config.q_dim(), 2048);
        assert_eq!(cfg.encoder_config.num_layers, 12);
        assert_eq!(cfg.dit_config.hidden_dim, 1024);
        assert_eq!(cfg.dit_config.q_dim(), 2048);
        assert_eq!(cfg.dit_config.num_layers, 12);
        assert!(!cfg.dit_config.dit_mean_mode);

        let (cos, sin) = cfg
            .lm_config
            .precompute_longrope(DEFAULT_KV_MAX_LEN)
            .expect("precompute LongRoPE");
        assert_eq!(cos.len(), DEFAULT_KV_MAX_LEN * 64);
        assert_eq!(sin.len(), DEFAULT_KV_MAX_LEN * 64);
        for i in 0..64 {
            assert!((cos[i] - 1.0).abs() < 1e-6);
            assert!(sin[i].abs() < 1e-6);
        }
        let expected_ang0 = 1.0f64 / cfg.lm_config.rope_scaling.short_factor[0];
        assert!((cos[64] - expected_ang0.cos() as f32).abs() < 1e-6);
        assert!((sin[64] - expected_ang0.sin() as f32).abs() < 1e-6);
    }

    #[test]
    fn real_voxcpm2_tokenizer_matches_python_multichar_chinese_split() {
        let Some(tok_path) = find_hf_cached_file("models--openbmb--VoxCPM2", "tokenizer.json")
        else {
            eprintln!("Skipping VoxCPM2 tokenizer test: tokenizer.json not found in HF cache");
            return;
        };
        let tok = VoxCpm2Tokenizer::from_file(&tok_path).expect("load VoxCPM2 tokenizer.json");
        assert_eq!(tok.vocab_size(), 73448);
        assert!(tok.multichar_chinese_count() > 1000);

        // Golden token IDs verified against Python `mask_multichar_chinese_tokens(LlamaTokenizerFast)`
        assert_eq!(tok.encode_text("Hello world!").unwrap(), vec![21045, 2809, 73]);
        assert_eq!(
            tok.encode_text("你好世界").unwrap(),
            vec![59320, 59496, 59495, 59792, 59868]
        );
        assert_eq!(
            tok.encode_text("สวัสดีครับ").unwrap(),
            vec![
                59320, 1313, 1273, 1259, 1313, 1273, 1256, 63808, 1313, 1273, 1259, 1313, 1273,
                1237, 1313, 1273, 1270, 1313, 1273, 1221, 63354, 63808, 1313, 1273, 1243
            ]
        );
        assert_eq!(
            tok.encode_text("おはようございます").unwrap(),
            vec![59320, 63114, 61579, 62678, 62158, 70244, 71369, 61340, 32902]
        );
        assert_eq!(
            tok.encode_text("Hello 你好 123").unwrap(),
            vec![21045, 59320, 59496, 59495, 59320, 59345, 59349, 59362]
        );
        // Round-trip decode check
        let ids = tok.encode_text("Hello world!").unwrap();
        assert_eq!(tok.decode_ids(&ids).unwrap(), "Hello world!");
    }
}
