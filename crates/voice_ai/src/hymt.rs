//! Pure-Rust `tencent/HY-MT1.5-1.8B` (`HunYuanDenseV1ForCausalLM`) end-to-end runtime.
//!
//! Provides:
//! - [`HyMtConfig`]: `config.json` parser, validator, exact HunYuan NTK-alpha RoPE frequency table,
//!   and GPU VRAM footprint estimator.
//! - HunYuan chat template formatter matching `chat_template.jinja` byte-for-byte, plus official
//!   Tencent HY-MT1.5 translation & Terminology Intervention prompt builders.
//! - [`HyMtTokenizer`]: Pure-Rust HuggingFace `tokenizers` (`fancy-regex`) wrapper for `tokenizer.json`.
//! - [`HyMtGpuEngine`]: Complete 100% pure-Rust GPU translator wired to [`crate::cuda_driver`] and
//!   [`crate::kernels`] using the winning zero-degradation precision profile:
//!   **W8A16 backbone + W8 fused SwiGLU + W4-MSE fused `lm_head` 2-stage GPU argmax +
//!   post-RoPE QK-norm + static KV-cache GQA attention + `step4_graph` (4-token unrolled CUDA Graph)**.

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
    CoreKernels, PackedQuantLinear, QuantLinearGpu, QuantPackJob, W4LinearGpu, W8LinearGpu,
};
use crate::safetensors::{DType, SafeTensorsError, SafeTensorsFile};

pub use crate::kernels::{
    dequantize_w4a16_g128_cpu, dequantize_w8a16_cpu, PackedW4Linear, PackedW8Linear,
};

/// Secondary EOS token (`<｜hy_end▁of▁sentence｜>`) honored alongside `eos_token_id` (`120020`).
pub const HY_EOS_ALT_ID: u32 = 120001;

// ---------------------------------------------------------------------------
// Special Tokens & Chat Template Constants (HY-MT1.5-1.8B)

pub const HY_BOS_TOKEN: &str = "<｜hy_begin▁of▁sentence｜>";
pub const HY_EOS_TOKEN: &str = "<｜hy_place▁holder▁no▁2｜>";
pub const HY_SYS_END_TOKEN: &str = "<｜hy_place▁holder▁no▁3｜>";
pub const HY_NO_GEN_END_TOKEN: &str = "<｜hy_place▁holder▁no▁8｜>";
pub const HY_USER_TOKEN: &str = "<｜hy_User｜>";
pub const HY_ASSISTANT_TOKEN: &str = "<｜hy_Assistant｜>";

pub const HY_BOS_ID: u32 = 120000;
pub const HY_PAD_ID: u32 = 120002;
pub const HY_USER_ID: u32 = 120006;
pub const HY_ASSISTANT_ID: u32 = 120007;
pub const HY_EOS_ID: u32 = 120020;

// ---------------------------------------------------------------------------
// Errors

#[derive(Debug)]
pub enum HyMtError {
    Io(std::io::Error),
    Json(serde_json::Error),
    ConfigInvalid(String),
    Tokenizer(String),
    SafeTensors(SafeTensorsError),
    Cuda(CudaError),
}

impl fmt::Display for HyMtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Json(e) => write!(f, "JSON config error: {e}"),
            Self::ConfigInvalid(msg) => write!(f, "invalid HY-MT1.5 config: {msg}"),
            Self::Tokenizer(msg) => write!(f, "tokenizer error: {msg}"),
            Self::SafeTensors(e) => write!(f, "safetensors error: {e}"),
            Self::Cuda(e) => write!(f, "CUDA error: {e}"),
        }
    }
}

impl std::error::Error for HyMtError {}

impl From<std::io::Error> for HyMtError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for HyMtError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl From<SafeTensorsError> for HyMtError {
    fn from(e: SafeTensorsError) -> Self {
        Self::SafeTensors(e)
    }
}

impl From<CudaError> for HyMtError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

// ---------------------------------------------------------------------------
// HY-MT1.5-1.8B Config Parser (`config.json`) & NTK-Alpha RoPE Math

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScalingConfig {
    #[serde(rename = "type", default)]
    pub rope_type: String,
    #[serde(default)]
    pub alpha: Option<f64>,
    #[serde(default = "default_one_f64")]
    pub factor: f64,
    #[serde(default)]
    pub beta_fast: Option<f64>,
    #[serde(default)]
    pub beta_slow: Option<f64>,
    #[serde(default = "default_one_f64")]
    pub mscale: f64,
    #[serde(default = "default_one_f64")]
    pub mscale_all_dim: f64,
}

fn default_one_f64() -> f64 {
    1.0
}

fn default_rms_eps() -> f32 {
    1e-5
}

fn default_rope_theta() -> f64 {
    10_000.0
}

fn default_true() -> bool {
    true
}

fn default_hidden_act() -> String {
    "silu".to_string()
}

/// Deserialized `config.json` for `tencent/HY-MT1.5-1.8B` (`HunYuanDenseV1ForCausalLM`).
#[derive(Debug, Clone, Deserialize)]
pub struct HyMtConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub attention_head_dim: Option<usize>,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    #[serde(default = "default_true")]
    pub use_rotary_pos_emb: bool,
    #[serde(default = "default_bos_id")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos_id")]
    pub eos_token_id: u32,
    #[serde(default = "default_pad_id")]
    pub pad_token_id: u32,
}

fn default_bos_id() -> u32 {
    HY_BOS_ID
}
fn default_eos_id() -> u32 {
    HY_EOS_ID
}
fn default_pad_id() -> u32 {
    HY_PAD_ID
}

/// Breakdown of estimated GPU VRAM usage for a loaded [`HyMtGpuEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramEstimate {
    pub embeddings_bytes: usize,
    pub layer_weights_bytes: usize,
    pub lm_head_bytes: usize,
    pub kv_cache_bytes: usize,
    pub rope_table_bytes: usize,
    pub scratch_bytes: usize,
}

impl VramEstimate {
    pub fn total_bytes(&self) -> usize {
        self.embeddings_bytes
            + self.layer_weights_bytes
            + self.lm_head_bytes
            + self.kv_cache_bytes
            + self.rope_table_bytes
            + self.scratch_bytes
    }

    pub fn total_mib(&self) -> f64 {
        self.total_bytes() as f64 / (1024.0 * 1024.0)
    }
}

impl HyMtConfig {
    /// Load and validate `config.json` from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, HyMtError> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Parse and validate `config.json` from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, HyMtError> {
        let cfg: Self = serde_json::from_str(json)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Effective per-head dimension (`128` for `HY-MT1.5-1.8B`).
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .or(self.attention_head_dim)
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    /// Total K/V projection width (`num_key_value_heads * head_dim`, `512` for HY-MT1.5-1.8B).
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim()
    }

    /// Number of query heads sharing each KV head (`16 / 4 = 4` for HY-MT1.5-1.8B).
    pub fn num_kv_groups(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads.max(1)
    }

    /// Validate structural invariants required by the transformer and W4A16 kernels.
    pub fn validate(&self) -> Result<(), HyMtError> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_hidden_layers == 0 {
            return Err(HyMtError::ConfigInvalid("zero vocab/hidden/layers".into()));
        }
        if self.num_key_value_heads == 0 || self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(HyMtError::ConfigInvalid(format!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        let hd = self.head_dim();
        if hd == 0 || hd % 2 != 0 {
            return Err(HyMtError::ConfigInvalid(format!("invalid head_dim {hd}")));
        }
        if self.num_attention_heads * hd != self.hidden_size {
            return Err(HyMtError::ConfigInvalid(format!(
                "num_attention_heads ({}) * head_dim ({hd}) != hidden_size ({})",
                self.num_attention_heads, self.hidden_size
            )));
        }
        if self.hidden_size % 128 != 0 || self.intermediate_size % 128 != 0 {
            return Err(HyMtError::ConfigInvalid(format!(
                "hidden_size ({}) and intermediate_size ({}) must be multiples of 128 for W4A16 group-128 kernels",
                self.hidden_size, self.intermediate_size
            )));
        }
        Ok(())
    }

    /// Effective RoPE base matching `HunYuanDenseV1RotaryEmbedding`:
    ///
    /// When `rope_scaling.type == "dynamic"` and `alpha` is set (as in HY-MT1.5-1.8B where
    /// `rope_theta = 10000.0` and `alpha = 1000.0`), HunYuan uses fixed NTK-alpha scaling:
    /// `base = rope_theta * alpha^(head_dim / (head_dim - 2))`.
    pub fn effective_rope_base(&self) -> f64 {
        let dim = self.head_dim() as f64;
        if let Some(rs) = &self.rope_scaling {
            if rs.rope_type == "dynamic" || rs.rope_type == "ntk_alpha" {
                if let Some(alpha) = rs.alpha {
                    if alpha > 0.0 && dim > 2.0 {
                        return self.rope_theta * alpha.powf(dim / (dim - 2.0));
                    }
                }
            }
        }
        self.rope_theta
    }

    /// Compute the `head_dim / 2` RoPE inverse frequencies in FP32.
    pub fn compute_rope_inv_freq(&self) -> Vec<f32> {
        let dim = self.head_dim();
        let half = dim / 2;
        let base = self.effective_rope_base();
        (0..half)
            .map(|i| {
                let exp = (2 * i) as f64 / dim as f64;
                (1.0 / base.powf(exp)) as f32
            })
            .collect()
    }

    /// Precompute `[max_seq_len, head_dim / 2]` FP32 `(cos, sin)` tables for GPU RoPE lookup.
    pub fn precompute_rope_cos_sin(&self, max_seq_len: usize) -> (Vec<f32>, Vec<f32>) {
        let inv_freq = self.compute_rope_inv_freq();
        let half = inv_freq.len();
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

    /// Estimate total GPU VRAM bytes for W4A16 (group-128) execution with `max_cache_len`.
    pub fn estimate_vram_w4a16(&self, max_cache_len: usize) -> VramEstimate {
        let h = self.hidden_size;
        let kv = self.kv_dim();
        let inter = self.intermediate_size;
        let hd = self.head_dim();
        let v = self.vocab_size;

        let w4_linear_bytes = |n: usize, k: usize| -> usize {
            let packed = n * (k / 2);
            let scales = n * (k / 128) * 4;
            packed + scales
        };

        // Embedding table kept in BF16 for O(1) token row lookup
        let embeddings_bytes = v * h * 2;
        let per_layer_bytes = w4_linear_bytes(h, h) // q_proj
            + w4_linear_bytes(kv, h) // k_proj
            + w4_linear_bytes(kv, h) // v_proj
            + w4_linear_bytes(h, h) // o_proj
            + w4_linear_bytes(inter, h) // gate_proj
            + w4_linear_bytes(inter, h) // up_proj
            + w4_linear_bytes(h, inter) // down_proj
            + (h * 2) * 2 // input_layernorm + post_attention_layernorm (BF16)
            + (hd * 2) * 2; // query_layernorm + key_layernorm (BF16)
        let layer_weights_bytes = per_layer_bytes * self.num_hidden_layers + h * 2; // + final norm
        let lm_head_bytes = w4_linear_bytes(v, h);

        // Static KV cache: 32 layers * 2 (K, V) * num_kv_heads * max_cache_len * head_dim * 2B
        let kv_cache_bytes = self.num_hidden_layers * 2 * kv * max_cache_len * 2;
        // FP32 cos + sin tables: 2 * max_cache_len * (head_dim / 2) * 4B
        let rope_table_bytes = 2 * max_cache_len * (hd / 2) * 4;
        // Decode scratch + 2-stage lm_head argmax buffers (ceil(vocab/16) * 8B)
        let argmax_blks = (v + 15) / 16;
        let scratch_bytes =
            (h * 6 + kv * 2 + inter) * 2 + argmax_blks * 8 + 1024;

        VramEstimate {
            embeddings_bytes,
            layer_weights_bytes,
            lm_head_bytes,
            kv_cache_bytes,
            rope_table_bytes,
            scratch_bytes,
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Safetensors Weight Key Layout for HY-MT1.5-1.8B

/// Canonical safetensors key names for `tencent/HY-MT1.5-1.8B`.
pub struct HyMtTensorNames;

impl HyMtTensorNames {
    pub const EMBED_TOKENS: &'static str = "model.embed_tokens.weight";
    pub const FINAL_NORM: &'static str = "model.norm.weight";
    pub const LM_HEAD: &'static str = "lm_head.weight";

    pub fn input_layernorm(layer: usize) -> String {
        format!("model.layers.{layer}.input_layernorm.weight")
    }
    pub fn q_proj(layer: usize) -> String {
        format!("model.layers.{layer}.self_attn.q_proj.weight")
    }
    pub fn k_proj(layer: usize) -> String {
        format!("model.layers.{layer}.self_attn.k_proj.weight")
    }
    pub fn v_proj(layer: usize) -> String {
        format!("model.layers.{layer}.self_attn.v_proj.weight")
    }
    pub fn o_proj(layer: usize) -> String {
        format!("model.layers.{layer}.self_attn.o_proj.weight")
    }
    pub fn query_layernorm(layer: usize) -> String {
        format!("model.layers.{layer}.self_attn.query_layernorm.weight")
    }
    pub fn key_layernorm(layer: usize) -> String {
        format!("model.layers.{layer}.self_attn.key_layernorm.weight")
    }
    pub fn post_attention_layernorm(layer: usize) -> String {
        format!("model.layers.{layer}.post_attention_layernorm.weight")
    }
    pub fn gate_proj(layer: usize) -> String {
        format!("model.layers.{layer}.mlp.gate_proj.weight")
    }
    pub fn up_proj(layer: usize) -> String {
        format!("model.layers.{layer}.mlp.up_proj.weight")
    }
    pub fn down_proj(layer: usize) -> String {
        format!("model.layers.{layer}.mlp.down_proj.weight")
    }
}

// ---------------------------------------------------------------------------
// HunYuan Chat Template & Official HY-MT1.5 Translation Prompt Formatter

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
        }
    }
}

/// Exact Rust implementation of `tencent/HY-MT1.5-1.8B/chat_template.jinja`.
pub fn format_hunyuan_chat_template(
    messages: &[ChatMessage],
    add_generation_prompt: bool,
) -> String {
    let mut out = String::with_capacity(256);
    let loop_messages = match messages.first() {
        Some(m) if m.role == ChatRole::System => {
            out.push_str(HY_BOS_TOKEN);
            out.push_str(&m.content);
            out.push_str(HY_SYS_END_TOKEN);
            &messages[1..]
        }
        _ => {
            out.push_str(HY_BOS_TOKEN);
            messages
        }
    };

    for msg in loop_messages {
        match msg.role {
            ChatRole::User => {
                out.push_str(HY_USER_TOKEN);
                out.push_str(&msg.content);
            }
            ChatRole::Assistant => {
                out.push_str(HY_ASSISTANT_TOKEN);
                out.push_str(&msg.content);
                out.push_str(HY_EOS_TOKEN);
            }
            ChatRole::System => {}
        }
    }

    if add_generation_prompt {
        out.push_str(HY_ASSISTANT_TOKEN);
    } else {
        out.push_str(HY_NO_GEN_END_TOKEN);
    }
    out
}

/// Chinese language names used by the official HY-MT1.5 Chinese & Terminology templates.
pub fn language_name_zh(lang: &str) -> &str {
    match lang {
        "English" => "英语",
        "Chinese" => "中文",
        "Cantonese" => "粤语",
        "Thai" => "泰语",
        "Japanese" => "日语",
        "Korean" => "韩语",
        "Spanish" => "西班牙语",
        "French" => "法语",
        "German" => "德语",
        "Hindi" => "印地语",
        "Portuguese" => "葡萄牙语",
        "Italian" => "意大利语",
        "Russian" => "俄语",
        "Arabic" => "阿拉伯语",
        "Vietnamese" => "越南语",
        "Indonesian" => "印尼语",
        "Malay" => "马来语",
        "Tagalog" => "他加禄语",
        "Filipino" => "菲律宾语",
        "Turkish" => "土耳其语",
        "Polish" => "波兰语",
        "Dutch" => "荷兰语",
        "Swedish" => "瑞典语",
        "Danish" => "丹麦语",
        "Finnish" => "芬兰语",
        "Norwegian" => "挪威语",
        "Greek" => "希腊语",
        "Hebrew" => "希伯来语",
        "Burmese" => "缅甸语",
        "Khmer" => "高棉语",
        other => other,
    }
}

/// Returns `true` when `text` contains non-Latin scripts (CJK, Kana, Hangul, Thai, Indic, Arabic,
/// Hebrew, Greek, Cyrillic).
pub fn has_non_latin_script(text: &str) -> bool {
    text.chars().any(|ch| {
        let o = ch as u32;
        (0x0370..=0x052F).contains(&o)
            || (0x0590..=0x06FF).contains(&o)
            || (0x0900..=0x0E7F).contains(&o)
            || (0x3040..=0x30FF).contains(&o)
            || (0x3400..=0x9FFF).contains(&o)
            || (0xAC00..=0xD7AF).contains(&o)
    })
}

/// Build the user-turn translation instruction matching Voice's production HY-MT1.5 prompts,
/// including Tencent's official Terminology Intervention glossary template.
pub fn build_translation_instruction(
    src_lang: &str,
    tgt_lang: &str,
    text: &str,
    glossary: Option<&[(&str, &str)]>,
) -> String {
    let tgt_zh = language_name_zh(tgt_lang);
    let mixed_to_en = src_lang.eq_ignore_ascii_case("english")
        && tgt_lang.eq_ignore_ascii_case("english")
        && has_non_latin_script(text);

    if mixed_to_en {
        format!(
            "Translate any non-English words or phrases in the following mixed-language \
             sentence into natural English while keeping the English parts intact, \
             without additional explanation.\n\n{text}"
        )
    } else if let Some(terms) = glossary.filter(|g| !g.is_empty()) {
        let lines = terms
            .iter()
            .take(5)
            .map(|(k, v)| format!("{k} 翻译成 {v}"))
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "参考下面的翻译：\n{lines}\n\n\
             将以下文本翻译为{tgt_zh}，注意只需要输出翻译后的结果，不要额外解释：\n{text}"
        )
    } else if matches!(src_lang, "Chinese" | "Cantonese")
        || matches!(tgt_lang, "Chinese" | "Cantonese")
    {
        format!("将以下文本翻译为{tgt_zh}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}")
    } else {
        format!(
            "Translate the following segment into {tgt_lang}, without additional explanation.\n\n{text}"
        )
    }
}

/// Build the full formatted HunYuan chat prompt ready for tokenization.
pub fn format_translation_chat(
    src_lang: &str,
    tgt_lang: &str,
    text: &str,
    glossary: Option<&[(&str, &str)]>,
) -> String {
    let instruction = build_translation_instruction(src_lang, tgt_lang, text, glossary);
    format_hunyuan_chat_template(&[ChatMessage::user(instruction)], true)
}

// ---------------------------------------------------------------------------
// Pure-Rust HuggingFace Tokenizer Wrapper (`tokenizers` + `fancy-regex`)

/// Pure-Rust BPE tokenizer wrapper for `HY-MT1.5-1.8B/tokenizer.json`.
pub struct HyMtTokenizer {
    inner: Tokenizer,
}

impl HyMtTokenizer {
    /// Load `tokenizer.json` from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, HyMtError> {
        let inner = Tokenizer::from_file(path).map_err(|e| HyMtError::Tokenizer(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Encode text into token IDs.
    ///
    /// Note: Pass `add_special_tokens = false` when encoding a string already formatted by
    /// [`format_hunyuan_chat_template`], because HuggingFace `added_tokens` (such as
    /// `<｜hy_begin▁of▁sentence｜>`, `<｜hy_User｜>`, `<｜hy_Assistant｜>`) are always matched
    /// directly by the tokenizer's added-token trie without duplicating BOS/EOS.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, HyMtError> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| HyMtError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, HyMtError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| HyMtError::Tokenizer(e.to_string()))
    }

    /// Look up the integer ID of a vocabulary or special token.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Total vocabulary size including added special tokens (`120818` for HY-MT1.5-1.8B).
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

// ---------------------------------------------------------------------------
// Quantization Policy & Transformer GPU Engine Wired to `cuda_driver` + `kernels`

/// Per-component quantization policy for [`HyMtGpuEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HyMtQuantPolicy {
    /// Winning zero-degradation profile from A/B benchmarks (#78/#84):
    /// W8A16 backbone + W8 fused SwiGLU + W4-MSE fused `lm_head` argmax.
    ZeroDriftW8BackboneW4MseHead,
    /// Uniform W8A16 across backbone and `lm_head`.
    AllW8,
    /// Aggressive W4-MSE across both backbone and `lm_head` (lowest VRAM).
    AllW4Mse,
}

impl Default for HyMtQuantPolicy {
    fn default() -> Self {
        Self::ZeroDriftW8BackboneW4MseHead
    }
}

/// Output of [`HyMtGpuEngine::translate`].
#[derive(Debug, Clone)]
pub struct TranslationOutput {
    pub text: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub elapsed_ms: f64,
}

/// GPU-resident weights for one `HunYuanDenseV1DecoderLayer`.
pub struct HyMtLayerWeightsGpu {
    pub input_layernorm: DeviceBuffer,
    pub q_proj: QuantLinearGpu,
    pub k_proj: QuantLinearGpu,
    pub v_proj: QuantLinearGpu,
    pub o_proj: QuantLinearGpu,
    pub query_layernorm: DeviceBuffer,
    pub key_layernorm: DeviceBuffer,
    pub post_attention_layernorm: DeviceBuffer,
    pub gate_proj: QuantLinearGpu,
    pub up_proj: QuantLinearGpu,
    pub down_proj: QuantLinearGpu,
}

/// Static preallocated GPU KV cache for zero-allocation CUDA-Graph decode.
///
/// Each layer owns contiguous `k` and `v` buffers of shape `[num_kv_heads, max_cache_len, head_dim]`
/// in BF16.
pub struct HyMtKvCacheGpu {
    pub max_cache_len: usize,
    pub layers: Vec<(DeviceBuffer, DeviceBuffer)>,
}

impl HyMtKvCacheGpu {
    pub fn allocate(
        device: &CudaDevice,
        config: &HyMtConfig,
        max_cache_len: usize,
    ) -> Result<Self, HyMtError> {
        let per_tensor_bytes = config.kv_dim() * max_cache_len * 2;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            let k = device.alloc_bytes(per_tensor_bytes)?;
            let v = device.alloc_bytes(per_tensor_bytes)?;
            layers.push((k, v));
        }
        Ok(Self {
            max_cache_len,
            layers,
        })
    }

    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<(), HyMtError> {
        for (k, v) in &mut self.layers {
            k.zero_async(stream)?;
            v.zero_async(stream)?;
        }
        Ok(())
    }
}

/// Preallocated single-token decode scratchpad & GPU step-control registers.
pub struct HyMtScratchGpu {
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
    pub max_unroll_k: usize,
}

impl HyMtScratchGpu {
    pub fn allocate(
        device: &CudaDevice,
        config: &HyMtConfig,
        max_unroll_k: usize,
    ) -> Result<Self, HyMtError> {
        let h_bytes = config.hidden_size * 2;
        let kv_bytes = config.kv_dim() * 2;
        let inter_bytes = config.intermediate_size * 2;
        let lm_blks = (config.vocab_size + 15) / 16;
        let k_slots = max_unroll_k.max(4);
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
            unroll_out: device.alloc_bytes(k_slots * 8)?,
            max_unroll_k: k_slots,
        })
    }
}

/// Grow-on-demand GPU scratchpad for multi-token batched prompt prefill (`M >= 2`).
pub struct HyMtPrefillScratchGpu {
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

impl HyMtPrefillScratchGpu {
    pub fn allocate(
        device: &CudaDevice,
        config: &HyMtConfig,
        capacity: usize,
    ) -> Result<Self, HyMtError> {
        let cap = capacity.max(1);
        let h_bytes = cap * config.hidden_size * 2;
        let kv_bytes = cap * config.kv_dim() * 2;
        let inter_bytes = cap * config.intermediate_size * 2;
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
        config: &HyMtConfig,
        required: usize,
    ) -> Result<(), HyMtError> {
        if required <= self.capacity {
            return Ok(());
        }
        let next_cap = required.next_power_of_two().max(required);
        *self = Self::allocate(device, config, next_cap)?;
        Ok(())
    }
}

/// Complete 100% pure-Rust `HY-MT1.5-1.8B` GPU inference & `step4_graph` translation engine.
pub struct HyMtGpuEngine {
    pub config: HyMtConfig,
    pub policy: HyMtQuantPolicy,
    pub tokenizer: HyMtTokenizer,
    pub device: Arc<CudaDevice>,
    pub stream: CudaStream,
    pub kernels: CoreKernels,
    pub embed_tokens: DeviceBuffer,
    pub layers: Vec<HyMtLayerWeightsGpu>,
    pub final_norm: DeviceBuffer,
    pub lm_head: QuantLinearGpu,
    pub rope_cos: DeviceBuffer,
    pub rope_sin: DeviceBuffer,
    pub kv_cache: HyMtKvCacheGpu,
    pub scratch: HyMtScratchGpu,
    pub prefill_scratch: HyMtPrefillScratchGpu,
    pub prefill1_graph: Option<CudaGraphExec>,
    pub step4_graph: Option<CudaGraphExec>,
}

impl HyMtGpuEngine {
    /// Load `HY-MT1.5-1.8B` directly from a local snapshot directory using the embedded portable
    /// `compute_75` PTX (ZERO NVRTC DLL required at runtime!).
    pub fn load_from_snapshot_dir_ptx<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        snapshot_dir: P,
        max_cache_len: usize,
    ) -> Result<Self, HyMtError> {
        Self::load_with_policy_internal(
            device,
            None,
            snapshot_dir,
            max_cache_len,
            HyMtQuantPolicy::default(),
        )
    }

    /// Load `HY-MT1.5-1.8B` with an explicit [`HyMtQuantPolicy`] using embedded portable PTX
    /// (ZERO NVRTC DLL required at runtime!).
    pub fn load_with_policy_ptx<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        snapshot_dir: P,
        max_cache_len: usize,
        policy: HyMtQuantPolicy,
    ) -> Result<Self, HyMtError> {
        Self::load_with_policy_internal(device, None, snapshot_dir, max_cache_len, policy)
    }

    /// Load `HY-MT1.5-1.8B` directly from a local HuggingFace snapshot directory using the
    /// default winning zero-degradation policy (W8A16 backbone + W8 fused SwiGLU + W4-MSE `lm_head`
    /// argmax + 4-token unrolled `step4_graph`).
    pub fn load_from_snapshot_dir<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: &NvrtcCompiler,
        snapshot_dir: P,
        max_cache_len: usize,
    ) -> Result<Self, HyMtError> {
        Self::load_with_policy(
            device,
            nvrtc,
            snapshot_dir,
            max_cache_len,
            HyMtQuantPolicy::default(),
        )
    }

    /// Load `HY-MT1.5-1.8B` with an explicit [`HyMtQuantPolicy`], load embedded portable PTX
    /// (falling back to `nvrtc` only when `VOICE_FORCE_NVRTC=1`), upload all quantized layers,
    /// and capture the 4-token unrolled `step4_graph`.
    pub fn load_with_policy<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: &NvrtcCompiler,
        snapshot_dir: P,
        max_cache_len: usize,
        policy: HyMtQuantPolicy,
    ) -> Result<Self, HyMtError> {
        Self::load_with_policy_internal(device, Some(nvrtc), snapshot_dir, max_cache_len, policy)
    }

    fn load_with_policy_internal<P: AsRef<Path>>(
        device: Arc<CudaDevice>,
        nvrtc: Option<&NvrtcCompiler>,
        snapshot_dir: P,
        max_cache_len: usize,
        policy: HyMtQuantPolicy,
    ) -> Result<Self, HyMtError> {
        device.bind_to_thread()?;
        let dir = snapshot_dir.as_ref();
        let config = HyMtConfig::from_file(dir.join("config.json"))?;
        let tokenizer = HyMtTokenizer::from_file(dir.join("tokenizer.json"))?;
        let st = SafeTensorsFile::open(dir.join("model.safetensors"))?;
        let kernels = CoreKernels::load_auto(&device, nvrtc)?;
        let stream = device.create_stream()?;

        let load_bf16 = |name: &str| -> Result<DeviceBuffer, HyMtError> {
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
            let bytes = st.tensor_bytes(name)?;
            Ok(device.upload_bytes(bytes)?)
        };

        let load_quant = |name: &str,
                          out_f: usize,
                          in_f: usize,
                          use_w4_mse: bool|
         -> Result<QuantLinearGpu, HyMtError> {
            let bytes = st.tensor_bytes(name)?;
            if use_w4_mse {
                let packed = pack_bf16_to_w4a16_g128(bytes, out_f, in_f, true)
                    .map_err(HyMtError::ConfigInvalid)?;
                Ok(QuantLinearGpu::W4(W4LinearGpu::upload(&device, &packed, None)?))
            } else {
                let packed =
                    pack_bf16_to_w8a16(bytes, out_f, in_f).map_err(HyMtError::ConfigInvalid)?;
                Ok(QuantLinearGpu::W8(W8LinearGpu::upload(&device, &packed, None)?))
            }
        };

        let backbone_w4 = matches!(policy, HyMtQuantPolicy::AllW4Mse);
        let head_w4 = matches!(
            policy,
            HyMtQuantPolicy::ZeroDriftW8BackboneW4MseHead | HyMtQuantPolicy::AllW4Mse
        );

        let embed_tokens = load_bf16(HyMtTensorNames::EMBED_TOKENS)?;
        let final_norm = load_bf16(HyMtTensorNames::FINAL_NORM)?;
        let lm_head_key = if st.tensor_info(HyMtTensorNames::LM_HEAD).is_some() {
            HyMtTensorNames::LM_HEAD
        } else {
            HyMtTensorNames::EMBED_TOKENS
        };
        let lm_head = load_quant(lm_head_key, config.vocab_size, config.hidden_size, head_w4)?;

        let h = config.hidden_size;
        let kv = config.kv_dim();
        let inter = config.intermediate_size;
        let n_layers = config.num_hidden_layers;
        let mut layers = Vec::with_capacity(n_layers);
        let upload_packed = |p: PackedQuantLinear| -> Result<QuantLinearGpu, HyMtError> {
            match p {
                PackedQuantLinear::W8(w) => Ok(QuantLinearGpu::W8(W8LinearGpu::upload(&device, &w, None)?)),
                PackedQuantLinear::W4(w) => Ok(QuantLinearGpu::W4(W4LinearGpu::upload(&device, &w, None)?)),
            }
        };

        let mut wave_start = 0usize;
        while wave_start < n_layers {
            let wave_end = (wave_start + 8).min(n_layers);
            let mut jobs = Vec::with_capacity((wave_end - wave_start) * 7);
            for i in wave_start..wave_end {
                for (name, out_f, in_f) in [
                    (HyMtTensorNames::q_proj(i), h, h),
                    (HyMtTensorNames::k_proj(i), kv, h),
                    (HyMtTensorNames::v_proj(i), kv, h),
                    (HyMtTensorNames::o_proj(i), h, h),
                    (HyMtTensorNames::gate_proj(i), inter, h),
                    (HyMtTensorNames::up_proj(i), inter, h),
                    (HyMtTensorNames::down_proj(i), h, inter),
                ] {
                    jobs.push(QuantPackJob {
                        bf16_bytes: st.tensor_bytes(&name)?,
                        out_features: out_f,
                        in_features: in_f,
                        use_w4_mse: backbone_w4,
                    });
                }
            }
            let mut packed = pack_bf16_batch_parallel(&jobs)
                .map_err(HyMtError::ConfigInvalid)?
                .into_iter();
            for i in wave_start..wave_end {
                layers.push(HyMtLayerWeightsGpu {
                    input_layernorm: load_bf16(&HyMtTensorNames::input_layernorm(i))?,
                    q_proj: upload_packed(packed.next().unwrap())?,
                    k_proj: upload_packed(packed.next().unwrap())?,
                    v_proj: upload_packed(packed.next().unwrap())?,
                    o_proj: upload_packed(packed.next().unwrap())?,
                    query_layernorm: load_bf16(&HyMtTensorNames::query_layernorm(i))?,
                    key_layernorm: load_bf16(&HyMtTensorNames::key_layernorm(i))?,
                    post_attention_layernorm: load_bf16(&HyMtTensorNames::post_attention_layernorm(i))?,
                    gate_proj: upload_packed(packed.next().unwrap())?,
                    up_proj: upload_packed(packed.next().unwrap())?,
                    down_proj: upload_packed(packed.next().unwrap())?,
                });
            }
            wave_start = wave_end;
        }

        let (cos_host, sin_host) = config.precompute_rope_cos_sin(max_cache_len);
        let rope_cos = device.upload_bytes(f32_slice_as_bytes(&cos_host))?;
        let rope_sin = device.upload_bytes(f32_slice_as_bytes(&sin_host))?;

        let kv_cache = HyMtKvCacheGpu::allocate(&device, &config, max_cache_len)?;
        let scratch = HyMtScratchGpu::allocate(&device, &config, 4)?;
        let prefill_scratch =
            HyMtPrefillScratchGpu::allocate(&device, &config, max_cache_len.min(128))?;

        let mut engine = Self {
            config,
            policy,
            tokenizer,
            device,
            stream,
            kernels,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            rope_cos,
            rope_sin,
            kv_cache,
            scratch,
            prefill_scratch,
            prefill1_graph: None,
            step4_graph: None,
        };
        engine.capture_graphs()?;
        Ok(engine)
    }

    /// Run all 32 transformer decoder layers + final RMSNorm onto `stream` (skipping `lm_head`).
    /// Used for fast KV-cache prefill on prompt tokens `0..prompt_len - 1`.
    pub fn enqueue_backbone_only(&self, stream: &CudaStream) -> Result<(), HyMtError> {
        let h = self.config.hidden_size as i32;
        let n_heads = self.config.num_attention_heads as u32;
        let n_kv_heads = self.config.num_key_value_heads as u32;
        let hd = self.config.head_dim() as i32;
        let n_kv_groups = self.config.num_kv_groups() as i32;
        let max_len = self.kv_cache.max_cache_len as i32;
        let eps = self.config.rms_norm_eps;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        // 1. Embedding lookup: scratch.dec_tok -> scratch.hidden
        self.kernels.launch_embed_lookup(
            self.scratch.dec_tok.device_ptr(),
            self.embed_tokens.device_ptr(),
            self.scratch.hidden.device_ptr(),
            h,
            stream,
        )?;

        // 2. 32 Transformer Decoder Layers (W8A16 backbone + W8 fused SwiGLU + post-RoPE QK-norm)
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.kernels.launch_rmsnorm(
                self.scratch.hidden.device_ptr(),
                layer.input_layernorm.device_ptr(),
                self.scratch.normed.device_ptr(),
                1,
                h,
                eps,
                stream,
            )?;

            self.kernels.launch_gemv_m1(
                self.scratch.normed.device_ptr(),
                &layer.q_proj,
                self.scratch.q.device_ptr(),
                stream,
            )?;
            self.kernels.launch_gemv_m1(
                self.scratch.normed.device_ptr(),
                &layer.k_proj,
                self.scratch.k.device_ptr(),
                stream,
            )?;
            self.kernels.launch_gemv_m1(
                self.scratch.normed.device_ptr(),
                &layer.v_proj,
                self.scratch.v.device_ptr(),
                stream,
            )?;

            // HunYuanDenseV1Attention exact order: RoPE FIRST, THEN QK-Norm!
            self.kernels.launch_rope_inplace(
                self.scratch.q.device_ptr(),
                self.rope_cos.device_ptr(),
                self.rope_sin.device_ptr(),
                self.scratch.dec_pos.device_ptr(),
                n_heads,
                hd,
                stream,
            )?;
            self.kernels.launch_rope_inplace(
                self.scratch.k.device_ptr(),
                self.rope_cos.device_ptr(),
                self.rope_sin.device_ptr(),
                self.scratch.dec_pos.device_ptr(),
                n_kv_heads,
                hd,
                stream,
            )?;
            self.kernels.launch_rmsnorm(
                self.scratch.q.device_ptr(),
                layer.query_layernorm.device_ptr(),
                self.scratch.q.device_ptr(),
                n_heads as i32,
                hd,
                eps,
                stream,
            )?;
            self.kernels.launch_rmsnorm(
                self.scratch.k.device_ptr(),
                layer.key_layernorm.device_ptr(),
                self.scratch.k.device_ptr(),
                n_kv_heads as i32,
                hd,
                eps,
                stream,
            )?;

            // Static KV cache scatter + online-softmax GQA decode attention
            let (ref k_cache, ref v_cache) = self.kv_cache.layers[layer_idx];
            self.kernels.launch_kv_write(
                self.scratch.k.device_ptr(),
                self.scratch.v.device_ptr(),
                k_cache.device_ptr(),
                v_cache.device_ptr(),
                self.scratch.dec_pos.device_ptr(),
                n_kv_heads,
                max_len,
                hd,
                stream,
            )?;
            self.kernels.launch_gqa_decode(
                self.scratch.q.device_ptr(),
                k_cache.device_ptr(),
                v_cache.device_ptr(),
                self.scratch.attn_out.device_ptr(),
                self.scratch.dec_pos.device_ptr(),
                n_heads,
                n_kv_groups,
                max_len,
                hd as u32,
                inv_sqrt_d,
                stream,
            )?;

            // Attention output projection + residual add
            self.kernels.launch_gemv_m1(
                self.scratch.attn_out.device_ptr(),
                &layer.o_proj,
                self.scratch.proj_out.device_ptr(),
                stream,
            )?;
            self.kernels.launch_residual_add(
                self.scratch.hidden.device_ptr(),
                self.scratch.proj_out.device_ptr(),
                self.scratch.hidden.device_ptr(),
                h,
                stream,
            )?;

            // Post-attention RMSNorm + 4-in-1 Fused SwiGLU + Down projection + residual add
            self.kernels.launch_rmsnorm(
                self.scratch.hidden.device_ptr(),
                layer.post_attention_layernorm.device_ptr(),
                self.scratch.normed.device_ptr(),
                1,
                h,
                eps,
                stream,
            )?;
            self.kernels.launch_swiglu_m1(
                self.scratch.normed.device_ptr(),
                &layer.gate_proj,
                &layer.up_proj,
                self.scratch.mlp_mid.device_ptr(),
                stream,
            )?;
            self.kernels.launch_gemv_m1(
                self.scratch.mlp_mid.device_ptr(),
                &layer.down_proj,
                self.scratch.proj_out.device_ptr(),
                stream,
            )?;
            self.kernels.launch_residual_add(
                self.scratch.hidden.device_ptr(),
                self.scratch.proj_out.device_ptr(),
                self.scratch.hidden.device_ptr(),
                h,
                stream,
            )?;
        }

        // 3. Final RMSNorm
        self.kernels.launch_rmsnorm(
            self.scratch.hidden.device_ptr(),
            self.final_norm.device_ptr(),
            self.scratch.normed.device_ptr(),
            1,
            h,
            eps,
            stream,
        )?;
        Ok(())
    }

    /// Encode one complete decode step (backbone + fused quantized `lm_head` 2-stage GPU argmax).
    pub fn enqueue_decode_step(&self, stream: &CudaStream) -> Result<(), HyMtError> {
        self.enqueue_backbone_only(stream)?;
        self.kernels.launch_lmhead_argmax(
            self.scratch.normed.device_ptr(),
            &self.lm_head,
            self.scratch.lm_blk_vals.device_ptr(),
            self.scratch.lm_blk_idxs.device_ptr(),
            self.scratch.dec_next.device_ptr(),
            stream,
        )?;
        Ok(())
    }

    /// Capture both the 1-token `prefill1_graph` (backbone-only) and 4-token unrolled
    /// `step4_graph` (backbone + fused `lm_head` argmax + GPU advance) directly via `nvcuda.dll`.
    pub fn capture_graphs(&mut self) -> Result<(), HyMtError> {
        self.device.bind_to_thread()?;
        let zero_i64 = 0i64.to_le_bytes();
        self.scratch.dec_tok.copy_from_host(&zero_i64)?;
        self.scratch.dec_pos.copy_from_host(&zero_i64)?;
        self.enqueue_decode_step(&self.stream)?;
        self.stream.synchronize()?;

        // 1. Capture 1-token prefill graph (32 layers + final norm, skipping lm_head)
        self.stream.begin_capture(StreamCaptureMode::ThreadLocal)?;
        let pf_res = self.enqueue_backbone_only(&self.stream);
        let pf_graph = self.stream.end_capture()?;
        pf_res?;
        self.prefill1_graph = Some(pf_graph.instantiate(0)?);

        // 2. Capture 4-token unrolled decode graph (`step4_graph`)
        self.stream.begin_capture(StreamCaptureMode::ThreadLocal)?;
        let cap_res = (|| -> Result<(), HyMtError> {
            for slot in 0..4i32 {
                self.enqueue_decode_step(&self.stream)?;
                self.kernels.launch_decode_advance(
                    self.scratch.dec_next.device_ptr(),
                    self.scratch.dec_tok.device_ptr(),
                    self.scratch.dec_pos.device_ptr(),
                    self.scratch.unroll_out.device_ptr(),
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

    /// Batched multi-token prompt prefill (`M >= 2`) using tiled `w8a16_gemm_bf16` +
    /// `causal_prefill_gqa_bf16` + fused W4-MSE `lm_head` argmax on the final prompt token.
    ///
    /// Populates `kv_cache` for positions `0..prompt_ids.len()` in a single forward sweep over
    /// all 32 layers and returns the first greedily decoded token ID.
    pub fn prefill_batched(&mut self, prompt_ids: &[u32]) -> Result<u32, HyMtError> {
        let m = prompt_ids.len();
        self.prefill_scratch
            .ensure_capacity(&self.device, &self.config, m)?;

        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let n_heads = self.config.num_attention_heads as u32;
        let n_kv_heads = self.config.num_key_value_heads as u32;
        let hd = self.config.head_dim() as i32;
        let n_kv_groups = self.config.num_kv_groups() as i32;
        let max_len = self.kv_cache.max_cache_len as i32;
        let eps = self.config.rms_norm_eps;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        // Keep host token array alive until stream.synchronize() for sound async HtoD DMA.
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

        // 1. Batched embedding lookup: tok_ids[M] -> pf.hidden[M, H]
        self.kernels.launch_embed_lookup_batch(
            pf.tok_ids.device_ptr(),
            self.embed_tokens.device_ptr(),
            pf.hidden.device_ptr(),
            m_u32,
            h as i32,
            &self.stream,
        )?;

        // 2. 32 Transformer Decoder Layers (tiled W8A16 GEMM + post-RoPE QK-norm + causal GQA)
        for (layer_idx, layer) in self.layers.iter().enumerate() {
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

            // HunYuanDenseV1Attention exact order: RoPE FIRST, THEN QK-Norm!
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
            self.kernels.launch_rmsnorm(
                pf.q.device_ptr(),
                layer.query_layernorm.device_ptr(),
                pf.q.device_ptr(),
                (m * n_heads as usize) as i32,
                hd,
                eps,
                &self.stream,
            )?;
            self.kernels.launch_rmsnorm(
                pf.k.device_ptr(),
                layer.key_layernorm.device_ptr(),
                pf.k.device_ptr(),
                (m * n_kv_heads as usize) as i32,
                hd,
                eps,
                &self.stream,
            )?;

            // Scatter K, V into static KV cache [0..M) and compute causal GQA across all M queries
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

            // Output projection + residual add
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

            // Post-attention RMSNorm + batched SwiGLU MLP + residual add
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

        // 3. Final RMSNorm on ONLY the last prompt token row + fused lm_head argmax
        let last_hidden_ptr = pf.hidden.device_ptr() + ((m - 1) * h * 2) as u64;
        self.kernels.launch_rmsnorm(
            last_hidden_ptr,
            self.final_norm.device_ptr(),
            self.scratch.normed.device_ptr(),
            1,
            h as i32,
            eps,
            &self.stream,
        )?;
        self.kernels.launch_lmhead_argmax(
            self.scratch.normed.device_ptr(),
            &self.lm_head,
            self.scratch.lm_blk_vals.device_ptr(),
            self.scratch.lm_blk_idxs.device_ptr(),
            self.scratch.dec_next.device_ptr(),
            &self.stream,
        )?;

        let mut first_buf = [0u8; 8];
        self.scratch
            .dec_next
            .copy_to_host_async(&mut first_buf, &self.stream)?;
        self.stream.synchronize()?;
        drop(tok_host);
        Ok(i64::from_le_bytes(first_buf) as u32)
    }

    /// Autoregressively generate greedy token IDs from `prompt_ids` using batched W8A16 GEMM
    /// prefill (with automatic `prefill1_graph` fallback for W4 backbones or 1-token prompts)
    /// followed by 4-token unrolled `step4_graph` bursts with early EOS termination.
    pub fn generate_tokens(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, HyMtError> {
        if prompt_ids.is_empty() || max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let max_len = self.kv_cache.max_cache_len;
        if prompt_ids.len() + max_new_tokens + 4 > max_len {
            return Err(HyMtError::ConfigInvalid(format!(
                "prompt ({}) + max_new_tokens ({max_new_tokens}) + 4 exceeds max_cache_len ({max_len})",
                prompt_ids.len()
            )));
        }
        self.device.bind_to_thread()?;
        if self.step4_graph.is_none() || self.prefill1_graph.is_none() {
            self.capture_graphs()?;
        }

        let eos_id = self.config.eos_token_id;
        let is_eos = |tok: u32| tok == eos_id || tok == HY_EOS_ALT_ID;
        let i64_bytes = |v: &i64| -> &[u8] {
            // SAFETY: `i64` has no padding and runs on little-endian targets.
            unsafe { std::slice::from_raw_parts(v as *const i64 as *const u8, 8) }
        };

        // 1. Prompt prefill -> first generated token
        let use_batched = prompt_ids.len() > 1
            && self.layers.first().is_some_and(|l| !l.q_proj.is_w4());
        let first_tok = if use_batched {
            self.prefill_batched(prompt_ids)?
        } else {
            // Keep host arrays alive through stream.synchronize() for sound FIFO-ordered async DMA
            let tok_host: Vec<i64> = prompt_ids.iter().map(|&t| t as i64).collect();
            let pos_host: Vec<i64> = (0..prompt_ids.len() as i64).collect();
            let last_idx = prompt_ids.len() - 1;
            for pos in 0..last_idx {
                self.scratch
                    .dec_tok
                    .copy_from_host_async(i64_bytes(&tok_host[pos]), &self.stream)?;
                self.scratch
                    .dec_pos
                    .copy_from_host_async(i64_bytes(&pos_host[pos]), &self.stream)?;
                if let Some(ref pf) = self.prefill1_graph {
                    pf.launch(&self.stream)?;
                } else {
                    self.enqueue_backbone_only(&self.stream)?;
                }
            }
            self.scratch
                .dec_tok
                .copy_from_host_async(i64_bytes(&tok_host[last_idx]), &self.stream)?;
            self.scratch
                .dec_pos
                .copy_from_host_async(i64_bytes(&pos_host[last_idx]), &self.stream)?;
            self.enqueue_decode_step(&self.stream)?;

            let mut first_buf = [0u8; 8];
            self.scratch
                .dec_next
                .copy_to_host_async(&mut first_buf, &self.stream)?;
            self.stream.synchronize()?;
            drop((tok_host, pos_host));
            i64::from_le_bytes(first_buf) as u32
        };

        let mut generated = Vec::with_capacity(max_new_tokens);
        if is_eos(first_tok) {
            return Ok(generated);
        }
        generated.push(first_tok);
        if generated.len() >= max_new_tokens {
            return Ok(generated);
        }

        // 3. Seed decode registers on `self.stream` and launch 4-token unrolled `step4_graph` bursts!
        let seed_tok = first_tok as i64;
        let seed_pos = prompt_ids.len() as i64;
        self.scratch
            .dec_tok
            .copy_from_host_async(i64_bytes(&seed_tok), &self.stream)?;
        self.scratch
            .dec_pos
            .copy_from_host_async(i64_bytes(&seed_pos), &self.stream)?;

        let mut burst_bytes = [0u8; 32]; // 4 x i64
        while generated.len() < max_new_tokens {
            let Some(ref exec) = self.step4_graph else {
                break;
            };
            exec.launch(&self.stream)?;
            self.scratch
                .unroll_out
                .copy_to_host_async(&mut burst_bytes, &self.stream)?;
            self.stream.synchronize()?;

            let mut hit_eos = false;
            for slot in 0..4 {
                let off = slot * 8;
                let tok = i64::from_le_bytes(burst_bytes[off..off + 8].try_into().unwrap()) as u32;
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

        Ok(generated)
    }

/// Exact zero-latency conversational translations for bare isolated 1-2 word interjections so
/// HY-MT1.5 never over-interprets `"Okay?"` as `"明白了吗？"` ("Do you understand now?") or
/// `"Huh!"` as angry `"哼！"` ("Hmph!"), and keeps back-translations natural instead of stiff.
pub fn casual_interjection_override(src_lang: &str, tgt_lang: &str, text: &str) -> Option<&'static str> {
    let t = text.trim();
    if t.is_empty() || t.chars().count() > 20 {
        return None;
    }
    let low = t.to_lowercase();
    let src = src_lang.trim().to_ascii_lowercase();
    let tgt = tgt_lang.trim().to_ascii_lowercase();

    if src == "english" {
        match tgt.as_str() {
            "chinese" => match low.as_str() {
                "okay?" | "ok?" => Some("好吗？"),
                "okay" | "okay." | "okay!" | "ok" | "ok." | "ok!" => Some("好的。"),
                "huh?" | "huh!" | "huh" | "huh." => Some("啊？"),
                "what's up" | "what's up?" | "what's up." | "whats up" | "whats up?" => {
                    Some("最近怎么样？")
                }
                "wait" | "wait." | "wait!" | "wait?" => Some("等一下。"),
                "really?" => Some("真的吗？"),
                _ => None,
            },
            "filipino" | "tagalog" => match low.as_str() {
                "okay?" | "ok?" => Some("Okay lang?"),
                "okay" | "okay." | "okay!" | "ok" | "ok." | "ok!" => Some("Sige."),
                "huh?" | "huh!" | "huh" | "huh." => Some("Ha?"),
                "wait" | "wait." | "wait!" | "wait?" => Some("Wait lang."),
                "really?" => Some("Talaga ba?"),
                _ => None,
            },
            "japanese" => match low.as_str() {
                "okay?" | "ok?" => Some("いい？"),
                "okay" | "okay." | "okay!" | "ok" | "ok." | "ok!" => Some("わかった。"),
                "huh?" | "huh!" | "huh" | "huh." => Some("えっ？"),
                _ => None,
            },
            "korean" => match low.as_str() {
                "okay?" | "ok?" => Some("괜찮아?"),
                "okay" | "okay." | "okay!" | "ok" | "ok." | "ok!" => Some("알겠어."),
                "huh?" | "huh!" | "huh" | "huh." => Some("어?"),
                _ => None,
            },
            "thai" => match low.as_str() {
                "okay?" | "ok?" => Some("โอเคไหม?"),
                "okay" | "okay." | "okay!" | "ok" | "ok." | "ok!" => Some("โอเค"),
                "huh?" | "huh!" | "huh" | "huh." => Some("ห๊ะ?"),
                _ => None,
            },
            _ => None,
        }
    } else if tgt == "english" {
        match src.as_str() {
            "chinese" => match t {
                "好吗？" | "好吗?" | "行吗？" | "行吗?" => Some("Okay?"),
                "好的。" | "好的" | "好。" => Some("Okay."),
                "啊？" | "啊?" | "嗯？" | "嗯?" => Some("Huh?"),
                "最近怎么样？" | "最近怎么样?" | "最近怎么样" => Some("What's up? / How's it going?"),
                "等一下。" | "等一下" => Some("Wait a second."),
                "真的吗？" | "真的吗?" => Some("Really?"),
                _ => None,
            },
            "filipino" | "tagalog" => match low.as_str() {
                "okay lang?" => Some("Okay?"),
                "sige." | "sige" => Some("Okay."),
                "ha?" => Some("Huh?"),
                "wait lang." | "wait lang" => Some("Wait a second."),
                "talaga ba?" => Some("Really?"),
                _ => None,
            },
            _ => None,
        }
    } else {
        None
    }
}

/// End-to-end pure-Rust GPU translation matching Voice's production `HY-MT1.5-1.8B` pipeline.
    pub fn translate(
        &mut self,
        src_lang: &str,
        tgt_lang: &str,
        text: &str,
        glossary: Option<&[(&str, &str)]>,
        max_new_tokens: Option<usize>,
    ) -> Result<TranslationOutput, HyMtError> {
        let mixed_to_en = src_lang.eq_ignore_ascii_case("english")
            && tgt_lang.eq_ignore_ascii_case("english")
            && has_non_latin_script(text);
        if src_lang.eq_ignore_ascii_case(tgt_lang) && !mixed_to_en {
            return Ok(TranslationOutput {
                text: text.to_string(),
                prompt_tokens: 0,
                generated_tokens: 0,
                elapsed_ms: 0.0,
            });
        }
        if glossary.is_none() || glossary.is_some_and(|g| g.is_empty()) {
            if let Some(fast) = Self::casual_interjection_override(src_lang, tgt_lang, text) {
                return Ok(TranslationOutput {
                    text: fast.to_string(),
                    prompt_tokens: 0,
                    generated_tokens: 0,
                    elapsed_ms: 0.0,
                });
            }
        }

        let formatted = format_translation_chat(src_lang, tgt_lang, text, glossary);
        let mut prompt_ids = self.tokenizer.encode(&formatted, false)?;
        let requested_budget = max_new_tokens
            .unwrap_or_else(|| ((text.chars().count() * 5) / 2 + 28).clamp(32, 112));
        // Keep prompt + generated tokens strictly inside KV cache even for long 600-char highlights.
        let max_len = self.kv_cache.max_cache_len;
        let max_prompt = max_len.saturating_sub(24);
        if prompt_ids.len() > max_prompt {
            prompt_ids.truncate(max_prompt);
        }
        let avail_gen = max_len.saturating_sub(prompt_ids.len() + 4);
        let budget = requested_budget.min(avail_gen).max(1);

        let t0 = Instant::now();
        let gen_ids = self.generate_tokens(&prompt_ids, budget)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut decoded = self.tokenizer.decode(&gen_ids, true)?.trim().to_string();
        if decoded.len() >= 2 {
            let first = decoded.as_bytes()[0];
            let last = decoded.as_bytes()[decoded.len() - 1];
            if first == last && (first == b'"' || first == b'\'') {
                decoded = decoded[1..decoded.len() - 1].trim().to_string();
            }
        }

        // Guard: if the Chinese terminology template bled CJK into an English output, re-run clean English prompt
        let has_cjk = decoded.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
        if glossary.is_some() && tgt_lang.eq_ignore_ascii_case("english") && has_cjk {
            return self.translate(src_lang, tgt_lang, text, None, max_new_tokens);
        }

        Ok(TranslationOutput {
            text: decoded,
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_ids.len(),
            elapsed_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_driver::CudaDriver;
    use crate::safetensors::{bf16_to_f32, f32_to_bf16, find_hf_cached_file};

    #[test]
    fn parses_real_hymt15_config_and_rope_ntk_alpha() {
        let Some(cfg_path) = find_hf_cached_file("models--tencent--HY-MT1.5-1.8B", "config.json")
        else {
            eprintln!("Skipping HY-MT1.5 config test: config.json not found in HF cache");
            return;
        };
        let cfg = HyMtConfig::from_file(&cfg_path).expect("parse real HY-MT1.5 config.json");
        assert_eq!(cfg.model_type, "hunyuan_v1_dense");
        assert_eq!(cfg.vocab_size, 120818);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.intermediate_size, 6144);
        assert_eq!(cfg.num_hidden_layers, 32);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 4);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.kv_dim(), 512);
        assert_eq!(cfg.num_kv_groups(), 4);
        assert_eq!(cfg.bos_token_id, 120000);
        assert_eq!(cfg.eos_token_id, 120020);
        assert!(cfg.use_qk_norm);

        // Verify NTK-alpha RoPE base: 10000 * 1000^(128/126) ~= 11_158_839.9
        let base = cfg.effective_rope_base();
        let expected_base = 10_000.0_f64 * 1000.0_f64.powf(128.0 / 126.0);
        assert!((base - expected_base).abs() < 1e-3);

        let inv_freq = cfg.compute_rope_inv_freq();
        assert_eq!(inv_freq.len(), 64);
        assert!((inv_freq[0] - 1.0).abs() < 1e-6);
        assert!(inv_freq[63] > 0.0 && inv_freq[63] < inv_freq[0]);

        let (cos, sin) = cfg.precompute_rope_cos_sin(16);
        assert_eq!(cos.len(), 16 * 64);
        assert_eq!(sin.len(), 16 * 64);
        // At position 0: cos == 1, sin == 0
        for i in 0..64 {
            assert!((cos[i] - 1.0).abs() < 1e-6);
            assert!(sin[i].abs() < 1e-6);
        }

        // Verify W4A16 VRAM estimate is well under 2.0 GiB (expected ~1.55 GiB)
        let est = cfg.estimate_vram_w4a16(768);
        assert!(
            est.total_mib() > 1100.0 && est.total_mib() < 1900.0,
            "unexpected W4A16 VRAM estimate: {:.1} MiB",
            est.total_mib()
        );
    }

    #[test]
    fn hunyuan_chat_template_and_translation_prompts() {
        // User-only turn with generation prompt
        let prompt = format_hunyuan_chat_template(&[ChatMessage::user("Hello!")], true);
        assert_eq!(
            prompt,
            "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello!<｜hy_Assistant｜>"
        );

        // System + multi-turn without generation prompt
        let multi = format_hunyuan_chat_template(
            &[
                ChatMessage::system("You are helpful."),
                ChatMessage::user("Hi"),
                ChatMessage::assistant("Hey"),
            ],
            false,
        );
        assert_eq!(
            multi,
            "<｜hy_begin▁of▁sentence｜>You are helpful.<｜hy_place▁holder▁no▁3｜>\
             <｜hy_User｜>Hi<｜hy_Assistant｜>Hey<｜hy_place▁holder▁no▁2｜>\
             <｜hy_place▁holder▁no▁8｜>"
        );

        // General English -> Thai prompt
        let en_th = format_translation_chat("English", "Thai", "Good morning.", None);
        assert!(en_th.starts_with("<｜hy_begin▁of▁sentence｜><｜hy_User｜>Translate the following segment into Thai, without additional explanation.\n\nGood morning."));
        assert!(en_th.ends_with("<｜hy_Assistant｜>"));

        // Chinese target prompt
        let en_zh = build_translation_instruction("English", "Chinese", "Hello", None);
        assert!(en_zh.contains("将以下文本翻译为中文"));

        // Official Tencent HY-MT1.5 Terminology Intervention prompt
        let gloss = build_translation_instruction(
            "Japanese",
            "English",
            "草生える",
            Some(&[("草", "LOL")]),
        );
        assert!(gloss.contains("参考下面的翻译：\n草 翻译成 LOL"));
        assert!(gloss.contains("将以下文本翻译为英语"));

        // Mixed-language code-switch to English
        let mixed = build_translation_instruction("English", "English", "Let's go ラーメン!", None);
        assert!(mixed.contains("mixed-language sentence"));
    }

    #[test]
    fn real_hymt15_tokenizer_round_trip_and_special_tokens() {
        let Some(tok_path) =
            find_hf_cached_file("models--tencent--HY-MT1.5-1.8B", "tokenizer.json")
        else {
            eprintln!("Skipping HY-MT1.5 tokenizer test: tokenizer.json not found in HF cache");
            return;
        };
        let tok = HyMtTokenizer::from_file(&tok_path).expect("load real HY-MT1.5 tokenizer.json");
        assert_eq!(tok.vocab_size(), 120818);
        assert_eq!(tok.token_to_id(HY_BOS_TOKEN), Some(HY_BOS_ID));
        assert_eq!(tok.token_to_id(HY_USER_TOKEN), Some(HY_USER_ID));
        assert_eq!(tok.token_to_id(HY_ASSISTANT_TOKEN), Some(HY_ASSISTANT_ID));
        assert_eq!(tok.token_to_id(HY_EOS_TOKEN), Some(HY_EOS_ID));

        let chat = format_translation_chat("English", "Thai", "How are you today?", None);
        let ids = tok.encode(&chat, false).expect("encode formatted HY-MT chat prompt");
        assert_eq!(ids[0], HY_BOS_ID, "first token must be BOS 120000");
        assert_eq!(ids[1], HY_USER_ID, "second token must be User 120006");
        assert_eq!(*ids.last().unwrap(), HY_ASSISTANT_ID, "last token must be Assistant 120007");

        // Multilingual round-trip fidelity (English, Chinese, Thai, Japanese)
        for sample in [
            "Hello world! 12345 — pure Rust zero-Python runtime.",
            "今天天气真不错，我们去喝咖啡吧！",
            "สวัสดีครับ ยินดีที่ได้รู้จัก",
            "おはようございます、今日もよろしくお願いします。",
        ] {
            let enc = tok.encode(sample, false).expect("encode sample");
            assert!(!enc.is_empty());
            let dec = tok.decode(&enc, true).expect("decode sample");
            assert_eq!(dec, sample, "tokenizer round-trip mismatch");
        }
    }

    #[test]
    fn w4a16_group128_pack_and_dequant_round_trip() {
        let out_f = 4;
        let in_f = 256;
        let mut orig = Vec::with_capacity(out_f * in_f);
        let mut bf16_bytes = Vec::with_capacity(out_f * in_f * 2);
        for r in 0..out_f {
            for c in 0..in_f {
                let v = (((r * 31 + c * 7) % 15) as f32 - 7.0) * 0.125;
                let bf = f32_to_bf16(v);
                orig.push(bf16_to_f32(bf));
                bf16_bytes.extend_from_slice(&bf.to_le_bytes());
            }
        }
        let packed = pack_bf16_to_w4a16_g128(&bf16_bytes, out_f, in_f, true).expect("pack W4A16");
        assert_eq!(packed.packed_weights.len(), out_f * (in_f / 2));
        assert_eq!(packed.scales.len(), out_f * (in_f / 128));

        let deq = dequantize_w4a16_g128_cpu(&packed);
        assert_eq!(deq.len(), orig.len());
        let max_err = orig
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Values were exact multiples of 0.125 in [-0.875, +0.875], so max_err should be ~0!
        assert!(max_err < 1e-5, "unexpected W4A16 round-trip error: {max_err}");
    }

    #[test]
    fn verifies_all_355_hymt15_safetensors_keys_and_real_w8_plus_w4_mse_pack() {
        let Some(cfg_path) = find_hf_cached_file("models--tencent--HY-MT1.5-1.8B", "config.json")
        else {
            return;
        };
        let Some(st_path) =
            find_hf_cached_file("models--tencent--HY-MT1.5-1.8B", "model.safetensors")
        else {
            return;
        };
        let cfg = HyMtConfig::from_file(&cfg_path).expect("load config.json");
        let st = SafeTensorsFile::open(&st_path).expect("mmap model.safetensors");

        let h = cfg.hidden_size as u64;
        let kv = cfg.kv_dim() as u64;
        let inter = cfg.intermediate_size as u64;
        let hd = cfg.head_dim() as u64;
        let v = cfg.vocab_size as u64;

        let check = |key: &str, expected_shape: &[u64]| {
            let info = st.tensor_info(key).unwrap_or_else(|| panic!("missing key {key}"));
            assert_eq!(info.dtype, DType::BF16, "unexpected dtype on {key}");
            assert_eq!(info.shape.as_slice(), expected_shape, "shape mismatch on {key}");
        };

        check(HyMtTensorNames::EMBED_TOKENS, &[v, h]);
        check(HyMtTensorNames::FINAL_NORM, &[h]);
        check(HyMtTensorNames::LM_HEAD, &[v, h]);

        let mut verified = 3usize;
        for i in 0..cfg.num_hidden_layers {
            check(&HyMtTensorNames::input_layernorm(i), &[h]);
            check(&HyMtTensorNames::q_proj(i), &[h, h]);
            check(&HyMtTensorNames::k_proj(i), &[kv, h]);
            check(&HyMtTensorNames::v_proj(i), &[kv, h]);
            check(&HyMtTensorNames::o_proj(i), &[h, h]);
            check(&HyMtTensorNames::query_layernorm(i), &[hd]);
            check(&HyMtTensorNames::key_layernorm(i), &[hd]);
            check(&HyMtTensorNames::post_attention_layernorm(i), &[h]);
            check(&HyMtTensorNames::gate_proj(i), &[inter, h]);
            check(&HyMtTensorNames::up_proj(i), &[inter, h]);
            check(&HyMtTensorNames::down_proj(i), &[h, inter]);
            verified += 11;
        }
        assert_eq!(verified, st.len(), "every tensor in HY-MT1.5-1.8B accounted for");

        // Pack a real BF16 backbone projection (`k_proj` [512, 2048]) to W8A16 AND W4-MSE
        let k_name = HyMtTensorNames::k_proj(0);
        let k_bytes = st.tensor_bytes(&k_name).expect("read k_proj bytes");
        let orig = st.tensor_bf16_to_f32(&k_name).expect("read k_proj f32");

        let packed_w8 = pack_bf16_to_w8a16(k_bytes, cfg.kv_dim(), cfg.hidden_size)
            .expect("pack real k_proj to W8A16");
        let deq_w8 = dequantize_w8a16_cpu(&packed_w8);
        let cos_w8 = cosine_f32(&orig, &deq_w8);
        assert!(cos_w8 > 0.9995, "W8A16 cosine on real k_proj too low: {cos_w8:.6}");

        let packed_w4 = pack_bf16_to_w4a16_g128(k_bytes, cfg.kv_dim(), cfg.hidden_size, true)
            .expect("pack real k_proj to W4-MSE");
        let deq_w4 = dequantize_w4a16_g128_cpu(&packed_w4);
        let cos_w4 = cosine_f32(&orig, &deq_w4);
        assert!(cos_w4 > 0.99, "W4-MSE cosine on real k_proj too low: {cos_w4:.6}");
    }

    fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[test]
    #[ignore = "GPU E2E translation test: run only after coordinator grants GPU green light"]
    fn gpu_e2e_hymt15_translate_smoke() {
        let cfg_path = find_hf_cached_file("models--tencent--HY-MT1.5-1.8B", "config.json")
            .expect("HY-MT1.5-1.8B not cached");
        let snap_dir = cfg_path.parent().unwrap();
        let driver = CudaDriver::load_and_init().expect("load nvcuda.dll");
        let device = CudaDevice::new(driver, 0).expect("retain CUDA primary context");
        let props = device.properties().clone();
        let (free_before, total_vram) = device.mem_info().expect("cuMemGetInfo_v2 before load");

        let t_load = Instant::now();
        let mut engine = HyMtGpuEngine::load_from_snapshot_dir_ptx(Arc::clone(&device), snap_dir, 768)
            .expect("load pure-Rust HY-MT1.5-1.8B GPU engine");
        let load_s = t_load.elapsed().as_secs_f64();
        let (free_after, _) = device.mem_info().expect("cuMemGetInfo_v2 after load");
        let vram_used_mb = free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
        let total_vram_mb = total_vram as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[Pure-Rust HY-MT1.5 GPU] Device: {} ({}, {}), loaded in {:.2}s, VRAM delta: {:.1} MB / {:.0} MB total",
            props.name,
            engine.kernels.arch_target,
            if engine.kernels.is_cubin { "native SASS CUBIN" } else { "PTX JIT" },
            load_s,
            vram_used_mb,
            total_vram_mb
        );

        // Warmup run (not timed)
        let _ = engine
            .translate("English", "Thai", "Hello.", None, Some(32))
            .expect("warmup translation");

        let suite: &[(&str, &str, &str, &str)] = &[
            ("EN->JA", "English", "Japanese", "We need to deploy the production update before midnight."),
            ("EN->TH", "English", "Thai", "Good morning, can we grab coffee after the meeting?"),
            ("JA->EN", "Japanese", "English", "今日は天気がいいので、公園を散歩しましょう。"),
            ("Spanglish->EN", "Spanish", "English", "Oye bro, vamos a hacer el deploy ahorita porque el server is lagging."),
            ("Taglish->EN", "Tagalog", "English", "Tara kain tayo later after ng meeting, gutom na ako sobra."),
        ];

        let mut latencies_ms = Vec::with_capacity(suite.len());
        let mut total_gen_toks = 0usize;
        let mut total_ms = 0.0f64;

        for &(tag, src, tgt, text) in suite {
            let out = engine
                .translate(src, tgt, text, None, Some(96))
                .unwrap_or_else(|e| panic!("translation {tag} failed: {e}"));
            let tps = if out.elapsed_ms > 0.0 {
                (out.generated_tokens as f64) / (out.elapsed_ms / 1000.0)
            } else {
                0.0
            };
            eprintln!(
                "  [{tag}] prompt={} tok, gen={} tok, {:.1} ms ({:.1} tok/s) => {:?}",
                out.prompt_tokens, out.generated_tokens, out.elapsed_ms, tps, out.text
            );
            assert!(!out.text.is_empty(), "{tag} produced empty translation");
            latencies_ms.push(out.elapsed_ms);
            total_gen_toks += out.generated_tokens;
            total_ms += out.elapsed_ms;
        }

        latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = latencies_ms[latencies_ms.len() / 2];
        let avg_tps = (total_gen_toks as f64) / (total_ms / 1000.0);
        eprintln!(
            "[Pure-Rust HY-MT1.5 GPU Summary] {} prompts: p50={:.1} ms, avg_e2e_tps={:.1} tok/s, VRAM={:.1} MB",
            suite.len(),
            p50,
            avg_tps,
            vram_used_mb
        );
    }
}
