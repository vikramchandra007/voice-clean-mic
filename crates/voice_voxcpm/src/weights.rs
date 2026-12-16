//! Pure-Rust weight verification, `weight_norm` pre-folding, and CPU reference math for VoxCPM2.
//!
//! - Verifies ALL 577 tensors in `openbmb/VoxCPM2/model.safetensors` via `voice_ai::safetensors`.
//! - Verifies ALL 312 tensors in `openbmb/VoxCPM2/audiovae.pth` via `voice_ai::pth_reader` (zero
//!   pickle execution!) and pre-folds every PyTorch `weight_norm(dim=0)` `(weight_g, weight_v)` pair
//!   into fused FP32 weights on CPU at load time (`g * v / ||v||_2`).
//! - Provides pure-Rust CPU math references for MiniCPM4 LongRoPE, FSQ (`ScalarQuantizationLayer`),
//!   Snake1d, `SinusoidalPosEmb`, causal padding, sway-sampled CFM time grids, and CFG-zero-star
//!   Euler steps.

use std::path::Path;

use voice_ai::pth_reader::{PthArchive, PthDType};
use voice_ai::safetensors::{DType, SafeTensorsError, SafeTensorsFile};

use crate::config::{AudioVaeConfig, AudioVaeError, VoxCpm2Config, VoxCpm2Error};

// ---------------------------------------------------------------------------
// Exact PyTorch `weight_norm(dim=0)` Pre-Folding & Pure-Rust Math Helpers

/// Exact PyTorch `weight_norm(dim=0)` pre-folding on CPU at load time:
/// `W[i, ..] = weight_g[i] * weight_v[i, ..] / ||weight_v[i, ..]||_2`.
///
/// Works identically for both `Conv1d` (`[out_ch, in_ch/g, K]`, `weight_g [out_ch, 1, 1]`)
/// and `ConvTranspose1d` (`[in_ch, out_ch/g, K]`, `weight_g [in_ch, 1, 1]`).
pub fn fold_weight_norm_dim0(
    weight_g: &[f32],
    weight_v: &[f32],
    dim0: usize,
) -> Result<Vec<f32>, String> {
    if dim0 == 0 {
        return Err("fold_weight_norm_dim0: dim0 must be > 0".into());
    }
    if weight_g.len() != dim0 {
        return Err(format!(
            "fold_weight_norm_dim0: weight_g len {} != dim0 {}",
            weight_g.len(),
            dim0
        ));
    }
    if weight_v.len() % dim0 != 0 {
        return Err(format!(
            "fold_weight_norm_dim0: weight_v len {} not divisible by dim0 {}",
            weight_v.len(),
            dim0
        ));
    }
    let stride = weight_v.len() / dim0;
    let mut folded = vec![0.0f32; weight_v.len()];
    for i in 0..dim0 {
        let row = &weight_v[i * stride..(i + 1) * stride];
        let norm_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let norm = norm_sq.sqrt();
        let scale = if norm > 0.0 {
            (weight_g[i] as f64) / norm
        } else {
            0.0
        };
        let dst = &mut folded[i * stride..(i + 1) * stride];
        for (o, &v) in dst.iter_mut().zip(row.iter()) {
            *o = ((v as f64) * scale) as f32;
        }
    }
    Ok(folded)
}

/// Convenience alias matching `weight_norm_fold(weight_g, weight_v) -> Vec<f32>` (infers `dim0 = weight_g.len()`).
pub fn weight_norm_fold(weight_g: &[f32], weight_v: &[f32]) -> Result<Vec<f32>, String> {
    fold_weight_norm_dim0(weight_g, weight_v, weight_g.len())
}

/// Exact causal left-padding formula from `AudioVAEV2`'s `CausalConv1d`:
/// `left_pad = padding * 2 - output_padding`.
#[inline]
pub const fn causal_left_pad(padding: usize, output_padding: usize) -> usize {
    padding * 2 - output_padding
}

/// CPU helper for causal left zero-padding of a `[channels, t_len]` channel-major buffer.
pub fn causal_half_pad_f32(
    input: &[f32],
    channels: usize,
    t_len: usize,
    pad_left: usize,
) -> Vec<f32> {
    let t_out = pad_left + t_len;
    let mut out = vec![0.0f32; channels * t_out];
    for c in 0..channels {
        let src = &input[c * t_len..(c + 1) * t_len];
        let dst = &mut out[c * t_out + pad_left..(c + 1) * t_out];
        dst.copy_from_slice(src);
    }
    out
}

/// CPU reference Snake1d activation (`x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)`).
#[inline]
pub fn snake1d_scalar(x: f32, alpha: f32) -> f32 {
    let s = (alpha * x).sin();
    x + (s * s) / (alpha + 1e-9)
}

/// CPU reference `ScalarQuantizationLayer` (FSQ) activation:
/// `round_ties_even(tanh(x) * scale) / scale`.
#[inline]
pub fn fsq_scalar(x: f32, scale: f32) -> f32 {
    let t = x.tanh();
    (t * scale).round_ties_even() / scale
}

/// CPU reference `SinusoidalPosEmb(dim, scale=1000.0)` matching `VoxCPMLocDiTV2`.
pub fn sinusoidal_pos_emb_cpu(t_val: f32, dim: usize, scale: f32) -> Vec<f32> {
    assert!(dim % 2 == 0 && dim >= 4, "dim must be even >= 4");
    let half = dim / 2;
    let emb_step = 10_000.0f64.ln() / ((half - 1) as f64);
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let angle = (scale as f64) * (t_val as f64) * (-(i as f64) * emb_step).exp();
        out[i] = angle.sin() as f32;
        out[i + half] = angle.cos() as f32;
    }
    out
}

/// CPU reference `UnifiedCFM` sway-sampled time grid `t_span` from `1.0 -> 0.0`.
pub fn cfm_sway_t_span(n_timesteps: usize, sway_sampling_coef: f32) -> Vec<f32> {
    let n = n_timesteps.max(1);
    let mut t_span = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let lin = 1.0f32 - (i as f32) / (n as f32);
        let warped =
            lin + sway_sampling_coef * ((std::f32::consts::FRAC_PI_2 * lin).cos() - 1.0 + lin);
        t_span.push(warped);
    }
    t_span
}

/// CPU reference `UnifiedCFM` CFG-zero-star velocity combination + Euler step.
pub fn cfm_euler_cfg_step_cpu(
    x: &mut [f32],
    v_cond: &[f32],
    v_uncond: &[f32],
    dt: f32,
    cfg_value: f32,
    use_cfg_zero_star: bool,
) {
    assert_eq!(x.len(), v_cond.len());
    assert_eq!(x.len(), v_uncond.len());
    let st_star = if use_cfg_zero_star {
        let mut dot = 0.0f64;
        let mut sq = 0.0f64;
        for (&vc, &vu) in v_cond.iter().zip(v_uncond.iter()) {
            dot += (vc as f64) * (vu as f64);
            sq += (vu as f64) * (vu as f64);
        }
        (dot / (sq + 1e-8)) as f32
    } else {
        1.0f32
    };
    for i in 0..x.len() {
        let vu_scaled = v_uncond[i] * st_star;
        let v_cfg = vu_scaled + cfg_value * (v_cond[i] - vu_scaled);
        x[i] -= dt * v_cfg;
    }
}

/// CPU reference `MiniCPMLongRoPE` precomputation (`[table_len, head_dim / 2]` FP32 tables).
pub fn precompute_minicpm4_longrope(
    head_dim: usize,
    rope_theta: f64,
    max_position_embeddings: usize,
    original_max_position_embeddings: usize,
    short_factor: &[f64],
    long_factor: &[f64],
    table_len: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let half = head_dim / 2;
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(format!("invalid head_dim {head_dim}"));
    }
    let ext_factors = if max_position_embeddings > original_max_position_embeddings {
        long_factor
    } else {
        short_factor
    };
    if ext_factors.len() != half {
        return Err(format!(
            "LongRoPE factor len {} != head_dim/2 ({half})",
            ext_factors.len()
        ));
    }
    let scale = (max_position_embeddings as f64) / (original_max_position_embeddings.max(2) as f64);
    let scaling_factor =
        (1.0 + scale.ln() / (original_max_position_embeddings.max(2) as f64).ln()).sqrt();

    let mut eff_freq = Vec::with_capacity(half);
    for (i, &ext) in ext_factors.iter().enumerate() {
        let inv_f = 1.0 / rope_theta.powf((2 * i) as f64 / (head_dim as f64));
        eff_freq.push(inv_f / ext);
    }

    let mut cos = Vec::with_capacity(table_len * half);
    let mut sin = Vec::with_capacity(table_len * half);
    for pos in 0..table_len {
        let p = pos as f64;
        for &f in &eff_freq {
            let ang = p * f;
            cos.push((ang.cos() * scaling_factor) as f32);
            sin.push((ang.sin() * scaling_factor) as f32);
        }
    }
    Ok((cos, sin))
}

// ---------------------------------------------------------------------------
// Exhaustive `model.safetensors` Schema Verifier (577 Tensors)

/// Verify ALL 577 tensor keys, exact BF16 dtypes, and exact shapes in `model.safetensors`
/// purely on CPU without touching the GPU.
pub fn verify_voxcpm2_safetensors(
    cfg: &VoxCpm2Config,
    st: &SafeTensorsFile,
) -> Result<usize, VoxCpm2Error> {
    let mut count = 0usize;
    let mut check = |key: &str, shape: &[u64]| -> Result<(), VoxCpm2Error> {
        let info = st
            .tensor_info(key)
            .ok_or_else(|| SafeTensorsError::TensorNotFound(key.to_string()))?;
        if info.dtype != DType::BF16 {
            return Err(SafeTensorsError::DTypeMismatch {
                tensor: key.to_string(),
                expected: DType::BF16,
                actual: info.dtype,
            }
            .into());
        }
        if info.shape.as_slice() != shape {
            return Err(VoxCpm2Error::ConfigInvalid(format!(
                "tensor {key} shape {:?} != expected {:?}",
                info.shape, shape
            )));
        }
        count += 1;
        Ok(())
    };

    let h = cfg.lm_config.hidden_size as u64;
    let inter = cfg.lm_config.intermediate_size as u64;
    let q = cfg.lm_config.q_dim() as u64;
    let kv = cfg.lm_config.kv_dim() as u64;
    let v = cfg.lm_config.vocab_size as u64;

    // 1. base_lm (28L)
    check("base_lm.embed_tokens.weight", &[v, h])?;
    check("base_lm.norm.weight", &[h])?;
    for i in 0..cfg.lm_config.num_hidden_layers {
        check(&format!("base_lm.layers.{i}.input_layernorm.weight"), &[h])?;
        check(&format!("base_lm.layers.{i}.post_attention_layernorm.weight"), &[h])?;
        check(&format!("base_lm.layers.{i}.self_attn.q_proj.weight"), &[q, h])?;
        check(&format!("base_lm.layers.{i}.self_attn.k_proj.weight"), &[kv, h])?;
        check(&format!("base_lm.layers.{i}.self_attn.v_proj.weight"), &[kv, h])?;
        check(&format!("base_lm.layers.{i}.self_attn.o_proj.weight"), &[h, q])?;
        check(&format!("base_lm.layers.{i}.mlp.gate_proj.weight"), &[inter, h])?;
        check(&format!("base_lm.layers.{i}.mlp.up_proj.weight"), &[inter, h])?;
        check(&format!("base_lm.layers.{i}.mlp.down_proj.weight"), &[h, inter])?;
    }

    // 2. residual_lm (8L)
    check("residual_lm.norm.weight", &[h])?;
    for i in 0..cfg.residual_lm_num_layers {
        check(&format!("residual_lm.layers.{i}.input_layernorm.weight"), &[h])?;
        check(&format!("residual_lm.layers.{i}.post_attention_layernorm.weight"), &[h])?;
        check(&format!("residual_lm.layers.{i}.self_attn.q_proj.weight"), &[q, h])?;
        check(&format!("residual_lm.layers.{i}.self_attn.k_proj.weight"), &[kv, h])?;
        check(&format!("residual_lm.layers.{i}.self_attn.v_proj.weight"), &[kv, h])?;
        check(&format!("residual_lm.layers.{i}.self_attn.o_proj.weight"), &[h, q])?;
        check(&format!("residual_lm.layers.{i}.mlp.gate_proj.weight"), &[inter, h])?;
        check(&format!("residual_lm.layers.{i}.mlp.up_proj.weight"), &[inter, h])?;
        check(&format!("residual_lm.layers.{i}.mlp.down_proj.weight"), &[h, inter])?;
    }

    // 3. feat_encoder (12L VoxCPMLocEnc)
    let eh = cfg.encoder_config.hidden_dim as u64;
    let effn = cfg.encoder_config.ffn_dim as u64;
    let eq = cfg.encoder_config.q_dim() as u64;
    let ekv = (cfg.lm_config.num_key_value_heads * cfg.encoder_config.head_dim()) as u64;
    let fd = cfg.feat_dim as u64;
    check("feat_encoder.special_token", &[1, 1, 1, eh])?;
    check("feat_encoder.in_proj.weight", &[eh, fd])?;
    check("feat_encoder.in_proj.bias", &[eh])?;
    check("feat_encoder.encoder.norm.weight", &[eh])?;
    for i in 0..cfg.encoder_config.num_layers {
        check(&format!("feat_encoder.encoder.layers.{i}.input_layernorm.weight"), &[eh])?;
        check(&format!("feat_encoder.encoder.layers.{i}.post_attention_layernorm.weight"), &[eh])?;
        check(&format!("feat_encoder.encoder.layers.{i}.self_attn.q_proj.weight"), &[eq, eh])?;
        check(&format!("feat_encoder.encoder.layers.{i}.self_attn.k_proj.weight"), &[ekv, eh])?;
        check(&format!("feat_encoder.encoder.layers.{i}.self_attn.v_proj.weight"), &[ekv, eh])?;
        check(&format!("feat_encoder.encoder.layers.{i}.self_attn.o_proj.weight"), &[eh, eq])?;
        check(&format!("feat_encoder.encoder.layers.{i}.mlp.gate_proj.weight"), &[effn, eh])?;
        check(&format!("feat_encoder.encoder.layers.{i}.mlp.up_proj.weight"), &[effn, eh])?;
        check(&format!("feat_encoder.encoder.layers.{i}.mlp.down_proj.weight"), &[eh, effn])?;
    }

    // 4. feat_decoder.estimator (12L VoxCPMLocDiTV2)
    let dh = cfg.dit_config.hidden_dim as u64;
    let dffn = cfg.dit_config.ffn_dim as u64;
    let dq = cfg.dit_config.q_dim() as u64;
    let dkv = (cfg.lm_config.num_key_value_heads * cfg.dit_config.head_dim()) as u64;
    check("feat_decoder.estimator.in_proj.weight", &[dh, fd])?;
    check("feat_decoder.estimator.in_proj.bias", &[dh])?;
    check("feat_decoder.estimator.cond_proj.weight", &[dh, fd])?;
    check("feat_decoder.estimator.cond_proj.bias", &[dh])?;
    check("feat_decoder.estimator.out_proj.weight", &[fd, dh])?;
    check("feat_decoder.estimator.out_proj.bias", &[fd])?;
    check("feat_decoder.estimator.time_mlp.linear_1.weight", &[dh, dh])?;
    check("feat_decoder.estimator.time_mlp.linear_1.bias", &[dh])?;
    check("feat_decoder.estimator.time_mlp.linear_2.weight", &[dh, dh])?;
    check("feat_decoder.estimator.time_mlp.linear_2.bias", &[dh])?;
    check("feat_decoder.estimator.delta_time_mlp.linear_1.weight", &[dh, dh])?;
    check("feat_decoder.estimator.delta_time_mlp.linear_1.bias", &[dh])?;
    check("feat_decoder.estimator.delta_time_mlp.linear_2.weight", &[dh, dh])?;
    check("feat_decoder.estimator.delta_time_mlp.linear_2.bias", &[dh])?;
    check("feat_decoder.estimator.decoder.norm.weight", &[dh])?;
    for i in 0..cfg.dit_config.num_layers {
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.input_layernorm.weight"), &[dh])?;
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.post_attention_layernorm.weight"), &[dh])?;
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.self_attn.q_proj.weight"), &[dq, dh])?;
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.self_attn.k_proj.weight"), &[dkv, dh])?;
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.self_attn.v_proj.weight"), &[dkv, dh])?;
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.self_attn.o_proj.weight"), &[dh, dq])?;
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.mlp.gate_proj.weight"), &[dffn, dh])?;
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.mlp.up_proj.weight"), &[dffn, dh])?;
        check(&format!("feat_decoder.estimator.decoder.layers.{i}.mlp.down_proj.weight"), &[dh, dffn])?;
    }

    // 5. Projections, FSQ, Stop Predictor
    let fsq_d = cfg.scalar_quantization_latent_dim as u64;
    check("fsq_layer.in_proj.weight", &[fsq_d, h])?;
    check("fsq_layer.in_proj.bias", &[fsq_d])?;
    check("fsq_layer.out_proj.weight", &[h, fsq_d])?;
    check("fsq_layer.out_proj.bias", &[h])?;
    check("enc_to_lm_proj.weight", &[h, eh])?;
    check("enc_to_lm_proj.bias", &[h])?;
    check("lm_to_dit_proj.weight", &[dh, h])?;
    check("lm_to_dit_proj.bias", &[dh])?;
    check("res_to_dit_proj.weight", &[dh, h])?;
    check("res_to_dit_proj.bias", &[dh])?;
    check("fusion_concat_proj.weight", &[h, h * 2])?;
    check("fusion_concat_proj.bias", &[h])?;
    check("stop_proj.weight", &[h, h])?;
    check("stop_proj.bias", &[h])?;
    check("stop_head.weight", &[2, h])?;

    if count != st.len() {
        return Err(VoxCpm2Error::ConfigInvalid(format!(
            "verified {count} tensors but model.safetensors has {}",
            st.len()
        )));
    }
    Ok(count)
}

// ---------------------------------------------------------------------------
// AudioVAEV2 CPU Weight Loader & Pre-Folder (All 312 `audiovae.pth` Tensors)

#[derive(Debug, Clone)]
pub struct FoldedConv1dCpu {
    pub in_ch: usize,
    pub out_ch: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
    pub pad_left: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct FoldedConvTranspose1dCpu {
    pub in_ch: usize,
    pub out_ch: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub groups: usize,
    pub trim_right: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ResidualUnitCpu {
    pub dim: usize,
    pub snake0_alpha: Vec<f32>,
    pub conv_dw: FoldedConv1dCpu,
    pub snake1_alpha: Vec<f32>,
    pub conv_pw: FoldedConv1dCpu,
}

#[derive(Debug, Clone)]
pub struct EncoderBlockCpu {
    pub res_units: [ResidualUnitCpu; 3],
    pub snake_alpha: Vec<f32>,
    pub downsample: FoldedConv1dCpu,
}

#[derive(Debug, Clone)]
pub struct DecoderBlockCpu {
    pub sr_scale: Option<Vec<f32>>,
    pub sr_bias: Option<Vec<f32>>,
    pub snake_alpha: Vec<f32>,
    pub upsample: FoldedConvTranspose1dCpu,
    pub res_units: [ResidualUnitCpu; 3],
}

/// Complete CPU-side pre-folded weights for `AudioVAEV2`, verified against all 312 checkpoint tensors.
#[derive(Debug, Clone)]
pub struct AudioVaeWeightsCpu {
    pub config: AudioVaeConfig,
    pub verified_tensor_count: usize,
    pub sr_bin_boundaries: Option<Vec<i32>>,
    pub active_sr_bucket: usize,
    pub enc_in_conv: FoldedConv1dCpu,
    pub enc_blocks: Vec<EncoderBlockCpu>,
    pub enc_fc_mu: FoldedConv1dCpu,
    pub dec_in_dw: Option<FoldedConv1dCpu>,
    pub dec_in_conv: FoldedConv1dCpu,
    pub dec_blocks: Vec<DecoderBlockCpu>,
    pub dec_final_snake: Vec<f32>,
    pub dec_final_conv: FoldedConv1dCpu,
}

impl AudioVaeWeightsCpu {
    /// Load and verify ALL tensors in `audiovae.pth` (312 tensors for VoxCPM2),
    /// pre-folding every `weight_g`/`weight_v` pair into standard convolution weights on CPU.
    pub fn load_from_pth<P: AsRef<Path>>(
        path: P,
        config: AudioVaeConfig,
    ) -> Result<Self, AudioVaeError> {
        let pth = PthArchive::open(path)?;
        Self::from_archive(&pth, config)
    }

    pub fn from_archive(pth: &PthArchive, config: AudioVaeConfig) -> Result<Self, AudioVaeError> {
        let mut seen: usize = 0;

        let load_snake = |prefix: &str, ch: usize, seen: &mut usize| -> Result<Vec<f32>, AudioVaeError> {
            let key = format!("{prefix}.alpha");
            let info = pth
                .tensor_info(&key)
                .ok_or_else(|| AudioVaeError::InvalidWeights(format!("missing tensor {key}")))?;
            if info.shape != [1, ch as u64, 1] {
                return Err(AudioVaeError::InvalidWeights(format!(
                    "{key} shape {:?} != [1, {ch}, 1]",
                    info.shape
                )));
            }
            *seen += 1;
            Ok(pth.read_tensor_as_f32(&key)?)
        };

        let load_wn_conv1d = |prefix: &str,
                              in_ch: usize,
                              out_ch: usize,
                              k: usize,
                              stride: usize,
                              dilation: usize,
                              groups: usize,
                              pad_left: usize,
                              seen: &mut usize|
         -> Result<FoldedConv1dCpu, AudioVaeError> {
            let k_b = format!("{prefix}.bias");
            let k_g = format!("{prefix}.weight_g");
            let k_v = format!("{prefix}.weight_v");

            let exp_v = [out_ch as u64, (in_ch / groups) as u64, k as u64];
            let exp_g = [out_ch as u64, 1, 1];
            let exp_b = [out_ch as u64];

            check_pth_shape(pth, &k_b, &exp_b)?;
            check_pth_shape(pth, &k_g, &exp_g)?;
            check_pth_shape(pth, &k_v, &exp_v)?;

            let bias = pth.read_tensor_as_f32(&k_b)?;
            let wg = pth.read_tensor_as_f32(&k_g)?;
            let wv = pth.read_tensor_as_f32(&k_v)?;
            let weight = fold_weight_norm_dim0(&wg, &wv, out_ch)
                .map_err(AudioVaeError::InvalidWeights)?;
            *seen += 3;

            Ok(FoldedConv1dCpu {
                in_ch,
                out_ch,
                kernel_size: k,
                stride,
                dilation,
                groups,
                pad_left,
                weight,
                bias,
            })
        };

        let load_wn_conv_t = |prefix: &str,
                              in_ch: usize,
                              out_ch: usize,
                              k: usize,
                              stride: usize,
                              groups: usize,
                              trim_right: usize,
                              seen: &mut usize|
         -> Result<FoldedConvTranspose1dCpu, AudioVaeError> {
            let k_b = format!("{prefix}.bias");
            let k_g = format!("{prefix}.weight_g");
            let k_v = format!("{prefix}.weight_v");

            let exp_v = [in_ch as u64, (out_ch / groups) as u64, k as u64];
            let exp_g = [in_ch as u64, 1, 1];
            let exp_b = [out_ch as u64];

            check_pth_shape(pth, &k_b, &exp_b)?;
            check_pth_shape(pth, &k_g, &exp_g)?;
            check_pth_shape(pth, &k_v, &exp_v)?;

            let bias = pth.read_tensor_as_f32(&k_b)?;
            let wg = pth.read_tensor_as_f32(&k_g)?;
            let wv = pth.read_tensor_as_f32(&k_v)?;
            let weight = fold_weight_norm_dim0(&wg, &wv, in_ch)
                .map_err(AudioVaeError::InvalidWeights)?;
            *seen += 3;

            Ok(FoldedConvTranspose1dCpu {
                in_ch,
                out_ch,
                kernel_size: k,
                stride,
                groups,
                trim_right,
                weight,
                bias,
            })
        };

        let load_res_unit = |prefix: &str,
                             dim: usize,
                             dilation: usize,
                             groups: usize,
                             seen: &mut usize|
         -> Result<ResidualUnitCpu, AudioVaeError> {
            let snake0_alpha = load_snake(&format!("{prefix}.0"), dim, seen)?;
            let pad = ((7 - 1) * dilation) / 2;
            let conv_dw = load_wn_conv1d(
                &format!("{prefix}.1"),
                dim,
                dim,
                7,
                1,
                dilation,
                groups,
                causal_left_pad(pad, 0),
                seen,
            )?;
            let snake1_alpha = load_snake(&format!("{prefix}.2"), dim, seen)?;
            let conv_pw = load_wn_conv1d(&format!("{prefix}.3"), dim, dim, 1, 1, 1, 1, 0, seen)?;
            Ok(ResidualUnitCpu {
                dim,
                snake0_alpha,
                conv_dw,
                snake1_alpha,
                conv_pw,
            })
        };

        // ---- Encoder ----
        let enc_in_conv = load_wn_conv1d(
            "encoder.block.0",
            1,
            config.encoder_dim,
            7,
            1,
            1,
            1,
            causal_left_pad(3, 0),
            &mut seen,
        )?;

        let mut enc_blocks = Vec::with_capacity(config.encoder_rates.len());
        let mut d_model = config.encoder_dim;
        for (idx, &stride) in config.encoder_rates.iter().enumerate() {
            let in_c = d_model;
            let out_c = d_model * 2;
            let groups = if config.depthwise { in_c } else { 1 };
            let blk = idx + 1;
            let r0 = load_res_unit(&format!("encoder.block.{blk}.block.0.block"), in_c, 1, groups, &mut seen)?;
            let r1 = load_res_unit(&format!("encoder.block.{blk}.block.1.block"), in_c, 3, groups, &mut seen)?;
            let r2 = load_res_unit(&format!("encoder.block.{blk}.block.2.block"), in_c, 9, groups, &mut seen)?;
            let snake_alpha = load_snake(&format!("encoder.block.{blk}.block.3"), in_c, &mut seen)?;
            let pad = (stride + 1) / 2;
            let out_pad = stride % 2;
            let downsample = load_wn_conv1d(
                &format!("encoder.block.{blk}.block.4"),
                in_c,
                out_c,
                2 * stride,
                stride,
                1,
                1,
                causal_left_pad(pad, out_pad),
                &mut seen,
            )?;
            enc_blocks.push(EncoderBlockCpu {
                res_units: [r0, r1, r2],
                snake_alpha,
                downsample,
            });
            d_model = out_c;
        }

        let enc_fc_mu = load_wn_conv1d(
            "encoder.fc_mu",
            d_model,
            config.latent_dim,
            3,
            1,
            1,
            1,
            causal_left_pad(1, 0),
            &mut seen,
        )?;
        let _enc_fc_logvar = load_wn_conv1d(
            "encoder.fc_logvar",
            d_model,
            config.latent_dim,
            3,
            1,
            1,
            1,
            causal_left_pad(1, 0),
            &mut seen,
        )?;

        // ---- Decoder ----
        let (sr_bin_boundaries, sr_buckets, active_sr_bucket) =
            if let Some(info) = pth.tensor_info("decoder.sr_bin_boundaries") {
                if info.dtype != PthDType::I32 {
                    return Err(AudioVaeError::InvalidWeights(format!(
                        "decoder.sr_bin_boundaries dtype {:?} != I32",
                        info.dtype
                    )));
                }
                let bins = pth.read_tensor_i32("decoder.sr_bin_boundaries")?;
                seen += 1;
                let buckets = bins.len() + 1;
                let idx = AudioVaeConfig::sr_bucket_index(config.out_sample_rate as i32, &bins);
                (Some(bins), buckets, idx)
            } else {
                (None, 0, 0)
            };

        let (dec_in_dw, dec_in_conv, dec_block_start) = if config.depthwise {
            let dw = load_wn_conv1d(
                "decoder.model.0",
                config.latent_dim,
                config.latent_dim,
                7,
                1,
                1,
                config.latent_dim,
                causal_left_pad(3, 0),
                &mut seen,
            )?;
            let pw = load_wn_conv1d(
                "decoder.model.1",
                config.latent_dim,
                config.decoder_dim,
                1,
                1,
                1,
                1,
                0,
                &mut seen,
            )?;
            (Some(dw), pw, 2usize)
        } else {
            let c0 = load_wn_conv1d(
                "decoder.model.0",
                config.latent_dim,
                config.decoder_dim,
                7,
                1,
                1,
                1,
                causal_left_pad(3, 0),
                &mut seen,
            )?;
            (None, c0, 1usize)
        };

        let mut dec_blocks = Vec::with_capacity(config.decoder_rates.len());
        let mut out_dim = config.decoder_dim;
        for (idx, &stride) in config.decoder_rates.iter().enumerate() {
            let in_c = config.decoder_dim >> idx;
            let out_c = config.decoder_dim >> (idx + 1);
            out_dim = out_c;
            let groups = if config.depthwise { out_c } else { 1 };
            let m_idx = dec_block_start + idx;

            let (sr_scale, sr_bias) = if sr_bin_boundaries.is_some() {
                let sk = format!("decoder.sr_cond_model.{m_idx}.scale_embed.weight");
                let bk = format!("decoder.sr_cond_model.{m_idx}.bias_embed.weight");
                check_pth_shape(pth, &sk, &[sr_buckets as u64, in_c as u64])?;
                check_pth_shape(pth, &bk, &[sr_buckets as u64, in_c as u64])?;
                let s_all = pth.read_tensor_as_f32(&sk)?;
                let b_all = pth.read_tensor_as_f32(&bk)?;
                seen += 2;
                let off = active_sr_bucket * in_c;
                (
                    Some(s_all[off..off + in_c].to_vec()),
                    Some(b_all[off..off + in_c].to_vec()),
                )
            } else {
                (None, None)
            };

            let snake_alpha = load_snake(&format!("decoder.model.{m_idx}.block.0"), in_c, &mut seen)?;
            let pad = (stride + 1) / 2;
            let out_pad = stride % 2;
            let upsample = load_wn_conv_t(
                &format!("decoder.model.{m_idx}.block.1"),
                in_c,
                out_c,
                2 * stride,
                stride,
                1,
                causal_left_pad(pad, out_pad),
                &mut seen,
            )?;
            let r0 = load_res_unit(&format!("decoder.model.{m_idx}.block.2.block"), out_c, 1, groups, &mut seen)?;
            let r1 = load_res_unit(&format!("decoder.model.{m_idx}.block.3.block"), out_c, 3, groups, &mut seen)?;
            let r2 = load_res_unit(&format!("decoder.model.{m_idx}.block.4.block"), out_c, 9, groups, &mut seen)?;
            dec_blocks.push(DecoderBlockCpu {
                sr_scale,
                sr_bias,
                snake_alpha,
                upsample,
                res_units: [r0, r1, r2],
            });
        }

        let final_snake_idx = dec_block_start + config.decoder_rates.len();
        let dec_final_snake = load_snake(&format!("decoder.model.{final_snake_idx}"), out_dim, &mut seen)?;
        let dec_final_conv = load_wn_conv1d(
            &format!("decoder.model.{}", final_snake_idx + 1),
            out_dim,
            1,
            7,
            1,
            1,
            1,
            causal_left_pad(3, 0),
            &mut seen,
        )?;

        if seen != pth.len() {
            return Err(AudioVaeError::InvalidWeights(format!(
                "verified {seen} tensors but audiovae.pth has {} tensors",
                pth.len()
            )));
        }

        Ok(Self {
            config,
            verified_tensor_count: seen,
            sr_bin_boundaries,
            active_sr_bucket,
            enc_in_conv,
            enc_blocks,
            enc_fc_mu,
            dec_in_dw,
            dec_in_conv,
            dec_blocks,
            dec_final_snake,
            dec_final_conv,
        })
    }

    /// Total FP32 weight bytes uploaded to GPU VRAM (after weight_norm folding).
    pub fn gpu_weight_bytes(&self) -> usize {
        let conv_b = |c: &FoldedConv1dCpu| (c.weight.len() + c.bias.len()) * 4;
        let convt_b = |c: &FoldedConvTranspose1dCpu| (c.weight.len() + c.bias.len()) * 4;
        let ru_b = |r: &ResidualUnitCpu| {
            (r.snake0_alpha.len() + r.snake1_alpha.len()) * 4
                + conv_b(&r.conv_dw)
                + conv_b(&r.conv_pw)
        };
        let mut total = conv_b(&self.enc_in_conv) + conv_b(&self.enc_fc_mu);
        for eb in &self.enc_blocks {
            total += eb.snake_alpha.len() * 4 + conv_b(&eb.downsample);
            for r in &eb.res_units {
                total += ru_b(r);
            }
        }
        if let Some(ref dw) = self.dec_in_dw {
            total += conv_b(dw);
        }
        total += conv_b(&self.dec_in_conv)
            + self.dec_final_snake.len() * 4
            + conv_b(&self.dec_final_conv);
        for db in &self.dec_blocks {
            total += db.snake_alpha.len() * 4 + convt_b(&db.upsample);
            if let Some(ref s) = db.sr_scale {
                total += s.len() * 4;
            }
            if let Some(ref b) = db.sr_bias {
                total += b.len() * 4;
            }
            for r in &db.res_units {
                total += ru_b(r);
            }
        }
        total
    }
}

fn check_pth_shape(pth: &PthArchive, key: &str, expected: &[u64]) -> Result<(), AudioVaeError> {
    let info = pth
        .tensor_info(key)
        .ok_or_else(|| AudioVaeError::InvalidWeights(format!("missing tensor {key}")))?;
    if info.shape.as_slice() != expected {
        return Err(AudioVaeError::InvalidWeights(format!(
            "{key} shape {:?} != expected {:?}",
            info.shape, expected
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_ai::kernels::{
        dequantize_w4a16_g128_cpu, dequantize_w8a16_cpu, pack_bf16_to_w4a16_g128,
        pack_bf16_to_w8a16,
    };
    use voice_ai::safetensors::find_hf_cached_file;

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
    fn weight_norm_dim0_folding_is_exact() {
        let wg = vec![2.5f32, -10.0f32];
        let wv = vec![3.0f32, 4.0, 0.0, 3.0, 4.0, 0.0];
        let folded = weight_norm_fold(&wg, &wv).expect("fold weight_norm");
        assert!((folded[0] - 1.5).abs() < 1e-6);
        assert!((folded[1] - 2.0).abs() < 1e-6);
        assert!((folded[2] - 0.0).abs() < 1e-6);
        assert!((folded[3] - (-6.0)).abs() < 1e-6);
        assert!((folded[4] - (-8.0)).abs() < 1e-6);
        assert!((folded[5] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn causal_padding_and_snake1d_math() {
        for s in [2usize, 5, 6, 8] {
            let padding = (s + 1) / 2;
            let out_pad = s % 2;
            assert_eq!(causal_left_pad(padding, out_pad), s);
        }
        for d in [1usize, 3, 9] {
            let pad = ((7 - 1) * d) / 2;
            assert_eq!(causal_left_pad(pad, 0), 6 * d);
        }
        let padded = causal_half_pad_f32(&[1.0, 2.0, 3.0, 4.0], 2, 2, 3);
        assert_eq!(padded, vec![0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 4.0]);

        assert!((snake1d_scalar(0.0, 1.5) - 0.0).abs() < 1e-7);
        let y = snake1d_scalar(std::f32::consts::FRAC_PI_2, 1.0);
        assert!((y - (std::f32::consts::FRAC_PI_2 + 1.0)).abs() < 1e-6);
    }

    #[test]
    fn fsq_sinusoidal_longrope_and_cfm_math() {
        assert_eq!(fsq_scalar(0.0, 9.0), 0.0);
        assert!((fsq_scalar(10.0, 9.0) - 1.0).abs() < 1e-6);
        assert!((fsq_scalar(-10.0, 9.0) - (-1.0)).abs() < 1e-6);
        let v = fsq_scalar(0.5, 9.0);
        let expected = ((0.5f32.tanh() * 9.0).round_ties_even()) / 9.0;
        assert!((v - expected).abs() < 1e-7);

        let e0 = sinusoidal_pos_emb_cpu(0.0, 1024, 1000.0);
        assert_eq!(e0.len(), 1024);
        for i in 0..512 {
            assert!(e0[i].abs() < 1e-7);
            assert!((e0[i + 512] - 1.0).abs() < 1e-7);
        }
        let e1 = sinusoidal_pos_emb_cpu(1.0, 1024, 1000.0);
        assert!((e1[0] - 1000.0f64.sin() as f32).abs() < 1e-5);
        assert!((e1[511] - 0.1f64.sin() as f32).abs() < 1e-6);
        assert!((e1[1023] - 0.1f64.cos() as f32).abs() < 1e-6);

        let factors = vec![2.0f64; 64];
        let (cos, sin) =
            precompute_minicpm4_longrope(128, 10000.0, 32768, 32768, &factors, &factors, 8)
                .expect("longrope");
        assert_eq!(cos.len(), 8 * 64);
        for i in 0..64 {
            assert!((cos[i] - 1.0).abs() < 1e-6);
            assert!(sin[i].abs() < 1e-6);
        }
        assert!((cos[64] - 0.5f32.cos()).abs() < 1e-6);
        assert!((sin[64] - 0.5f32.sin()).abs() < 1e-6);

        let ts = cfm_sway_t_span(6, 1.0);
        assert_eq!(ts.len(), 7);
        assert!((ts[0] - 1.0).abs() < 1e-6);
        assert!(ts[6].abs() < 1e-6);
        for w in ts.windows(2) {
            assert!(w[0] > w[1]);
        }

        let mut x = vec![1.0f32, 2.0];
        cfm_euler_cfg_step_cpu(&mut x, &[3.0, 4.0], &[1.0, 0.0], 0.5, 2.0, false);
        assert!((x[0] - (-1.5)).abs() < 1e-6);
        assert!((x[1] - (-2.0)).abs() < 1e-6);

        let mut x2 = vec![1.0f32, 1.0];
        cfm_euler_cfg_step_cpu(&mut x2, &[2.0, 0.0], &[1.0, 0.0], 0.25, 2.0, true);
        assert!((x2[0] - 0.5).abs() < 1e-5);
        assert!((x2[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn loads_and_folds_all_312_real_audiovae_pth_tensors_cpu() {
        let Some(pth_path) = find_hf_cached_file("models--openbmb--VoxCPM2", "audiovae.pth") else {
            eprintln!("Skipping AudioVAE CPU weight test: audiovae.pth not found in HF cache");
            return;
        };
        let cpu = AudioVaeWeightsCpu::load_from_pth(&pth_path, AudioVaeConfig::default())
            .expect("load and fold all 312 tensors from real audiovae.pth");

        assert_eq!(cpu.verified_tensor_count, 312);
        assert_eq!(cpu.sr_bin_boundaries.as_deref(), Some(&[20000, 30000, 40000][..]));
        assert_eq!(cpu.active_sr_bucket, 3);
        assert_eq!(cpu.enc_blocks.len(), 4);
        assert_eq!(cpu.dec_blocks.len(), 6);
        assert!(cpu.dec_in_dw.is_some());

        let pth = PthArchive::open(&pth_path).unwrap();
        let g_fc = pth.read_tensor_f32("encoder.fc_mu.weight_g").unwrap();
        let stride = 2048 * 3;
        for ch in 0..64 {
            let row = &cpu.enc_fc_mu.weight[ch * stride..(ch + 1) * stride];
            let norm = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            assert!(
                (norm - (g_fc[ch].abs() as f64)).abs() < 1e-4,
                "fc_mu ch {ch} folded L2 norm {norm} != |weight_g| {}",
                g_fc[ch].abs()
            );
        }

        let g_up = pth.read_tensor_f32("decoder.model.2.block.1.weight_g").unwrap();
        let up_stride = 1024 * 16;
        for ic in [0usize, 17, 511, 2047] {
            let row = &cpu.dec_blocks[0].upsample.weight[ic * up_stride..(ic + 1) * up_stride];
            let norm = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            assert!(
                (norm - (g_up[ic].abs() as f64)).abs() < 1e-4,
                "decoder upsample0 ic {ic} folded L2 norm {norm} != |weight_g| {}",
                g_up[ic].abs()
            );
        }

        assert!(cpu.enc_in_conv.weight.iter().all(|v| v.is_finite()));
        assert!(cpu.dec_final_conv.weight.iter().all(|v| v.is_finite()));
        let mb = cpu.gpu_weight_bytes() as f64 / (1024.0 * 1024.0);
        assert!(mb > 150.0 && mb < 500.0, "unexpected AudioVAE weight size: {mb:.1} MiB");
    }

    #[test]
    fn verifies_all_577_voxcpm2_safetensors_and_real_w4_mse_plus_w8_pack() {
        let Some(cfg_path) = find_hf_cached_file("models--openbmb--VoxCPM2", "config.json") else {
            return;
        };
        let Some(st_path) = find_hf_cached_file("models--openbmb--VoxCPM2", "model.safetensors")
        else {
            return;
        };
        let cfg = VoxCpm2Config::from_file(&cfg_path).expect("load VoxCPM2 config.json");
        let st = SafeTensorsFile::open(&st_path).expect("mmap VoxCPM2 model.safetensors");

        let verified = verify_voxcpm2_safetensors(&cfg, &st)
            .expect("verify all 577 tensors in VoxCPM2 model.safetensors");
        assert_eq!(verified, 577);

        let base_k_key = "base_lm.layers.0.self_attn.k_proj.weight";
        let base_k_orig = st.tensor_bf16_to_f32(base_k_key).unwrap();
        let base_k_w4_rtn =
            pack_bf16_to_w4a16_g128(st.tensor_bytes(base_k_key).unwrap(), 256, 2048, false)
                .expect("pack base_lm k_proj W4-RTN");
        let base_k_w4 =
            pack_bf16_to_w4a16_g128(st.tensor_bytes(base_k_key).unwrap(), 256, 2048, true)
                .expect("pack base_lm k_proj W4-MSE");
        let cos_w4_rtn = cosine_f32(&base_k_orig, &dequantize_w4a16_g128_cpu(&base_k_w4_rtn));
        let cos_w4 = cosine_f32(&base_k_orig, &dequantize_w4a16_g128_cpu(&base_k_w4));
        assert!(cos_w4 > 0.975, "W4-MSE cosine too low: {cos_w4:.6}");
        assert!(
            cos_w4 >= cos_w4_rtn,
            "W4-MSE ({cos_w4:.6}) should beat/match W4-RTN ({cos_w4_rtn:.6})"
        );

        let dit_q_key = "feat_decoder.estimator.decoder.layers.0.self_attn.q_proj.weight";
        let dit_q_orig = st.tensor_bf16_to_f32(dit_q_key).unwrap();
        let dit_q_w8 =
            pack_bf16_to_w8a16(st.tensor_bytes(dit_q_key).unwrap(), 2048, 1024)
                .expect("pack LocDiT q_proj W8A16");
        let cos_w8 = cosine_f32(&dit_q_orig, &dequantize_w8a16_cpu(&dit_q_w8));
        assert!(cos_w8 > 0.9995, "W8A16 cosine too low: {cos_w8:.6}");
    }
}
