//! Portable header-free CUDA C kernels (`sm_75..sm_120+`) and CPU reference math helpers
//! for the Pure-Rust VoxCPM2 48 kHz voice cloning engine.
//!
//! Covers two kernel families compiled together via `voice_ai::cuda_driver::NvrtcCompiler`:
//! 1. **AudioVAEV2 (FP32, `[C, T]` channel-major)**:
//!    - `conv1d_f32` (general stride, dilation, groups, causal zero-pad & reflect-pad)
//!    - `conv1d_depthwise_f32` (fast coalesced depthwise dilated conv for all 30 residual units)
//!    - `conv1d_pointwise_tiled_f32` (16x16 shared-memory tiled 1x1 conv)
//!    - `conv1d_tiled_f32` (16x16 shared-memory tiled strided/general conv for `groups == 1`)
//!    - `conv_transpose1d_f32` (phase-grouped 16x16 tiled transposed conv with stride, groups & causal trim)
//!    - `snake1d_f32` (`x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)`)
//!    - `sr_scale_bias_f32`, `causal_pad_f32`, `copy_tail_state_f32`, `add_f32`, `tanh_f32`,
//!      `transpose_ct_to_tc_f32`, `transpose_tc_to_ct_f32`
//! 2. **VoxCPM2 Transformer / LocEnc / LocDiT / UnifiedCFM (BF16 activations, FP32 accum)**:
//!    - W4A16 (group-128, MSE-clipped) & W8A16 (per-channel): GEMV (`M=1`, `M=2..8`) + 16x16 tiled GEMM (`M>8`)
//!    - 4-in-1 Fused SwiGLU (`M=1`, `M=2..8`) + elementwise `swiglu_elem_bf16` (`M>8`)
//!    - Warp-specialized RMSNorm (`K=1024`, `K=2048`, general)
//!    - MiniCPM4 LongRoPE (single-step decode + batched sequence)
//!    - Online-softmax GQA attention (cached decode + causal/bidirectional batched prefill)
//!    - `sinusoidal_pos_emb_bf16`, `cfm_euler_cfg_step_bf16` (CFG-zero-star + standard CFG),
//!      `fsq_quantize_bf16`, `apply_fsq_mask_bf16`, `silu_inplace_bf16`, `residual_add_scaled_bf16`,
//!      and zero-CPU-bounce tensor assembly/conversion helpers.

use std::ffi::c_void;
use std::sync::Arc;

use voice_ai::cuda_driver::{
    force_nvrtc_enabled, CudaDevice, CudaError, CudaFunction, CudaModule, CudaStream, Dim3,
    LaunchConfig, NvrtcCompiler,
};
use voice_ai::kernels::QuantLinearGpu;

/// Pre-compiled portable `compute_75` PTX covering all 57 VoxCPM2 + AudioVAEV2 CUDA kernels
/// (`sm_75`..`sm_120+` via `nvcuda.dll` JIT — ZERO NVRTC DLL required at runtime!).
pub const VOXCPM_PTX_COMPUTE75: &[u8] = include_bytes!("../ptx/voxcpm_compute75.ptx");

// ---------------------------------------------------------------------------
// Portable Header-Free CUDA C Kernels (sm_75..sm_120+)

pub const VOXCPM_CUDA_KERNELS_SRC: &str = r#"
extern "C" {

// ===========================================================================
// Low-Level Bit-Exact BF16 / INT4 / INT8 / Warp Helpers
// ===========================================================================

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}
__device__ __forceinline__ float bf16_lo(unsigned int pair) {
    return __uint_as_float(pair << 16);
}
__device__ __forceinline__ float bf16_hi(unsigned int pair) {
    return __uint_as_float(pair & 0xFFFF0000u);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}
__device__ __forceinline__ float u4_to_f32(unsigned int u) {
    return __fsub_rn(__uint_as_float(0x4B400000u | u), 12582920.0f);
}
__device__ __forceinline__ float u8_biased_to_f32(unsigned int u) {
    return __fsub_rn(__uint_as_float(0x4B400000u | u), 12583040.0f);
}
__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}
__device__ __forceinline__ float dot4_s8_bf16(int w_packed, unsigned int x01, unsigned int x23) {
    unsigned int u = ((unsigned int)w_packed) ^ 0x80808080u;
    float s = u8_biased_to_f32(u & 0xFFu) * bf16_lo(x01);
    s = fmaf(u8_biased_to_f32((u >> 8)  & 0xFFu), bf16_hi(x01), s);
    s = fmaf(u8_biased_to_f32((u >> 16) & 0xFFu), bf16_lo(x23), s);
    s = fmaf(u8_biased_to_f32(u >> 24),           bf16_hi(x23), s);
    return s;
}
__device__ __forceinline__ float dot8_u4_bf16(unsigned int w8, uint4 x) {
    float s = u4_to_f32(w8 & 0xFu) * bf16_lo(x.x);
    s = fmaf(u4_to_f32((w8 >> 4)  & 0xFu), bf16_hi(x.x), s);
    s = fmaf(u4_to_f32((w8 >> 8)  & 0xFu), bf16_lo(x.y), s);
    s = fmaf(u4_to_f32((w8 >> 12) & 0xFu), bf16_hi(x.y), s);
    s = fmaf(u4_to_f32((w8 >> 16) & 0xFu), bf16_lo(x.z), s);
    s = fmaf(u4_to_f32((w8 >> 20) & 0xFu), bf16_hi(x.z), s);
    s = fmaf(u4_to_f32((w8 >> 24) & 0xFu), bf16_lo(x.w), s);
    s = fmaf(u4_to_f32(w8 >> 28),          bf16_hi(x.w), s);
    return s;
}
__device__ __forceinline__ float dot32_u4_bf16(uint4 wv, const uint4* __restrict__ x8, int i) {
    int base = i << 2;
    return dot8_u4_bf16(wv.x, __ldg(x8 + base))
         + dot8_u4_bf16(wv.y, __ldg(x8 + base + 1))
         + dot8_u4_bf16(wv.z, __ldg(x8 + base + 2))
         + dot8_u4_bf16(wv.w, __ldg(x8 + base + 3));
}
__device__ __forceinline__ int reflect_index(int idx, int len) {
    if (len <= 1) return 0;
    int period = 2 * (len - 1);
    int m = idx % period;
    if (m < 0) m += period;
    return (m < len) ? m : (period - m);
}

// ===========================================================================
// PART 1: AudioVAEV2 FP32 Kernels ([C, T] channel-major)
// ===========================================================================

// Causal/reflect left-padding (or streaming state prepend) into [C, pad_left + T].
__global__ void causal_pad_f32(
    const float* __restrict__ x,
    const float* __restrict__ state,
    float* __restrict__ out,
    int C,
    int T,
    int pad_left,
    int pad_mode
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int t_out = pad_left + T;
    if (c >= C || t >= t_out) return;

    float v = 0.0f;
    if (t < pad_left) {
        if (state != nullptr) {
            v = state[(size_t)c * (size_t)pad_left + (size_t)t];
        } else if (pad_mode == 1) {
            int r = reflect_index(t - pad_left, T);
            v = x[(size_t)c * (size_t)T + (size_t)r];
        }
    } else {
        v = x[(size_t)c * (size_t)T + (size_t)(t - pad_left)];
    }
    out[(size_t)c * (size_t)t_out + (size_t)t] = v;
}

// Copy trailing `pad_left` frames of `x_pad [C, pad_left + T]` into `state [C, pad_left]`.
__global__ void copy_tail_state_f32(
    const float* __restrict__ x_pad,
    float* __restrict__ state,
    int C,
    int T,
    int pad_left
) {
    const int c = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || i >= pad_left) return;
    const int t_pad = pad_left + T;
    state[(size_t)c * (size_t)pad_left + (size_t)i] =
        x_pad[(size_t)c * (size_t)t_pad + (size_t)(T + i)];
}

// General Conv1d (FP32) supporting arbitrary stride, dilation, groups, causal zero-pad & reflect-pad.
// pad_mode: 0 = zero causal left-pad, 1 = reflect pad.
__global__ void conv1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int in_ch,
    int out_ch,
    int t_in,
    int t_out,
    int K,
    int stride,
    int dilation,
    int groups,
    int pad_left,
    int pad_mode
) {
    const int oc = blockIdx.y;
    const int t  = blockIdx.x * blockDim.x + threadIdx.x;
    if (oc >= out_ch || t >= t_out) return;

    const int out_per_group = out_ch / groups;
    const int in_per_group  = in_ch / groups;
    const int g             = oc / out_per_group;
    const int ic_base       = g * in_per_group;
    const float* w_oc       = w + (size_t)oc * (size_t)in_per_group * (size_t)K;

    float acc = (bias != nullptr) ? bias[oc] : 0.0f;
    for (int ic = 0; ic < in_per_group; ++ic) {
        const float* x_ic = x + (size_t)(ic_base + ic) * (size_t)t_in;
        const float* w_ik = w_oc + (size_t)ic * (size_t)K;
        for (int k = 0; k < K; ++k) {
            int ti = t * stride + k * dilation - pad_left;
            float xv = 0.0f;
            if (ti >= 0 && ti < t_in) {
                xv = __ldg(x_ic + ti);
            } else if (pad_mode == 1) {
                xv = __ldg(x_ic + reflect_index(ti, t_in));
            }
            acc = fmaf(__ldg(w_ik + k), xv, acc);
        }
    }
    y[(size_t)oc * (size_t)t_out + (size_t)t] = acc;
}

// Fast coalesced depthwise Conv1d (groups == in_ch == out_ch, stride == 1).
__global__ void conv1d_depthwise_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C,
    int t_in,
    int t_out,
    int K,
    int dilation,
    int pad_left,
    int pad_mode
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || t >= t_out) return;

    const float* x_c = x + (size_t)c * (size_t)t_in;
    const float* w_c = w + (size_t)c * (size_t)K;
    float acc = (bias != nullptr) ? __ldg(bias + c) : 0.0f;

    for (int k = 0; k < K; ++k) {
        int ti = t + k * dilation - pad_left;
        float xv = 0.0f;
        if (ti >= 0 && ti < t_in) {
            xv = __ldg(x_c + ti);
        } else if (pad_mode == 1) {
            xv = __ldg(x_c + reflect_index(ti, t_in));
        }
        acc = fmaf(__ldg(w_c + k), xv, acc);
    }
    y[(size_t)c * (size_t)t_out + (size_t)t] = acc;
}

// 32x32 shared-memory tiled pointwise Conv1d (K == 1, stride == 1, groups == 1) with 2x2 register
// blocking and coalesced float4 loads.
__global__ void conv1d_pointwise_tiled_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int in_ch,
    int out_ch,
    int T
) {
    __shared__ float sh_w[32][33];
    __shared__ float sh_x[32][33];

    const int tx  = threadIdx.x; // 0..15
    const int ty  = threadIdx.y; // 0..15
    const int tid = (ty << 4) + tx; // 0..255
    const int oc0 = blockIdx.y << 5;
    const int t0  = blockIdx.x << 5;

    const int rw = tid >> 3;         // 0..31
    const int cw = (tid & 7) << 2;   // 0,4,8,...,28
    const bool vec_w = ((in_ch & 3) == 0);
    const bool vec_x = ((T & 3) == 0);

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    const int ry = ty << 1;
    const int rx = tx << 1;

    for (int ic_blk = 0; ic_blk < in_ch; ic_blk += 32) {
        const int g_oc = oc0 + rw;
        const int g_ic_w = ic_blk + cw;
        if (vec_w && g_oc < out_ch && (g_ic_w + 3) < in_ch) {
            float4 wv = __ldg(reinterpret_cast<const float4*>(
                w + (size_t)g_oc * (size_t)in_ch + (size_t)g_ic_w
            ));
            sh_w[rw][cw]     = wv.x;
            sh_w[rw][cw + 1] = wv.y;
            sh_w[rw][cw + 2] = wv.z;
            sh_w[rw][cw + 3] = wv.w;
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int ic = g_ic_w + u;
                sh_w[rw][cw + u] = (g_oc < out_ch && ic < in_ch)
                    ? __ldg(w + (size_t)g_oc * (size_t)in_ch + (size_t)ic)
                    : 0.0f;
            }
        }

        const int g_ic_x = ic_blk + rw;
        const int g_t = t0 + cw;
        if (vec_x && g_ic_x < in_ch && (g_t + 3) < T) {
            float4 xv = __ldg(reinterpret_cast<const float4*>(
                x + (size_t)g_ic_x * (size_t)T + (size_t)g_t
            ));
            sh_x[rw][cw]     = xv.x;
            sh_x[rw][cw + 1] = xv.y;
            sh_x[rw][cw + 2] = xv.z;
            sh_x[rw][cw + 3] = xv.w;
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int tt = g_t + u;
                sh_x[rw][cw + u] = (g_ic_x < in_ch && tt < T)
                    ? __ldg(x + (size_t)g_ic_x * (size_t)T + (size_t)tt)
                    : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float w0 = sh_w[ry][k];
            float w1 = sh_w[ry + 1][k];
            float x0 = sh_x[k][rx];
            float x1 = sh_x[k][rx + 1];
            c00 = fmaf(w0, x0, c00);
            c01 = fmaf(w0, x1, c01);
            c10 = fmaf(w1, x0, c10);
            c11 = fmaf(w1, x1, c11);
        }
        __syncthreads();
    }

    const int o0 = oc0 + ry;
    const int o1 = o0 + 1;
    const int gt0 = t0 + rx;
    const int gt1 = gt0 + 1;
    if (o0 < out_ch) {
        float b0 = (bias != nullptr) ? __ldg(bias + o0) : 0.0f;
        if (gt0 < T) y[(size_t)o0 * (size_t)T + (size_t)gt0] = c00 + b0;
        if (gt1 < T) y[(size_t)o0 * (size_t)T + (size_t)gt1] = c01 + b0;
    }
    if (o1 < out_ch) {
        float b1 = (bias != nullptr) ? __ldg(bias + o1) : 0.0f;
        if (gt0 < T) y[(size_t)o1 * (size_t)T + (size_t)gt0] = c10 + b1;
        if (gt1 < T) y[(size_t)o1 * (size_t)T + (size_t)gt1] = c11 + b1;
    }
}

// 16x16 shared-memory tiled general Conv1d for groups == 1 (encoder downsampling & fc_mu).
__global__ void conv1d_tiled_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int in_ch,
    int out_ch,
    int t_in,
    int t_out,
    int K,
    int stride,
    int dilation,
    int pad_left,
    int pad_mode
) {
    __shared__ float sh_w[16][17];
    __shared__ float sh_x[16][17];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int oc = blockIdx.y * 16 + ty;
    const int t  = blockIdx.x * 16 + tx;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int ti = t * stride + k * dilation - pad_left;
        bool valid_t = (t < t_out);
        int ti_eff = ti;
        bool in_bounds = valid_t && (ti >= 0 && ti < t_in);
        if (valid_t && !in_bounds && pad_mode == 1) {
            ti_eff = reflect_index(ti, t_in);
            in_bounds = true;
        }
        for (int ic_blk = 0; ic_blk < in_ch; ic_blk += 16) {
            int ic_w = ic_blk + tx;
            sh_w[ty][tx] = (oc < out_ch && ic_w < in_ch)
                ? __ldg(w + ((size_t)oc * (size_t)in_ch + (size_t)ic_w) * (size_t)K + (size_t)k)
                : 0.0f;
            int ic_x = ic_blk + ty;
            sh_x[ty][tx] = (ic_x < in_ch && in_bounds)
                ? __ldg(x + (size_t)ic_x * (size_t)t_in + (size_t)ti_eff)
                : 0.0f;
            __syncthreads();

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc = fmaf(sh_w[ty][i], sh_x[i][tx], acc);
            }
            __syncthreads();
        }
    }
    if (oc < out_ch && t < t_out) {
        if (bias != nullptr) acc += __ldg(bias + oc);
        y[(size_t)oc * (size_t)t_out + (size_t)t] = acc;
    }
}

// Phase-grouped 16x16 shared-memory tiled ConvTranspose1d (FP32, stride, groups, causal trim).
// Weight layout matches PyTorch: [in_ch, out_ch / groups, K].
// grid = (ceil_div(n_tg, 16), groups * ceil_div(out_ch / groups, 16), stride), block = (16, 16, 1).
__global__ void conv_transpose1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int in_ch,
    int out_ch,
    int t_in,
    int t_out,
    int K,
    int stride,
    int groups,
    int trim_left
) {
    __shared__ float sh_w[16][17];
    __shared__ float sh_x[16][17];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int phase = blockIdx.z;

    const int out_per_group = out_ch / groups;
    const int in_per_group  = in_ch / groups;
    const int oc_blks_per_g = (out_per_group + 15) >> 4;
    const int g             = blockIdx.y / oc_blks_per_g;
    const int oc_in_g       = (blockIdx.y % oc_blks_per_g) * 16 + ty;
    const int oc            = g * out_per_group + oc_in_g;
    const int ic_base       = g * in_per_group;

    const int tg_start = (trim_left > phase) ? ((trim_left - phase + stride - 1) / stride) : 0;
    const int tg       = tg_start + blockIdx.x * 16 + tx;
    const int u        = tg * stride + phase;
    const int to       = u - trim_left;
    const bool valid_o = (to >= 0 && to < t_out);

    float acc = 0.0f;
    for (int tap = 0; ; ++tap) {
        int k = phase + tap * stride;
        if (k >= K) break;
        int ti = tg - tap;
        bool valid_ti = valid_o && (ti >= 0 && ti < t_in);

        for (int ic_blk = 0; ic_blk < in_per_group; ic_blk += 16) {
            int ic_w = ic_blk + tx;
            sh_w[tx][ty] = (oc_in_g < out_per_group && ic_w < in_per_group)
                ? __ldg(w + (((size_t)(ic_base + ic_w) * (size_t)out_per_group + (size_t)oc_in_g) * (size_t)K + (size_t)k))
                : 0.0f;
            int ic_x = ic_blk + ty;
            sh_x[ty][tx] = (ic_x < in_per_group && valid_ti)
                ? __ldg(x + (size_t)(ic_base + ic_x) * (size_t)t_in + (size_t)ti)
                : 0.0f;
            __syncthreads();

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc = fmaf(sh_w[i][ty], sh_x[i][tx], acc);
            }
            __syncthreads();
        }
    }

    if (oc_in_g < out_per_group && valid_o) {
        if (bias != nullptr) acc += __ldg(bias + oc);
        y[(size_t)oc * (size_t)t_out + (size_t)to] = acc;
    }
}

// High-throughput coalesced ConvTranspose1d using CPU-repacked weights of shape
// [groups, stride, n_taps, out_per_group, in_per_group] (100% coalesced float4 weight reads!).
// grid = (ceil_div(n_tg, 16), groups * ceil_div(out_per_group, 32), stride), block = (16, 16, 1).
__global__ void conv_transpose1d_repacked_f32(
    const float* __restrict__ x,
    const float* __restrict__ w_rep,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int in_ch,
    int out_ch,
    int t_in,
    int t_out,
    int n_taps,
    int stride,
    int groups,
    int trim_left
) {
    __shared__ float sh_w[32][33];
    __shared__ float sh_x[32][17];

    const int tx    = threadIdx.x; // 0..15
    const int ty    = threadIdx.y; // 0..15
    const int tid   = (ty << 4) + tx; // 0..255
    const int phase = blockIdx.z;

    const int out_per_group = out_ch / groups;
    const int in_per_group  = in_ch / groups;
    const int oc_blks_per_g = (out_per_group + 31) >> 5;
    const int g             = blockIdx.y / oc_blks_per_g;
    const int oc0_in_g      = (blockIdx.y % oc_blks_per_g) << 5;
    const int ic_base       = g * in_per_group;

    const int tg_start = (trim_left > phase) ? ((trim_left - phase + stride - 1) / stride) : 0;
    const int tg0      = tg_start + (blockIdx.x << 4);
    const int tg_self  = tg0 + tx;
    const int to_self  = tg_self * stride + phase - trim_left;
    const bool valid_o = (to_self >= 0 && to_self < t_out);

    const int rw = tid >> 3;       // 0..31
    const int cw = (tid & 7) << 2; // 0,4,...,28
    const int rx0 = tid >> 4;      // 0..15
    const int rx1 = rx0 + 16;      // 16..31
    const int cx  = tid & 15;      // 0..15
    const bool vec_w = ((in_per_group & 3) == 0);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const size_t tap_stride = (size_t)out_per_group * (size_t)in_per_group;
    const float* w_gp = w_rep + ((size_t)(g * stride + phase) * (size_t)n_taps) * tap_stride;

    for (int tap = 0; tap < n_taps; ++tap) {
        const float* w_tap = w_gp + (size_t)tap * tap_stride;
        const int tg_l = tg0 + cx;
        const int to_l = tg_l * stride + phase - trim_left;
        const int ti_l = tg_l - tap;
        const bool valid_ti = (to_l >= 0 && to_l < t_out && ti_l >= 0 && ti_l < t_in);

        for (int ic_blk = 0; ic_blk < in_per_group; ic_blk += 32) {
            const int oc_l = oc0_in_g + rw;
            const int ic_l = ic_blk + cw;
            if (vec_w && oc_l < out_per_group && (ic_l + 3) < in_per_group) {
                float4 wv = __ldg(reinterpret_cast<const float4*>(
                    w_tap + (size_t)oc_l * (size_t)in_per_group + (size_t)ic_l
                ));
                sh_w[rw][cw]     = wv.x;
                sh_w[rw][cw + 1] = wv.y;
                sh_w[rw][cw + 2] = wv.z;
                sh_w[rw][cw + 3] = wv.w;
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int ic = ic_l + u;
                    sh_w[rw][cw + u] = (oc_l < out_per_group && ic < in_per_group)
                        ? __ldg(w_tap + (size_t)oc_l * (size_t)in_per_group + (size_t)ic)
                        : 0.0f;
                }
            }

            const int ic0 = ic_blk + rx0;
            const int ic1 = ic_blk + rx1;
            sh_x[rx0][cx] = (ic0 < in_per_group && valid_ti)
                ? __ldg(x + (size_t)(ic_base + ic0) * (size_t)t_in + (size_t)ti_l)
                : 0.0f;
            sh_x[rx1][cx] = (ic1 < in_per_group && valid_ti)
                ? __ldg(x + (size_t)(ic_base + ic1) * (size_t)t_in + (size_t)ti_l)
                : 0.0f;
            __syncthreads();

            #pragma unroll
            for (int k = 0; k < 32; ++k) {
                float xv = sh_x[k][tx];
                acc0 = fmaf(sh_w[ty][k], xv, acc0);
                acc1 = fmaf(sh_w[ty + 16][k], xv, acc1);
            }
            __syncthreads();
        }
    }

    if (valid_o) {
        const int oc_in_g0 = oc0_in_g + ty;
        if (oc_in_g0 < out_per_group) {
            const int oc = g * out_per_group + oc_in_g0;
            if (bias != nullptr) acc0 += __ldg(bias + oc);
            y[(size_t)oc * (size_t)t_out + (size_t)to_self] = acc0;
        }
        const int oc_in_g1 = oc_in_g0 + 16;
        if (oc_in_g1 < out_per_group) {
            const int oc = g * out_per_group + oc_in_g1;
            if (bias != nullptr) acc1 += __ldg(bias + oc);
            y[(size_t)oc * (size_t)t_out + (size_t)to_self] = acc1;
        }
    }
}

// Snake1d activation: y = x + (1 / (alpha + 1e-9)) * sin^2(alpha * x).
__global__ void snake1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    float* __restrict__ y,
    int C,
    int T
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || t >= T) return;
    const float a = __ldg(alpha + c);
    const size_t idx = (size_t)c * (size_t)T + (size_t)t;
    const float v = x[idx];
    const float s = sinf(a * v);
    y[idx] = v + (s * s) / (a + 1e-9f);
}

// SampleRateConditionLayer: y[c, t] = x[c, t] * scale[c] + bias[c].
__global__ void sr_scale_bias_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C,
    int T
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || t >= T) return;
    const size_t idx = (size_t)c * (size_t)T + (size_t)t;
    y[idx] = fmaf(x[idx], __ldg(scale + c), __ldg(bias + c));
}

__global__ void add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

__global__ void tanh_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = tanhf(x[i]);
}

__global__ void transpose_ct_to_tc_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int C,
    int T
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || t >= T) return;
    dst[(size_t)t * (size_t)C + (size_t)c] = src[(size_t)c * (size_t)T + (size_t)t];
}

__global__ void transpose_tc_to_ct_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int T,
    int C
) {
    const int c = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || t >= T) return;
    dst[(size_t)c * (size_t)T + (size_t)t] = src[(size_t)t * (size_t)C + (size_t)c];
}

// ===========================================================================
// PART 2: W4-MSE & W8A16 GEMV (M=1..8), Tiled GEMM (M>8), & Fused SwiGLU
// ===========================================================================

__global__ void w4a16_gemv_m1_bf16(
    const unsigned short* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ scale,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const int n_groups  = K >> 7;
    const int vec_iters = K >> 5;
    const uint4* w32   = reinterpret_cast<const uint4*>(w + (size_t)row * (size_t)(K >> 1));
    const float* s_row = scale + (size_t)row * (size_t)n_groups;
    const uint4* x8    = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int i = lane; i < vec_iters; i += 32) {
        uint4 wv = __ldg(w32 + i);
        float sc = __ldg(s_row + (i >> 2));
        acc = fmaf(dot32_u4_bf16(wv, x8, i), sc, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bf16_to_f32(bias[row]);
        y[row] = f32_to_bf16(acc);
    }
}

__global__ void w4a16_gemv_mb_bf16(
    const unsigned short* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ scale,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const int n_groups  = K >> 7;
    const int vec_iters = K >> 5;
    const uint4* w32   = reinterpret_cast<const uint4*>(w + (size_t)row * (size_t)(K >> 1));
    const float* s_row = scale + (size_t)row * (size_t)n_groups;

    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    for (int i = lane; i < vec_iters; i += 32) {
        uint4 wv = __ldg(w32 + i);
        float sc = __ldg(s_row + (i >> 2));
        for (int b = 0; b < M; ++b) {
            const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)b * (size_t)K);
            acc[b] = fmaf(dot32_u4_bf16(wv, xb, i), sc, acc[b]);
        }
    }
    float bias_v = (lane == 0 && bias != nullptr) ? bf16_to_f32(bias[row]) : 0.0f;
    for (int b = 0; b < M; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) {
            y[(size_t)b * (size_t)N + (size_t)row] = f32_to_bf16(s + bias_v);
        }
    }
}

// Vectorized BM=32, BN=32, BK=32 W4A16 GEMM (block=(8, 16) = 128 threads, 2x4 register tile,
// uint4 X loads & uint32 packed-8-nibble W loads; requires K % 128 == 0).
__global__ void w4a16_gemm_tiled_bf16(
    const unsigned short* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ scale,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    const int tx    = threadIdx.x; // 0..7
    const int ty    = threadIdx.y; // 0..15
    const int tid   = (ty << 3) + tx; // 0..127
    const int m0    = blockIdx.y << 5;
    const int n0    = blockIdx.x << 5;
    const int n_grp = K >> 7;

    const int r = tid >> 2;         // 0..31
    const int c = (tid & 3) << 3;   // 0, 8, 16, 24
    const int gm_ld = m0 + r;
    const int gn_ld = n0 + r;
    const size_t w_row_off = (size_t)gn_ld * (size_t)(K >> 1);
    const size_t s_row_off = (size_t)gn_ld * (size_t)n_grp;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    const int mr = ty << 1;
    const int nr = tx << 2;

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gk = k0 + c;
        if (gm_ld < M) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x + (size_t)gm_ld * (size_t)K + (size_t)gk
            ));
            As[r][c]     = bf16_lo(xv.x);
            As[r][c + 1] = bf16_hi(xv.x);
            As[r][c + 2] = bf16_lo(xv.y);
            As[r][c + 3] = bf16_hi(xv.y);
            As[r][c + 4] = bf16_lo(xv.z);
            As[r][c + 5] = bf16_hi(xv.z);
            As[r][c + 6] = bf16_lo(xv.w);
            As[r][c + 7] = bf16_hi(xv.w);
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) As[r][c + u] = 0.0f;
        }

        if (gn_ld < N) {
            float sc = __ldg(scale + s_row_off + (size_t)(k0 >> 7));
            unsigned int w8 = __ldg(reinterpret_cast<const unsigned int*>(
                w + w_row_off + (size_t)(gk >> 1)
            ));
            Bs[r][c]     = u4_to_f32(w8 & 0xFu) * sc;
            Bs[r][c + 1] = u4_to_f32((w8 >> 4) & 0xFu) * sc;
            Bs[r][c + 2] = u4_to_f32((w8 >> 8) & 0xFu) * sc;
            Bs[r][c + 3] = u4_to_f32((w8 >> 12) & 0xFu) * sc;
            Bs[r][c + 4] = u4_to_f32((w8 >> 16) & 0xFu) * sc;
            Bs[r][c + 5] = u4_to_f32((w8 >> 20) & 0xFu) * sc;
            Bs[r][c + 6] = u4_to_f32((w8 >> 24) & 0xFu) * sc;
            Bs[r][c + 7] = u4_to_f32(w8 >> 28) * sc;
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) Bs[r][c + u] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            float a0 = As[mr][kk];
            float a1 = As[mr + 1][kk];
            float b0 = Bs[nr][kk];
            float b1 = Bs[nr + 1][kk];
            float b2 = Bs[nr + 2][kk];
            float b3 = Bs[nr + 3][kk];
            c00 = fmaf(a0, b0, c00); c01 = fmaf(a0, b1, c01);
            c02 = fmaf(a0, b2, c02); c03 = fmaf(a0, b3, c03);
            c10 = fmaf(a1, b0, c10); c11 = fmaf(a1, b1, c11);
            c12 = fmaf(a1, b2, c12); c13 = fmaf(a1, b3, c13);
        }
        __syncthreads();
    }

    float bi[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int gn = n0 + nr + j;
        bi[j] = (gn < N && bias != nullptr) ? bf16_to_f32(__ldg(bias + gn)) : 0.0f;
    }
    const int gm0 = m0 + mr;
    const int gm1 = gm0 + 1;
    float r0[4] = { c00, c01, c02, c03 };
    float r1[4] = { c10, c11, c12, c13 };
    if (gm0 < M) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = n0 + nr + j;
            if (gn < N) y[(size_t)gm0 * (size_t)N + (size_t)gn] = f32_to_bf16(r0[j] + bi[j]);
        }
    }
    if (gm1 < M) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = n0 + nr + j;
            if (gn < N) y[(size_t)gm1 * (size_t)N + (size_t)gn] = f32_to_bf16(r1[j] + bi[j]);
        }
    }
}

__global__ void w8a16_gemv_m1_bf16(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ scale,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const signed char* w_row = w + (size_t)row * (size_t)K;
    float acc = 0.0f;
    if ((K & 15) == 0) {
        const int4*  w16 = reinterpret_cast<const int4*>(w_row);
        const uint4* x8  = reinterpret_cast<const uint4*>(x);
        const int vec_iters = K >> 4;
        for (int i = lane; i < vec_iters; i += 32) {
            int4  wv = __ldg(w16 + i);
            uint4 xa = __ldg(x8 + (i << 1));
            uint4 xb = __ldg(x8 + (i << 1) + 1);
            acc += dot4_s8_bf16(wv.x, xa.x, xa.y);
            acc += dot4_s8_bf16(wv.y, xa.z, xa.w);
            acc += dot4_s8_bf16(wv.z, xb.x, xb.y);
            acc += dot4_s8_bf16(wv.w, xb.z, xb.w);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf((float)w_row[k], bf16_to_f32(x[k]), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float val = acc * scale[row];
        if (bias != nullptr) val += bf16_to_f32(bias[row]);
        y[row] = f32_to_bf16(val);
    }
}

__global__ void w8a16_gemv_mb_bf16(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ scale,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const signed char* w_row = w + (size_t)row * (size_t)K;
    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    if ((K & 15) == 0) {
        const int4* w16 = reinterpret_cast<const int4*>(w_row);
        const int vec_iters = K >> 4;
        for (int i = lane; i < vec_iters; i += 32) {
            int4 wv = __ldg(w16 + i);
            for (int b = 0; b < M; ++b) {
                const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)b * (size_t)K);
                uint4 xa = __ldg(xb + (i << 1));
                uint4 xc = __ldg(xb + (i << 1) + 1);
                acc[b] += dot4_s8_bf16(wv.x, xa.x, xa.y)
                        + dot4_s8_bf16(wv.y, xa.z, xa.w)
                        + dot4_s8_bf16(wv.z, xc.x, xc.y)
                        + dot4_s8_bf16(wv.w, xc.z, xc.w);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float wf = (float)w_row[k];
            for (int b = 0; b < M; ++b) {
                acc[b] = fmaf(wf, bf16_to_f32(x[(size_t)b * (size_t)K + (size_t)k]), acc[b]);
            }
        }
    }
    float sc = scale[row];
    float bv = (lane == 0 && bias != nullptr) ? bf16_to_f32(bias[row]) : 0.0f;
    for (int b = 0; b < M; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) {
            y[(size_t)b * (size_t)N + (size_t)row] = f32_to_bf16(s * sc + bv);
        }
    }
}

// High-occupancy 1-warp-per-row W8A16 kernel for 9 <= M <= 24 (e.g., LocDiT CFG M=22, K % 16 == 0).
// Streams each weight row ONCE via coalesced int4 loads, dequantizes 16 INT8s once into registers,
// and reuses them across all M rows of X (hot in L1/L2 cache) with ZERO barriers and 64..1024 blocks!
__global__ void w8a16_gemv_m24_bf16(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ scale,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const int4* w16 = reinterpret_cast<const int4*>(w + (size_t)row * (size_t)K);
    const int vec_iters = K >> 4;

    float acc[24];
    #pragma unroll
    for (int b = 0; b < 24; ++b) acc[b] = 0.0f;

    for (int i = lane; i < vec_iters; i += 32) {
        int4 wv = __ldg(w16 + i);
        unsigned int u0 = ((unsigned int)wv.x) ^ 0x80808080u;
        unsigned int u1 = ((unsigned int)wv.y) ^ 0x80808080u;
        unsigned int u2 = ((unsigned int)wv.z) ^ 0x80808080u;
        unsigned int u3 = ((unsigned int)wv.w) ^ 0x80808080u;
        float w0  = u8_biased_to_f32(u0 & 0xFFu);
        float w1  = u8_biased_to_f32((u0 >> 8) & 0xFFu);
        float w2  = u8_biased_to_f32((u0 >> 16) & 0xFFu);
        float w3  = u8_biased_to_f32(u0 >> 24);
        float w4  = u8_biased_to_f32(u1 & 0xFFu);
        float w5  = u8_biased_to_f32((u1 >> 8) & 0xFFu);
        float w6  = u8_biased_to_f32((u1 >> 16) & 0xFFu);
        float w7  = u8_biased_to_f32(u1 >> 24);
        float w8  = u8_biased_to_f32(u2 & 0xFFu);
        float w9  = u8_biased_to_f32((u2 >> 8) & 0xFFu);
        float w10 = u8_biased_to_f32((u2 >> 16) & 0xFFu);
        float w11 = u8_biased_to_f32(u2 >> 24);
        float w12 = u8_biased_to_f32(u3 & 0xFFu);
        float w13 = u8_biased_to_f32((u3 >> 8) & 0xFFu);
        float w14 = u8_biased_to_f32((u3 >> 16) & 0xFFu);
        float w15 = u8_biased_to_f32(u3 >> 24);

        const size_t x_vec_off = (size_t)(i << 1);
        for (int b = 0; b < M; ++b) {
            const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)b * (size_t)K);
            uint4 xa = __ldg(xb + x_vec_off);
            uint4 xc = __ldg(xb + x_vec_off + 1);
            float s = acc[b];
            s = fmaf(w0,  bf16_lo(xa.x), s); s = fmaf(w1,  bf16_hi(xa.x), s);
            s = fmaf(w2,  bf16_lo(xa.y), s); s = fmaf(w3,  bf16_hi(xa.y), s);
            s = fmaf(w4,  bf16_lo(xa.z), s); s = fmaf(w5,  bf16_hi(xa.z), s);
            s = fmaf(w6,  bf16_lo(xa.w), s); s = fmaf(w7,  bf16_hi(xa.w), s);
            s = fmaf(w8,  bf16_lo(xc.x), s); s = fmaf(w9,  bf16_hi(xc.x), s);
            s = fmaf(w10, bf16_lo(xc.y), s); s = fmaf(w11, bf16_hi(xc.y), s);
            s = fmaf(w12, bf16_lo(xc.z), s); s = fmaf(w13, bf16_hi(xc.z), s);
            s = fmaf(w14, bf16_lo(xc.w), s); s = fmaf(w15, bf16_hi(xc.w), s);
            acc[b] = s;
        }
    }

    float sc = __ldg(scale + row);
    float bv = (lane == 0 && bias != nullptr) ? bf16_to_f32(__ldg(bias + row)) : 0.0f;
    for (int b = 0; b < M; ++b) {
        float s = warp_sum(acc[b]);
        if (lane == 0) {
            y[(size_t)b * (size_t)N + (size_t)row] = f32_to_bf16(fmaf(s, sc, bv));
        }
    }
}

// Vectorized BM=32, BN=32, BK=32 W8A16 GEMM (block=(8, 16) = 128 threads, 2x4 register tile,
// uint4 X loads & int2 W loads with zero-I2F biased unpack; handles arbitrary K incl. K=64).
__global__ void w8a16_gemm_tiled_bf16(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ scale,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];

    const int tx  = threadIdx.x; // 0..7
    const int ty  = threadIdx.y; // 0..15
    const int tid = (ty << 3) + tx; // 0..127
    const int m0  = blockIdx.y << 5;
    const int n0  = blockIdx.x << 5;

    const int r = tid >> 2;         // 0..31
    const int c = (tid & 3) << 3;   // 0, 8, 16, 24
    const int gm_ld = m0 + r;
    const int gn_ld = n0 + r;
    const bool vec_k = ((K & 7) == 0);

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    const int mr = ty << 1;
    const int nr = tx << 2;

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gk = k0 + c;
        if (vec_k && gm_ld < M && (gk + 7) < K) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x + (size_t)gm_ld * (size_t)K + (size_t)gk
            ));
            As[r][c]     = bf16_lo(xv.x);
            As[r][c + 1] = bf16_hi(xv.x);
            As[r][c + 2] = bf16_lo(xv.y);
            As[r][c + 3] = bf16_hi(xv.y);
            As[r][c + 4] = bf16_lo(xv.z);
            As[r][c + 5] = bf16_hi(xv.z);
            As[r][c + 6] = bf16_lo(xv.w);
            As[r][c + 7] = bf16_hi(xv.w);
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int kk = gk + u;
                As[r][c + u] = (gm_ld < M && kk < K)
                    ? bf16_to_f32(__ldg(x + (size_t)gm_ld * (size_t)K + (size_t)kk))
                    : 0.0f;
            }
        }

        if (vec_k && gn_ld < N && (gk + 7) < K) {
            int2 wv = __ldg(reinterpret_cast<const int2*>(
                w + (size_t)gn_ld * (size_t)K + (size_t)gk
            ));
            unsigned int u0 = ((unsigned int)wv.x) ^ 0x80808080u;
            unsigned int u1 = ((unsigned int)wv.y) ^ 0x80808080u;
            Bs[r][c]     = u8_biased_to_f32(u0 & 0xFFu);
            Bs[r][c + 1] = u8_biased_to_f32((u0 >> 8) & 0xFFu);
            Bs[r][c + 2] = u8_biased_to_f32((u0 >> 16) & 0xFFu);
            Bs[r][c + 3] = u8_biased_to_f32(u0 >> 24);
            Bs[r][c + 4] = u8_biased_to_f32(u1 & 0xFFu);
            Bs[r][c + 5] = u8_biased_to_f32((u1 >> 8) & 0xFFu);
            Bs[r][c + 6] = u8_biased_to_f32((u1 >> 16) & 0xFFu);
            Bs[r][c + 7] = u8_biased_to_f32(u1 >> 24);
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int kk = gk + u;
                Bs[r][c + u] = (gn_ld < N && kk < K)
                    ? (float)__ldg(w + (size_t)gn_ld * (size_t)K + (size_t)kk)
                    : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            float a0 = As[mr][kk];
            float a1 = As[mr + 1][kk];
            float b0 = Bs[nr][kk];
            float b1 = Bs[nr + 1][kk];
            float b2 = Bs[nr + 2][kk];
            float b3 = Bs[nr + 3][kk];
            c00 = fmaf(a0, b0, c00); c01 = fmaf(a0, b1, c01);
            c02 = fmaf(a0, b2, c02); c03 = fmaf(a0, b3, c03);
            c10 = fmaf(a1, b0, c10); c11 = fmaf(a1, b1, c11);
            c12 = fmaf(a1, b2, c12); c13 = fmaf(a1, b3, c13);
        }
        __syncthreads();
    }

    float sc[4], bi[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int gn = n0 + nr + j;
        if (gn < N) {
            sc[j] = __ldg(scale + gn);
            bi[j] = (bias != nullptr) ? bf16_to_f32(__ldg(bias + gn)) : 0.0f;
        } else {
            sc[j] = 0.0f;
            bi[j] = 0.0f;
        }
    }
    const int gm0 = m0 + mr;
    const int gm1 = gm0 + 1;
    float r0[4] = { c00, c01, c02, c03 };
    float r1[4] = { c10, c11, c12, c13 };
    if (gm0 < M) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = n0 + nr + j;
            if (gn < N) y[(size_t)gm0 * (size_t)N + (size_t)gn] = f32_to_bf16(fmaf(r0[j], sc[j], bi[j]));
        }
    }
    if (gm1 < M) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = n0 + nr + j;
            if (gn < N) y[(size_t)gm1 * (size_t)N + (size_t)gn] = f32_to_bf16(fmaf(r1[j], sc[j], bi[j]));
        }
    }
}

// 4-in-1 Fused SwiGLU MLP: y = silu(x @ Wg^T) * (x @ Wu^T) for W4A16 & W8A16 (M=1 and M=2..8).
__global__ void w4a16_swiglu_m1_bf16(
    const unsigned short* __restrict__ x,
    const unsigned char* __restrict__ wg,
    const float* __restrict__ sg,
    const unsigned char* __restrict__ wu,
    const float* __restrict__ su,
    unsigned short* __restrict__ y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const int n_groups  = K >> 7;
    const int vec_iters = K >> 5;
    const size_t w_off  = (size_t)row * (size_t)(K >> 1);
    const size_t s_off  = (size_t)row * (size_t)n_groups;
    const uint4* wg32   = reinterpret_cast<const uint4*>(wg + w_off);
    const uint4* wu32   = reinterpret_cast<const uint4*>(wu + w_off);
    const float* sg_row = sg + s_off;
    const float* su_row = su + s_off;
    const uint4* x8     = reinterpret_cast<const uint4*>(x);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = lane; i < vec_iters; i += 32) {
        int base = i << 2;
        uint4 xa = __ldg(x8 + base);
        uint4 xb = __ldg(x8 + base + 1);
        uint4 xc = __ldg(x8 + base + 2);
        uint4 xd = __ldg(x8 + base + 3);

        uint4 vg  = __ldg(wg32 + i);
        float scg = __ldg(sg_row + (i >> 2));
        acc_g = fmaf(dot8_u4_bf16(vg.x, xa) + dot8_u4_bf16(vg.y, xb)
                   + dot8_u4_bf16(vg.z, xc) + dot8_u4_bf16(vg.w, xd), scg, acc_g);

        uint4 vu  = __ldg(wu32 + i);
        float scu = __ldg(su_row + (i >> 2));
        acc_u = fmaf(dot8_u4_bf16(vu.x, xa) + dot8_u4_bf16(vu.y, xb)
                   + dot8_u4_bf16(vu.z, xc) + dot8_u4_bf16(vu.w, xd), scu, acc_u);
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
        y[row] = f32_to_bf16((acc_g / (1.0f + __expf(-acc_g))) * acc_u);
    }
}

__global__ void w4a16_swiglu_mb_bf16(
    const unsigned short* __restrict__ x,
    const unsigned char* __restrict__ wg,
    const float* __restrict__ sg,
    const unsigned char* __restrict__ wu,
    const float* __restrict__ su,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const int n_groups  = K >> 7;
    const int vec_iters = K >> 5;
    const size_t w_off  = (size_t)row * (size_t)(K >> 1);
    const size_t s_off  = (size_t)row * (size_t)n_groups;
    const uint4* wg32   = reinterpret_cast<const uint4*>(wg + w_off);
    const uint4* wu32   = reinterpret_cast<const uint4*>(wu + w_off);
    const float* sg_row = sg + s_off;
    const float* su_row = su + s_off;

    float ag[8], au[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) { ag[b] = 0.0f; au[b] = 0.0f; }

    for (int i = lane; i < vec_iters; i += 32) {
        uint4 vg  = __ldg(wg32 + i);
        float scg = __ldg(sg_row + (i >> 2));
        uint4 vu  = __ldg(wu32 + i);
        float scu = __ldg(su_row + (i >> 2));
        int base  = i << 2;
        for (int b = 0; b < M; ++b) {
            const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)b * (size_t)K);
            uint4 x0 = __ldg(xb + base);
            uint4 x1 = __ldg(xb + base + 1);
            uint4 x2 = __ldg(xb + base + 2);
            uint4 x3 = __ldg(xb + base + 3);
            ag[b] = fmaf(dot8_u4_bf16(vg.x, x0) + dot8_u4_bf16(vg.y, x1)
                       + dot8_u4_bf16(vg.z, x2) + dot8_u4_bf16(vg.w, x3), scg, ag[b]);
            au[b] = fmaf(dot8_u4_bf16(vu.x, x0) + dot8_u4_bf16(vu.y, x1)
                       + dot8_u4_bf16(vu.z, x2) + dot8_u4_bf16(vu.w, x3), scu, au[b]);
        }
    }
    for (int b = 0; b < M; ++b) {
        float g = warp_sum(ag[b]);
        float u = warp_sum(au[b]);
        if (lane == 0) {
            y[(size_t)b * (size_t)N + (size_t)row] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
        }
    }
}

__global__ void w8a16_swiglu_m1_bf16(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ wg,
    const float* __restrict__ sg,
    const signed char* __restrict__ wu,
    const float* __restrict__ su,
    unsigned short* __restrict__ y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const int4*  wg16 = reinterpret_cast<const int4*>(wg + (size_t)row * (size_t)K);
    const int4*  wu16 = reinterpret_cast<const int4*>(wu + (size_t)row * (size_t)K);
    const uint4* x8   = reinterpret_cast<const uint4*>(x);
    const int vec_iters = K >> 4;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = lane; i < vec_iters; i += 32) {
        uint4 xa = __ldg(x8 + (i << 1));
        uint4 xb = __ldg(x8 + (i << 1) + 1);
        int4  vg = __ldg(wg16 + i);
        int4  vu = __ldg(wu16 + i);
        acc_g += dot4_s8_bf16(vg.x, xa.x, xa.y) + dot4_s8_bf16(vg.y, xa.z, xa.w)
               + dot4_s8_bf16(vg.z, xb.x, xb.y) + dot4_s8_bf16(vg.w, xb.z, xb.w);
        acc_u += dot4_s8_bf16(vu.x, xa.x, xa.y) + dot4_s8_bf16(vu.y, xa.z, xa.w)
               + dot4_s8_bf16(vu.z, xb.x, xb.y) + dot4_s8_bf16(vu.w, xb.z, xb.w);
    }
    acc_g = warp_sum(acc_g) * sg[row];
    acc_u = warp_sum(acc_u) * su[row];
    if (lane == 0) {
        y[row] = f32_to_bf16((acc_g / (1.0f + __expf(-acc_g))) * acc_u);
    }
}

__global__ void w8a16_swiglu_mb_bf16(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ wg,
    const float* __restrict__ sg,
    const signed char* __restrict__ wu,
    const float* __restrict__ su,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    const int4* wg16 = reinterpret_cast<const int4*>(wg + (size_t)row * (size_t)K);
    const int4* wu16 = reinterpret_cast<const int4*>(wu + (size_t)row * (size_t)K);
    const int vec_iters = K >> 4;

    float ag[8], au[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) { ag[b] = 0.0f; au[b] = 0.0f; }

    for (int i = lane; i < vec_iters; i += 32) {
        int4 vg = __ldg(wg16 + i);
        int4 vu = __ldg(wu16 + i);
        for (int b = 0; b < M; ++b) {
            const uint4* xb = reinterpret_cast<const uint4*>(x + (size_t)b * (size_t)K);
            uint4 xa = __ldg(xb + (i << 1));
            uint4 xc = __ldg(xb + (i << 1) + 1);
            ag[b] += dot4_s8_bf16(vg.x, xa.x, xa.y) + dot4_s8_bf16(vg.y, xa.z, xa.w)
                   + dot4_s8_bf16(vg.z, xc.x, xc.y) + dot4_s8_bf16(vg.w, xc.z, xc.w);
            au[b] += dot4_s8_bf16(vu.x, xa.x, xa.y) + dot4_s8_bf16(vu.y, xa.z, xa.w)
                   + dot4_s8_bf16(vu.z, xc.x, xc.y) + dot4_s8_bf16(vu.w, xc.z, xc.w);
        }
    }
    float scg = sg[row], scu = su[row];
    for (int b = 0; b < M; ++b) {
        float g = warp_sum(ag[b]) * scg;
        float u = warp_sum(au[b]) * scu;
        if (lane == 0) {
            y[(size_t)b * (size_t)N + (size_t)row] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
        }
    }
}

__global__ void swiglu_elem_bf16(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    y[i] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

// ===========================================================================
// PART 3: RMSNorm (K=1024, K=2048, general)
// ===========================================================================

__global__ void rmsnorm_k1024_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 128 threads x 8 elems = 1024
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)row * 1024);
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    uint4*       y8 = reinterpret_cast<uint4*>(y + (size_t)row * 1024);

    uint4 xv = __ldg(x8 + tid);
    float f0 = bf16_to_f32((unsigned short)(xv.x & 0xFFFFu));
    float f1 = bf16_to_f32((unsigned short)(xv.x >> 16));
    float f2 = bf16_to_f32((unsigned short)(xv.y & 0xFFFFu));
    float f3 = bf16_to_f32((unsigned short)(xv.y >> 16));
    float f4 = bf16_to_f32((unsigned short)(xv.z & 0xFFFFu));
    float f5 = bf16_to_f32((unsigned short)(xv.z >> 16));
    float f6 = bf16_to_f32((unsigned short)(xv.w & 0xFFFFu));
    float f7 = bf16_to_f32((unsigned short)(xv.w >> 16));

    float sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3,
               fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, f7 * f7)))))));
    __shared__ float smem[4];
    float ws = warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();

    if (tid == 0) {
        float total = smem[0] + smem[1] + smem[2] + smem[3];
        smem[0] = rsqrtf(total * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    uint4 wv = __ldg(w8 + tid);
    uint4 ov;
    ov.x = ((unsigned int)f32_to_bf16(f0 * inv_rms * bf16_to_f32((unsigned short)(wv.x & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f1 * inv_rms * bf16_to_f32((unsigned short)(wv.x >> 16)))) << 16);
    ov.y = ((unsigned int)f32_to_bf16(f2 * inv_rms * bf16_to_f32((unsigned short)(wv.y & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f3 * inv_rms * bf16_to_f32((unsigned short)(wv.y >> 16)))) << 16);
    ov.z = ((unsigned int)f32_to_bf16(f4 * inv_rms * bf16_to_f32((unsigned short)(wv.z & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f5 * inv_rms * bf16_to_f32((unsigned short)(wv.z >> 16)))) << 16);
    ov.w = ((unsigned int)f32_to_bf16(f6 * inv_rms * bf16_to_f32((unsigned short)(wv.w & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f7 * inv_rms * bf16_to_f32((unsigned short)(wv.w >> 16)))) << 16);
    y8[tid] = ov;
}

__global__ void rmsnorm_k2048_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads x 8 elems = 2048
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)row * 2048);
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    uint4*       y8 = reinterpret_cast<uint4*>(y + (size_t)row * 2048);

    uint4 xv = __ldg(x8 + tid);
    float f0 = bf16_to_f32((unsigned short)(xv.x & 0xFFFFu));
    float f1 = bf16_to_f32((unsigned short)(xv.x >> 16));
    float f2 = bf16_to_f32((unsigned short)(xv.y & 0xFFFFu));
    float f3 = bf16_to_f32((unsigned short)(xv.y >> 16));
    float f4 = bf16_to_f32((unsigned short)(xv.z & 0xFFFFu));
    float f5 = bf16_to_f32((unsigned short)(xv.z >> 16));
    float f6 = bf16_to_f32((unsigned short)(xv.w & 0xFFFFu));
    float f7 = bf16_to_f32((unsigned short)(xv.w >> 16));

    float sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3,
               fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, f7 * f7)))))));
    __shared__ float smem[8];
    float ws = warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();

    float total = (tid < 8) ? smem[tid] : 0.0f;
    if (tid < 32) {
        total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
        total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
        total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
        if (tid == 0) smem[0] = rsqrtf(total * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    uint4 wv = __ldg(w8 + tid);
    uint4 ov;
    ov.x = ((unsigned int)f32_to_bf16(f0 * inv_rms * bf16_to_f32((unsigned short)(wv.x & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f1 * inv_rms * bf16_to_f32((unsigned short)(wv.x >> 16)))) << 16);
    ov.y = ((unsigned int)f32_to_bf16(f2 * inv_rms * bf16_to_f32((unsigned short)(wv.y & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f3 * inv_rms * bf16_to_f32((unsigned short)(wv.y >> 16)))) << 16);
    ov.z = ((unsigned int)f32_to_bf16(f4 * inv_rms * bf16_to_f32((unsigned short)(wv.z & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f5 * inv_rms * bf16_to_f32((unsigned short)(wv.z >> 16)))) << 16);
    ov.w = ((unsigned int)f32_to_bf16(f6 * inv_rms * bf16_to_f32((unsigned short)(wv.w & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f7 * inv_rms * bf16_to_f32((unsigned short)(wv.w >> 16)))) << 16);
    y8[tid] = ov;
}

__global__ void rmsnorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    int K,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* x_row = x + (size_t)row * (size_t)K;
    unsigned short*       y_row = y + (size_t)row * (size_t)K;

    float sum_sq = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        float v = bf16_to_f32(x_row[k]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    __shared__ float smem[8];
    float wsum = warp_sum(sum_sq);
    if ((tid & 31) == 0) smem[tid >> 5] = wsum;
    __syncthreads();

    float total = (tid < 8) ? smem[tid] : 0.0f;
    if (tid < 32) {
        total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
        total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
        total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
        if (tid == 0) smem[0] = rsqrtf(total / (float)K + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (int k = tid; k < K; k += blockDim.x) {
        y_row[k] = f32_to_bf16(bf16_to_f32(x_row[k]) * inv_rms * bf16_to_f32(w[k]));
    }
}

// ===========================================================================
// PART 4: MiniCPM4 LongRoPE & Online-Softmax GQA Attention
// ===========================================================================

__global__ void apply_rope_step_bf16(
    unsigned short* __restrict__ vec,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int pos,
    int head_dim
) {
    const int head = blockIdx.x;
    const int i    = threadIdx.x;
    const int half = head_dim >> 1;
    if (i >= half) return;

    const float c = __ldg(cos_table + (size_t)pos * (size_t)half + (size_t)i);
    const float s = __ldg(sin_table + (size_t)pos * (size_t)half + (size_t)i);

    unsigned short* h_ptr = vec + (size_t)head * (size_t)head_dim;
    const float x1 = bf16_to_f32(h_ptr[i]);
    const float x2 = bf16_to_f32(h_ptr[i + half]);
    h_ptr[i]        = f32_to_bf16(fmaf(x1, c, -x2 * s));
    h_ptr[i + half] = f32_to_bf16(fmaf(x2, c,  x1 * s));
}

__global__ void apply_rope_step_ptr_bf16(
    unsigned short* __restrict__ vec,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int* __restrict__ pos_ptr,
    int head_dim
) {
    const int head = blockIdx.x;
    const int i    = threadIdx.x;
    const int half = head_dim >> 1;
    if (i >= half) return;

    const int pos = pos_ptr[0];
    const float c = __ldg(cos_table + (size_t)pos * (size_t)half + (size_t)i);
    const float s = __ldg(sin_table + (size_t)pos * (size_t)half + (size_t)i);

    unsigned short* h_ptr = vec + (size_t)head * (size_t)head_dim;
    const float x1 = bf16_to_f32(h_ptr[i]);
    const float x2 = bf16_to_f32(h_ptr[i + half]);
    h_ptr[i]        = f32_to_bf16(fmaf(x1, c, -x2 * s));
    h_ptr[i + half] = f32_to_bf16(fmaf(x2, c,  x1 * s));
}

// Batched [B, seq_len, num_heads, head_dim] LongRoPE in-place (with optional pos_offset).
__global__ void apply_rope_seq_bf16(
    unsigned short* __restrict__ vec,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int seq_len,
    int num_heads,
    int head_dim,
    int pos_offset
) {
    const int pos  = blockIdx.x;
    const int head = blockIdx.y;
    const int b    = blockIdx.z;
    const int i    = threadIdx.x;
    const int half = head_dim >> 1;
    if (i >= half) return;

    const int rope_pos = pos + pos_offset;
    const float c = __ldg(cos_table + (size_t)rope_pos * (size_t)half + (size_t)i);
    const float s = __ldg(sin_table + (size_t)rope_pos * (size_t)half + (size_t)i);

    const size_t off = (((size_t)b * (size_t)seq_len + (size_t)pos) * (size_t)num_heads + (size_t)head) * (size_t)head_dim;
    unsigned short* h_ptr = vec + off;
    const float x1 = bf16_to_f32(h_ptr[i]);
    const float x2 = bf16_to_f32(h_ptr[i + half]);
    h_ptr[i]        = f32_to_bf16(fmaf(x1, c, -x2 * s));
    h_ptr[i + half] = f32_to_bf16(fmaf(x2, c,  x1 * s));
}

__global__ void kv_cache_write_step_bf16(
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    int pos,
    int max_cache_len,
    int head_dim
) {
    const int kv_h = blockIdx.x;
    const int d    = threadIdx.x;
    if (d >= head_dim) return;
    const size_t src_idx = (size_t)kv_h * (size_t)head_dim + (size_t)d;
    const size_t dst_idx = ((size_t)kv_h * (size_t)max_cache_len + (size_t)pos) * (size_t)head_dim + (size_t)d;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

__global__ void kv_cache_write_step_ptr_bf16(
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    const int* __restrict__ pos_ptr,
    int max_cache_len,
    int head_dim
) {
    const int kv_h = blockIdx.x;
    const int d    = threadIdx.x;
    if (d >= head_dim) return;
    const int pos = pos_ptr[0];
    const size_t src_idx = (size_t)kv_h * (size_t)head_dim + (size_t)d;
    const size_t dst_idx = ((size_t)kv_h * (size_t)max_cache_len + (size_t)pos) * (size_t)head_dim + (size_t)d;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

__global__ void kv_cache_write_prefill_bf16(
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    int num_kv_heads,
    int max_cache_len,
    int head_dim,
    int pos_offset
) {
    const int pos  = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int d    = threadIdx.x;
    if (d >= head_dim) return;
    const size_t src_idx = ((size_t)pos * (size_t)num_kv_heads + (size_t)kv_h) * (size_t)head_dim + (size_t)d;
    const size_t dst_idx = ((size_t)kv_h * (size_t)max_cache_len + (size_t)(pos + pos_offset)) * (size_t)head_dim + (size_t)d;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

// Copy [num_kv_heads, prefix_len, head_dim] between strided KV cache and compact prefix snapshot.
__global__ void kv_prefix_copy_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    int src_stride_t,
    int dst_stride_t,
    int head_dim
) {
    const int t    = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int d    = threadIdx.x;
    if (d >= head_dim) return;
    const size_t s_idx = ((size_t)kv_h * (size_t)src_stride_t + (size_t)t) * (size_t)head_dim + (size_t)d;
    const size_t d_idx = ((size_t)kv_h * (size_t)dst_stride_t + (size_t)t) * (size_t)head_dim + (size_t)d;
    dst[d_idx] = src[s_idx];
}

__global__ void gqa_decode_attn_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ out,
    int seq_len,
    int num_kv_groups,
    int max_cache_len,
    int head_dim,
    float inv_sqrt_d
) {
    const int q_head  = blockIdx.x;
    const int kv_head = q_head / num_kv_groups;
    const int tid     = threadIdx.x;
    const int n_warps = head_dim >> 5;

    const float q_val = bf16_to_f32(q[(size_t)q_head * (size_t)head_dim + (size_t)tid]);
    const unsigned short* k_base = k_cache + (size_t)kv_head * (size_t)max_cache_len * (size_t)head_dim;
    const unsigned short* v_base = v_cache + (size_t)kv_head * (size_t)max_cache_len * (size_t)head_dim;

    __shared__ float smem_dot[8];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        float kv_k = bf16_to_f32(__ldg(k_base + (size_t)t * (size_t)head_dim + (size_t)tid));
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float dot = 0.0f;
            for (int w = 0; w < n_warps; ++w) dot += smem_dot[w];
            float score   = dot * inv_sqrt_d;
            float new_max = fmaxf(max_score, score);
            float alpha   = __expf(max_score - new_max);
            float w_t     = __expf(score - new_max);
            sum_exp   = sum_exp * alpha + w_t;
            max_score = new_max;
            s_alpha   = alpha;
            s_weight  = w_t;
        }
        __syncthreads();

        float kv_v = bf16_to_f32(__ldg(v_base + (size_t)t * (size_t)head_dim + (size_t)tid));
        acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    out[(size_t)q_head * (size_t)head_dim + (size_t)tid] = f32_to_bf16(acc_out * smem_dot[0]);
}

__global__ void gqa_decode_attn_ptr_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ out,
    const int* __restrict__ pos_ptr,
    int num_kv_groups,
    int max_cache_len,
    int head_dim,
    float inv_sqrt_d
) {
    const int q_head  = blockIdx.x;
    const int kv_head = q_head / num_kv_groups;
    const int tid     = threadIdx.x;
    const int n_warps = head_dim >> 5;
    const int seq_len = pos_ptr[0] + 1;

    const float q_val = bf16_to_f32(q[(size_t)q_head * (size_t)head_dim + (size_t)tid]);
    const unsigned short* k_base = k_cache + (size_t)kv_head * (size_t)max_cache_len * (size_t)head_dim;
    const unsigned short* v_base = v_cache + (size_t)kv_head * (size_t)max_cache_len * (size_t)head_dim;

    __shared__ float smem_dot[8];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        float kv_k = bf16_to_f32(__ldg(k_base + (size_t)t * (size_t)head_dim + (size_t)tid));
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float dot = 0.0f;
            for (int w = 0; w < n_warps; ++w) dot += smem_dot[w];
            float score   = dot * inv_sqrt_d;
            float new_max = fmaxf(max_score, score);
            float alpha   = __expf(max_score - new_max);
            float w_t     = __expf(score - new_max);
            sum_exp   = sum_exp * alpha + w_t;
            max_score = new_max;
            s_alpha   = alpha;
            s_weight  = w_t;
        }
        __syncthreads();

        float kv_v = bf16_to_f32(__ldg(v_base + (size_t)t * (size_t)head_dim + (size_t)tid));
        acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    out[(size_t)q_head * (size_t)head_dim + (size_t)tid] = f32_to_bf16(acc_out * smem_dot[0]);
}

// Zero-barrier 1-warp-per-head uint2-vectorized GQA decode (for head_dim == 128).
__global__ void gqa_decode_attn_ptr_hd128_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ out,
    const int* __restrict__ pos_ptr,
    int num_kv_groups,
    int max_cache_len,
    float inv_sqrt_d
) {
    const int q_head  = blockIdx.x;
    const int kv_head = q_head / num_kv_groups;
    const int lane    = threadIdx.x; // 0..31 -> 4 elems/lane = 128
    const int seq_len = pos_ptr[0] + 1;

    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + (size_t)q_head * 128) + lane);
    const float q0 = bf16_lo(qv.x);
    const float q1 = bf16_hi(qv.x);
    const float q2 = bf16_lo(qv.y);
    const float q3 = bf16_hi(qv.y);

    const uint2* k_base = reinterpret_cast<const uint2*>(
        k_cache + (size_t)kv_head * (size_t)max_cache_len * 128
    );
    const uint2* v_base = reinterpret_cast<const uint2*>(
        v_cache + (size_t)kv_head * (size_t)max_cache_len * 128
    );

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const size_t off = (size_t)t * 32 + (size_t)lane;
        uint2 kv = __ldg(k_base + off);
        float dot = fmaf(q0, bf16_lo(kv.x),
                    fmaf(q1, bf16_hi(kv.x),
                    fmaf(q2, bf16_lo(kv.y), q3 * bf16_hi(kv.y))));
        dot = warp_sum(dot);
        float score   = __shfl_sync(0xFFFFFFFFu, dot * inv_sqrt_d, 0);
        float new_max = fmaxf(max_score, score);
        float alpha   = __expf(max_score - new_max);
        float w_t     = __expf(score - new_max);
        sum_exp       = sum_exp * alpha + w_t;
        max_score     = new_max;

        uint2 vv = __ldg(v_base + off);
        o0 = fmaf(o0, alpha, w_t * bf16_lo(vv.x));
        o1 = fmaf(o1, alpha, w_t * bf16_hi(vv.x));
        o2 = fmaf(o2, alpha, w_t * bf16_lo(vv.y));
        o3 = fmaf(o3, alpha, w_t * bf16_hi(vv.y));
    }

    float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    uint2 ov;
    ov.x = ((unsigned int)f32_to_bf16(o0 * inv_s))
         | (((unsigned int)f32_to_bf16(o1 * inv_s)) << 16);
    ov.y = ((unsigned int)f32_to_bf16(o2 * inv_s))
         | (((unsigned int)f32_to_bf16(o3 * inv_s)) << 16);
    reinterpret_cast<uint2*>(out + (size_t)q_head * 128)[lane] = ov;
}

// Zero-barrier 1-warp-per-head uint2-vectorized batched GQA prefill (for head_dim == 128).
__global__ void gqa_prefill_attn_hd128_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ out,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int is_causal,
    float inv_sqrt_d
) {
    const int q_pos   = blockIdx.x;
    const int q_head  = blockIdx.y;
    const int b       = blockIdx.z;
    const int lane    = threadIdx.x; // 0..31
    const int kv_head = q_head / (num_heads / num_kv_heads);
    const int end_t   = is_causal ? (q_pos + 1) : seq_len;

    const size_t q_off = (((size_t)b * (size_t)seq_len + (size_t)q_pos) * (size_t)num_heads + (size_t)q_head) * 128;
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + q_off) + lane);
    const float q0 = bf16_lo(qv.x);
    const float q1 = bf16_hi(qv.x);
    const float q2 = bf16_lo(qv.y);
    const float q3 = bf16_hi(qv.y);

    const uint2* k_b = reinterpret_cast<const uint2*>(
        k + ((size_t)b * (size_t)seq_len * (size_t)num_kv_heads + (size_t)kv_head) * 128
    );
    const uint2* v_b = reinterpret_cast<const uint2*>(
        v + ((size_t)b * (size_t)seq_len * (size_t)num_kv_heads + (size_t)kv_head) * 128
    );
    const size_t kv_t_stride = (size_t)num_kv_heads * 32;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = 0; t < end_t; ++t) {
        const size_t off = (size_t)t * kv_t_stride + (size_t)lane;
        uint2 kv = __ldg(k_b + off);
        float dot = fmaf(q0, bf16_lo(kv.x),
                    fmaf(q1, bf16_hi(kv.x),
                    fmaf(q2, bf16_lo(kv.y), q3 * bf16_hi(kv.y))));
        dot = warp_sum(dot);
        float score   = __shfl_sync(0xFFFFFFFFu, dot * inv_sqrt_d, 0);
        float new_max = fmaxf(max_score, score);
        float alpha   = __expf(max_score - new_max);
        float w_t     = __expf(score - new_max);
        sum_exp       = sum_exp * alpha + w_t;
        max_score     = new_max;

        uint2 vv = __ldg(v_b + off);
        o0 = fmaf(o0, alpha, w_t * bf16_lo(vv.x));
        o1 = fmaf(o1, alpha, w_t * bf16_hi(vv.x));
        o2 = fmaf(o2, alpha, w_t * bf16_lo(vv.y));
        o3 = fmaf(o3, alpha, w_t * bf16_hi(vv.y));
    }

    float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    uint2 ov;
    ov.x = ((unsigned int)f32_to_bf16(o0 * inv_s))
         | (((unsigned int)f32_to_bf16(o1 * inv_s)) << 16);
    ov.y = ((unsigned int)f32_to_bf16(o2 * inv_s))
         | (((unsigned int)f32_to_bf16(o3 * inv_s)) << 16);
    reinterpret_cast<uint2*>(out + q_off)[lane] = ov;
}

// Batched [B, seq_len, num_heads, head_dim] GQA attention (causal or bidirectional).
__global__ void gqa_prefill_attn_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ out,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int is_causal,
    float inv_sqrt_d
) {
    const int q_pos   = blockIdx.x;
    const int q_head  = blockIdx.y;
    const int b       = blockIdx.z;
    const int tid     = threadIdx.x;
    const int n_warps = head_dim >> 5;
    const int kv_head = q_head / (num_heads / num_kv_heads);
    const int end_t   = is_causal ? (q_pos + 1) : seq_len;

    const size_t q_off = (((size_t)b * (size_t)seq_len + (size_t)q_pos) * (size_t)num_heads + (size_t)q_head) * (size_t)head_dim;
    const float q_val  = bf16_to_f32(q[q_off + (size_t)tid]);
    const size_t b_kv_base = (size_t)b * (size_t)seq_len * (size_t)num_kv_heads * (size_t)head_dim;
    const size_t kv_stride = (size_t)num_kv_heads * (size_t)head_dim;
    const size_t kvh_off   = (size_t)kv_head * (size_t)head_dim + (size_t)tid;

    __shared__ float smem_dot[8];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = 0; t < end_t; ++t) {
        const size_t off = b_kv_base + (size_t)t * kv_stride + kvh_off;
        float kv_k = bf16_to_f32(__ldg(k + off));
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float dot = 0.0f;
            for (int w = 0; w < n_warps; ++w) dot += smem_dot[w];
            float score   = dot * inv_sqrt_d;
            float new_max = fmaxf(max_score, score);
            float alpha   = __expf(max_score - new_max);
            float w_t     = __expf(score - new_max);
            sum_exp   = sum_exp * alpha + w_t;
            max_score = new_max;
            s_alpha   = alpha;
            s_weight  = w_t;
        }
        __syncthreads();

        float kv_v = bf16_to_f32(__ldg(v + off));
        acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    out[q_off + (size_t)tid] = f32_to_bf16(acc_out * smem_dot[0]);
}

// Zero-barrier 1-warp-per-head uint2-vectorized causal suffix prefill GQA (head_dim == 128).
__global__ void gqa_prefill_attn_cached_hd128_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ out,
    int pos_offset,
    int num_heads,
    int num_kv_heads,
    int max_cache_len,
    float inv_sqrt_d
) {
    const int q_pos   = blockIdx.x;
    const int q_head  = blockIdx.y;
    const int lane    = threadIdx.x; // 0..31
    const int kv_head = q_head / (num_heads / num_kv_heads);
    const int end_t   = pos_offset + q_pos + 1;

    const size_t q_off = ((size_t)q_pos * (size_t)num_heads + (size_t)q_head) * 128;
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + q_off) + lane);
    const float q0 = bf16_lo(qv.x);
    const float q1 = bf16_hi(qv.x);
    const float q2 = bf16_lo(qv.y);
    const float q3 = bf16_hi(qv.y);

    const uint2* k_base = reinterpret_cast<const uint2*>(
        k_cache + (size_t)kv_head * (size_t)max_cache_len * 128
    );
    const uint2* v_base = reinterpret_cast<const uint2*>(
        v_cache + (size_t)kv_head * (size_t)max_cache_len * 128
    );

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = 0; t < end_t; ++t) {
        const size_t off = (size_t)t * 32 + (size_t)lane;
        uint2 kv = __ldg(k_base + off);
        float dot = fmaf(q0, bf16_lo(kv.x),
                    fmaf(q1, bf16_hi(kv.x),
                    fmaf(q2, bf16_lo(kv.y), q3 * bf16_hi(kv.y))));
        dot = warp_sum(dot);
        float score   = __shfl_sync(0xFFFFFFFFu, dot * inv_sqrt_d, 0);
        float new_max = fmaxf(max_score, score);
        float alpha   = __expf(max_score - new_max);
        float w_t     = __expf(score - new_max);
        sum_exp       = sum_exp * alpha + w_t;
        max_score     = new_max;

        uint2 vv = __ldg(v_base + off);
        o0 = fmaf(o0, alpha, w_t * bf16_lo(vv.x));
        o1 = fmaf(o1, alpha, w_t * bf16_hi(vv.x));
        o2 = fmaf(o2, alpha, w_t * bf16_lo(vv.y));
        o3 = fmaf(o3, alpha, w_t * bf16_hi(vv.y));
    }

    float inv_s = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    uint2 ov;
    ov.x = ((unsigned int)f32_to_bf16(o0 * inv_s))
         | (((unsigned int)f32_to_bf16(o1 * inv_s)) << 16);
    ov.y = ((unsigned int)f32_to_bf16(o2 * inv_s))
         | (((unsigned int)f32_to_bf16(o3 * inv_s)) << 16);
    reinterpret_cast<uint2*>(out + q_off)[lane] = ov;
}

// Causal suffix prefill GQA attending over KV cache [0 .. pos_offset + q_pos + 1).
__global__ void gqa_prefill_attn_cached_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ out,
    int pos_offset,
    int num_heads,
    int num_kv_heads,
    int max_cache_len,
    int head_dim,
    float inv_sqrt_d
) {
    const int q_pos   = blockIdx.x;
    const int q_head  = blockIdx.y;
    const int tid     = threadIdx.x;
    const int n_warps = head_dim >> 5;
    const int kv_head = q_head / (num_heads / num_kv_heads);
    const int end_t   = pos_offset + q_pos + 1;

    const size_t q_off = ((size_t)q_pos * (size_t)num_heads + (size_t)q_head) * (size_t)head_dim;
    const float q_val  = bf16_to_f32(q[q_off + (size_t)tid]);
    const unsigned short* k_base = k_cache + (size_t)kv_head * (size_t)max_cache_len * (size_t)head_dim;
    const unsigned short* v_base = v_cache + (size_t)kv_head * (size_t)max_cache_len * (size_t)head_dim;

    __shared__ float smem_dot[8];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = 0; t < end_t; ++t) {
        float kv_k = bf16_to_f32(__ldg(k_base + (size_t)t * (size_t)head_dim + (size_t)tid));
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float dot = 0.0f;
            for (int w = 0; w < n_warps; ++w) dot += smem_dot[w];
            float score   = dot * inv_sqrt_d;
            float new_max = fmaxf(max_score, score);
            float alpha   = __expf(max_score - new_max);
            float w_t     = __expf(score - new_max);
            sum_exp   = sum_exp * alpha + w_t;
            max_score = new_max;
            s_alpha   = alpha;
            s_weight  = w_t;
        }
        __syncthreads();

        float kv_v = bf16_to_f32(__ldg(v_base + (size_t)t * (size_t)head_dim + (size_t)tid));
        acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    out[q_off + (size_t)tid] = f32_to_bf16(acc_out * smem_dot[0]);
}

// ===========================================================================
// PART 5: VoxCPM2 Conditioning, FSQ, Sinusoidal Emb, CFG Euler CFM & Utils
// ===========================================================================

__global__ void residual_add_scaled_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ delta,
    unsigned short* __restrict__ y,
    float scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = f32_to_bf16(fmaf(bf16_to_f32(delta[i]), scale, bf16_to_f32(x[i])));
    }
}

__global__ void silu_inplace_bf16(unsigned short* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = bf16_to_f32(x[i]);
        x[i] = f32_to_bf16(v / (1.0f + __expf(-v)));
    }
}

// Exact ScalarQuantizationLayer eval math: round_ties_even(tanh(x) * scale) / scale.
__global__ void fsq_quantize_bf16(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ y,
    float scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = tanhf(bf16_to_f32(x[i]));
        float q = rintf(v * scale) / scale;
        y[i] = f32_to_bf16(q);
    }
}

__global__ void embed_lookup_batch_bf16(
    const int* __restrict__ tokens,
    const unsigned short* __restrict__ embed_table,
    unsigned short* __restrict__ out,
    float scale_emb,
    int T,
    int hidden_size
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= hidden_size) return;
    const int tok = tokens[t];
    float v = bf16_to_f32(__ldg(embed_table + (size_t)tok * (size_t)hidden_size + (size_t)d));
    out[(size_t)t * (size_t)hidden_size + (size_t)d] = f32_to_bf16(v * scale_emb);
}

// out[t, d] = text_mask[t] * text_emb[t, d] + audio_mask[t] * feat_emb[t, d]
__global__ void combine_masked_rows_bf16(
    const unsigned short* __restrict__ a,
    const float* __restrict__ mask_a,
    const unsigned short* __restrict__ b,
    const float* __restrict__ mask_b,
    unsigned short* __restrict__ out,
    int T,
    int D
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    const size_t idx = (size_t)t * (size_t)D + (size_t)d;
    float va = bf16_to_f32(a[idx]) * mask_a[t];
    float vb = bf16_to_f32(b[idx]) * mask_b[t];
    out[idx] = f32_to_bf16(va + vb);
}

// Concatenate a[M, D1] and b[M, D2] along last dim -> out[M, D1 + D2]
// (optionally masking `b` by `mask_b[m]` when `mask_b != nullptr`).
__global__ void concat_last_dim_bf16(
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    const float* __restrict__ mask_b,
    unsigned short* __restrict__ out,
    int M,
    int D1,
    int D2
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = D1 + D2;
    if (m >= M || d >= total) return;
    unsigned short v;
    if (d < D1) {
        v = a[(size_t)m * (size_t)D1 + (size_t)d];
    } else {
        unsigned short bv = b[(size_t)m * (size_t)D2 + (size_t)(d - D1)];
        if (mask_b != nullptr) {
            v = f32_to_bf16(bf16_to_f32(bv) * mask_b[m]);
        } else {
            v = bv;
        }
    }
    out[(size_t)m * (size_t)total + (size_t)d] = v;
}

// SinusoidalPosEmb(dim, scale=1000.0): [sin(scale * t * exp(-i * ln(10000)/(half-1))), cos(...)]
__global__ void sinusoidal_pos_emb_bf16(
    float t_val,
    unsigned short* __restrict__ out,
    int dim,
    float scale
) {
    const int half = dim >> 1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    float emb_step = logf(10000.0f) / (float)(half - 1);
    float angle = scale * t_val * expf(-(float)i * emb_step);
    out[i]        = f32_to_bf16(sinf(angle));
    out[i + half] = f32_to_bf16(cosf(angle));
}

// Assemble VoxCPMLocEnc input [T, P + 1, H] by prepending special_token [H] before each patch [T, P, H].
__global__ void assemble_locenc_input_bf16(
    const unsigned short* __restrict__ special_tok,
    const unsigned short* __restrict__ proj_feats,
    unsigned short* __restrict__ out,
    int T,
    int P,
    int H
) {
    const int seq = P + 1;
    const int row = blockIdx.y; // 0 .. T * (P + 1) - 1
    const int d   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= T * seq || d >= H) return;
    const int t = row / seq;
    const int p = row % seq;
    unsigned short v = (p == 0)
        ? special_tok[d]
        : proj_feats[((size_t)t * (size_t)P + (size_t)(p - 1)) * (size_t)H + (size_t)d];
    out[(size_t)row * (size_t)H + (size_t)d] = v;
}

// Extract CLS token (index 0 of each (P+1) block) -> [T, H].
__global__ void extract_locenc_cls_bf16(
    const unsigned short* __restrict__ enc_out,
    unsigned short* __restrict__ out,
    int T,
    int P,
    int H
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    out[(size_t)t * (size_t)H + (size_t)d] =
        enc_out[(size_t)t * (size_t)(P + 1) * (size_t)H + (size_t)d];
}

// Assemble VoxCPMLocDiTV2 CFG input [2, 2 + 1 + P + P, H] = [2, 11, 1024]:
//   batch 0 (cond):   [mu_1 (1), mu_2 (1), t_emb (1), cond_proj (P), x_proj (P)]
//   batch 1 (uncond): [0 (1),    0 (1),    t_emb (1), cond_proj (P), x_proj (P)]
__global__ void assemble_dit_input_bf16(
    const unsigned short* __restrict__ mu_1,
    const unsigned short* __restrict__ mu_2,
    const unsigned short* __restrict__ t_emb,
    const unsigned short* __restrict__ cond_proj,
    const unsigned short* __restrict__ x_proj,
    unsigned short* __restrict__ out,
    int P,
    int H
) {
    const int seq = 3 + 2 * P;
    const int row = blockIdx.y; // 0 .. 2 * seq - 1
    const int d   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= 2 * seq || d >= H) return;
    const int b = row / seq;
    const int s = row % seq;
    unsigned short v = 0;
    if (s == 0) {
        v = (b == 0) ? mu_1[d] : 0;
    } else if (s == 1) {
        v = (b == 0) ? mu_2[d] : 0;
    } else if (s == 2) {
        v = t_emb[d];
    } else if (s < 3 + P) {
        v = cond_proj[(size_t)(s - 3) * (size_t)H + (size_t)d];
    } else {
        v = x_proj[(size_t)(s - 3 - P) * (size_t)H + (size_t)d];
    }
    out[(size_t)row * (size_t)H + (size_t)d] = v;
}

// Extract the last P tokens of both CFG branches from [2, 3 + 2*P, H] -> [2*P, H].
__global__ void extract_dit_output_bf16(
    const unsigned short* __restrict__ dit_out,
    unsigned short* __restrict__ out,
    int P,
    int H
) {
    const int seq   = 3 + 2 * P;
    const int start = 3 + P;
    const int row   = blockIdx.y; // 0 .. 2*P - 1
    const int d     = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= 2 * P || d >= H) return;
    const int b = row / P;
    const int p = row % P;
    out[(size_t)row * (size_t)H + (size_t)d] =
        dit_out[((size_t)b * (size_t)seq + (size_t)(start + p)) * (size_t)H + (size_t)d];
}

// UnifiedCFM CFG + CFG-zero-star Euler step (single 256-thread block over N = P * D = 256 elements):
//   if use_cfg_zero_star:
//     st_star = dot(v_cond, v_uncond) / (dot(v_uncond, v_uncond) + 1e-8)
//   else:
//     st_star = 1.0
//   v_cfg = v_uncond * st_star + cfg_value * (v_cond - v_uncond * st_star)
//   x[i] = x[i] - dt * v_cfg
__global__ void cfm_euler_cfg_step_bf16(
    unsigned short* __restrict__ x,
    const unsigned short* __restrict__ v_both,
    float dt,
    float cfg_value,
    int use_cfg_zero_star,
    int N
) {
    const int tid = threadIdx.x;
    float local_dot = 0.0f;
    float local_sq  = 0.0f;
    if (use_cfg_zero_star) {
        for (int i = tid; i < N; i += blockDim.x) {
            float vc = bf16_to_f32(v_both[i]);
            float vu = bf16_to_f32(v_both[N + i]);
            local_dot = fmaf(vc, vu, local_dot);
            local_sq  = fmaf(vu, vu, local_sq);
        }
    }
    __shared__ float s_dot[8];
    __shared__ float s_sq[8];
    __shared__ float s_star;

    float wd = warp_sum(local_dot);
    float ws = warp_sum(local_sq);
    if ((tid & 31) == 0) {
        s_dot[tid >> 5] = wd;
        s_sq[tid >> 5]  = ws;
    }
    __syncthreads();

    if (tid == 0) {
        if (use_cfg_zero_star) {
            float td = 0.0f, ts = 0.0f;
            int nw = blockDim.x >> 5;
            for (int w = 0; w < nw; ++w) {
                td += s_dot[w];
                ts += s_sq[w];
            }
            s_star = td / (ts + 1e-8f);
        } else {
            s_star = 1.0f;
        }
    }
    __syncthreads();

    const float st = s_star;
    for (int i = tid; i < N; i += blockDim.x) {
        float vc    = bf16_to_f32(v_both[i]);
        float vu    = bf16_to_f32(v_both[N + i]) * st;
        float v_cfg = vu + cfg_value * (vc - vu);
        float cur   = bf16_to_f32(x[i]);
        x[i] = f32_to_bf16(cur - dt * v_cfg);
    }
}

__global__ void bf16_to_f32_buf(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32(src[i]);
}

__global__ void f32_to_bf16_buf(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

} // extern "C"
"#;

// ---------------------------------------------------------------------------
// Re-export CPU Reference & Load-Time Math Helpers from `weights`

pub use crate::weights::{
    causal_half_pad_f32, causal_left_pad, cfm_euler_cfg_step_cpu, cfm_sway_t_span,
    fold_weight_norm_dim0, fsq_scalar, precompute_minicpm4_longrope, sinusoidal_pos_emb_cpu,
    snake1d_scalar,
};

// ---------------------------------------------------------------------------
// Compiled VoxCPM2 CUDA Kernel Bundle & Dispatch Helpers

/// Compiled handle to all AudioVAE + VoxCPM2 Transformer/LocDiT CUDA kernels.
pub struct VoxCpmKernels {
    _module: CudaModule,
    pub arch_target: String,
    pub is_cubin: bool,
    // AudioVAE FP32 kernels
    pub fn_causal_pad: CudaFunction,
    pub fn_copy_tail_state: CudaFunction,
    pub fn_conv1d: CudaFunction,
    pub fn_conv1d_depthwise: CudaFunction,
    pub fn_conv1d_pointwise_tiled: CudaFunction,
    pub fn_conv1d_tiled: CudaFunction,
    pub fn_conv_transpose1d: CudaFunction,
    pub fn_conv_transpose1d_repacked: CudaFunction,
    pub fn_snake1d: CudaFunction,
    pub fn_sr_scale_bias: CudaFunction,
    pub fn_add_f32: CudaFunction,
    pub fn_tanh_f32: CudaFunction,
    pub fn_transpose_ct_to_tc: CudaFunction,
    pub fn_transpose_tc_to_ct: CudaFunction,
    // Transformer / LocEnc / LocDiT / CFM kernels
    pub fn_w4_gemv_m1: CudaFunction,
    pub fn_w4_gemv_mb: CudaFunction,
    pub fn_w4_gemm_tiled: CudaFunction,
    pub fn_w8_gemv_m1: CudaFunction,
    pub fn_w8_gemv_mb: CudaFunction,
    pub fn_w8_gemv_m24: CudaFunction,
    pub fn_w8_gemm_tiled: CudaFunction,
    pub fn_w4_swiglu_m1: CudaFunction,
    pub fn_w4_swiglu_mb: CudaFunction,
    pub fn_w8_swiglu_m1: CudaFunction,
    pub fn_w8_swiglu_mb: CudaFunction,
    pub fn_swiglu_elem: CudaFunction,
    pub fn_rmsnorm_k1024: CudaFunction,
    pub fn_rmsnorm_k2048: CudaFunction,
    pub fn_rmsnorm: CudaFunction,
    pub fn_rope_step: CudaFunction,
    pub fn_rope_step_ptr: CudaFunction,
    pub fn_rope_seq: CudaFunction,
    pub fn_kv_write_step: CudaFunction,
    pub fn_kv_write_step_ptr: CudaFunction,
    pub fn_kv_write_prefill: CudaFunction,
    pub fn_kv_prefix_copy: CudaFunction,
    pub fn_gqa_decode: CudaFunction,
    pub fn_gqa_decode_ptr: CudaFunction,
    pub fn_gqa_decode_ptr_hd128: CudaFunction,
    pub fn_gqa_prefill: CudaFunction,
    pub fn_gqa_prefill_hd128: CudaFunction,
    pub fn_gqa_prefill_cached: CudaFunction,
    pub fn_gqa_prefill_cached_hd128: CudaFunction,
    pub fn_residual_add_scaled: CudaFunction,
    pub fn_silu_inplace: CudaFunction,
    pub fn_fsq_quantize: CudaFunction,
    pub fn_embed_lookup_batch: CudaFunction,
    pub fn_combine_masked_rows: CudaFunction,
    pub fn_concat_last_dim: CudaFunction,
    pub fn_sinusoidal_pos_emb: CudaFunction,
    pub fn_assemble_locenc: CudaFunction,
    pub fn_extract_locenc_cls: CudaFunction,
    pub fn_assemble_dit: CudaFunction,
    pub fn_extract_dit_out: CudaFunction,
    pub fn_cfm_euler_cfg_step: CudaFunction,
    pub fn_bf16_to_f32: CudaFunction,
    pub fn_f32_to_bf16: CudaFunction,
}

impl VoxCpmKernels {
    /// Compile [`VOXCPM_CUDA_KERNELS_SRC`] via NVRTC for the active GPU (`sm_75..sm_120+`
    /// native SASS CUBIN with portable PTX fallback) and resolve every kernel handle.
    pub fn compile_and_load(device: &CudaDevice, nvrtc: &NvrtcCompiler) -> Result<Self, CudaError> {
        let props = device.properties();
        let compiled = nvrtc.compile_for_arch(
            VOXCPM_CUDA_KERNELS_SRC,
            "voice_voxcpm_kernels.cu",
            props.compute_major,
            props.compute_minor,
            &["--use_fast_math"],
        )?;
        let module = device.load_module(&compiled.bytes)?;
        Self::from_module(module, compiled.arch_target, compiled.is_cubin)
    }

    /// Load pre-compiled portable PTX (e.g. `compute_75`) directly via `nvcuda.dll` with zero NVRTC.
    pub fn load_ptx(device: &Arc<CudaDevice>, ptx: &[u8]) -> Result<Self, CudaError> {
        let module = device.load_ptx(ptx)?;
        Self::from_module(module, "compute_75".to_string(), false)
    }

    /// Load the statically embedded [`VOXCPM_PTX_COMPUTE75`] directly via `nvcuda.dll`
    /// (zero NVRTC DLL needed at runtime; works on RTX 20/30/40/50+).
    pub fn load_embedded_ptx(device: &Arc<CudaDevice>) -> Result<Self, CudaError> {
        Self::load_ptx(device, VOXCPM_PTX_COMPUTE75)
    }

    /// Load embedded portable `compute_75` PTX directly via `nvcuda.dll` by default,
    /// falling back to NVRTC compilation ONLY when `VOICE_FORCE_NVRTC=1`.
    pub fn load_auto(
        device: &Arc<CudaDevice>,
        nvrtc: Option<&NvrtcCompiler>,
    ) -> Result<Self, CudaError> {
        if !force_nvrtc_enabled() {
            return Self::load_embedded_ptx(device);
        }
        if let Some(compiler) = nvrtc {
            return Self::compile_and_load(device, compiler);
        }
        let dll = NvrtcCompiler::discover_dll_path().ok_or_else(|| CudaError::LibraryLoadFailed {
            library: "nvrtc64_*.dll".into(),
            message: "VOICE_FORCE_NVRTC=1 set, but no nvrtc64_*.dll found".into(),
        })?;
        let compiler = NvrtcCompiler::load(&dll)?;
        Self::compile_and_load(device, &compiler)
    }

    fn from_module(module: CudaModule, arch_target: String, is_cubin: bool) -> Result<Self, CudaError> {
        Ok(Self {
            fn_causal_pad: module.get_function("causal_pad_f32")?,
            fn_copy_tail_state: module.get_function("copy_tail_state_f32")?,
            fn_conv1d: module.get_function("conv1d_f32")?,
            fn_conv1d_depthwise: module.get_function("conv1d_depthwise_f32")?,
            fn_conv1d_pointwise_tiled: module.get_function("conv1d_pointwise_tiled_f32")?,
            fn_conv1d_tiled: module.get_function("conv1d_tiled_f32")?,
            fn_conv_transpose1d: module.get_function("conv_transpose1d_f32")?,
            fn_conv_transpose1d_repacked: module.get_function("conv_transpose1d_repacked_f32")?,
            fn_snake1d: module.get_function("snake1d_f32")?,
            fn_sr_scale_bias: module.get_function("sr_scale_bias_f32")?,
            fn_add_f32: module.get_function("add_f32")?,
            fn_tanh_f32: module.get_function("tanh_f32")?,
            fn_transpose_ct_to_tc: module.get_function("transpose_ct_to_tc_f32")?,
            fn_transpose_tc_to_ct: module.get_function("transpose_tc_to_ct_f32")?,
            fn_w4_gemv_m1: module.get_function("w4a16_gemv_m1_bf16")?,
            fn_w4_gemv_mb: module.get_function("w4a16_gemv_mb_bf16")?,
            fn_w4_gemm_tiled: module.get_function("w4a16_gemm_tiled_bf16")?,
            fn_w8_gemv_m1: module.get_function("w8a16_gemv_m1_bf16")?,
            fn_w8_gemv_mb: module.get_function("w8a16_gemv_mb_bf16")?,
            fn_w8_gemv_m24: module.get_function("w8a16_gemv_m24_bf16")?,
            fn_w8_gemm_tiled: module.get_function("w8a16_gemm_tiled_bf16")?,
            fn_w4_swiglu_m1: module.get_function("w4a16_swiglu_m1_bf16")?,
            fn_w4_swiglu_mb: module.get_function("w4a16_swiglu_mb_bf16")?,
            fn_w8_swiglu_m1: module.get_function("w8a16_swiglu_m1_bf16")?,
            fn_w8_swiglu_mb: module.get_function("w8a16_swiglu_mb_bf16")?,
            fn_swiglu_elem: module.get_function("swiglu_elem_bf16")?,
            fn_rmsnorm_k1024: module.get_function("rmsnorm_k1024_bf16")?,
            fn_rmsnorm_k2048: module.get_function("rmsnorm_k2048_bf16")?,
            fn_rmsnorm: module.get_function("rmsnorm_bf16")?,
            fn_rope_step: module.get_function("apply_rope_step_bf16")?,
            fn_rope_step_ptr: module.get_function("apply_rope_step_ptr_bf16")?,
            fn_rope_seq: module.get_function("apply_rope_seq_bf16")?,
            fn_kv_write_step: module.get_function("kv_cache_write_step_bf16")?,
            fn_kv_write_step_ptr: module.get_function("kv_cache_write_step_ptr_bf16")?,
            fn_kv_write_prefill: module.get_function("kv_cache_write_prefill_bf16")?,
            fn_kv_prefix_copy: module.get_function("kv_prefix_copy_bf16")?,
            fn_gqa_decode: module.get_function("gqa_decode_attn_bf16")?,
            fn_gqa_decode_ptr: module.get_function("gqa_decode_attn_ptr_bf16")?,
            fn_gqa_decode_ptr_hd128: module.get_function("gqa_decode_attn_ptr_hd128_bf16")?,
            fn_gqa_prefill: module.get_function("gqa_prefill_attn_bf16")?,
            fn_gqa_prefill_hd128: module.get_function("gqa_prefill_attn_hd128_bf16")?,
            fn_gqa_prefill_cached: module.get_function("gqa_prefill_attn_cached_bf16")?,
            fn_gqa_prefill_cached_hd128: module.get_function("gqa_prefill_attn_cached_hd128_bf16")?,
            fn_residual_add_scaled: module.get_function("residual_add_scaled_bf16")?,
            fn_silu_inplace: module.get_function("silu_inplace_bf16")?,
            fn_fsq_quantize: module.get_function("fsq_quantize_bf16")?,
            fn_embed_lookup_batch: module.get_function("embed_lookup_batch_bf16")?,
            fn_combine_masked_rows: module.get_function("combine_masked_rows_bf16")?,
            fn_concat_last_dim: module.get_function("concat_last_dim_bf16")?,
            fn_sinusoidal_pos_emb: module.get_function("sinusoidal_pos_emb_bf16")?,
            fn_assemble_locenc: module.get_function("assemble_locenc_input_bf16")?,
            fn_extract_locenc_cls: module.get_function("extract_locenc_cls_bf16")?,
            fn_assemble_dit: module.get_function("assemble_dit_input_bf16")?,
            fn_extract_dit_out: module.get_function("extract_dit_output_bf16")?,
            fn_cfm_euler_cfg_step: module.get_function("cfm_euler_cfg_step_bf16")?,
            fn_bf16_to_f32: module.get_function("bf16_to_f32_buf")?,
            fn_f32_to_bf16: module.get_function("f32_to_bf16_buf")?,
            arch_target,
            is_cubin,
            _module: module,
        })
    }

    // ---- AudioVAE Launchers ----

    #[allow(clippy::too_many_arguments)]
    pub fn launch_causal_pad(
        &self,
        x: u64,
        state: u64,
        out: u64,
        c: i32,
        t: i32,
        pad_left: i32,
        pad_mode: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_st = state;
        let mut p_out = out;
        let mut p_c = c;
        let mut p_t = t;
        let mut p_pl = pad_left;
        let mut p_pm = pad_mode;
        let mut args: [*mut c_void; 7] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_st as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_pl as *mut i32 as *mut c_void,
            &mut p_pm as *mut i32 as *mut c_void,
        ];
        let t_out = (pad_left + t) as u32;
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(t_out, 256), c as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_causal_pad.launch(cfg, stream, &mut args) }
    }

    pub fn launch_copy_tail_state(
        &self,
        x_pad: u64,
        state: u64,
        c: i32,
        t: i32,
        pad_left: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_xp = x_pad;
        let mut p_st = state;
        let mut p_c = c;
        let mut p_t = t;
        let mut p_pl = pad_left;
        let mut args: [*mut c_void; 5] = [
            &mut p_xp as *mut u64 as *mut c_void,
            &mut p_st as *mut u64 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_pl as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(pad_left as u32, 256), c as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_copy_tail_state.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_conv1d(
        &self,
        x: u64,
        w: u64,
        bias: u64,
        y: u64,
        in_ch: i32,
        out_ch: i32,
        t_in: i32,
        t_out: i32,
        k: i32,
        stride: i32,
        dilation: i32,
        groups: i32,
        pad_left: i32,
        pad_mode: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_w = w;
        let mut p_b = bias;
        let mut p_y = y;
        let mut p_ic = in_ch;
        let mut p_oc = out_ch;
        let mut p_ti = t_in;
        let mut p_to = t_out;
        let mut p_k = k;
        let mut p_s = stride;
        let mut p_d = dilation;
        let mut p_g = groups;
        let mut p_pl = pad_left;
        let mut p_pm = pad_mode;

        if groups == in_ch && groups == out_ch && stride == 1 {
            let mut args: [*mut c_void; 11] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_b as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_oc as *mut i32 as *mut c_void,
                &mut p_ti as *mut i32 as *mut c_void,
                &mut p_to as *mut i32 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void,
                &mut p_d as *mut i32 as *mut c_void,
                &mut p_pl as *mut i32 as *mut c_void,
                &mut p_pm as *mut i32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::new(Dim3::ceil_div(t_out as u32, 256), out_ch as u32, 1),
                block: Dim3::d1(256),
                shared_mem_bytes: 0,
            };
            return unsafe { self.fn_conv1d_depthwise.launch(cfg, stream, &mut args) };
        }

        if k == 1 && stride == 1 && groups == 1 && pad_left == 0 && t_in == t_out {
            let mut args: [*mut c_void; 7] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_b as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_ic as *mut i32 as *mut c_void,
                &mut p_oc as *mut i32 as *mut c_void,
                &mut p_to as *mut i32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::new(
                    Dim3::ceil_div(t_out as u32, 32),
                    Dim3::ceil_div(out_ch as u32, 32),
                    1,
                ),
                block: Dim3::new(16, 16, 1),
                shared_mem_bytes: 0,
            };
            return unsafe { self.fn_conv1d_pointwise_tiled.launch(cfg, stream, &mut args) };
        }

        if groups == 1 && in_ch >= 16 && out_ch >= 16 {
            let mut args: [*mut c_void; 13] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_b as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_ic as *mut i32 as *mut c_void,
                &mut p_oc as *mut i32 as *mut c_void,
                &mut p_ti as *mut i32 as *mut c_void,
                &mut p_to as *mut i32 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void,
                &mut p_s as *mut i32 as *mut c_void,
                &mut p_d as *mut i32 as *mut c_void,
                &mut p_pl as *mut i32 as *mut c_void,
                &mut p_pm as *mut i32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::new(
                    Dim3::ceil_div(t_out as u32, 16),
                    Dim3::ceil_div(out_ch as u32, 16),
                    1,
                ),
                block: Dim3::new(16, 16, 1),
                shared_mem_bytes: 0,
            };
            return unsafe { self.fn_conv1d_tiled.launch(cfg, stream, &mut args) };
        }

        let mut args: [*mut c_void; 14] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_ic as *mut i32 as *mut c_void,
            &mut p_oc as *mut i32 as *mut c_void,
            &mut p_ti as *mut i32 as *mut c_void,
            &mut p_to as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
            &mut p_s as *mut i32 as *mut c_void,
            &mut p_d as *mut i32 as *mut c_void,
            &mut p_g as *mut i32 as *mut c_void,
            &mut p_pl as *mut i32 as *mut c_void,
            &mut p_pm as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(t_out as u32, 256), out_ch as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_conv1d.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_conv_transpose1d(
        &self,
        x: u64,
        w: u64,
        bias: u64,
        y: u64,
        in_ch: i32,
        out_ch: i32,
        t_in: i32,
        t_out: i32,
        k: i32,
        stride: i32,
        groups: i32,
        trim_left: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_w = w;
        let mut p_b = bias;
        let mut p_y = y;
        let mut p_ic = in_ch;
        let mut p_oc = out_ch;
        let mut p_ti = t_in;
        let mut p_to = t_out;
        let mut p_k = k;
        let mut p_s = stride;
        let mut p_g = groups;
        let mut p_tl = trim_left;
        let mut args: [*mut c_void; 12] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_ic as *mut i32 as *mut c_void,
            &mut p_oc as *mut i32 as *mut c_void,
            &mut p_ti as *mut i32 as *mut c_void,
            &mut p_to as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
            &mut p_s as *mut i32 as *mut c_void,
            &mut p_g as *mut i32 as *mut c_void,
            &mut p_tl as *mut i32 as *mut c_void,
        ];
        let n_tg = ((t_out as u32) + (stride as u32) - 1) / (stride as u32) + 1;
        let out_per_g = (out_ch / groups) as u32;
        let grid_y = (groups as u32) * Dim3::ceil_div(out_per_g, 16);
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(n_tg, 16), grid_y, stride as u32),
            block: Dim3::new(16, 16, 1),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_conv_transpose1d.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_conv_transpose1d_repacked(
        &self,
        x: u64,
        w_rep: u64,
        bias: u64,
        y: u64,
        in_ch: i32,
        out_ch: i32,
        t_in: i32,
        t_out: i32,
        n_taps: i32,
        stride: i32,
        groups: i32,
        trim_left: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_w = w_rep;
        let mut p_b = bias;
        let mut p_y = y;
        let mut p_ic = in_ch;
        let mut p_oc = out_ch;
        let mut p_ti = t_in;
        let mut p_to = t_out;
        let mut p_nt = n_taps;
        let mut p_s = stride;
        let mut p_g = groups;
        let mut p_tl = trim_left;
        let mut args: [*mut c_void; 12] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_ic as *mut i32 as *mut c_void,
            &mut p_oc as *mut i32 as *mut c_void,
            &mut p_ti as *mut i32 as *mut c_void,
            &mut p_to as *mut i32 as *mut c_void,
            &mut p_nt as *mut i32 as *mut c_void,
            &mut p_s as *mut i32 as *mut c_void,
            &mut p_g as *mut i32 as *mut c_void,
            &mut p_tl as *mut i32 as *mut c_void,
        ];
        let n_tg = ((t_out as u32) + (stride as u32) - 1) / (stride as u32) + 1;
        let out_per_g = (out_ch / groups) as u32;
        let grid_y = (groups as u32) * Dim3::ceil_div(out_per_g, 32);
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(n_tg, 16), grid_y, stride as u32),
            block: Dim3::new(16, 16, 1),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_conv_transpose1d_repacked.launch(cfg, stream, &mut args) }
    }

    pub fn launch_snake1d(
        &self,
        x: u64,
        alpha: u64,
        y: u64,
        c: i32,
        t: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_a = alpha;
        let mut p_y = y;
        let mut p_c = c;
        let mut p_t = t;
        let mut args: [*mut c_void; 5] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(t as u32, 256), c as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_snake1d.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_sr_scale_bias(
        &self,
        x: u64,
        scale: u64,
        bias: u64,
        y: u64,
        c: i32,
        t: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_s = scale;
        let mut p_b = bias;
        let mut p_y = y;
        let mut p_c = c;
        let mut p_t = t;
        let mut args: [*mut c_void; 6] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(t as u32, 256), c as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_sr_scale_bias.launch(cfg, stream, &mut args) }
    }

    pub fn launch_add_f32(
        &self,
        a: u64,
        b: u64,
        y: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_a = a;
        let mut p_b = b;
        let mut p_y = y;
        let mut p_n = n;
        let mut args: [*mut c_void; 4] = [
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        unsafe {
            self.fn_add_f32
                .launch(LaunchConfig::linear(n as u32, 256), stream, &mut args)
        }
    }

    pub fn launch_tanh_f32(
        &self,
        x: u64,
        y: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_y = y;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        unsafe {
            self.fn_tanh_f32
                .launch(LaunchConfig::linear(n as u32, 256), stream, &mut args)
        }
    }

    pub fn launch_transpose_ct_to_tc(
        &self,
        src: u64,
        dst: u64,
        c: i32,
        t: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_s = src;
        let mut p_d = dst;
        let mut p_c = c;
        let mut p_t = t;
        let mut args: [*mut c_void; 4] = [
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_d as *mut u64 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(t as u32, 256), c as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_transpose_ct_to_tc.launch(cfg, stream, &mut args) }
    }

    pub fn launch_transpose_tc_to_ct(
        &self,
        src: u64,
        dst: u64,
        t: i32,
        c: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_s = src;
        let mut p_d = dst;
        let mut p_t = t;
        let mut p_c = c;
        let mut args: [*mut c_void; 4] = [
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_d as *mut u64 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(t as u32, 256), c as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_transpose_tc_to_ct.launch(cfg, stream, &mut args) }
    }

    // ---- Transformer / LocEnc / LocDiT / CFM Launchers ----

    /// Polymorphic quantized linear dispatch:
    /// - `M == 1`: vectorized 128-bit GEMV (`w4a16_gemv_m1` / `w8a16_gemv_m1`)
    /// - `2 <= M <= 8`: single-weight-read small-batch GEMV (`w4a16_gemv_mb` / `w8a16_gemv_mb`)
    /// - `M > 8`: 16x16 shared-memory tiled GEMM (`w4a16_gemm_tiled` / `w8a16_gemm_tiled`)
    pub fn launch_linear(
        &self,
        x: u64,
        linear: &QuantLinearGpu,
        y: u64,
        m: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if m <= 0 {
            return Ok(());
        }
        let mut p_x = x;
        let mut p_w = linear.weight_ptr();
        let mut p_s = linear.scale_ptr();
        let mut p_b = linear.bias_ptr();
        let mut p_y = y;
        let mut p_m = m;
        let mut p_n = linear.out_features() as i32;
        let mut p_k = linear.in_features() as i32;

        if m == 1 {
            let mut args: [*mut c_void; 7] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_s as *mut u64 as *mut c_void,
                &mut p_b as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_n as *mut i32 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::d1(Dim3::ceil_div(linear.out_features() as u32, 4)),
                block: Dim3::d1(128),
                shared_mem_bytes: 0,
            };
            let f = if linear.is_w4() {
                &self.fn_w4_gemv_m1
            } else {
                &self.fn_w8_gemv_m1
            };
            unsafe { f.launch(cfg, stream, &mut args) }
        } else if m <= 8 {
            let mut args: [*mut c_void; 8] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_s as *mut u64 as *mut c_void,
                &mut p_b as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_m as *mut i32 as *mut c_void,
                &mut p_n as *mut i32 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::d1(Dim3::ceil_div(linear.out_features() as u32, 4)),
                block: Dim3::d1(128),
                shared_mem_bytes: 0,
            };
            let f = if linear.is_w4() {
                &self.fn_w4_gemv_mb
            } else {
                &self.fn_w8_gemv_mb
            };
            unsafe { f.launch(cfg, stream, &mut args) }
        } else if !linear.is_w4()
            && m <= 24
            && linear.out_features() <= 2048
            && (linear.in_features() & 15) == 0
        {
            let mut args: [*mut c_void; 8] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_s as *mut u64 as *mut c_void,
                &mut p_b as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_m as *mut i32 as *mut c_void,
                &mut p_n as *mut i32 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::d1(Dim3::ceil_div(linear.out_features() as u32, 4)),
                block: Dim3::d1(128),
                shared_mem_bytes: 0,
            };
            unsafe { self.fn_w8_gemv_m24.launch(cfg, stream, &mut args) }
        } else {
            let mut args: [*mut c_void; 8] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_s as *mut u64 as *mut c_void,
                &mut p_b as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_m as *mut i32 as *mut c_void,
                &mut p_n as *mut i32 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::new(
                    Dim3::ceil_div(linear.out_features() as u32, 32),
                    Dim3::ceil_div(m as u32, 32),
                    1,
                ),
                block: Dim3::new(8, 16, 1),
                shared_mem_bytes: 0,
            };
            let f = if linear.is_w4() {
                &self.fn_w4_gemm_tiled
            } else {
                &self.fn_w8_gemm_tiled
            };
            unsafe { f.launch(cfg, stream, &mut args) }
        }
    }

    /// Fused SwiGLU dispatch for `M <= 8` (`w4a16`/`w8a16` 4-in-1 fused kernel), or
    /// tiled GEMM + elementwise SwiGLU for `M > 8` using `scratch_up`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_swiglu(
        &self,
        x: u64,
        gate: &QuantLinearGpu,
        up: &QuantLinearGpu,
        y: u64,
        scratch_up: u64,
        m: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if m <= 0 {
            return Ok(());
        }
        if m <= 8 && gate.is_w4() == up.is_w4() {
            let mut p_x = x;
            let mut p_wg = gate.weight_ptr();
            let mut p_sg = gate.scale_ptr();
            let mut p_wu = up.weight_ptr();
            let mut p_su = up.scale_ptr();
            let mut p_y = y;
            let mut p_m = m;
            let mut p_n = gate.out_features() as i32;
            let mut p_k = gate.in_features() as i32;
            let cfg = LaunchConfig {
                grid: Dim3::d1(Dim3::ceil_div(gate.out_features() as u32, 4)),
                block: Dim3::d1(128),
                shared_mem_bytes: 0,
            };
            if m == 1 {
                let mut args: [*mut c_void; 8] = [
                    &mut p_x as *mut u64 as *mut c_void,
                    &mut p_wg as *mut u64 as *mut c_void,
                    &mut p_sg as *mut u64 as *mut c_void,
                    &mut p_wu as *mut u64 as *mut c_void,
                    &mut p_su as *mut u64 as *mut c_void,
                    &mut p_y as *mut u64 as *mut c_void,
                    &mut p_n as *mut i32 as *mut c_void,
                    &mut p_k as *mut i32 as *mut c_void,
                ];
                let f = if gate.is_w4() {
                    &self.fn_w4_swiglu_m1
                } else {
                    &self.fn_w8_swiglu_m1
                };
                return unsafe { f.launch(cfg, stream, &mut args) };
            } else {
                let mut args: [*mut c_void; 9] = [
                    &mut p_x as *mut u64 as *mut c_void,
                    &mut p_wg as *mut u64 as *mut c_void,
                    &mut p_sg as *mut u64 as *mut c_void,
                    &mut p_wu as *mut u64 as *mut c_void,
                    &mut p_su as *mut u64 as *mut c_void,
                    &mut p_y as *mut u64 as *mut c_void,
                    &mut p_m as *mut i32 as *mut c_void,
                    &mut p_n as *mut i32 as *mut c_void,
                    &mut p_k as *mut i32 as *mut c_void,
                ];
                let f = if gate.is_w4() {
                    &self.fn_w4_swiglu_mb
                } else {
                    &self.fn_w8_swiglu_mb
                };
                return unsafe { f.launch(cfg, stream, &mut args) };
            }
        }

        // M > 8 tiled GEMM path
        self.launch_linear(x, gate, y, m, stream)?;
        self.launch_linear(x, up, scratch_up, m, stream)?;
        let total = m * (gate.out_features() as i32);
        let mut p_g = y;
        let mut p_u = scratch_up;
        let mut p_out = y;
        let mut p_n = total;
        let mut args: [*mut c_void; 4] = [
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_u as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        unsafe {
            self.fn_swiglu_elem
                .launch(LaunchConfig::linear(total as u32, 256), stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rmsnorm(
        &self,
        x: u64,
        w: u64,
        y: u64,
        m: i32,
        k: i32,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_w = w;
        let mut p_y = y;
        let mut p_k = k;
        let mut p_e = eps;
        if k == 1024 {
            let mut args: [*mut c_void; 4] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_e as *mut f32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::d1(m as u32),
                block: Dim3::d1(128),
                shared_mem_bytes: 0,
            };
            unsafe { self.fn_rmsnorm_k1024.launch(cfg, stream, &mut args) }
        } else if k == 2048 {
            let mut args: [*mut c_void; 4] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_e as *mut f32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::d1(m as u32),
                block: Dim3::d1(256),
                shared_mem_bytes: 0,
            };
            unsafe { self.fn_rmsnorm_k2048.launch(cfg, stream, &mut args) }
        } else {
            let mut args: [*mut c_void; 5] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void,
                &mut p_e as *mut f32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::d1(m as u32),
                block: Dim3::d1(256),
                shared_mem_bytes: 0,
            };
            unsafe { self.fn_rmsnorm.launch(cfg, stream, &mut args) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_step(
        &self,
        vec_ptr: u64,
        cos_ptr: u64,
        sin_ptr: u64,
        pos: i32,
        num_heads: u32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_v = vec_ptr;
        let mut p_c = cos_ptr;
        let mut p_s = sin_ptr;
        let mut p_p = pos;
        let mut p_hd = head_dim;
        let mut args: [*mut c_void; 5] = [
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_c as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_p as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(num_heads),
            block: Dim3::d1((head_dim / 2) as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_rope_step.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_step_ptr(
        &self,
        vec_ptr: u64,
        cos_ptr: u64,
        sin_ptr: u64,
        pos_ptr: u64,
        num_heads: u32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_v = vec_ptr;
        let mut p_c = cos_ptr;
        let mut p_s = sin_ptr;
        let mut p_p = pos_ptr;
        let mut p_hd = head_dim;
        let mut args: [*mut c_void; 5] = [
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_c as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_p as *mut u64 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(num_heads),
            block: Dim3::d1((head_dim / 2) as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_rope_step_ptr.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_seq(
        &self,
        vec_ptr: u64,
        cos_ptr: u64,
        sin_ptr: u64,
        batch: u32,
        seq_len: i32,
        num_heads: i32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.launch_rope_seq_offset(vec_ptr, cos_ptr, sin_ptr, batch, seq_len, num_heads, head_dim, 0, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_seq_offset(
        &self,
        vec_ptr: u64,
        cos_ptr: u64,
        sin_ptr: u64,
        batch: u32,
        seq_len: i32,
        num_heads: i32,
        head_dim: i32,
        pos_offset: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_v = vec_ptr;
        let mut p_c = cos_ptr;
        let mut p_s = sin_ptr;
        let mut p_sl = seq_len;
        let mut p_nh = num_heads;
        let mut p_hd = head_dim;
        let mut p_po = pos_offset;
        let mut args: [*mut c_void; 7] = [
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_c as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_sl as *mut i32 as *mut c_void,
            &mut p_nh as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_po as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(seq_len as u32, num_heads as u32, batch),
            block: Dim3::d1((head_dim / 2) as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_rope_seq.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_kv_write_step(
        &self,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        pos: i32,
        num_kv_heads: u32,
        max_cache_len: i32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_ki = k_in;
        let mut p_vi = v_in;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_pos = pos;
        let mut p_ml = max_cache_len;
        let mut p_hd = head_dim;
        let mut args: [*mut c_void; 7] = [
            &mut p_ki as *mut u64 as *mut c_void,
            &mut p_vi as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_pos as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(num_kv_heads),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_kv_write_step.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_kv_write_step_ptr(
        &self,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        pos_ptr: u64,
        num_kv_heads: u32,
        max_cache_len: i32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_ki = k_in;
        let mut p_vi = v_in;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_pos = pos_ptr;
        let mut p_ml = max_cache_len;
        let mut p_hd = head_dim;
        let mut args: [*mut c_void; 7] = [
            &mut p_ki as *mut u64 as *mut c_void,
            &mut p_vi as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_pos as *mut u64 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(num_kv_heads),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_kv_write_step_ptr.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_kv_write_prefill(
        &self,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        seq_len: u32,
        num_kv_heads: i32,
        max_cache_len: i32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        self.launch_kv_write_prefill_offset(
            k_in,
            v_in,
            k_cache,
            v_cache,
            seq_len,
            num_kv_heads,
            max_cache_len,
            head_dim,
            0,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_kv_write_prefill_offset(
        &self,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        seq_len: u32,
        num_kv_heads: i32,
        max_cache_len: i32,
        head_dim: i32,
        pos_offset: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_ki = k_in;
        let mut p_vi = v_in;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_nkv = num_kv_heads;
        let mut p_ml = max_cache_len;
        let mut p_hd = head_dim;
        let mut p_po = pos_offset;
        let mut args: [*mut c_void; 8] = [
            &mut p_ki as *mut u64 as *mut c_void,
            &mut p_vi as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_nkv as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_po as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(seq_len, num_kv_heads as u32, 1),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_kv_write_prefill.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_kv_prefix_copy(
        &self,
        src: u64,
        dst: u64,
        src_stride_t: i32,
        dst_stride_t: i32,
        prefix_len: u32,
        num_kv_heads: u32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_s = src;
        let mut p_d = dst;
        let mut p_ss = src_stride_t;
        let mut p_ds = dst_stride_t;
        let mut p_hd = head_dim;
        let mut args: [*mut c_void; 5] = [
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_d as *mut u64 as *mut c_void,
            &mut p_ss as *mut i32 as *mut c_void,
            &mut p_ds as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(prefix_len, num_kv_heads, 1),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_kv_prefix_copy.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_decode(
        &self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        seq_len: i32,
        num_heads: u32,
        num_kv_groups: i32,
        max_cache_len: i32,
        head_dim: i32,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_o = out;
        let mut p_sl = seq_len;
        let mut p_grp = num_kv_groups;
        let mut p_ml = max_cache_len;
        let mut p_hd = head_dim;
        let mut p_sc = inv_sqrt_d;
        let mut args: [*mut c_void; 9] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_sl as *mut i32 as *mut c_void,
            &mut p_grp as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(num_heads),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_gqa_decode.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_decode_ptr(
        &self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        pos_ptr: u64,
        num_heads: u32,
        num_kv_groups: i32,
        max_cache_len: i32,
        head_dim: i32,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_o = out;
        let mut p_pos = pos_ptr;
        let mut p_grp = num_kv_groups;
        let mut p_ml = max_cache_len;
        let mut p_hd = head_dim;
        let mut p_sc = inv_sqrt_d;
        if head_dim == 128 {
            let mut args: [*mut c_void; 8] = [
                &mut p_q as *mut u64 as *mut c_void,
                &mut p_kc as *mut u64 as *mut c_void,
                &mut p_vc as *mut u64 as *mut c_void,
                &mut p_o as *mut u64 as *mut c_void,
                &mut p_pos as *mut u64 as *mut c_void,
                &mut p_grp as *mut i32 as *mut c_void,
                &mut p_ml as *mut i32 as *mut c_void,
                &mut p_sc as *mut f32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::d1(num_heads),
                block: Dim3::d1(32),
                shared_mem_bytes: 0,
            };
            return unsafe { self.fn_gqa_decode_ptr_hd128.launch(cfg, stream, &mut args) };
        }
        let mut args: [*mut c_void; 9] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_pos as *mut u64 as *mut c_void,
            &mut p_grp as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(num_heads),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_gqa_decode_ptr.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_prefill(
        &self,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        batch: u32,
        seq_len: i32,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        is_causal: bool,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_o = out;
        let mut p_sl = seq_len;
        let mut p_nh = num_heads;
        let mut p_nkv = num_kv_heads;
        let mut p_hd = head_dim;
        let mut p_c = if is_causal { 1i32 } else { 0i32 };
        let mut p_sc = inv_sqrt_d;
        if head_dim == 128 {
            let mut args: [*mut c_void; 9] = [
                &mut p_q as *mut u64 as *mut c_void,
                &mut p_k as *mut u64 as *mut c_void,
                &mut p_v as *mut u64 as *mut c_void,
                &mut p_o as *mut u64 as *mut c_void,
                &mut p_sl as *mut i32 as *mut c_void,
                &mut p_nh as *mut i32 as *mut c_void,
                &mut p_nkv as *mut i32 as *mut c_void,
                &mut p_c as *mut i32 as *mut c_void,
                &mut p_sc as *mut f32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::new(seq_len as u32, num_heads as u32, batch),
                block: Dim3::d1(32),
                shared_mem_bytes: 0,
            };
            return unsafe { self.fn_gqa_prefill_hd128.launch(cfg, stream, &mut args) };
        }
        let mut args: [*mut c_void; 10] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_sl as *mut i32 as *mut c_void,
            &mut p_nh as *mut i32 as *mut c_void,
            &mut p_nkv as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(seq_len as u32, num_heads as u32, batch),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_gqa_prefill.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_prefill_cached(
        &self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        seq_len: u32,
        pos_offset: i32,
        num_heads: i32,
        num_kv_heads: i32,
        max_cache_len: i32,
        head_dim: i32,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_o = out;
        let mut p_po = pos_offset;
        let mut p_nh = num_heads;
        let mut p_nkv = num_kv_heads;
        let mut p_ml = max_cache_len;
        let mut p_hd = head_dim;
        let mut p_sc = inv_sqrt_d;
        if head_dim == 128 {
            let mut args: [*mut c_void; 9] = [
                &mut p_q as *mut u64 as *mut c_void,
                &mut p_kc as *mut u64 as *mut c_void,
                &mut p_vc as *mut u64 as *mut c_void,
                &mut p_o as *mut u64 as *mut c_void,
                &mut p_po as *mut i32 as *mut c_void,
                &mut p_nh as *mut i32 as *mut c_void,
                &mut p_nkv as *mut i32 as *mut c_void,
                &mut p_ml as *mut i32 as *mut c_void,
                &mut p_sc as *mut f32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::new(seq_len, num_heads as u32, 1),
                block: Dim3::d1(32),
                shared_mem_bytes: 0,
            };
            return unsafe { self.fn_gqa_prefill_cached_hd128.launch(cfg, stream, &mut args) };
        }
        let mut args: [*mut c_void; 10] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_po as *mut i32 as *mut c_void,
            &mut p_nh as *mut i32 as *mut c_void,
            &mut p_nkv as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(seq_len, num_heads as u32, 1),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_gqa_prefill_cached.launch(cfg, stream, &mut args) }
    }

    pub fn launch_residual_add_scaled(
        &self,
        x: u64,
        delta: u64,
        y: u64,
        scale: f32,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_d = delta;
        let mut p_y = y;
        let mut p_s = scale;
        let mut p_n = n;
        let mut args: [*mut c_void; 5] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_d as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_s as *mut f32 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        unsafe {
            self.fn_residual_add_scaled
                .launch(LaunchConfig::linear(n as u32, 256), stream, &mut args)
        }
    }

    pub fn launch_silu_inplace(
        &self,
        x: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_n = n;
        let mut args: [*mut c_void; 2] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        unsafe {
            self.fn_silu_inplace
                .launch(LaunchConfig::linear(n as u32, 256), stream, &mut args)
        }
    }

    pub fn launch_fsq_quantize(
        &self,
        x: u64,
        y: u64,
        scale: f32,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_y = y;
        let mut p_s = scale;
        let mut p_n = n;
        let mut args: [*mut c_void; 4] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_s as *mut f32 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        unsafe {
            self.fn_fsq_quantize
                .launch(LaunchConfig::linear(n as u32, 256), stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_embed_lookup_batch(
        &self,
        tokens: u64,
        embed_table: u64,
        out: u64,
        scale_emb: f32,
        t: i32,
        hidden_size: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_tok = tokens;
        let mut p_emb = embed_table;
        let mut p_out = out;
        let mut p_sc = scale_emb;
        let mut p_t = t;
        let mut p_h = hidden_size;
        let mut args: [*mut c_void; 6] = [
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_emb as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(hidden_size as u32, 256), t as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_embed_lookup_batch.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_combine_masked_rows(
        &self,
        a: u64,
        mask_a: u64,
        b: u64,
        mask_b: u64,
        out: u64,
        t: i32,
        d: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_a = a;
        let mut p_ma = mask_a;
        let mut p_b = b;
        let mut p_mb = mask_b;
        let mut p_o = out;
        let mut p_t = t;
        let mut p_d = d;
        let mut args: [*mut c_void; 7] = [
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_ma as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_mb as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_d as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(d as u32, 256), t as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_combine_masked_rows.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_concat_last_dim(
        &self,
        a: u64,
        b: u64,
        mask_b: u64,
        out: u64,
        m: i32,
        d1: i32,
        d2: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_a = a;
        let mut p_b = b;
        let mut p_mb = mask_b;
        let mut p_o = out;
        let mut p_m = m;
        let mut p_d1 = d1;
        let mut p_d2 = d2;
        let mut args: [*mut c_void; 7] = [
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_mb as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_m as *mut i32 as *mut c_void,
            &mut p_d1 as *mut i32 as *mut c_void,
            &mut p_d2 as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div((d1 + d2) as u32, 256), m as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_concat_last_dim.launch(cfg, stream, &mut args) }
    }

    pub fn launch_sinusoidal_pos_emb(
        &self,
        t_val: f32,
        out: u64,
        dim: i32,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_t = t_val;
        let mut p_o = out;
        let mut p_d = dim;
        let mut p_s = scale;
        let mut args: [*mut c_void; 4] = [
            &mut p_t as *mut f32 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_d as *mut i32 as *mut c_void,
            &mut p_s as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.fn_sinusoidal_pos_emb
                .launch(LaunchConfig::linear((dim / 2) as u32, 256), stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_assemble_locenc(
        &self,
        special_tok: u64,
        proj_feats: u64,
        out: u64,
        t: i32,
        p: i32,
        h: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_st = special_tok;
        let mut p_pf = proj_feats;
        let mut p_o = out;
        let mut p_t = t;
        let mut p_p = p;
        let mut p_h = h;
        let mut args: [*mut c_void; 6] = [
            &mut p_st as *mut u64 as *mut c_void,
            &mut p_pf as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_p as *mut i32 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(h as u32, 256), (t * (p + 1)) as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_assemble_locenc.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_extract_locenc_cls(
        &self,
        enc_out: u64,
        out: u64,
        t: i32,
        p: i32,
        h: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_in = enc_out;
        let mut p_o = out;
        let mut p_t = t;
        let mut p_p = p;
        let mut p_h = h;
        let mut args: [*mut c_void; 5] = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_p as *mut i32 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(h as u32, 256), t as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_extract_locenc_cls.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_assemble_dit(
        &self,
        mu_1: u64,
        mu_2: u64,
        t_emb: u64,
        cond_proj: u64,
        x_proj: u64,
        out: u64,
        p: i32,
        h: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_m1 = mu_1;
        let mut p_m2 = mu_2;
        let mut p_te = t_emb;
        let mut p_cp = cond_proj;
        let mut p_xp = x_proj;
        let mut p_o = out;
        let mut p_p = p;
        let mut p_h = h;
        let mut args: [*mut c_void; 8] = [
            &mut p_m1 as *mut u64 as *mut c_void,
            &mut p_m2 as *mut u64 as *mut c_void,
            &mut p_te as *mut u64 as *mut c_void,
            &mut p_cp as *mut u64 as *mut c_void,
            &mut p_xp as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_p as *mut i32 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
        ];
        let rows = (2 * (3 + 2 * p)) as u32;
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(h as u32, 256), rows, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_assemble_dit.launch(cfg, stream, &mut args) }
    }

    pub fn launch_extract_dit_out(
        &self,
        dit_out: u64,
        out: u64,
        p: i32,
        h: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_in = dit_out;
        let mut p_o = out;
        let mut p_p = p;
        let mut p_h = h;
        let mut args: [*mut c_void; 4] = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_p as *mut i32 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::new(Dim3::ceil_div(h as u32, 256), (2 * p) as u32, 1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_extract_dit_out.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_cfm_euler_cfg_step(
        &self,
        x: u64,
        v_both: u64,
        dt: f32,
        cfg_value: f32,
        use_cfg_zero_star: bool,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_v = v_both;
        let mut p_dt = dt;
        let mut p_cfg = cfg_value;
        let mut p_zs = if use_cfg_zero_star { 1i32 } else { 0i32 };
        let mut p_n = n;
        let mut args: [*mut c_void; 6] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_dt as *mut f32 as *mut c_void,
            &mut p_cfg as *mut f32 as *mut c_void,
            &mut p_zs as *mut i32 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_cfm_euler_cfg_step.launch(cfg, stream, &mut args) }
    }

    pub fn launch_bf16_to_f32(
        &self,
        src: u64,
        dst: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_s = src;
        let mut p_d = dst;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_d as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        unsafe {
            self.fn_bf16_to_f32
                .launch(LaunchConfig::linear(n as u32, 256), stream, &mut args)
        }
    }

    pub fn launch_f32_to_bf16(
        &self,
        src: u64,
        dst: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_s = src;
        let mut p_d = dst;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_d as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        unsafe {
            self.fn_f32_to_bf16
                .launch(LaunchConfig::linear(n as u32, 256), stream, &mut args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_exports_all_voxcpm_symbols() {
        for sym in [
            "causal_pad_f32",
            "copy_tail_state_f32",
            "conv1d_f32",
            "conv1d_depthwise_f32",
            "conv1d_pointwise_tiled_f32",
            "conv1d_tiled_f32",
            "conv_transpose1d_f32",
            "snake1d_f32",
            "sr_scale_bias_f32",
            "add_f32",
            "tanh_f32",
            "transpose_ct_to_tc_f32",
            "transpose_tc_to_ct_f32",
            "w4a16_gemv_m1_bf16",
            "w4a16_gemv_mb_bf16",
            "w4a16_gemm_tiled_bf16",
            "w8a16_gemv_m1_bf16",
            "w8a16_gemv_mb_bf16",
            "w8a16_gemv_m24_bf16",
            "w8a16_gemm_tiled_bf16",
            "w4a16_swiglu_m1_bf16",
            "w4a16_swiglu_mb_bf16",
            "w8a16_swiglu_m1_bf16",
            "w8a16_swiglu_mb_bf16",
            "swiglu_elem_bf16",
            "rmsnorm_k1024_bf16",
            "rmsnorm_k2048_bf16",
            "rmsnorm_bf16",
            "apply_rope_step_bf16",
            "apply_rope_step_ptr_bf16",
            "apply_rope_seq_bf16",
            "kv_cache_write_step_bf16",
            "kv_cache_write_step_ptr_bf16",
            "kv_cache_write_prefill_bf16",
            "gqa_decode_attn_bf16",
            "gqa_decode_attn_ptr_bf16",
            "gqa_decode_attn_ptr_hd128_bf16",
            "gqa_prefill_attn_bf16",
            "gqa_prefill_attn_hd128_bf16",
            "gqa_prefill_attn_cached_bf16",
            "gqa_prefill_attn_cached_hd128_bf16",
            "kv_prefix_copy_bf16",
            "conv_transpose1d_repacked_f32",
            "residual_add_scaled_bf16",
            "silu_inplace_bf16",
            "fsq_quantize_bf16",
            "embed_lookup_batch_bf16",
            "combine_masked_rows_bf16",
            "concat_last_dim_bf16",
            "sinusoidal_pos_emb_bf16",
            "assemble_locenc_input_bf16",
            "extract_locenc_cls_bf16",
            "assemble_dit_input_bf16",
            "extract_dit_output_bf16",
            "cfm_euler_cfg_step_bf16",
            "bf16_to_f32_buf",
            "f32_to_bf16_buf",
        ] {
            assert!(
                VOXCPM_CUDA_KERNELS_SRC.contains(sym),
                "missing CUDA kernel symbol {sym}"
            );
            let ptx_str = std::str::from_utf8(VOXCPM_PTX_COMPUTE75)
                .expect("embedded compute_75 PTX must be UTF-8");
            assert!(
                ptx_str.contains(".target sm_75"),
                "embedded PTX missing .target sm_75"
            );
            assert!(
                ptx_str.contains(&format!(".visible .entry {sym}("))
                    || ptx_str.contains(&format!(".visible .entry {sym}\n"))
                    || ptx_str.contains(&format!(".visible .entry {sym} ")),
                "embedded PTX missing .visible .entry {sym}"
            );
        }
    }

    #[test]
    #[ignore = "GPU kernel microbenchmark for VoxCPM2 hot-path GEMV/GEMM/SwiGLU"]
    fn gpu_bench_voxcpm_hot_kernels() {
        use std::time::Instant;
        use voice_ai::cuda_driver::CudaDriver;
        use voice_ai::kernels::{W4LinearGpu, W8LinearGpu};

        let driver = CudaDriver::load_and_init().expect("load nvcuda");
        let dev = CudaDevice::new(driver, 0).expect("open dev 0");
        let kernels = VoxCpmKernels::load_auto(&dev, None).expect("load embedded PTX");
        let stream = dev.create_stream().expect("stream");

        // 1. W8A16 GEMM (LocDiT M=22, N=4096, K=1024)
        let w8 = QuantLinearGpu::W8(W8LinearGpu {
            weight: dev.alloc_bytes(4096 * 1024).unwrap(),
            scale: dev.alloc_bytes(4096 * 4).unwrap(),
            bias: None,
            out_features: 4096,
            in_features: 1024,
        });
        let x22 = dev.alloc_bytes(22 * 1024 * 2).unwrap();
        let y22 = dev.alloc_bytes(22 * 4096 * 2).unwrap();
        for _ in 0..10 {
            kernels.launch_linear(x22.device_ptr(), &w8, y22.device_ptr(), 22, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..200 {
            kernels.launch_linear(x22.device_ptr(), &w8, y22.device_ptr(), 22, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let w8_m22_us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;

        // 2. W4A16 GEMV M=1 (base_lm down_proj N=2048, K=6144)
        let w4_down = QuantLinearGpu::W4(W4LinearGpu {
            weight: dev.alloc_bytes(2048 * 3072).unwrap(),
            scale: dev.alloc_bytes(2048 * 48 * 4).unwrap(),
            bias: None,
            out_features: 2048,
            in_features: 6144,
        });
        let x1 = dev.alloc_bytes(6144 * 2).unwrap();
        let y1 = dev.alloc_bytes(2048 * 2).unwrap();
        for _ in 0..10 {
            kernels.launch_linear(x1.device_ptr(), &w4_down, y1.device_ptr(), 1, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let t1 = Instant::now();
        for _ in 0..200 {
            kernels.launch_linear(x1.device_ptr(), &w4_down, y1.device_ptr(), 1, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let w4_m1_us = t1.elapsed().as_secs_f64() * 1e6 / 200.0;

        // 3. W4A16 SwiGLU M=1 (base_lm gate+up N=6144, K=2048)
        let w4_g = QuantLinearGpu::W4(W4LinearGpu {
            weight: dev.alloc_bytes(6144 * 1024).unwrap(),
            scale: dev.alloc_bytes(6144 * 16 * 4).unwrap(),
            bias: None,
            out_features: 6144,
            in_features: 2048,
        });
        let w4_u = QuantLinearGpu::W4(W4LinearGpu {
            weight: dev.alloc_bytes(6144 * 1024).unwrap(),
            scale: dev.alloc_bytes(6144 * 16 * 4).unwrap(),
            bias: None,
            out_features: 6144,
            in_features: 2048,
        });
        let x_h = dev.alloc_bytes(2048 * 2).unwrap();
        let y_i = dev.alloc_bytes(6144 * 2).unwrap();
        for _ in 0..10 {
            kernels.launch_swiglu(x_h.device_ptr(), &w4_g, &w4_u, y_i.device_ptr(), 0, 1, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let t2 = Instant::now();
        for _ in 0..200 {
            kernels.launch_swiglu(x_h.device_ptr(), &w4_g, &w4_u, y_i.device_ptr(), 0, 1, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let w4_swiglu_us = t2.elapsed().as_secs_f64() * 1e6 / 200.0;

        // 4. W4A16 GEMV M=5 (LocEnc N=4096, K=1024)
        let w4_e = QuantLinearGpu::W4(W4LinearGpu {
            weight: dev.alloc_bytes(4096 * 512).unwrap(),
            scale: dev.alloc_bytes(4096 * 8 * 4).unwrap(),
            bias: None,
            out_features: 4096,
            in_features: 1024,
        });
        let x5 = dev.alloc_bytes(5 * 1024 * 2).unwrap();
        let y5 = dev.alloc_bytes(5 * 4096 * 2).unwrap();
        for _ in 0..10 {
            kernels.launch_linear(x5.device_ptr(), &w4_e, y5.device_ptr(), 5, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let t3 = Instant::now();
        for _ in 0..200 {
            kernels.launch_linear(x5.device_ptr(), &w4_e, y5.device_ptr(), 5, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let w4_m5_us = t3.elapsed().as_secs_f64() * 1e6 / 200.0;

        // 5. Additional LocDiT M=22 shapes: down_proj (1024x4096), o_proj (1024x2048), q_proj (2048x1024), k_proj (256x1024)
        let bench_w8 = |m: i32, n: usize, k: usize| -> f64 {
            let w = QuantLinearGpu::W8(W8LinearGpu {
                weight: dev.alloc_bytes(n * k).unwrap(),
                scale: dev.alloc_bytes(n * 4).unwrap(),
                bias: None,
                out_features: n,
                in_features: k,
            });
            let x = dev.alloc_bytes(m as usize * k * 2).unwrap();
            let y = dev.alloc_bytes(m as usize * n * 2).unwrap();
            for _ in 0..10 {
                kernels.launch_linear(x.device_ptr(), &w, y.device_ptr(), m, &stream).unwrap();
            }
            stream.synchronize().unwrap();
            let ts = Instant::now();
            for _ in 0..200 {
                kernels.launch_linear(x.device_ptr(), &w, y.device_ptr(), m, &stream).unwrap();
            }
            stream.synchronize().unwrap();
            ts.elapsed().as_secs_f64() * 1e6 / 200.0
        };
        let w8_down_us = bench_w8(22, 1024, 4096);
        let w8_o_us = bench_w8(22, 1024, 2048);
        let w8_q_us = bench_w8(22, 2048, 1024);
        let w8_k_us = bench_w8(22, 256, 1024);

        // 6. GQA decode (seq=100) & prefill (B=2, seq=11)
        let q_buf = dev.alloc_bytes(22 * 2048 * 2).unwrap();
        let k_buf = dev.alloc_bytes(22 * 256 * 2).unwrap();
        let v_buf = dev.alloc_bytes(22 * 256 * 2).unwrap();
        let o_buf = dev.alloc_bytes(22 * 2048 * 2).unwrap();
        let kc_buf = dev.alloc_bytes(2 * 1024 * 128 * 2).unwrap();
        let vc_buf = dev.alloc_bytes(2 * 1024 * 128 * 2).unwrap();
        let pos_buf = dev.upload_bytes(&100i32.to_le_bytes()).unwrap();
        for _ in 0..10 {
            kernels.launch_gqa_prefill(q_buf.device_ptr(), k_buf.device_ptr(), v_buf.device_ptr(), o_buf.device_ptr(), 2, 11, 16, 2, 128, false, 1.0 / 128.0f32.sqrt(), &stream).unwrap();
            kernels.launch_gqa_decode_ptr(q_buf.device_ptr(), kc_buf.device_ptr(), vc_buf.device_ptr(), o_buf.device_ptr(), pos_buf.device_ptr(), 16, 8, 1024, 128, 1.0 / 128.0f32.sqrt(), &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let tg0 = Instant::now();
        for _ in 0..200 {
            kernels.launch_gqa_prefill(q_buf.device_ptr(), k_buf.device_ptr(), v_buf.device_ptr(), o_buf.device_ptr(), 2, 11, 16, 2, 128, false, 1.0 / 128.0f32.sqrt(), &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let gqa_pref_us = tg0.elapsed().as_secs_f64() * 1e6 / 200.0;
        let tg1 = Instant::now();
        for _ in 0..200 {
            kernels.launch_gqa_decode_ptr(q_buf.device_ptr(), kc_buf.device_ptr(), vc_buf.device_ptr(), o_buf.device_ptr(), pos_buf.device_ptr(), 16, 8, 1024, 128, 1.0 / 128.0f32.sqrt(), &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let gqa_dec_us = tg1.elapsed().as_secs_f64() * 1e6 / 200.0;

        // 7. W4A16 SwiGLU M=5 (LocEnc gate+up 4096x1024)
        let w4_e2 = QuantLinearGpu::W4(W4LinearGpu {
            weight: dev.alloc_bytes(4096 * 512).unwrap(),
            scale: dev.alloc_bytes(4096 * 8 * 4).unwrap(),
            bias: None,
            out_features: 4096,
            in_features: 1024,
        });
        for _ in 0..10 {
            kernels.launch_swiglu(x5.device_ptr(), &w4_e, &w4_e2, y5.device_ptr(), 0, 5, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let ts5 = Instant::now();
        for _ in 0..200 {
            kernels.launch_swiglu(x5.device_ptr(), &w4_e, &w4_e2, y5.device_ptr(), 0, 5, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        let w4_swiglu_m5_us = ts5.elapsed().as_secs_f64() * 1e6 / 200.0;

        eprintln!(
            "[VoxCPM Kernel Bench] arch={} | W8_M22 gate={w8_m22_us:.1}us down={w8_down_us:.1}us o={w8_o_us:.1}us q={w8_q_us:.1}us k={w8_k_us:.1}us | W4_M1 down={w4_m1_us:.1}us swiglu={w4_swiglu_us:.1}us | W4_M5 lin={w4_m5_us:.1}us swiglu={w4_swiglu_m5_us:.1}us | GQA pref={gqa_pref_us:.1}us dec100={gqa_dec_us:.1}us",
            kernels.arch_target
        );

        // 8. Strict numerical parity check: w8a16_gemv_m24 vs w8a16_gemm_tiled & hd128 GQA vs general GQA
        use voice_ai::safetensors::{bf16_to_f32, f32_to_bf16};
        let (tm, tn, tk) = (22usize, 256usize, 1024usize);
        let mut x_host = vec![0u8; tm * tk * 2];
        for (idx, chunk) in x_host.chunks_exact_mut(2).enumerate() {
            let v = ((idx as f32 * 0.137).sin()) * 0.5;
            chunk.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let mut w_host = vec![0i8; tn * tk];
        for (idx, v) in w_host.iter_mut().enumerate() {
            *v = (((idx * 37 + 13) % 251) as i32 - 125) as i8;
        }
        let sc_host: Vec<f32> = (0..tn).map(|i| 0.005 + (i % 11) as f32 * 0.001).collect();
        let mut bi_host = vec![0u8; tn * 2];
        for (i, chunk) in bi_host.chunks_exact_mut(2).enumerate() {
            chunk.copy_from_slice(&f32_to_bf16(((i as f32) * 0.21).cos() * 0.1).to_le_bytes());
        }
        let x_d = dev.upload_bytes(&x_host).unwrap();
        let w_bytes = unsafe { std::slice::from_raw_parts(w_host.as_ptr() as *const u8, w_host.len()) };
        let w_d = dev.upload_bytes(w_bytes).unwrap();
        let sc_d = dev.upload_bytes(voice_ai::kernels::f32_slice_as_bytes(&sc_host)).unwrap();
        let bi_d = dev.upload_bytes(&bi_host).unwrap();
        let y_a = dev.alloc_bytes(tm * tn * 2).unwrap();
        let y_b = dev.alloc_bytes(tm * tn * 2).unwrap();

        let (mut px, mut pw, mut ps, mut pb, mut pya, mut pyb) = (
            x_d.device_ptr(),
            w_d.device_ptr(),
            sc_d.device_ptr(),
            bi_d.device_ptr(),
            y_a.device_ptr(),
            y_b.device_ptr(),
        );
        let (mut pm, mut pn, mut pk) = (tm as i32, tn as i32, tk as i32);
        let mut args_a: [*mut c_void; 8] = [
            &mut px as *mut u64 as *mut c_void,
            &mut pw as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pb as *mut u64 as *mut c_void,
            &mut pya as *mut u64 as *mut c_void,
            &mut pm as *mut i32 as *mut c_void,
            &mut pn as *mut i32 as *mut c_void,
            &mut pk as *mut i32 as *mut c_void,
        ];
        unsafe {
            kernels.fn_w8_gemv_m24.launch(
                LaunchConfig { grid: Dim3::d1(Dim3::ceil_div(tn as u32, 4)), block: Dim3::d1(128), shared_mem_bytes: 0 },
                &stream,
                &mut args_a,
            ).unwrap();
        }
        let mut args_b: [*mut c_void; 8] = [
            &mut px as *mut u64 as *mut c_void,
            &mut pw as *mut u64 as *mut c_void,
            &mut ps as *mut u64 as *mut c_void,
            &mut pb as *mut u64 as *mut c_void,
            &mut pyb as *mut u64 as *mut c_void,
            &mut pm as *mut i32 as *mut c_void,
            &mut pn as *mut i32 as *mut c_void,
            &mut pk as *mut i32 as *mut c_void,
        ];
        unsafe {
            kernels.fn_w8_gemm_tiled.launch(
                LaunchConfig { grid: Dim3::new(Dim3::ceil_div(tn as u32, 32), Dim3::ceil_div(tm as u32, 32), 1), block: Dim3::new(8, 16, 1), shared_mem_bytes: 0 },
                &stream,
                &mut args_b,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let mut ha = vec![0u8; tm * tn * 2];
        let mut hb = vec![0u8; tm * tn * 2];
        y_a.copy_to_host(&mut ha).unwrap();
        y_b.copy_to_host(&mut hb).unwrap();
        let mut max_d = 0.0f32;
        for (ca, cb) in ha.chunks_exact(2).zip(hb.chunks_exact(2)) {
            let va = bf16_to_f32(u16::from_le_bytes([ca[0], ca[1]]));
            let vb = bf16_to_f32(u16::from_le_bytes([cb[0], cb[1]]));
            max_d = max_d.max((va - vb).abs());
        }
        eprintln!("[Kernel Parity] w8a16_gemv_m24 vs w8a16_gemm_tiled max_diff={max_d:.2e}");
        assert!(max_d < 1e-2, "w8a16_gemv_m24 mismatch: {max_d}");

        // GQA prefill hd128 vs general GQA prefill parity
        let mut qh = vec![0u8; 2 * 11 * 16 * 128 * 2];
        let mut kh = vec![0u8; 2 * 11 * 2 * 128 * 2];
        let mut vh = vec![0u8; 2 * 11 * 2 * 128 * 2];
        for (i, c) in qh.chunks_exact_mut(2).enumerate() {
            c.copy_from_slice(&f32_to_bf16(((i as f32) * 0.031).sin() * 0.4).to_le_bytes());
        }
        for (i, c) in kh.chunks_exact_mut(2).enumerate() {
            c.copy_from_slice(&f32_to_bf16(((i as f32) * 0.053).cos() * 0.4).to_le_bytes());
        }
        for (i, c) in vh.chunks_exact_mut(2).enumerate() {
            c.copy_from_slice(&f32_to_bf16(((i as f32) * 0.071).sin() * 0.4).to_le_bytes());
        }
        let qd = dev.upload_bytes(&qh).unwrap();
        let kd = dev.upload_bytes(&kh).unwrap();
        let vd = dev.upload_bytes(&vh).unwrap();
        let oa = dev.alloc_bytes(qh.len()).unwrap();
        let ob = dev.alloc_bytes(qh.len()).unwrap();
        kernels.launch_gqa_prefill(qd.device_ptr(), kd.device_ptr(), vd.device_ptr(), oa.device_ptr(), 2, 11, 16, 2, 128, false, 1.0 / 128.0f32.sqrt(), &stream).unwrap();
        let (mut pq, mut pk_p, mut pv_p, mut po_b) = (qd.device_ptr(), kd.device_ptr(), vd.device_ptr(), ob.device_ptr());
        let (mut psl, mut pnh, mut pnkv, mut phd, mut pc, mut psc) = (11i32, 16i32, 2i32, 128i32, 0i32, 1.0f32 / 128.0f32.sqrt());
        let mut args_g: [*mut c_void; 10] = [
            &mut pq as *mut u64 as *mut c_void,
            &mut pk_p as *mut u64 as *mut c_void,
            &mut pv_p as *mut u64 as *mut c_void,
            &mut po_b as *mut u64 as *mut c_void,
            &mut psl as *mut i32 as *mut c_void,
            &mut pnh as *mut i32 as *mut c_void,
            &mut pnkv as *mut i32 as *mut c_void,
            &mut phd as *mut i32 as *mut c_void,
            &mut pc as *mut i32 as *mut c_void,
            &mut psc as *mut f32 as *mut c_void,
        ];
        unsafe {
            kernels.fn_gqa_prefill.launch(
                LaunchConfig { grid: Dim3::new(11, 16, 2), block: Dim3::d1(128), shared_mem_bytes: 0 },
                &stream,
                &mut args_g,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let mut goa = vec![0u8; qh.len()];
        let mut gob = vec![0u8; qh.len()];
        oa.copy_to_host(&mut goa).unwrap();
        ob.copy_to_host(&mut gob).unwrap();
        let mut g_max_d = 0.0f32;
        for (ca, cb) in goa.chunks_exact(2).zip(gob.chunks_exact(2)) {
            let va = bf16_to_f32(u16::from_le_bytes([ca[0], ca[1]]));
            let vb = bf16_to_f32(u16::from_le_bytes([cb[0], cb[1]]));
            g_max_d = g_max_d.max((va - vb).abs());
        }
        eprintln!("[Kernel Parity] gqa_prefill_hd128 vs gqa_prefill max_diff={g_max_d:.2e}");
        assert!(g_max_d < 1e-2, "gqa_prefill_hd128 mismatch: {g_max_d}");

        // Optional offline PTX regeneration helper (triggered only when VOXCPM_REGEN_PTX=1)
        if std::env::var("VOXCPM_REGEN_PTX").is_ok_and(|v| v == "1") {
            let nvrtc_path = NvrtcCompiler::discover_dll_path().expect("discover nvrtc");
            let nvrtc = NvrtcCompiler::load(&nvrtc_path).expect("load nvrtc");
            let ptx = nvrtc
                .compile_ptx(
                    VOXCPM_CUDA_KERNELS_SRC,
                    "voice_voxcpm_kernels.cu",
                    "compute_75",
                    &["--use_fast_math"],
                )
                .expect("compile compute_75 PTX");
            let ptx_text = String::from_utf8(ptx.bytes.clone()).expect("PTX must be valid UTF-8");
            assert!(ptx_text.contains(".target sm_75"), "missing .target sm_75");
            let out_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("ptx");
            std::fs::create_dir_all(&out_dir).expect("create ptx dir");
            let out_path = out_dir.join("voxcpm_compute75.ptx");
            std::fs::write(&out_path, &ptx.bytes).expect("write voxcpm_compute75.ptx");
            eprintln!(
                "[VoxCPM PTX] Wrote {} ({} bytes)",
                out_path.display(),
                ptx.bytes.len()
            );
        }
    }
}
