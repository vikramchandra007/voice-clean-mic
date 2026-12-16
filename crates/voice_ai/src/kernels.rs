//! Shared auditable portable CUDA C kernels & CPU weight quantizers for Voice AI models.
//!
//! Works across ALL NVIDIA GPUs (`sm_75`..`sm_120+` via native SASS CUBIN + portable PTX fallback).
//! Implements the zero-degradation hybrid quantization kernel suite:
//! - W8A16 symmetric per-channel INT8 vectorized 128-bit GEMV (`w8a16_gemv_m1_bf16`)
//! - W4A16 symmetric group-128 INT4 vectorized 128-bit GEMV (`w4a16_gemv_m1_bf16`)
//! - 4-in-1 fused SwiGLU MLP for both W8A16 (`w8a16_swiglu_m1_bf16`) and W4A16 (`w4a16_swiglu_m1_bf16`)
//! - Fused quantized `lm_head` + 2-stage GPU argmax (`w4a16_lmhead_argmax_s1`, `w8a16_lmhead_argmax_s1`,
//!   `argmax_reduce_s2`) with ZERO `[vocab]` logit buffer write
//! - Warp-specialized RMSNorm (`rmsnorm_k128_bf16`, `rmsnorm_k2048_bf16`, `rmsnorm_bf16`)
//! - Half-split RoPE (`apply_rope_bf16`), static KV-cache write (`kv_cache_write_bf16`),
//!   online-softmax GQA decode attention (`gqa_decode_attn_bf16`)
//! - GPU-side embedding lookup (`embed_lookup_bf16`), residual add (`residual_add_bf16`),
//!   and K-token unrolled CUDA Graph step advance (`decode_advance_i64`)

use std::ffi::c_void;
use std::sync::Arc;

use crate::cuda_driver::{
    force_nvrtc_enabled, CudaDevice, CudaError, CudaFunction, CudaModule, CudaStream, DeviceBuffer,
    Dim3, LaunchConfig, NvrtcCompiler,
};
use crate::safetensors::bf16_to_f32;

/// Pre-compiled portable `compute_75` (`.target sm_75`) PTX for all 37 kernels in
/// [`VOICE_AI_CUDA_KERNELS_SRC`]. Loaded directly by `nvcuda.dll` with ZERO NVRTC DLL at runtime
/// and driver-JIT compiled across Turing (RTX 20), Ampere (RTX 30), Ada (RTX 40), Hopper, and
/// Blackwell (RTX 50+).
pub const VOICE_AI_PTX_COMPUTE75: &[u8] = include_bytes!("../ptx/voice_ai_compute75.ptx");

// ---------------------------------------------------------------------------
// Portable Header-Free CUDA C Kernels (sm_75..sm_120+)

pub const VOICE_AI_CUDA_KERNELS_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}
__device__ __forceinline__ float bf16_lo(unsigned int pair) {
    return __uint_as_float(pair << 16);
}
__device__ __forceinline__ float bf16_hi(unsigned int pair) {
    return __uint_as_float(pair & 0xFFFF0000u);
}

// Bit-exact full-rate FP32 conversion for nibble u in [0..15] -> (float)(u - 8) without I2F stall.
__device__ __forceinline__ float u4_to_f32(unsigned int u) {
    return __fsub_rn(__uint_as_float(0x4B400000u | u), 12582920.0f);
}

// Bit-exact full-rate FP32 conversion for biased uint8 byte (s8 ^ 0x80) -> (float)s8.
__device__ __forceinline__ float u8_biased_to_f32(unsigned int u) {
    return __fsub_rn(__uint_as_float(0x4B400000u | u), 12583040.0f);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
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

// ===========================================================================
// 1. Token Embedding Lookup (reads *tok_ptr on GPU -> CUDA Graph capturable)
// ===========================================================================

__global__ void embed_lookup_bf16(
    const long long* __restrict__ tok_ptr,
    const unsigned short* __restrict__ embed_table,
    unsigned short* __restrict__ out_hidden,
    int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_n = hidden_size >> 3;
    if (idx >= vec_n) return;
    long long tok = tok_ptr[0];
    const uint4* src = reinterpret_cast<const uint4*>(embed_table + (size_t)tok * (size_t)hidden_size);
    uint4* dst = reinterpret_cast<uint4*>(out_hidden);
    dst[idx] = __ldg(src + idx);
}

// ===========================================================================
// 2. W8A16 & W4A16 M=1 GEMV (128-bit vectorized, optional bias)
// ===========================================================================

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

// ===========================================================================
// 3. 4-in-1 Fused SwiGLU MLP (W8A16 & W4A16)
// ===========================================================================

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

        uint4 vg = __ldg(wg32 + i);
        float scg = __ldg(sg_row + (i >> 2));
        acc_g = fmaf(dot8_u4_bf16(vg.x, xa) + dot8_u4_bf16(vg.y, xb)
                   + dot8_u4_bf16(vg.z, xc) + dot8_u4_bf16(vg.w, xd), scg, acc_g);

        uint4 vu = __ldg(wu32 + i);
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

// ===========================================================================
// 4. Warp-Specialized RMSNorm (K=128 zero-barrier, K=2048 1-read, general)
// ===========================================================================

__global__ void rmsnorm_k128_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    int M,
    float eps
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = (blockIdx.x << 2) + wid;
    if (row >= M) return;

    const uint2* x4 = reinterpret_cast<const uint2*>(x + (size_t)row * 128);
    const uint2* w4 = reinterpret_cast<const uint2*>(w);
    uint2*       y4 = reinterpret_cast<uint2*>(y + (size_t)row * 128);

    uint2 xv = __ldg(x4 + lane);
    float f0 = bf16_to_f32((unsigned short)(xv.x & 0xFFFFu));
    float f1 = bf16_to_f32((unsigned short)(xv.x >> 16));
    float f2 = bf16_to_f32((unsigned short)(xv.y & 0xFFFFu));
    float f3 = bf16_to_f32((unsigned short)(xv.y >> 16));

    float sq = warp_sum(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
    float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(sq * (1.0f / 128.0f) + eps), 0);

    uint2 wv = __ldg(w4 + lane);
    uint2 ov;
    ov.x = ((unsigned int)f32_to_bf16(f0 * inv_rms * bf16_to_f32((unsigned short)(wv.x & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f1 * inv_rms * bf16_to_f32((unsigned short)(wv.x >> 16)))) << 16);
    ov.y = ((unsigned int)f32_to_bf16(f2 * inv_rms * bf16_to_f32((unsigned short)(wv.y & 0xFFFFu))))
         | (((unsigned int)f32_to_bf16(f3 * inv_rms * bf16_to_f32((unsigned short)(wv.y >> 16)))) << 16);
    y4[lane] = ov;
}

__global__ void rmsnorm_k2048_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ y,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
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
// 5. Half-Split RoPE, Static KV-Cache Scatter & Online-Softmax GQA Attention
// ===========================================================================

__global__ void apply_rope_bf16(
    unsigned short* __restrict__ vec,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const long long* __restrict__ pos_ptr,
    int head_dim
) {
    const int head = blockIdx.x;
    const int i    = threadIdx.x;
    const int half = head_dim >> 1;
    if (i >= half) return;

    const long long pos = pos_ptr[0];
    const float c = __ldg(cos_table + (size_t)pos * (size_t)half + i);
    const float s = __ldg(sin_table + (size_t)pos * (size_t)half + i);

    unsigned short* h_ptr = vec + (size_t)head * (size_t)head_dim;
    const float x1 = bf16_to_f32(h_ptr[i]);
    const float x2 = bf16_to_f32(h_ptr[i + half]);
    h_ptr[i]        = f32_to_bf16(fmaf(x1, c, -x2 * s));
    h_ptr[i + half] = f32_to_bf16(fmaf(x2, c,  x1 * s));
}

__global__ void kv_cache_write_bf16(
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    const long long* __restrict__ pos_ptr,
    int max_cache_len,
    int head_dim
) {
    const int kv_h = blockIdx.x;
    const int d    = threadIdx.x;
    if (d >= head_dim) return;
    const long long pos = pos_ptr[0];
    const size_t src_idx = (size_t)kv_h * (size_t)head_dim + (size_t)d;
    const size_t dst_idx = ((size_t)kv_h * (size_t)max_cache_len + (size_t)pos) * (size_t)head_dim + (size_t)d;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

__global__ void gqa_decode_attn_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ out,
    const long long* __restrict__ pos_ptr,
    int num_kv_groups,
    int max_cache_len,
    float inv_sqrt_d
) {
    const int q_head  = blockIdx.x;
    const int kv_head = q_head / num_kv_groups;
    const int tid     = threadIdx.x; // 0..127 (head_dim = 128)
    const int seq_len = (int)pos_ptr[0] + 1;

    const float q_val = bf16_to_f32(q[(size_t)q_head * 128 + tid]);
    const unsigned short* k_base = k_cache + (size_t)kv_head * (size_t)max_cache_len * 128;
    const unsigned short* v_base = v_cache + (size_t)kv_head * (size_t)max_cache_len * 128;

    __shared__ float smem_dot[4];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        float kv_k = bf16_to_f32(__ldg(k_base + (size_t)t * 128 + tid));
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float score = (smem_dot[0] + smem_dot[1] + smem_dot[2] + smem_dot[3]) * inv_sqrt_d;
            float new_max = fmaxf(max_score, score);
            float alpha = __expf(max_score - new_max);
            float w_t   = __expf(score - new_max);
            sum_exp   = sum_exp * alpha + w_t;
            max_score = new_max;
            s_alpha   = alpha;
            s_weight  = w_t;
        }
        __syncthreads();

        float kv_v = bf16_to_f32(__ldg(v_base + (size_t)t * 128 + tid));
        acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    out[(size_t)q_head * 128 + tid] = f32_to_bf16(acc_out * smem_dot[0]);
}

__global__ void residual_add_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ delta,
    unsigned short* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(delta[i]));
}

// ===========================================================================
// 6. Fused Quantized lm_head + 2-Stage GPU Argmax (W4A16 & W8A16)
// ===========================================================================

__global__ void w4a16_lmhead_argmax_s1(
    const unsigned short* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ scale,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_idxs,
    int V,
    int K
) {
    const int warp_id   = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int base_row  = (blockIdx.x << 4) + (warp_id << 2);
    const int n_groups  = K >> 7;
    const int vec_iters = K >> 5;
    const uint4* x8     = reinterpret_cast<const uint4*>(x);

    float best_v = -3.4028234e38f;
    int   best_i = 0;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + r;
        if (row >= V) break;
        const uint4* w32   = reinterpret_cast<const uint4*>(w + (size_t)row * (size_t)(K >> 1));
        const float* s_row = scale + (size_t)row * (size_t)n_groups;
        float acc = 0.0f;
        for (int i = lane; i < vec_iters; i += 32) {
            uint4 wv = __ldg(w32 + i);
            float sc = __ldg(s_row + (i >> 2));
            acc = fmaf(dot32_u4_bf16(wv, x8, i), sc, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            if (acc > best_v || (acc == best_v && row < best_i)) {
                best_v = acc;
                best_i = row;
            }
        }
    }

    __shared__ float sv[4];
    __shared__ int   si[4];
    if (lane == 0) {
        sv[warp_id] = best_v;
        si[warp_id] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = sv[0];
        int   bi = si[0];
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) {
                bv = sv[k];
                bi = si[k];
            }
        }
        blk_vals[blockIdx.x] = bv;
        blk_idxs[blockIdx.x] = bi;
    }
}

__global__ void w8a16_lmhead_argmax_s1(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ scale,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_idxs,
    int V,
    int K
) {
    const int warp_id   = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int base_row  = (blockIdx.x << 4) + (warp_id << 2);
    const uint4* x8     = reinterpret_cast<const uint4*>(x);
    const int vec_iters = K >> 4;

    float best_v = -3.4028234e38f;
    int   best_i = 0;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + r;
        if (row >= V) break;
        const int4* w16 = reinterpret_cast<const int4*>(w + (size_t)row * (size_t)K);
        float acc = 0.0f;
        for (int i = lane; i < vec_iters; i += 32) {
            int4  wv = __ldg(w16 + i);
            uint4 xa = __ldg(x8 + (i << 1));
            uint4 xb = __ldg(x8 + (i << 1) + 1);
            acc += dot4_s8_bf16(wv.x, xa.x, xa.y) + dot4_s8_bf16(wv.y, xa.z, xa.w)
                 + dot4_s8_bf16(wv.z, xb.x, xb.y) + dot4_s8_bf16(wv.w, xb.z, xb.w);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float v = acc * scale[row];
            if (v > best_v || (v == best_v && row < best_i)) {
                best_v = v;
                best_i = row;
            }
        }
    }

    __shared__ float sv[4];
    __shared__ int   si[4];
    if (lane == 0) {
        sv[warp_id] = best_v;
        si[warp_id] = best_i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = sv[0];
        int   bi = si[0];
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) {
                bv = sv[k];
                bi = si[k];
            }
        }
        blk_vals[blockIdx.x] = bv;
        blk_idxs[blockIdx.x] = bi;
    }
}

__global__ void argmax_reduce_s2(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_idxs,
    long long* __restrict__ out_tok,
    int num_blks
) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    float bv = -3.4028234e38f;
    int   bi = 0;
    for (int i = tid; i < num_blks; i += blockDim.x) {
        float v = blk_vals[i];
        int   k = blk_idxs[i];
        if (v > bv || (v == bv && k < bi)) {
            bv = v;
            bi = k;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    if (lane == 0) {
        sv[wid] = bv;
        si[wid] = bi;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = sv[0];
        int   fi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
                fv = sv[w];
                fi = si[w];
            }
        }
        out_tok[0] = (long long)fi;
    }
}

// ===========================================================================
// 7. GPU-side Decode Step Advance (enables K-token unrolled CUDA Graphs!)
// ===========================================================================

__global__ void decode_advance_i64(
    const long long* __restrict__ dec_next,
    long long* __restrict__ dec_tok,
    long long* __restrict__ dec_pos,
    long long* __restrict__ out_buf,
    int slot
) {
    long long tok = dec_next[0];
    out_buf[slot] = tok;
    dec_tok[0] = tok;
    dec_pos[0] = dec_pos[0] + 1LL;
}

// ===========================================================================
// 8. Tiled Multi-Token GEMM (W8A16 & BF16, zero cuBLAS!) — BM=32, BN=64, BK=32
// ===========================================================================

__global__ void w8a16_gemm_bf16(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ scale,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K
) {
    const int tx  = threadIdx.x; // 0..15
    const int ty  = threadIdx.y; // 0..15
    const int tid = (ty << 4) + tx; // 0..255
    const int m0  = blockIdx.y << 5; // * 32
    const int n0  = blockIdx.x << 6; // * 64

    __shared__ float As[32][33];
    __shared__ float Bs[64][33];

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    const int mr = ty << 1;
    const int nr = tx << 2;

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + (u << 8);
            int r = idx >> 5;
            int c = idx & 31;
            int gm = m0 + r;
            int gk = k0 + c;
            As[r][c] = (gm < M && gk < K)
                ? bf16_to_f32(__ldg(x + (size_t)gm * (size_t)K + gk))
                : 0.0f;
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + (u << 8);
            int r = idx >> 5;
            int c = idx & 31;
            int gn = n0 + r;
            int gk = k0 + c;
            Bs[r][c] = (gn < N && gk < K)
                ? (float)__ldg(w + (size_t)gn * (size_t)K + gk)
                : 0.0f;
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
    float row0[4] = { c00, c01, c02, c03 };
    float row1[4] = { c10, c11, c12, c13 };
    if (gm0 < M) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = n0 + nr + j;
            if (gn < N) y[(size_t)gm0 * (size_t)N + gn] = f32_to_bf16(fmaf(row0[j], sc[j], bi[j]));
        }
    }
    if (gm1 < M) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = n0 + nr + j;
            if (gn < N) y[(size_t)gm1 * (size_t)N + gn] = f32_to_bf16(fmaf(row1[j], sc[j], bi[j]));
        }
    }
}

__global__ void bf16_gemm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ y,
    int M,
    int N,
    int K,
    int apply_gelu
) {
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int tid = (ty << 4) + tx;
    const int m0  = blockIdx.y << 5;
    const int n0  = blockIdx.x << 6;

    __shared__ float As[32][33];
    __shared__ float Bs[64][33];

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    const int mr = ty << 1;
    const int nr = tx << 2;

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + (u << 8);
            int r = idx >> 5;
            int c = idx & 31;
            int gm = m0 + r;
            int gk = k0 + c;
            As[r][c] = (gm < M && gk < K)
                ? bf16_to_f32(__ldg(x + (size_t)gm * (size_t)K + gk))
                : 0.0f;
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + (u << 8);
            int r = idx >> 5;
            int c = idx & 31;
            int gn = n0 + r;
            int gk = k0 + c;
            Bs[r][c] = (gn < N && gk < K)
                ? bf16_to_f32(__ldg(w + (size_t)gn * (size_t)K + gk))
                : 0.0f;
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
    float row0[4] = { c00, c01, c02, c03 };
    float row1[4] = { c10, c11, c12, c13 };
    if (gm0 < M) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = n0 + nr + j;
            if (gn < N) {
                float v = row0[j] + bi[j];
                if (apply_gelu == 1) v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
                else if (apply_gelu == 2) v = v / (1.0f + __expf(-v));
                y[(size_t)gm0 * (size_t)N + gn] = f32_to_bf16(v);
            }
        }
    }
    if (gm1 < M) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gn = n0 + nr + j;
            if (gn < N) {
                float v = row1[j] + bi[j];
                if (apply_gelu == 1) v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
                else if (apply_gelu == 2) v = v / (1.0f + __expf(-v));
                y[(size_t)gm1 * (size_t)N + gn] = f32_to_bf16(v);
            }
        }
    }
}

// ===========================================================================
// 9. Batched Prefill Kernels (Embed, RoPE, KV-Scatter, Causal GQA, SwiGLU)
// ===========================================================================

__global__ void embed_lookup_batch_bf16(
    const long long* __restrict__ tok_ids,
    const unsigned short* __restrict__ embed_table,
    unsigned short* __restrict__ out,
    int hidden_size
) {
    const int row = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_n = hidden_size >> 3;
    if (idx >= vec_n) return;
    const long long tok = tok_ids[row];
    const uint4* src = reinterpret_cast<const uint4*>(embed_table + (size_t)tok * (size_t)hidden_size);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)row * (size_t)hidden_size);
    dst[idx] = __ldg(src + idx);
}

__global__ void apply_rope_batch_bf16(
    unsigned short* __restrict__ vec,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int start_pos,
    int num_heads,
    int head_dim
) {
    const int head = blockIdx.x;
    const int m    = blockIdx.y;
    const int i    = threadIdx.x;
    const int half = head_dim >> 1;
    if (i >= half) return;

    const int pos = start_pos + m;
    const float c = __ldg(cos_table + (size_t)pos * (size_t)half + i);
    const float s = __ldg(sin_table + (size_t)pos * (size_t)half + i);

    unsigned short* h_ptr = vec + ((size_t)m * (size_t)num_heads + (size_t)head) * (size_t)head_dim;
    const float x1 = bf16_to_f32(h_ptr[i]);
    const float x2 = bf16_to_f32(h_ptr[i + half]);
    h_ptr[i]        = f32_to_bf16(fmaf(x1, c, -x2 * s));
    h_ptr[i + half] = f32_to_bf16(fmaf(x2, c,  x1 * s));
}

__global__ void kv_cache_write_batch_bf16(
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    int start_pos,
    int num_kv_heads,
    int max_cache_len,
    int head_dim
) {
    const int kv_h = blockIdx.x;
    const int m    = blockIdx.y;
    const int d    = threadIdx.x;
    if (d >= head_dim) return;
    const int pos = start_pos + m;
    const size_t src_idx = ((size_t)m * (size_t)num_kv_heads + (size_t)kv_h) * (size_t)head_dim + (size_t)d;
    const size_t dst_idx = ((size_t)kv_h * (size_t)max_cache_len + (size_t)pos) * (size_t)head_dim + (size_t)d;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

__global__ void causal_prefill_gqa_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ out,
    int start_pos,
    int num_heads,
    int num_kv_groups,
    int max_cache_len,
    float inv_sqrt_d
) {
    const int q_head  = blockIdx.x;
    const int m       = blockIdx.y;
    const int kv_head = q_head / num_kv_groups;
    const int tid     = threadIdx.x; // 0..127 (head_dim = 128)
    const int seq_len = start_pos + m + 1;

    const size_t q_off = ((size_t)m * (size_t)num_heads + (size_t)q_head) * 128 + (size_t)tid;
    const float q_val = bf16_to_f32(q[q_off]);
    const unsigned short* k_base = k_cache + (size_t)kv_head * (size_t)max_cache_len * 128;
    const unsigned short* v_base = v_cache + (size_t)kv_head * (size_t)max_cache_len * 128;

    __shared__ float smem_dot[4];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        float kv_k = bf16_to_f32(__ldg(k_base + (size_t)t * 128 + tid));
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float score = (smem_dot[0] + smem_dot[1] + smem_dot[2] + smem_dot[3]) * inv_sqrt_d;
            if (t == 0) {
                max_score = score;
                sum_exp   = 1.0f;
                s_alpha   = 0.0f;
                s_weight  = 1.0f;
            } else {
                float new_max = fmaxf(max_score, score);
                float alpha   = __expf(max_score - new_max);
                float w_t     = __expf(score - new_max);
                sum_exp       = sum_exp * alpha + w_t;
                max_score     = new_max;
                s_alpha       = alpha;
                s_weight      = w_t;
            }
        }
        __syncthreads();

        float kv_v = bf16_to_f32(__ldg(v_base + (size_t)t * 128 + tid));
        acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    out[q_off] = f32_to_bf16(acc_out * smem_dot[0]);
}

__global__ void silu_mul_bf16(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    out[i] = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
}

// ===========================================================================
// 10. Qwen3-ASR Audio Encoder Kernels (im2col Conv2d, LayerNorm, GELU, MHA)
// ===========================================================================

__global__ void im2col_3x3_s2_nhwc_bf16(
    const unsigned short* __restrict__ inp,
    unsigned short* __restrict__ col,
    int H_in,
    int W_in,
    int C_in,
    int H_out,
    int W_out
) {
    const int k_dim = 9 * C_in;
    const int col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_idx >= k_dim) return;
    const int row = blockIdx.y;
    const int hw_out = H_out * W_out;
    const int b  = row / hw_out;
    const int rem = row - b * hw_out;
    const int oh = rem / W_out;
    const int ow = rem - oh * W_out;

    const int kpos = col_idx / C_in;
    const int ci   = col_idx - kpos * C_in;
    const int kh   = kpos / 3;
    const int kw   = kpos - kh * 3;
    const int ih   = (oh << 1) + kh - 1;
    const int iw   = (ow << 1) + kw - 1;

    unsigned short v = 0;
    if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
        size_t src = (((size_t)b * (size_t)H_in + (size_t)ih) * (size_t)W_in + (size_t)iw) * (size_t)C_in + (size_t)ci;
        v = __ldg(inp + src);
    }
    col[(size_t)row * (size_t)k_dim + (size_t)col_idx] = v;
}

__global__ void conv3_pack_valid_bf16(
    const unsigned short* __restrict__ conv3_nhwc,
    unsigned short* __restrict__ out_packed,
    int freq_bins,
    int time_steps,
    int channels
) {
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_dim = channels * freq_bins;
    if (col >= out_dim) return;

    const int chunk = tok / time_steps;
    const int t     = tok - chunk * time_steps;
    const int ch    = col / freq_bins;
    const int f     = col - ch * freq_bins;

    size_t src = (((size_t)chunk * (size_t)freq_bins + (size_t)f) * (size_t)time_steps + (size_t)t) * (size_t)channels + (size_t)ch;
    out_packed[(size_t)tok * (size_t)out_dim + (size_t)col] = __ldg(conv3_nhwc + src);
}

__global__ void add_sinusoidal_pos_mod13_bf16(
    unsigned short* __restrict__ hidden,
    const float* __restrict__ pos_table,
    int N,
    int D,
    int period
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= N || col >= D) return;
    const int p_row = row % period;
    size_t idx = (size_t)row * (size_t)D + (size_t)col;
    float v = bf16_to_f32(hidden[idx]) + __ldg(pos_table + (size_t)p_row * (size_t)D + (size_t)col);
    hidden[idx] = f32_to_bf16(v);
}

__global__ void layernorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    const unsigned short* __restrict__ b,
    unsigned short* __restrict__ y,
    int K,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* x_row = x + (size_t)row * (size_t)K;
    unsigned short*       y_row = y + (size_t)row * (size_t)K;

    float s1 = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        s1 += bf16_to_f32(x_row[k]);
    }
    __shared__ float smem[8];
    float ws = warp_sum(s1);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? smem[tid] : 0.0f;
        t += __shfl_down_sync(0xFFFFFFFFu, t, 4);
        t += __shfl_down_sync(0xFFFFFFFFu, t, 2);
        t += __shfl_down_sync(0xFFFFFFFFu, t, 1);
        if (tid == 0) smem[0] = t / (float)K;
    }
    __syncthreads();
    const float mean = smem[0];

    float s2 = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        float d = bf16_to_f32(x_row[k]) - mean;
        s2 = fmaf(d, d, s2);
    }
    float ws2 = warp_sum(s2);
    if ((tid & 31) == 0) smem[tid >> 5] = ws2;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? smem[tid] : 0.0f;
        t += __shfl_down_sync(0xFFFFFFFFu, t, 4);
        t += __shfl_down_sync(0xFFFFFFFFu, t, 2);
        t += __shfl_down_sync(0xFFFFFFFFu, t, 1);
        if (tid == 0) smem[0] = rsqrtf(t / (float)K + eps);
    }
    __syncthreads();
    const float inv_std = smem[0];

    for (int k = tid; k < K; k += blockDim.x) {
        float norm = (bf16_to_f32(x_row[k]) - mean) * inv_std;
        float val  = fmaf(norm, bf16_to_f32(w[k]), (b != nullptr) ? bf16_to_f32(b[k]) : 0.0f);
        y_row[k] = f32_to_bf16(val);
    }
}

__global__ void gelu_bf16(
    unsigned short* __restrict__ x,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32(x[i]);
    x[i] = f32_to_bf16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

// Windowed bidirectional MHA for Qwen3ASRAudioAttention (head_dim = 64, 2 warps/CTA)
__global__ void windowed_bidir_mha_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ out,
    int seq_len,
    int num_heads,
    int window_size,
    float inv_sqrt_d
) {
    const int head  = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int tid   = threadIdx.x; // 0..63 (head_dim = 64)
    const int d_model = num_heads * 64;

    const int w_start = (q_idx / window_size) * window_size;
    int w_end = w_start + window_size;
    if (w_end > seq_len) w_end = seq_len;

    const size_t q_off = (size_t)q_idx * (size_t)d_model + (size_t)head * 64 + (size_t)tid;
    const float q_val = bf16_to_f32(q[q_off]);

    __shared__ float smem_dot[2];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = w_start; t < w_end; ++t) {
        size_t kv_off = (size_t)t * (size_t)d_model + (size_t)head * 64 + (size_t)tid;
        float kv_k = bf16_to_f32(__ldg(k + kv_off));
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float score = (smem_dot[0] + smem_dot[1]) * inv_sqrt_d;
            if (t == w_start) {
                max_score = score;
                sum_exp   = 1.0f;
                s_alpha   = 0.0f;
                s_weight  = 1.0f;
            } else {
                float new_max = fmaxf(max_score, score);
                float alpha   = __expf(max_score - new_max);
                float w_t     = __expf(score - new_max);
                sum_exp       = sum_exp * alpha + w_t;
                max_score     = new_max;
                s_alpha       = alpha;
                s_weight      = w_t;
            }
        }
        __syncthreads();

        float kv_v = bf16_to_f32(__ldg(v + kv_off));
        acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    out[q_off] = f32_to_bf16(acc_out * smem_dot[0]);
}

__global__ void scatter_audio_embeds_bf16(
    const unsigned short* __restrict__ audio_embeds,
    unsigned short* __restrict__ lm_embeds,
    int audio_start_pos,
    int num_audio_tokens,
    int hidden_size
) {
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_audio_tokens || col >= hidden_size) return;
    size_t src = (size_t)tok * (size_t)hidden_size + (size_t)col;
    size_t dst = (size_t)(audio_start_pos + tok) * (size_t)hidden_size + (size_t)col;
    lm_embeds[dst] = audio_embeds[src];
}

// ===========================================================================
// 11. Cohere Transcribe 2.0 FastConformer & Cross-Attention Kernels
// ===========================================================================

__global__ void depthwise_conv2d_3x3_s2_nhwc_bf16(
    const unsigned short* __restrict__ inp,
    const unsigned short* __restrict__ weight,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ out,
    int H_in,
    int W_in,
    int C,
    int H_out,
    int W_out
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int hw = blockIdx.y;
    const int oh = hw / W_out;
    const int ow = hw - oh * W_out;

    float acc = (bias != nullptr) ? bf16_to_f32(__ldg(bias + c)) : 0.0f;
    const unsigned short* w_c = weight + (size_t)c * 9;
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = (oh << 1) + kh - 1;
        if (ih < 0 || ih >= H_in) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = (ow << 1) + kw - 1;
            if (iw < 0 || iw >= W_in) continue;
            float xv = bf16_to_f32(__ldg(inp + ((size_t)ih * (size_t)W_in + (size_t)iw) * (size_t)C + (size_t)c));
            float wv = bf16_to_f32(__ldg(w_c + kh * 3 + kw));
            acc = fmaf(xv, wv, acc);
        }
    }
    out[(size_t)hw * (size_t)C + (size_t)c] = f32_to_bf16(acc);
}

__global__ void nhwc_to_tc_f_bf16(
    const unsigned short* __restrict__ inp,
    unsigned short* __restrict__ out,
    int F,
    int C
) {
    const int t = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int cf = C * F;
    if (col >= cf) return;
    const int c = col / F;
    const int f = col - c * F;
    out[(size_t)t * (size_t)cf + (size_t)col] = __ldg(inp + ((size_t)t * (size_t)F + (size_t)f) * (size_t)C + (size_t)c);
}

__global__ void glu_channel_bf16(
    const unsigned short* __restrict__ inp,
    unsigned short* __restrict__ out,
    int C
) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const unsigned short* row = inp + (size_t)t * (size_t)(C << 1);
    float a = bf16_to_f32(__ldg(row + c));
    float b = bf16_to_f32(__ldg(row + C + c));
    out[(size_t)t * (size_t)C + (size_t)c] = f32_to_bf16(a / (1.0f + __expf(-b)));
}

__global__ void depthwise_conv1d_k9_silu_bf16(
    const unsigned short* __restrict__ inp,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    unsigned short* __restrict__ out,
    int T,
    int C
) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || t >= T) return;

    float acc = __ldg(bias + c);
    const float* w_c = weight + (size_t)c * 9;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < T) {
            float xv = bf16_to_f32(__ldg(inp + (size_t)ti * (size_t)C + (size_t)c));
            acc = fmaf(xv, __ldg(w_c + k), acc);
        }
    }
    out[(size_t)t * (size_t)C + (size_t)c] = f32_to_bf16(acc / (1.0f + __expf(-acc)));
}

__global__ void bidir_mha_general_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ out,
    int seq_len,
    int num_heads,
    int head_dim,
    float inv_sqrt_d
) {
    const int head  = blockIdx.x;
    const int q_idx = blockIdx.y;
    const int tid   = threadIdx.x; // 0..255 (supports head_dim <= 256, e.g. 96 or 160)
    const int d_model = num_heads * head_dim;
    const bool active = (tid < head_dim);

    const size_t q_off = (size_t)q_idx * (size_t)d_model + (size_t)head * (size_t)head_dim + (size_t)tid;
    const float q_val = active ? bf16_to_f32(q[q_off]) : 0.0f;

    __shared__ float smem_dot[8];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        size_t kv_off = (size_t)t * (size_t)d_model + (size_t)head * (size_t)head_dim + (size_t)tid;
        float kv_k = active ? bf16_to_f32(__ldg(k + kv_off)) : 0.0f;
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float dot = smem_dot[0] + smem_dot[1] + smem_dot[2] + smem_dot[3]
                      + smem_dot[4] + smem_dot[5] + smem_dot[6] + smem_dot[7];
            float score = dot * inv_sqrt_d;
            if (t == 0) {
                max_score = score;
                sum_exp   = 1.0f;
                s_alpha   = 0.0f;
                s_weight  = 1.0f;
            } else {
                float new_max = fmaxf(max_score, score);
                float alpha   = __expf(max_score - new_max);
                float w_t     = __expf(score - new_max);
                sum_exp       = sum_exp * alpha + w_t;
                max_score     = new_max;
                s_alpha       = alpha;
                s_weight      = w_t;
            }
        }
        __syncthreads();

        if (active) {
            float kv_v = bf16_to_f32(__ldg(v + kv_off));
            acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
        }
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    if (active) out[q_off] = f32_to_bf16(acc_out * smem_dot[0]);
}

__global__ void cross_attn_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cross,
    const unsigned short* __restrict__ v_cross,
    unsigned short* __restrict__ out,
    const long long* __restrict__ enc_len_ptr,
    int num_heads,
    int max_enc_len,
    float inv_sqrt_d
) {
    const int head    = blockIdx.x;
    const int m       = blockIdx.y;
    const int tid     = threadIdx.x; // 0..127 (head_dim = 128)
    const int enc_len = (int)enc_len_ptr[0];

    const size_t q_off = ((size_t)m * (size_t)num_heads + (size_t)head) * 128 + (size_t)tid;
    const float q_val = bf16_to_f32(q[q_off]);
    const unsigned short* k_base = k_cross + (size_t)head * (size_t)max_enc_len * 128;
    const unsigned short* v_base = v_cross + (size_t)head * (size_t)max_enc_len * 128;

    __shared__ float smem_dot[4];
    __shared__ float s_alpha;
    __shared__ float s_weight;

    float max_score = -3.4028234e38f;
    float sum_exp   = 0.0f;
    float acc_out   = 0.0f;

    for (int t = 0; t < enc_len; ++t) {
        float kv_k = bf16_to_f32(__ldg(k_base + (size_t)t * 128 + tid));
        float wsum = warp_sum(q_val * kv_k);
        if ((tid & 31) == 0) smem_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float score = (smem_dot[0] + smem_dot[1] + smem_dot[2] + smem_dot[3]) * inv_sqrt_d;
            if (t == 0) {
                max_score = score;
                sum_exp   = 1.0f;
                s_alpha   = 0.0f;
                s_weight  = 1.0f;
            } else {
                float new_max = fmaxf(max_score, score);
                float alpha   = __expf(max_score - new_max);
                float w_t     = __expf(score - new_max);
                sum_exp       = sum_exp * alpha + w_t;
                max_score     = new_max;
                s_alpha       = alpha;
                s_weight      = w_t;
            }
        }
        __syncthreads();

        float kv_v = bf16_to_f32(__ldg(v_base + (size_t)t * 128 + tid));
        acc_out = fmaf(acc_out, s_alpha, s_weight * kv_v);
    }

    if (tid == 0) smem_dot[0] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    __syncthreads();
    out[q_off] = f32_to_bf16(acc_out * smem_dot[0]);
}

__global__ void residual_add_scaled_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ delta,
    unsigned short* __restrict__ y,
    int n,
    float scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = f32_to_bf16(fmaf(scale, bf16_to_f32(delta[i]), bf16_to_f32(x[i])));
}

} // extern "C"
"#;

// ---------------------------------------------------------------------------
// CPU Quantizers: W8A16 Per-Channel + W4A16 Group-128 (RTN & MSE-Optimal)

/// Host-side symmetric per-channel INT8 weight matrix (`[out_features, in_features]`).
#[derive(Debug, Clone)]
pub struct PackedW8Linear {
    pub out_features: usize,
    pub in_features: usize,
    pub weights: Vec<i8>,
    pub scales: Vec<f32>,
}

/// Host-side symmetric group-128 INT4 packed weight matrix (`[out_features, in_features / 2]`).
#[derive(Debug, Clone)]
pub struct PackedW4Linear {
    pub out_features: usize,
    pub in_features: usize,
    pub packed_weights: Vec<u8>,
    pub scales: Vec<f32>,
}

/// Pack a row-major `[out_features, in_features]` BF16 byte buffer into symmetric per-channel INT8.
/// Automatically parallelizes across CPU threads via `std::thread::scope` for large matrices.
pub fn pack_bf16_to_w8a16(
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<PackedW8Linear, String> {
    // Reserve 2 CPU cores for real-time WASAPI audio + DeepFilterNet3 during model loading.
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(1))
        .unwrap_or(1);
    let total_elems = out_features.saturating_mul(in_features);
    if n_threads <= 1 || out_features < 64 || total_elems < 524_288 {
        return pack_bf16_to_w8a16_serial(bf16_bytes, out_features, in_features);
    }
    let expected = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "W8A16 dimensions overflow".to_string())?;
    if bf16_bytes.len() != expected {
        return Err(format!(
            "BF16 byte length {} != expected {expected} for [{out_features}, {in_features}]",
            bf16_bytes.len()
        ));
    }

    let mut weights = vec![0i8; out_features * in_features];
    let mut scales = vec![0f32; out_features];
    let workers = n_threads.min(out_features);
    let rows_per_chunk = (out_features + workers - 1) / workers;
    let w_chunk_len = rows_per_chunk * in_features;

    std::thread::scope(|s| {
        for (chunk_idx, (w_chunk, sc_chunk)) in weights
            .chunks_mut(w_chunk_len)
            .zip(scales.chunks_mut(rows_per_chunk))
            .enumerate()
        {
            let row_start = chunk_idx * rows_per_chunk;
            let row_count = sc_chunk.len();
            let src_start = row_start * in_features * 2;
            let src_slice = &bf16_bytes[src_start..src_start + row_count * in_features * 2];
            s.spawn(move || {
                pack_w8_rows(src_slice, w_chunk, sc_chunk, row_count, in_features);
            });
        }
    });

    Ok(PackedW8Linear {
        out_features,
        in_features,
        weights,
        scales,
    })
}

/// Single-threaded W8A16 packer (used inside multi-matrix batch parallelization to avoid oversubscription).
pub fn pack_bf16_to_w8a16_serial(
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<PackedW8Linear, String> {
    let expected = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "W8A16 dimensions overflow".to_string())?;
    if bf16_bytes.len() != expected {
        return Err(format!(
            "BF16 byte length {} != expected {expected} for [{out_features}, {in_features}]",
            bf16_bytes.len()
        ));
    }
    let mut weights = vec![0i8; out_features * in_features];
    let mut scales = vec![0f32; out_features];
    pack_w8_rows(bf16_bytes, &mut weights, &mut scales, out_features, in_features);
    Ok(PackedW8Linear {
        out_features,
        in_features,
        weights,
        scales,
    })
}

fn pack_w8_rows(
    bf16_bytes: &[u8],
    weights: &mut [i8],
    scales: &mut [f32],
    row_count: usize,
    in_features: usize,
) {
    let mut row_buf = vec![0f32; in_features];
    for r in 0..row_count {
        let base = r * in_features * 2;
        let mut max_abs = 0.0f32;
        for c in 0..in_features {
            let bits = u16::from_le_bytes([bf16_bytes[base + c * 2], bf16_bytes[base + c * 2 + 1]]);
            let v = bf16_to_f32(bits);
            row_buf[c] = v;
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = max_abs.max(1e-8) / 127.0;
        let inv_scale = 1.0 / scale;
        scales[r] = scale;
        let out_row = &mut weights[r * in_features..(r + 1) * in_features];
        for c in 0..in_features {
            out_row[c] = (row_buf[c] * inv_scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// CPU reference dequantizer for [`PackedW8Linear`].
pub fn dequantize_w8a16_cpu(w: &PackedW8Linear) -> Vec<f32> {
    let mut out = vec![0f32; w.out_features * w.in_features];
    for r in 0..w.out_features {
        let sc = w.scales[r];
        let src = &w.weights[r * w.in_features..(r + 1) * w.in_features];
        let dst = &mut out[r * w.in_features..(r + 1) * w.in_features];
        for c in 0..w.in_features {
            dst[c] = (src[c] as f32) * sc;
        }
    }
    out
}

/// Pack a row-major `[out_features, in_features]` BF16 weight slice into W4A16 group-128 format.
///
/// When `mse_clip == true`, performs per-group MSE-optimal clipping search across shrink ratios
/// `[0.72..=1.00]` (zero-degradation `lm_head` recipe from A/B benchmarks).
/// Automatically parallelizes across CPU threads via `std::thread::scope` for large matrices.
pub fn pack_bf16_to_w4a16_g128(
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    mse_clip: bool,
) -> Result<PackedW4Linear, String> {
    // Reserve 2 CPU cores for real-time WASAPI audio + DeepFilterNet3 during model loading.
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(1))
        .unwrap_or(1);
    let total_elems = out_features.saturating_mul(in_features);
    let min_par_elems = if mse_clip { 65_536 } else { 524_288 };
    if n_threads <= 1 || out_features < 32 || total_elems < min_par_elems {
        return pack_bf16_to_w4a16_g128_serial(bf16_bytes, out_features, in_features, mse_clip);
    }
    if in_features == 0 || in_features % 128 != 0 {
        return Err(format!(
            "W4A16 group-128 requires in_features % 128 == 0, got {in_features}"
        ));
    }
    let expected = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "W4A16 dimensions overflow".to_string())?;
    if bf16_bytes.len() != expected {
        return Err(format!(
            "BF16 byte length {} != expected {expected} for [{out_features}, {in_features}]",
            bf16_bytes.len()
        ));
    }

    let n_groups = in_features / 128;
    let pack_stride = in_features / 2;
    let mut packed = vec![0u8; out_features * pack_stride];
    let mut scales = vec![0f32; out_features * n_groups];
    let workers = n_threads.min(out_features);
    let rows_per_chunk = (out_features + workers - 1) / workers;

    std::thread::scope(|s| {
        for (chunk_idx, (p_chunk, sc_chunk)) in packed
            .chunks_mut(rows_per_chunk * pack_stride)
            .zip(scales.chunks_mut(rows_per_chunk * n_groups))
            .enumerate()
        {
            let row_start = chunk_idx * rows_per_chunk;
            let row_count = sc_chunk.len() / n_groups;
            let src_start = row_start * in_features * 2;
            let src_slice = &bf16_bytes[src_start..src_start + row_count * in_features * 2];
            s.spawn(move || {
                pack_w4_rows(
                    src_slice,
                    p_chunk,
                    sc_chunk,
                    row_count,
                    in_features,
                    mse_clip,
                );
            });
        }
    });

    Ok(PackedW4Linear {
        out_features,
        in_features,
        packed_weights: packed,
        scales,
    })
}

/// Single-threaded W4A16 group-128 packer (used inside multi-matrix batch parallelization).
pub fn pack_bf16_to_w4a16_g128_serial(
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    mse_clip: bool,
) -> Result<PackedW4Linear, String> {
    if in_features == 0 || in_features % 128 != 0 {
        return Err(format!(
            "W4A16 group-128 requires in_features % 128 == 0, got {in_features}"
        ));
    }
    let expected = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "W4A16 dimensions overflow".to_string())?;
    if bf16_bytes.len() != expected {
        return Err(format!(
            "BF16 byte length {} != expected {expected} for [{out_features}, {in_features}]",
            bf16_bytes.len()
        ));
    }

    let n_groups = in_features / 128;
    let mut packed = vec![0u8; out_features * (in_features / 2)];
    let mut scales = vec![0f32; out_features * n_groups];
    pack_w4_rows(
        bf16_bytes,
        &mut packed,
        &mut scales,
        out_features,
        in_features,
        mse_clip,
    );

    Ok(PackedW4Linear {
        out_features,
        in_features,
        packed_weights: packed,
        scales,
    })
}

fn pack_w4_rows(
    bf16_bytes: &[u8],
    packed: &mut [u8],
    scales: &mut [f32],
    row_count: usize,
    in_features: usize,
    mse_clip: bool,
) {
    const MSE_ALPHAS: [f32; 8] = [1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72];
    let n_groups = in_features / 128;
    let mut g_vals = [0f32; 128];

    for row in 0..row_count {
        let row_byte_off = row * in_features * 2;
        let out_pack_off = row * (in_features / 2);
        let out_scale_off = row * n_groups;

        for g in 0..n_groups {
            let g_byte_off = row_byte_off + g * 128 * 2;
            let mut max_abs = 0.0f32;
            for i in 0..128 {
                let bits = u16::from_le_bytes([
                    bf16_bytes[g_byte_off + i * 2],
                    bf16_bytes[g_byte_off + i * 2 + 1],
                ]);
                let v = bf16_to_f32(bits);
                g_vals[i] = v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }

            let best_scale = if max_abs <= 1e-12 {
                1.0f32
            } else if !mse_clip {
                max_abs / 7.0
            } else {
                let mut best_sc = max_abs / 7.0;
                let mut best_err = f32::INFINITY;
                for &alpha in &MSE_ALPHAS {
                    let sc = (max_abs * alpha).max(1e-8) / 7.0;
                    let inv = 1.0 / sc;
                    let mut mse = 0.0f32;
                    for &v in &g_vals {
                        let q = (v * inv).round().clamp(-7.0, 7.0);
                        let diff = v - q * sc;
                        mse += diff * diff;
                    }
                    if mse < best_err {
                        best_err = mse;
                        best_sc = sc;
                    }
                }
                best_sc
            };

            let inv_scale = if max_abs <= 1e-12 { 0.0 } else { 1.0 / best_scale };
            scales[out_scale_off + g] = best_scale;

            let g_pack_off = out_pack_off + g * 64;
            for pair in 0..64 {
                let q0 = (g_vals[pair * 2] * inv_scale).round().clamp(-7.0, 7.0) as i32;
                let q1 = (g_vals[pair * 2 + 1] * inv_scale).round().clamp(-7.0, 7.0) as i32;
                let u0 = (q0 + 8) as u8;
                let u1 = (q1 + 8) as u8;
                packed[g_pack_off + pair] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
            }
        }
    }
}

/// Host-packed linear matrix produced by [`pack_bf16_batch_parallel`].
#[derive(Debug, Clone)]
pub enum PackedQuantLinear {
    W8(PackedW8Linear),
    W4(PackedW4Linear),
}

/// Specification for one matrix in a parallel CPU packing wave.
#[derive(Debug, Clone, Copy)]
pub struct QuantPackJob<'a> {
    pub bf16_bytes: &'a [u8],
    pub out_features: usize,
    pub in_features: usize,
    pub use_w4_mse: bool,
}

/// Pack a batch of BF16 linear weights across all CPU cores using `std::thread::scope` with
/// lock-free atomic work-stealing (bit-exact vs serial packing, zero thread oversubscription).
pub fn pack_bf16_batch_parallel(
    jobs: &[QuantPackJob<'_>],
) -> Result<Vec<PackedQuantLinear>, String> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(1))
        .unwrap_or(1)
        .min(jobs.len());
    if n_threads <= 1 {
        let mut out = Vec::with_capacity(jobs.len());
        for job in jobs {
            let p = if job.use_w4_mse {
                PackedQuantLinear::W4(pack_bf16_to_w4a16_g128_serial(
                    job.bf16_bytes,
                    job.out_features,
                    job.in_features,
                    true,
                )?)
            } else {
                PackedQuantLinear::W8(pack_bf16_to_w8a16_serial(
                    job.bf16_bytes,
                    job.out_features,
                    job.in_features,
                )?)
            };
            out.push(p);
        }
        return Ok(out);
    }

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<Result<PackedQuantLinear, String>>>> =
        (0..jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| loop {
                let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                let job = jobs[idx];
                let res = if job.use_w4_mse {
                    pack_bf16_to_w4a16_g128_serial(
                        job.bf16_bytes,
                        job.out_features,
                        job.in_features,
                        true,
                    )
                    .map(PackedQuantLinear::W4)
                } else {
                    pack_bf16_to_w8a16_serial(job.bf16_bytes, job.out_features, job.in_features)
                        .map(PackedQuantLinear::W8)
                };
                *results[idx].lock().unwrap() = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(jobs.len());
    for slot in results {
        let res = slot
            .into_inner()
            .unwrap()
            .ok_or_else(|| "missing parallel pack result".to_string())??;
        out.push(res);
    }
    Ok(out)
}

/// CPU reference dequantizer for [`PackedW4Linear`].
pub fn dequantize_w4a16_g128_cpu(w: &PackedW4Linear) -> Vec<f32> {
    let n_groups = w.in_features / 128;
    let mut out = vec![0f32; w.out_features * w.in_features];
    for row in 0..w.out_features {
        let pack_row = &w.packed_weights[row * (w.in_features / 2)..(row + 1) * (w.in_features / 2)];
        let scale_row = &w.scales[row * n_groups..(row + 1) * n_groups];
        let out_row = &mut out[row * w.in_features..(row + 1) * w.in_features];
        for g in 0..n_groups {
            let sc = scale_row[g];
            for pair in 0..64 {
                let b = pack_row[g * 64 + pair];
                let q0 = (b & 0x0F) as i32 - 8;
                let q1 = (b >> 4) as i32 - 8;
                out_row[g * 128 + pair * 2] = (q0 as f32) * sc;
                out_row[g * 128 + pair * 2 + 1] = (q1 as f32) * sc;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// GPU-Resident Quantized Linear Layers & Compiled Kernel Dispatch

/// GPU-resident symmetric per-channel INT8 linear projection.
pub struct W8LinearGpu {
    pub weight: DeviceBuffer,
    pub scale: DeviceBuffer,
    pub bias: Option<DeviceBuffer>,
    pub out_features: usize,
    pub in_features: usize,
}

impl W8LinearGpu {
    pub fn upload(
        device: &CudaDevice,
        packed: &PackedW8Linear,
        bias_bf16: Option<&[u8]>,
    ) -> Result<Self, CudaError> {
        let w_bytes = unsafe {
            std::slice::from_raw_parts(packed.weights.as_ptr() as *const u8, packed.weights.len())
        };
        let weight = device.upload_bytes(w_bytes)?;
        let scale = device.upload_bytes(f32_slice_as_bytes(&packed.scales))?;
        let bias = match bias_bf16 {
            Some(b) => Some(device.upload_bytes(b)?),
            None => None,
        };
        Ok(Self {
            weight,
            scale,
            bias,
            out_features: packed.out_features,
            in_features: packed.in_features,
        })
    }
}

/// GPU-resident symmetric group-128 INT4 linear projection.
pub struct W4LinearGpu {
    pub weight: DeviceBuffer,
    pub scale: DeviceBuffer,
    pub bias: Option<DeviceBuffer>,
    pub out_features: usize,
    pub in_features: usize,
}

impl W4LinearGpu {
    pub fn upload(
        device: &CudaDevice,
        packed: &PackedW4Linear,
        bias_bf16: Option<&[u8]>,
    ) -> Result<Self, CudaError> {
        let weight = device.upload_bytes(&packed.packed_weights)?;
        let scale = device.upload_bytes(f32_slice_as_bytes(&packed.scales))?;
        let bias = match bias_bf16 {
            Some(b) => Some(device.upload_bytes(b)?),
            None => None,
        };
        Ok(Self {
            weight,
            scale,
            bias,
            out_features: packed.out_features,
            in_features: packed.in_features,
        })
    }
}

/// Polymorphic GPU-resident quantized linear layer (supports hybrid W8A16 + W4A16 per projection).
pub enum QuantLinearGpu {
    W8(W8LinearGpu),
    W4(W4LinearGpu),
}

impl QuantLinearGpu {
    pub fn out_features(&self) -> usize {
        match self {
            Self::W8(l) => l.out_features,
            Self::W4(l) => l.out_features,
        }
    }

    pub fn in_features(&self) -> usize {
        match self {
            Self::W8(l) => l.in_features,
            Self::W4(l) => l.in_features,
        }
    }

    pub fn weight_ptr(&self) -> u64 {
        match self {
            Self::W8(l) => l.weight.device_ptr(),
            Self::W4(l) => l.weight.device_ptr(),
        }
    }

    pub fn scale_ptr(&self) -> u64 {
        match self {
            Self::W8(l) => l.scale.device_ptr(),
            Self::W4(l) => l.scale.device_ptr(),
        }
    }

    pub fn bias_ptr(&self) -> u64 {
        match self {
            Self::W8(l) => l.bias.as_ref().map_or(0, DeviceBuffer::device_ptr),
            Self::W4(l) => l.bias.as_ref().map_or(0, DeviceBuffer::device_ptr),
        }
    }

    pub fn is_w4(&self) -> bool {
        matches!(self, Self::W4(_))
    }
}

/// GPU-resident lossless BF16 linear/conv projection (`[out_features, in_features]`).
pub struct Bf16LinearGpu {
    pub weight: DeviceBuffer,
    pub bias: Option<DeviceBuffer>,
    pub out_features: usize,
    pub in_features: usize,
}

impl Bf16LinearGpu {
    pub fn upload(
        device: &CudaDevice,
        weight_bf16: &[u8],
        bias_bf16: Option<&[u8]>,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, CudaError> {
        let weight = device.upload_bytes(weight_bf16)?;
        let bias = match bias_bf16 {
            Some(b) => Some(device.upload_bytes(b)?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            out_features,
            in_features,
        })
    }

    pub fn bias_ptr(&self) -> u64 {
        self.bias.as_ref().map_or(0, DeviceBuffer::device_ptr)
    }
}

/// Transpose PyTorch `[C_out, C_in, 3, 3]` BF16 Conv2d weights into `[C_out, 3 * 3 * C_in]`
/// (matching `im2col_3x3_s2_nhwc_bf16`'s `(kh, kw, ci)` column layout) once on CPU at load time.
pub fn transpose_conv2d_3x3_oihw_to_ohwi_bf16(
    oihw_bytes: &[u8],
    c_out: usize,
    c_in: usize,
) -> Result<Vec<u8>, String> {
    let expected = c_out * c_in * 9 * 2;
    if oihw_bytes.len() != expected {
        return Err(format!(
            "conv2d weight bytes {} != expected {expected} for [{c_out}, {c_in}, 3, 3]",
            oihw_bytes.len()
        ));
    }
    let k_dim = 9 * c_in;
    let mut out = vec![0u8; expected];
    for co in 0..c_out {
        for kh in 0..3 {
            for kw in 0..3 {
                let kpos = kh * 3 + kw;
                for ci in 0..c_in {
                    let src_elem = ((co * c_in + ci) * 3 + kh) * 3 + kw;
                    let dst_elem = co * k_dim + kpos * c_in + ci;
                    out[dst_elem * 2] = oihw_bytes[src_elem * 2];
                    out[dst_elem * 2 + 1] = oihw_bytes[src_elem * 2 + 1];
                }
            }
        }
    }
    Ok(out)
}

/// Compiled handle to all shared CUDA kernels in [`VOICE_AI_CUDA_KERNELS_SRC`].
pub struct CoreKernels {
    _module: CudaModule,
    pub arch_target: String,
    pub is_cubin: bool,
    pub fn_embed_lookup: CudaFunction,
    pub fn_embed_lookup_batch: CudaFunction,
    pub fn_w8_gemv_m1: CudaFunction,
    pub fn_w4_gemv_m1: CudaFunction,
    pub fn_w8_gemm: CudaFunction,
    pub fn_bf16_gemm: CudaFunction,
    pub fn_w8_swiglu_m1: CudaFunction,
    pub fn_w4_swiglu_m1: CudaFunction,
    pub fn_silu_mul: CudaFunction,
    pub fn_rmsnorm_k128: CudaFunction,
    pub fn_rmsnorm_k2048: CudaFunction,
    pub fn_rmsnorm: CudaFunction,
    pub fn_apply_rope: CudaFunction,
    pub fn_apply_rope_batch: CudaFunction,
    pub fn_kv_write: CudaFunction,
    pub fn_kv_write_batch: CudaFunction,
    pub fn_gqa_decode: CudaFunction,
    pub fn_causal_prefill_gqa: CudaFunction,
    pub fn_residual_add: CudaFunction,
    pub fn_w4_lmhead_s1: CudaFunction,
    pub fn_w8_lmhead_s1: CudaFunction,
    pub fn_argmax_s2: CudaFunction,
    pub fn_decode_advance: CudaFunction,
    pub fn_im2col_3x3_s2: CudaFunction,
    pub fn_conv3_pack_valid: CudaFunction,
    pub fn_add_sin_pos: CudaFunction,
    pub fn_layernorm: CudaFunction,
    pub fn_gelu: CudaFunction,
    pub fn_windowed_bidir_mha: CudaFunction,
    pub fn_scatter_audio: CudaFunction,
    pub fn_dw_conv2d_3x3_s2: CudaFunction,
    pub fn_nhwc_to_tc_f: CudaFunction,
    pub fn_glu_channel: CudaFunction,
    pub fn_dw_conv1d_k9_silu: CudaFunction,
    pub fn_bidir_mha_general: CudaFunction,
    pub fn_cross_attn: CudaFunction,
    pub fn_residual_add_scaled: CudaFunction,
}

impl CoreKernels {
    fn from_module(
        module: CudaModule,
        arch_target: String,
        is_cubin: bool,
    ) -> Result<Self, CudaError> {
        Ok(Self {
            fn_embed_lookup: module.get_function("embed_lookup_bf16")?,
            fn_embed_lookup_batch: module.get_function("embed_lookup_batch_bf16")?,
            fn_w8_gemv_m1: module.get_function("w8a16_gemv_m1_bf16")?,
            fn_w4_gemv_m1: module.get_function("w4a16_gemv_m1_bf16")?,
            fn_w8_gemm: module.get_function("w8a16_gemm_bf16")?,
            fn_bf16_gemm: module.get_function("bf16_gemm_bf16")?,
            fn_w8_swiglu_m1: module.get_function("w8a16_swiglu_m1_bf16")?,
            fn_w4_swiglu_m1: module.get_function("w4a16_swiglu_m1_bf16")?,
            fn_silu_mul: module.get_function("silu_mul_bf16")?,
            fn_rmsnorm_k128: module.get_function("rmsnorm_k128_bf16")?,
            fn_rmsnorm_k2048: module.get_function("rmsnorm_k2048_bf16")?,
            fn_rmsnorm: module.get_function("rmsnorm_bf16")?,
            fn_apply_rope: module.get_function("apply_rope_bf16")?,
            fn_apply_rope_batch: module.get_function("apply_rope_batch_bf16")?,
            fn_kv_write: module.get_function("kv_cache_write_bf16")?,
            fn_kv_write_batch: module.get_function("kv_cache_write_batch_bf16")?,
            fn_gqa_decode: module.get_function("gqa_decode_attn_bf16")?,
            fn_causal_prefill_gqa: module.get_function("causal_prefill_gqa_bf16")?,
            fn_residual_add: module.get_function("residual_add_bf16")?,
            fn_w4_lmhead_s1: module.get_function("w4a16_lmhead_argmax_s1")?,
            fn_w8_lmhead_s1: module.get_function("w8a16_lmhead_argmax_s1")?,
            fn_argmax_s2: module.get_function("argmax_reduce_s2")?,
            fn_decode_advance: module.get_function("decode_advance_i64")?,
            fn_im2col_3x3_s2: module.get_function("im2col_3x3_s2_nhwc_bf16")?,
            fn_conv3_pack_valid: module.get_function("conv3_pack_valid_bf16")?,
            fn_add_sin_pos: module.get_function("add_sinusoidal_pos_mod13_bf16")?,
            fn_layernorm: module.get_function("layernorm_bf16")?,
            fn_gelu: module.get_function("gelu_bf16")?,
            fn_windowed_bidir_mha: module.get_function("windowed_bidir_mha_bf16")?,
            fn_scatter_audio: module.get_function("scatter_audio_embeds_bf16")?,
            fn_dw_conv2d_3x3_s2: module.get_function("depthwise_conv2d_3x3_s2_nhwc_bf16")?,
            fn_nhwc_to_tc_f: module.get_function("nhwc_to_tc_f_bf16")?,
            fn_glu_channel: module.get_function("glu_channel_bf16")?,
            fn_dw_conv1d_k9_silu: module.get_function("depthwise_conv1d_k9_silu_bf16")?,
            fn_bidir_mha_general: module.get_function("bidir_mha_general_bf16")?,
            fn_cross_attn: module.get_function("cross_attn_bf16")?,
            fn_residual_add_scaled: module.get_function("residual_add_scaled_bf16")?,
            arch_target,
            is_cubin,
            _module: module,
        })
    }

    /// Load the pre-compiled embedded portable `compute_75` PTX directly via `nvcuda.dll`
    /// with ZERO NVRTC DLL dependency at runtime.
    pub fn load_embedded_ptx(device: &Arc<CudaDevice>) -> Result<Self, CudaError> {
        let module = CudaModule::load_ptx(device, VOICE_AI_PTX_COMPUTE75)?;
        Self::from_module(module, "compute_75".to_string(), false)
    }

    /// Preferred runtime loader: loads embedded portable `compute_75` PTX directly via
    /// `nvcuda.dll` first, falling back to NVRTC compilation ONLY when `VOICE_FORCE_NVRTC=1`.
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
        let compiler = NvrtcCompiler::load(dll)?;
        Self::compile_and_load(device, &compiler)
    }

    /// Compile [`VOICE_AI_CUDA_KERNELS_SRC`] via NVRTC for the active NVIDIA GPU and load all kernels.
    pub fn compile_and_load(device: &CudaDevice, nvrtc: &NvrtcCompiler) -> Result<Self, CudaError> {
        let props = device.properties();
        let compiled = nvrtc.compile_for_arch(
            VOICE_AI_CUDA_KERNELS_SRC,
            "voice_ai_kernels.cu",
            props.compute_major,
            props.compute_minor,
            &["--use_fast_math"],
        )?;
        let module = device.load_module(&compiled.bytes)?;
        Self::from_module(module, compiled.arch_target, compiled.is_cubin)
    }

    pub fn launch_embed_lookup(
        &self,
        tok_ptr: u64,
        embed_ptr: u64,
        out_ptr: u64,
        hidden_size: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_tok = tok_ptr;
        let mut p_emb = embed_ptr;
        let mut p_out = out_ptr;
        let mut p_h = hidden_size;
        let mut args: [*mut c_void; 4] = [
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_emb as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig::linear((hidden_size as u32) / 8, 256);
        unsafe { self.fn_embed_lookup.launch(cfg, stream, &mut args) }
    }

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
        let mut p_m = m;
        let mut p_k = k;
        let mut p_e = eps;

        if k == 128 {
            let mut args: [*mut c_void; 5] = [
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_w as *mut u64 as *mut c_void,
                &mut p_y as *mut u64 as *mut c_void,
                &mut p_m as *mut i32 as *mut c_void,
                &mut p_e as *mut f32 as *mut c_void,
            ];
            let cfg = LaunchConfig {
                grid: Dim3::d1(Dim3::ceil_div(m as u32, 4)),
                block: Dim3::d1(128),
                shared_mem_bytes: 0,
            };
            unsafe { self.fn_rmsnorm_k128.launch(cfg, stream, &mut args) }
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

    pub fn launch_gemv_m1(
        &self,
        x: u64,
        linear: &QuantLinearGpu,
        y: u64,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_w = linear.weight_ptr();
        let mut p_s = linear.scale_ptr();
        let mut p_b = linear.bias_ptr();
        let mut p_y = y;
        let mut p_n = linear.out_features() as i32;
        let mut p_k = linear.in_features() as i32;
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
        let func = if linear.is_w4() {
            &self.fn_w4_gemv_m1
        } else {
            &self.fn_w8_gemv_m1
        };
        unsafe { func.launch(cfg, stream, &mut args) }
    }

    pub fn launch_swiglu_m1(
        &self,
        x: u64,
        gate: &QuantLinearGpu,
        up: &QuantLinearGpu,
        y: u64,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if gate.is_w4() != up.is_w4() {
            return Err(CudaError::InvalidArgument(
                "fused SwiGLU requires gate_proj and up_proj to share quantization precision".into(),
            ));
        }
        let mut p_x = x;
        let mut p_wg = gate.weight_ptr();
        let mut p_sg = gate.scale_ptr();
        let mut p_wu = up.weight_ptr();
        let mut p_su = up.scale_ptr();
        let mut p_y = y;
        let mut p_n = gate.out_features() as i32;
        let mut p_k = gate.in_features() as i32;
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
        let cfg = LaunchConfig {
            grid: Dim3::d1(Dim3::ceil_div(gate.out_features() as u32, 4)),
            block: Dim3::d1(128),
            shared_mem_bytes: 0,
        };
        let func = if gate.is_w4() {
            &self.fn_w4_swiglu_m1
        } else {
            &self.fn_w8_swiglu_m1
        };
        unsafe { func.launch(cfg, stream, &mut args) }
    }

    pub fn launch_rope_inplace(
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
        let mut p_cos = cos_ptr;
        let mut p_sin = sin_ptr;
        let mut p_pos = pos_ptr;
        let mut p_hd = head_dim;
        let mut args: [*mut c_void; 5] = [
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_cos as *mut u64 as *mut c_void,
            &mut p_sin as *mut u64 as *mut c_void,
            &mut p_pos as *mut u64 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(num_heads),
            block: Dim3::d1((head_dim / 2) as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_apply_rope.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_kv_write(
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
        unsafe { self.fn_kv_write.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_decode(
        &self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        pos_ptr: u64,
        num_heads: u32,
        num_kv_groups: i32,
        max_cache_len: i32,
        head_dim: u32,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_ao = out;
        let mut p_pos = pos_ptr;
        let mut p_grp = num_kv_groups;
        let mut p_ml = max_cache_len;
        let mut p_sc = inv_sqrt_d;
        let mut args: [*mut c_void; 8] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_ao as *mut u64 as *mut c_void,
            &mut p_pos as *mut u64 as *mut c_void,
            &mut p_grp as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(num_heads),
            block: Dim3::d1(head_dim),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_gqa_decode.launch(cfg, stream, &mut args) }
    }

    pub fn launch_residual_add(
        &self,
        x: u64,
        delta: u64,
        y: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_d = delta;
        let mut p_y = y;
        let mut p_n = n;
        let mut args: [*mut c_void; 4] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_d as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig::linear(n as u32, 256);
        unsafe { self.fn_residual_add.launch(cfg, stream, &mut args) }
    }

    pub fn launch_lmhead_argmax(
        &self,
        x: u64,
        lm_head: &QuantLinearGpu,
        tmp_vals: u64,
        tmp_idxs: u64,
        out_tok: u64,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let vocab = lm_head.out_features() as i32;
        let k = lm_head.in_features() as i32;
        let num_blks = Dim3::ceil_div(vocab as u32, 16);

        let mut p_x = x;
        let mut p_w = lm_head.weight_ptr();
        let mut p_s = lm_head.scale_ptr();
        let mut p_tv = tmp_vals;
        let mut p_ti = tmp_idxs;
        let mut p_v = vocab;
        let mut p_k = k;
        let mut p1: [*mut c_void; 7] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_tv as *mut u64 as *mut c_void,
            &mut p_ti as *mut u64 as *mut c_void,
            &mut p_v as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
        ];
        let cfg1 = LaunchConfig {
            grid: Dim3::d1(num_blks),
            block: Dim3::d1(128),
            shared_mem_bytes: 0,
        };
        let fn_s1 = if lm_head.is_w4() {
            &self.fn_w4_lmhead_s1
        } else {
            &self.fn_w8_lmhead_s1
        };
        unsafe { fn_s1.launch(cfg1, stream, &mut p1)? };

        let mut p_out = out_tok;
        let mut p_nb = num_blks as i32;
        let mut p2: [*mut c_void; 4] = [
            &mut p_tv as *mut u64 as *mut c_void,
            &mut p_ti as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_nb as *mut i32 as *mut c_void,
        ];
        let cfg2 = LaunchConfig {
            grid: Dim3::d1(1),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_argmax_s2.launch(cfg2, stream, &mut p2) }
    }

    pub fn launch_decode_advance(
        &self,
        dec_next: u64,
        dec_tok: u64,
        dec_pos: u64,
        out_buf: u64,
        slot: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_next = dec_next;
        let mut p_tok = dec_tok;
        let mut p_pos = dec_pos;
        let mut p_out = out_buf;
        let mut p_slot = slot;
        let mut args: [*mut c_void; 5] = [
            &mut p_next as *mut u64 as *mut c_void,
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_pos as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_slot as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(1),
            block: Dim3::d1(1),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_decode_advance.launch(cfg, stream, &mut args) }
    }

    /// Tiled W8A16 multi-token GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T * scale + bias`).
    pub fn launch_w8_gemm(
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
        if m == 1 {
            return self.launch_gemv_m1(x, linear, y, stream);
        }
        if linear.is_w4() {
            return Err(CudaError::InvalidArgument(
                "launch_w8_gemm requires W8A16 QuantLinearGpu".into(),
            ));
        }
        let mut p_x = x;
        let mut p_w = linear.weight_ptr();
        let mut p_s = linear.scale_ptr();
        let mut p_b = linear.bias_ptr();
        let mut p_y = y;
        let mut p_m = m;
        let mut p_n = linear.out_features() as i32;
        let mut p_k = linear.in_features() as i32;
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
            grid: Dim3::d2(
                Dim3::ceil_div(linear.out_features() as u32, 64),
                Dim3::ceil_div(m as u32, 32),
            ),
            block: Dim3::d2(16, 16),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_w8_gemm.launch(cfg, stream, &mut args) }
    }

    /// Tiled lossless BF16 GEMM (`Y[M, N] = gelu?(X[M, K] @ W[N, K]^T + bias)`).
    pub fn launch_bf16_gemm(
        &self,
        x: u64,
        linear: &Bf16LinearGpu,
        y: u64,
        m: i32,
        apply_gelu: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if m <= 0 {
            return Ok(());
        }
        let mut p_x = x;
        let mut p_w = linear.weight.device_ptr();
        let mut p_b = linear.bias_ptr();
        let mut p_y = y;
        let mut p_m = m;
        let mut p_n = linear.out_features as i32;
        let mut p_k = linear.in_features as i32;
        let mut p_g: i32 = if apply_gelu { 1 } else { 0 };
        let mut args: [*mut c_void; 8] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_m as *mut i32 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
            &mut p_g as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(
                Dim3::ceil_div(linear.out_features as u32, 64),
                Dim3::ceil_div(m as u32, 32),
            ),
            block: Dim3::d2(16, 16),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_bf16_gemm.launch(cfg, stream, &mut args) }
    }

    pub fn launch_embed_lookup_batch(
        &self,
        tok_ids_ptr: u64,
        embed_ptr: u64,
        out_ptr: u64,
        m: u32,
        hidden_size: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_tok = tok_ids_ptr;
        let mut p_emb = embed_ptr;
        let mut p_out = out_ptr;
        let mut p_h = hidden_size;
        let mut args: [*mut c_void; 4] = [
            &mut p_tok as *mut u64 as *mut c_void,
            &mut p_emb as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div((hidden_size as u32) / 8, 256), m),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_embed_lookup_batch.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_batch_inplace(
        &self,
        vec_ptr: u64,
        cos_ptr: u64,
        sin_ptr: u64,
        start_pos: i32,
        m: u32,
        num_heads: u32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_v = vec_ptr;
        let mut p_cos = cos_ptr;
        let mut p_sin = sin_ptr;
        let mut p_sp = start_pos;
        let mut p_nh = num_heads as i32;
        let mut p_hd = head_dim;
        let mut args: [*mut c_void; 6] = [
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_cos as *mut u64 as *mut c_void,
            &mut p_sin as *mut u64 as *mut c_void,
            &mut p_sp as *mut i32 as *mut c_void,
            &mut p_nh as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(num_heads, m),
            block: Dim3::d1((head_dim / 2) as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_apply_rope_batch.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_kv_write_batch(
        &self,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        start_pos: i32,
        m: u32,
        num_kv_heads: u32,
        max_cache_len: i32,
        head_dim: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_ki = k_in;
        let mut p_vi = v_in;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_sp = start_pos;
        let mut p_nk = num_kv_heads as i32;
        let mut p_ml = max_cache_len;
        let mut p_hd = head_dim;
        let mut args: [*mut c_void; 8] = [
            &mut p_ki as *mut u64 as *mut c_void,
            &mut p_vi as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_sp as *mut i32 as *mut c_void,
            &mut p_nk as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(num_kv_heads, m),
            block: Dim3::d1(head_dim as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_kv_write_batch.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_causal_prefill_gqa(
        &self,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        start_pos: i32,
        m: u32,
        num_heads: u32,
        num_kv_groups: i32,
        max_cache_len: i32,
        head_dim: u32,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_kc = k_cache;
        let mut p_vc = v_cache;
        let mut p_o = out;
        let mut p_sp = start_pos;
        let mut p_nh = num_heads as i32;
        let mut p_grp = num_kv_groups;
        let mut p_ml = max_cache_len;
        let mut p_sc = inv_sqrt_d;
        let mut args: [*mut c_void; 9] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_kc as *mut u64 as *mut c_void,
            &mut p_vc as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_sp as *mut i32 as *mut c_void,
            &mut p_nh as *mut i32 as *mut c_void,
            &mut p_grp as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(num_heads, m),
            block: Dim3::d1(head_dim),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_causal_prefill_gqa.launch(cfg, stream, &mut args) }
    }

    pub fn launch_silu_mul(
        &self,
        gate: u64,
        up: u64,
        out: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_g = gate;
        let mut p_u = up;
        let mut p_o = out;
        let mut p_n = n;
        let mut args: [*mut c_void; 4] = [
            &mut p_g as *mut u64 as *mut c_void,
            &mut p_u as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig::linear(n as u32, 256);
        unsafe { self.fn_silu_mul.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_im2col_3x3_s2(
        &self,
        inp: u64,
        col: u64,
        batch: u32,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        h_out: i32,
        w_out: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_in = inp;
        let mut p_col = col;
        let mut p_hi = h_in;
        let mut p_wi = w_in;
        let mut p_ci = c_in;
        let mut p_ho = h_out;
        let mut p_wo = w_out;
        let mut args: [*mut c_void; 7] = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_col as *mut u64 as *mut c_void,
            &mut p_hi as *mut i32 as *mut c_void,
            &mut p_wi as *mut i32 as *mut c_void,
            &mut p_ci as *mut i32 as *mut c_void,
            &mut p_ho as *mut i32 as *mut c_void,
            &mut p_wo as *mut i32 as *mut c_void,
        ];
        let k_dim = (9 * c_in) as u32;
        let rows = batch * (h_out as u32) * (w_out as u32);
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(k_dim, 256), rows),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_im2col_3x3_s2.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_conv3_pack_valid(
        &self,
        conv3_nhwc: u64,
        out_packed: u64,
        valid_tokens: u32,
        freq_bins: i32,
        time_steps: i32,
        channels: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_in = conv3_nhwc;
        let mut p_out = out_packed;
        let mut p_f = freq_bins;
        let mut p_t = time_steps;
        let mut p_c = channels;
        let mut args: [*mut c_void; 5] = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_f as *mut i32 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
        ];
        let out_dim = (channels * freq_bins) as u32;
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(out_dim, 256), valid_tokens),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_conv3_pack_valid.launch(cfg, stream, &mut args) }
    }

    pub fn launch_add_sin_pos(
        &self,
        hidden: u64,
        pos_table: u64,
        n: i32,
        d: i32,
        period: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_h = hidden;
        let mut p_pos = pos_table;
        let mut p_n = n;
        let mut p_d = d;
        let mut p_per = period;
        let mut args: [*mut c_void; 5] = [
            &mut p_h as *mut u64 as *mut c_void,
            &mut p_pos as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
            &mut p_d as *mut i32 as *mut c_void,
            &mut p_per as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(d as u32, 256), n as u32),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_add_sin_pos.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_layernorm(
        &self,
        x: u64,
        w: u64,
        b: u64,
        y: u64,
        m: u32,
        k: i32,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_w = w;
        let mut p_b = b;
        let mut p_y = y;
        let mut p_k = k;
        let mut p_e = eps;
        let mut args: [*mut c_void; 6] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
            &mut p_e as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(m),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_layernorm.launch(cfg, stream, &mut args) }
    }

    pub fn launch_gelu_inplace(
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
        let cfg = LaunchConfig::linear(n as u32, 256);
        unsafe { self.fn_gelu.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_windowed_bidir_mha(
        &self,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        seq_len: i32,
        num_heads: u32,
        window_size: i32,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_o = out;
        let mut p_sl = seq_len;
        let mut p_nh = num_heads as i32;
        let mut p_ws = window_size;
        let mut p_sc = inv_sqrt_d;
        let mut args: [*mut c_void; 8] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_sl as *mut i32 as *mut c_void,
            &mut p_nh as *mut i32 as *mut c_void,
            &mut p_ws as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(num_heads, seq_len as u32),
            block: Dim3::d1(64),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_windowed_bidir_mha.launch(cfg, stream, &mut args) }
    }

    pub fn launch_scatter_audio(
        &self,
        audio_embeds: u64,
        lm_embeds: u64,
        audio_start_pos: i32,
        num_audio_tokens: i32,
        hidden_size: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_a = audio_embeds;
        let mut p_l = lm_embeds;
        let mut p_sp = audio_start_pos;
        let mut p_na = num_audio_tokens;
        let mut p_h = hidden_size;
        let mut args: [*mut c_void; 5] = [
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_l as *mut u64 as *mut c_void,
            &mut p_sp as *mut i32 as *mut c_void,
            &mut p_na as *mut i32 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(hidden_size as u32, 256), num_audio_tokens as u32),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_scatter_audio.launch(cfg, stream, &mut args) }
    }

    /// Tiled lossless BF16 GEMM with fused SiLU (`Y[M, N] = silu(X[M, K] @ W[N, K]^T + bias)`).
    pub fn launch_bf16_gemm_silu(
        &self,
        x: u64,
        linear: &Bf16LinearGpu,
        y: u64,
        m: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if m <= 0 {
            return Ok(());
        }
        let mut p_x = x;
        let mut p_w = linear.weight.device_ptr();
        let mut p_b = linear.bias_ptr();
        let mut p_y = y;
        let mut p_m = m;
        let mut p_n = linear.out_features as i32;
        let mut p_k = linear.in_features as i32;
        let mut p_act: i32 = 2; // SiLU
        let mut args: [*mut c_void; 8] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_m as *mut i32 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
            &mut p_act as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(
                Dim3::ceil_div(linear.out_features as u32, 64),
                Dim3::ceil_div(m as u32, 32),
            ),
            block: Dim3::d2(16, 16),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_bf16_gemm.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dw_conv2d_3x3_s2(
        &self,
        inp: u64,
        weight: u64,
        bias: u64,
        out: u64,
        h_in: i32,
        w_in: i32,
        channels: i32,
        h_out: i32,
        w_out: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_in = inp;
        let mut p_w = weight;
        let mut p_b = bias;
        let mut p_out = out;
        let mut p_hi = h_in;
        let mut p_wi = w_in;
        let mut p_c = channels;
        let mut p_ho = h_out;
        let mut p_wo = w_out;
        let mut args: [*mut c_void; 9] = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_hi as *mut i32 as *mut c_void,
            &mut p_wi as *mut i32 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
            &mut p_ho as *mut i32 as *mut c_void,
            &mut p_wo as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(
                Dim3::ceil_div(channels as u32, 256),
                (h_out as u32) * (w_out as u32),
            ),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_dw_conv2d_3x3_s2.launch(cfg, stream, &mut args) }
    }

    pub fn launch_nhwc_to_tc_f(
        &self,
        inp: u64,
        out: u64,
        t_steps: u32,
        freq_bins: i32,
        channels: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_in = inp;
        let mut p_out = out;
        let mut p_f = freq_bins;
        let mut p_c = channels;
        let mut args: [*mut c_void; 4] = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_f as *mut i32 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
        ];
        let cf = (channels * freq_bins) as u32;
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(cf, 256), t_steps),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_nhwc_to_tc_f.launch(cfg, stream, &mut args) }
    }

    pub fn launch_glu_channel(
        &self,
        inp: u64,
        out: u64,
        t_steps: u32,
        channels: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_in = inp;
        let mut p_out = out;
        let mut p_c = channels;
        let mut args: [*mut c_void; 3] = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(channels as u32, 256), t_steps),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_glu_channel.launch(cfg, stream, &mut args) }
    }

    pub fn launch_dw_conv1d_k9_silu(
        &self,
        inp: u64,
        weight_f32: u64,
        bias_f32: u64,
        out: u64,
        t_steps: i32,
        channels: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_in = inp;
        let mut p_w = weight_f32;
        let mut p_b = bias_f32;
        let mut p_out = out;
        let mut p_t = t_steps;
        let mut p_c = channels;
        let mut args: [*mut c_void; 6] = [
            &mut p_in as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_out as *mut u64 as *mut c_void,
            &mut p_t as *mut i32 as *mut c_void,
            &mut p_c as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(channels as u32, 256), t_steps as u32),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_dw_conv1d_k9_silu.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_bidir_mha_general(
        &self,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        seq_len: i32,
        num_heads: u32,
        head_dim: i32,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_o = out;
        let mut p_sl = seq_len;
        let mut p_nh = num_heads as i32;
        let mut p_hd = head_dim;
        let mut p_sc = inv_sqrt_d;
        let mut args: [*mut c_void; 8] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_sl as *mut i32 as *mut c_void,
            &mut p_nh as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(num_heads, seq_len as u32),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_bidir_mha_general.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_cross_attn(
        &self,
        q: u64,
        k_cross: u64,
        v_cross: u64,
        out: u64,
        enc_len_ptr: u64,
        m: u32,
        num_heads: u32,
        max_enc_len: i32,
        inv_sqrt_d: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_q = q;
        let mut p_k = k_cross;
        let mut p_v = v_cross;
        let mut p_o = out;
        let mut p_el = enc_len_ptr;
        let mut p_nh = num_heads as i32;
        let mut p_ml = max_enc_len;
        let mut p_sc = inv_sqrt_d;
        let mut args: [*mut c_void; 8] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_el as *mut u64 as *mut c_void,
            &mut p_nh as *mut i32 as *mut c_void,
            &mut p_ml as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(num_heads, m),
            block: Dim3::d1(128),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_cross_attn.launch(cfg, stream, &mut args) }
    }

    pub fn launch_residual_add_scaled(
        &self,
        x: u64,
        delta: u64,
        y: u64,
        n: i32,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let mut p_x = x;
        let mut p_d = delta;
        let mut p_y = y;
        let mut p_n = n;
        let mut p_s = scale;
        let mut args: [*mut c_void; 5] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_d as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
            &mut p_s as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig::linear(n as u32, 256);
        unsafe { self.fn_residual_add_scaled.launch(cfg, stream, &mut args) }
    }
}

pub fn f32_slice_as_bytes(slice: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding bytes and `u8` has alignment 1.
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::f32_to_bf16;

    #[test]
    fn kernel_source_exports_all_30_symbols() {
        for sym in [
            "embed_lookup_bf16",
            "embed_lookup_batch_bf16",
            "w8a16_gemv_m1_bf16",
            "w4a16_gemv_m1_bf16",
            "w8a16_gemm_bf16",
            "bf16_gemm_bf16",
            "w8a16_swiglu_m1_bf16",
            "w4a16_swiglu_m1_bf16",
            "silu_mul_bf16",
            "rmsnorm_k128_bf16",
            "rmsnorm_k2048_bf16",
            "rmsnorm_bf16",
            "apply_rope_bf16",
            "apply_rope_batch_bf16",
            "kv_cache_write_bf16",
            "kv_cache_write_batch_bf16",
            "gqa_decode_attn_bf16",
            "causal_prefill_gqa_bf16",
            "residual_add_bf16",
            "w4a16_lmhead_argmax_s1",
            "w8a16_lmhead_argmax_s1",
            "argmax_reduce_s2",
            "decode_advance_i64",
            "im2col_3x3_s2_nhwc_bf16",
            "conv3_pack_valid_bf16",
            "add_sinusoidal_pos_mod13_bf16",
            "layernorm_bf16",
            "gelu_bf16",
            "windowed_bidir_mha_bf16",
            "scatter_audio_embeds_bf16",
            "depthwise_conv2d_3x3_s2_nhwc_bf16",
            "nhwc_to_tc_f_bf16",
            "glu_channel_bf16",
            "depthwise_conv1d_k9_silu_bf16",
            "bidir_mha_general_bf16",
            "cross_attn_bf16",
            "residual_add_scaled_bf16",
        ] {
            assert!(
                VOICE_AI_CUDA_KERNELS_SRC.contains(sym),
                "missing kernel symbol {sym}"
            );
        }
    }

    #[test]
    fn w8_and_w4_mse_clip_strictly_improve_outlier_groups() {
        let out_f = 2;
        let in_f = 256;
        let mut orig = Vec::with_capacity(out_f * in_f);
        let mut bf16 = Vec::with_capacity(out_f * in_f * 2);
        for r in 0..out_f {
            for c in 0..in_f {
                // Realistic heavy-tailed transformer weight distribution with 1 outlier per group
                let v = if c % 128 == 0 {
                    2.5f32
                } else {
                    (((r * 19 + c * 7) % 17) as f32 - 8.0) * 0.04
                };
                let b = f32_to_bf16(v);
                orig.push(bf16_to_f32(b));
                bf16.extend_from_slice(&b.to_le_bytes());
            }
        }

        // W8A16 per-channel round-trip
        let w8 = pack_bf16_to_w8a16(&bf16, out_f, in_f).expect("pack W8A16");
        let d8 = dequantize_w8a16_cpu(&w8);
        let mse_w8: f64 = orig
            .iter()
            .zip(d8.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / orig.len() as f64;
        assert!(mse_w8 < 1e-4, "W8A16 MSE too large: {mse_w8}");

        // W4-MSE vs W4-RTN: MSE-optimal clipping must strictly beat or match naive RTN!
        let w4_rtn = pack_bf16_to_w4a16_g128(&bf16, out_f, in_f, false).expect("pack W4-RTN");
        let w4_mse = pack_bf16_to_w4a16_g128(&bf16, out_f, in_f, true).expect("pack W4-MSE");
        let d_rtn = dequantize_w4a16_g128_cpu(&w4_rtn);
        let d_mse = dequantize_w4a16_g128_cpu(&w4_mse);

        let mse_rtn: f64 = orig
            .iter()
            .zip(d_rtn.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        let mse_opt: f64 = orig
            .iter()
            .zip(d_mse.iter())
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        assert!(
            mse_opt < mse_rtn,
            "W4-MSE clipping ({mse_opt:.6}) should beat W4-RTN ({mse_rtn:.6}) on outlier groups"
        );
    }

    #[test]
    fn embedded_compute75_ptx_contains_all_37_kernel_entries() {
        let ptx = std::str::from_utf8(VOICE_AI_PTX_COMPUTE75)
            .expect("embedded voice_ai_compute75.ptx must be valid UTF-8");
        assert!(ptx.len() > 10_000, "unexpectedly small embedded PTX: {} bytes", ptx.len());
        assert!(ptx.contains(".version "), "missing .version header");
        assert!(ptx.contains(".target sm_75"), "missing .target sm_75 header");
        let entry_count = ptx
            .lines()
            .filter(|l| l.trim_start().starts_with(".visible .entry "))
            .count();
        assert_eq!(entry_count, 37, "expected all 37 voice_ai kernel entries in embedded PTX");
        for name in [
            "embed_lookup_bf16",
            "w8a16_gemv_m1_bf16",
            "w4a16_swiglu_m1_bf16",
            "w4a16_lmhead_argmax_s1",
            "gqa_decode_attn_bf16",
            "depthwise_conv1d_k9_silu_bf16",
            "cross_attn_bf16",
            "residual_add_scaled_bf16",
        ] {
            assert!(
                ptx.contains(&format!(".visible .entry {name}(")),
                "embedded PTX missing kernel {name}"
            );
        }
    }

    #[test]
    fn parallel_w8_w4_and_batch_packing_match_serial_bit_for_bit() {
        // Dimensions large enough to exercise multi-threaded `std::thread::scope` row-chunking
        // and multi-tensor `pack_bf16_batch_parallel`.
        let out_f = 512;
        let in_f = 256;
        let mut bf16 = Vec::with_capacity(out_f * in_f * 2);
        for r in 0..out_f {
            for c in 0..in_f {
                let v = if c % 128 == 0 {
                    2.25 * if (r & 1) == 0 { 1.0 } else { -1.0 }
                } else {
                    ((((r * 31 + c * 17) % 29) as f32) - 14.0) * 0.035
                };
                bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }

        let w8_ser = pack_bf16_to_w8a16_serial(&bf16, out_f, in_f).expect("serial W8");
        let w8_par = pack_bf16_to_w8a16(&bf16, out_f, in_f).expect("parallel W8");
        assert_eq!(w8_par.weights, w8_ser.weights);
        assert_eq!(w8_par.scales, w8_ser.scales);

        let w4_rtn_ser = pack_bf16_to_w4a16_g128_serial(&bf16, out_f, in_f, false).expect("serial W4 RTN");
        let w4_rtn_par = pack_bf16_to_w4a16_g128(&bf16, out_f, in_f, false).expect("parallel W4 RTN");
        assert_eq!(w4_rtn_par.packed_weights, w4_rtn_ser.packed_weights);
        assert_eq!(w4_rtn_par.scales, w4_rtn_ser.scales);

        let w4_mse_ser = pack_bf16_to_w4a16_g128_serial(&bf16, out_f, in_f, true).expect("serial W4 MSE");
        let w4_mse_par = pack_bf16_to_w4a16_g128(&bf16, out_f, in_f, true).expect("parallel W4 MSE");
        assert_eq!(w4_mse_par.packed_weights, w4_mse_ser.packed_weights);
        assert_eq!(w4_mse_par.scales, w4_mse_ser.scales);

        let jobs = vec![
            QuantPackJob {
                bf16_bytes: &bf16,
                out_features: out_f,
                in_features: in_f,
                use_w4_mse: false,
            },
            QuantPackJob {
                bf16_bytes: &bf16,
                out_features: out_f,
                in_features: in_f,
                use_w4_mse: true,
            },
        ];
        let batch = pack_bf16_batch_parallel(&jobs).expect("batch parallel pack");
        assert_eq!(batch.len(), 2);
        match &batch[0] {
            PackedQuantLinear::W8(w) => {
                assert_eq!(w.weights, w8_ser.weights);
                assert_eq!(w.scales, w8_ser.scales);
            }
            _ => panic!("expected W8 at index 0"),
        }
        match &batch[1] {
            PackedQuantLinear::W4(w) => {
                assert_eq!(w.packed_weights, w4_mse_ser.packed_weights);
                assert_eq!(w.scales, w4_mse_ser.scales);
            }
            _ => panic!("expected W4 MSE at index 1"),
        }
    }
}
