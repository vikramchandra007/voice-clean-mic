//! Pure-Rust Direct NVIDIA GPU Controller & Generalized Multi-Arch CUDA Engine (v2).
//!
//! Works across ALL NVIDIA GPUs (Turing sm_75, Ampere sm_80/86, Ada sm_89, Hopper sm_90,
//! Blackwell sm_100/120) by querying the active GPU's compute capability at runtime and
//! compiling native SASS CUBIN (with portable PTX fallback).
//!
//! Security & Transparency Guarantees:
//! - 100% pure Rust + auditable inline standard CUDA C (zero third-party prebuilt binaries).
//! - Dynamically loads ONLY Windows' signed `nvcuda.dll` and PyTorch's `nvrtc64_*.dll`.
//! - SHA3-256 verified at startup via compile-time manifest embedded in `Voice.exe`.
//! - 100% lock-free hot path (`OnceLock`) & 100% CUDA-Graph capturable on the caller's `CUstream`.
//!
//! Kernels included:
//! 1. W4A16 (4-bit symmetric group-128) vectorized 128-bit GEMV for M=1, M=2 (CFG), M=3..8 + dequant
//! 2. W8A16 (8-bit symmetric per-channel) vectorized 128-bit GEMV for M=1, M=2 (CFG) + dequant
//! 3. 4-in-1 Fused SwiGLU MLP (gate_proj + up_proj + SiLU * mul) for W4A16 & W8A16 (M=1, M=2, M=3..8)
//! 4. Fused Quantized lm_head + 2-Stage GPU Argmax (W4A16 & W8A16, zero vocab logit buffer!)
//! 5. Warp-specialized zero-barrier RMSNorm (K=128) & single-read register-cached uint4 RMSNorm (K=2048)
//! 6. GPU-side decode step advance (`decode_advance_i64`) for K-token unrolled CUDA Graphs

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use windows::core::PCWSTR;
use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

// ---------------------------------------------------------------------------
// Auditable Embedded Standard CUDA C Kernels (header-free, portable sm_75..sm_120)

const VOICE_CUDA_SRC: &str = r#"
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
// __fsub_rn prevents --use_fast_math from reassociating the magic bias with downstream multiplies.
__device__ __forceinline__ float u4_to_f32(unsigned int u) {
    return __fsub_rn(__uint_as_float(0x4B400000u | u), 12582920.0f);
}

// Bit-exact full-rate FP32 conversion for biased uint8 byte (s8 ^ 0x80) in [0..255] -> (float)s8.
__device__ __forceinline__ float u8_biased_to_f32(unsigned int u) {
    return __fsub_rn(__uint_as_float(0x4B400000u | u), 12583040.0f);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ unsigned int f32x2_to_bf16x2(float a, float b) {
    return ((unsigned int)f32_to_bf16(a)) | (((unsigned int)f32_to_bf16(b)) << 16);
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

// Dot product of 8 packed 4-bit weights (stored as q + 8 in [1..15]) with 8 BF16 activations (1 uint4).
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

// Unpack 8 nibbles ONCE and dot with two BF16 vectors (M=2 CFG fast path).
__device__ __forceinline__ void dot8_u4_bf16_m2(
    unsigned int w8, uint4 x0, uint4 x1, float &d0, float &d1
) {
    float w0 = u4_to_f32(w8 & 0xFu);
    float w1 = u4_to_f32((w8 >> 4)  & 0xFu);
    float w2 = u4_to_f32((w8 >> 8)  & 0xFu);
    float w3 = u4_to_f32((w8 >> 12) & 0xFu);
    float w4 = u4_to_f32((w8 >> 16) & 0xFu);
    float w5 = u4_to_f32((w8 >> 20) & 0xFu);
    float w6 = u4_to_f32((w8 >> 24) & 0xFu);
    float w7 = u4_to_f32(w8 >> 28);
    d0 = fmaf(w0, bf16_lo(x0.x), d0); d1 = fmaf(w0, bf16_lo(x1.x), d1);
    d0 = fmaf(w1, bf16_hi(x0.x), d0); d1 = fmaf(w1, bf16_hi(x1.x), d1);
    d0 = fmaf(w2, bf16_lo(x0.y), d0); d1 = fmaf(w2, bf16_lo(x1.y), d1);
    d0 = fmaf(w3, bf16_hi(x0.y), d0); d1 = fmaf(w3, bf16_hi(x1.y), d1);
    d0 = fmaf(w4, bf16_lo(x0.z), d0); d1 = fmaf(w4, bf16_lo(x1.z), d1);
    d0 = fmaf(w5, bf16_hi(x0.z), d0); d1 = fmaf(w5, bf16_hi(x1.z), d1);
    d0 = fmaf(w6, bf16_lo(x0.w), d0); d1 = fmaf(w6, bf16_lo(x1.w), d1);
    d0 = fmaf(w7, bf16_hi(x0.w), d0); d1 = fmaf(w7, bf16_hi(x1.w), d1);
}

__device__ __forceinline__ float dot32_u4_bf16(uint4 wv, const uint4* __restrict__ x8, int i) {
    int base = i << 2;
    uint4 xa = __ldg(x8 + base);
    uint4 xb = __ldg(x8 + base + 1);
    uint4 xc = __ldg(x8 + base + 2);
    uint4 xd = __ldg(x8 + base + 3);
    float d = dot8_u4_bf16(wv.x, xa);
    d += dot8_u4_bf16(wv.y, xb);
    d += dot8_u4_bf16(wv.z, xc);
    d += dot8_u4_bf16(wv.w, xd);
    return d;
}

// ===========================================================================
// 1. W8A16 GEMV (M=1, M=2) & Dequant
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

__global__ void w8a16_gemv_m2_bf16(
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
    const unsigned short* x0 = x;
    const unsigned short* x1 = x + K;
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((K & 15) == 0) {
        const int4*  w16 = reinterpret_cast<const int4*>(w_row);
        const uint4* x0v = reinterpret_cast<const uint4*>(x0);
        const uint4* x1v = reinterpret_cast<const uint4*>(x1);
        const int vec_iters = K >> 4;
        for (int i = lane; i < vec_iters; i += 32) {
            int4  wv  = __ldg(w16 + i);
            uint4 x0a = __ldg(x0v + (i << 1));
            uint4 x0b = __ldg(x0v + (i << 1) + 1);
            uint4 x1a = __ldg(x1v + (i << 1));
            uint4 x1b = __ldg(x1v + (i << 1) + 1);
            acc0 += dot4_s8_bf16(wv.x, x0a.x, x0a.y);
            acc0 += dot4_s8_bf16(wv.y, x0a.z, x0a.w);
            acc0 += dot4_s8_bf16(wv.z, x0b.x, x0b.y);
            acc0 += dot4_s8_bf16(wv.w, x0b.z, x0b.w);
            acc1 += dot4_s8_bf16(wv.x, x1a.x, x1a.y);
            acc1 += dot4_s8_bf16(wv.y, x1a.z, x1a.w);
            acc1 += dot4_s8_bf16(wv.z, x1b.x, x1b.y);
            acc1 += dot4_s8_bf16(wv.w, x1b.z, x1b.w);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float wf = (float)w_row[k];
            acc0 = fmaf(wf, bf16_to_f32(x0[k]), acc0);
            acc1 = fmaf(wf, bf16_to_f32(x1[k]), acc1);
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        float sc = scale[row];
        float b  = (bias != nullptr) ? bf16_to_f32(bias[row]) : 0.0f;
        y[row]     = f32_to_bf16(acc0 * sc + b);
        y[N + row] = f32_to_bf16(acc1 * sc + b);
    }
}

__global__ void w8_dequant_bf16(
    const signed char* __restrict__ w,
    const float* __restrict__ scale,
    unsigned short* __restrict__ out,
    int N,
    int K
) {
    if ((K & 7) == 0) {
        const int k8 = K >> 3;
        const int col8 = blockIdx.x * blockDim.x + threadIdx.x;
        if (col8 >= k8) return;
        for (int row = blockIdx.y; row < N; row += gridDim.y) {
            const float sc = __ldg(scale + row);
            const uint2 packed = __ldg(reinterpret_cast<const uint2*>(w + (size_t)row * (size_t)K) + col8);
            const unsigned int u0 = packed.x ^ 0x80808080u;
            const unsigned int u1 = packed.y ^ 0x80808080u;
            uint4 ov;
            ov.x = f32x2_to_bf16x2(u8_biased_to_f32(u0 & 0xFFu) * sc, u8_biased_to_f32((u0 >> 8)  & 0xFFu) * sc);
            ov.y = f32x2_to_bf16x2(u8_biased_to_f32((u0 >> 16) & 0xFFu) * sc, u8_biased_to_f32(u0 >> 24) * sc);
            ov.z = f32x2_to_bf16x2(u8_biased_to_f32(u1 & 0xFFu) * sc, u8_biased_to_f32((u1 >> 8)  & 0xFFu) * sc);
            ov.w = f32x2_to_bf16x2(u8_biased_to_f32((u1 >> 16) & 0xFFu) * sc, u8_biased_to_f32(u1 >> 24) * sc);
            reinterpret_cast<uint4*>(out + (size_t)row * (size_t)K)[col8] = ov;
        }
    } else {
        const int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (col >= K) return;
        for (int row = blockIdx.y; row < N; row += gridDim.y) {
            const size_t idx = (size_t)row * (size_t)K + (size_t)col;
            out[idx] = f32_to_bf16((float)w[idx] * scale[row]);
        }
    }
}

// ===========================================================================
// 2. W4A16 Group-128 Symmetric INT4 GEMV (M=1, M=2, M=3..8) & Dequant
//    Requires K % 128 == 0. Half the VRAM & memory traffic of W8A16!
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

__global__ void w4a16_gemv_m2_bf16(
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
    const uint4* x0    = reinterpret_cast<const uint4*>(x);
    const uint4* x1    = reinterpret_cast<const uint4*>(x + K);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = lane; i < vec_iters; i += 32) {
        uint4 wv = __ldg(w32 + i);
        float sc = __ldg(s_row + (i >> 2));
        int base = i << 2;
        float d0 = 0.0f, d1 = 0.0f;
        dot8_u4_bf16_m2(wv.x, __ldg(x0 + base),     __ldg(x1 + base),     d0, d1);
        dot8_u4_bf16_m2(wv.y, __ldg(x0 + base + 1), __ldg(x1 + base + 1), d0, d1);
        dot8_u4_bf16_m2(wv.z, __ldg(x0 + base + 2), __ldg(x1 + base + 2), d0, d1);
        dot8_u4_bf16_m2(wv.w, __ldg(x0 + base + 3), __ldg(x1 + base + 3), d0, d1);
        acc0 = fmaf(d0, sc, acc0);
        acc1 = fmaf(d1, sc, acc1);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        float b = (bias != nullptr) ? bf16_to_f32(bias[row]) : 0.0f;
        y[row]     = f32_to_bf16(acc0 + b);
        y[N + row] = f32_to_bf16(acc1 + b);
    }
}

// Small-batch W4A16 (M = 3..8, e.g. VoxCPM2 feat_encoder M=4 & LocDiT estimator M=8!)
// Reads every 4-bit weight ONCE from VRAM across all M rows!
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
            y[(size_t)b * (size_t)N + row] = f32_to_bf16(s + bias_v);
        }
    }
}

__global__ void w4_dequant_bf16(
    const unsigned char* __restrict__ w,
    const float* __restrict__ scale,
    unsigned short* __restrict__ out,
    int N,
    int K
) {
    // 2D grid (zero 64-bit div!): each thread unpacks 1 uint32 (8 nibbles) -> 1 uint4 (128-bit BF16 store).
    const int k8 = K >> 3;
    const int n_groups = K >> 7;
    const int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (col8 >= k8) return;
    const int g = col8 >> 4;

    for (int row = blockIdx.y; row < N; row += gridDim.y) {
        const float sc = __ldg(scale + (size_t)row * (size_t)n_groups + g);
        const unsigned int w8 = __ldg(reinterpret_cast<const unsigned int*>(w + (size_t)row * (size_t)(K >> 1)) + col8);
        uint4 ov;
        ov.x = f32x2_to_bf16x2(u4_to_f32(w8 & 0xFu) * sc,         u4_to_f32((w8 >> 4)  & 0xFu) * sc);
        ov.y = f32x2_to_bf16x2(u4_to_f32((w8 >> 8)  & 0xFu) * sc, u4_to_f32((w8 >> 12) & 0xFu) * sc);
        ov.z = f32x2_to_bf16x2(u4_to_f32((w8 >> 16) & 0xFu) * sc, u4_to_f32((w8 >> 20) & 0xFu) * sc);
        ov.w = f32x2_to_bf16x2(u4_to_f32((w8 >> 24) & 0xFu) * sc, u4_to_f32(w8 >> 28)          * sc);
        reinterpret_cast<uint4*>(out + (size_t)row * (size_t)K)[col8] = ov;
    }
}

// ===========================================================================
// 3. 4-in-1 Fused SwiGLU MLP: y = silu(x @ W_gate^T) * (x @ W_up^T)
//    Replaces 4 kernels + eliminates BOTH [M, intermediate] temp buffers!
// ===========================================================================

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
        float dg = dot8_u4_bf16(vg.x, xa) + dot8_u4_bf16(vg.y, xb)
                 + dot8_u4_bf16(vg.z, xc) + dot8_u4_bf16(vg.w, xd);
        acc_g = fmaf(dg, scg, acc_g);

        uint4 vu = __ldg(wu32 + i);
        float scu = __ldg(su_row + (i >> 2));
        float du = dot8_u4_bf16(vu.x, xa) + dot8_u4_bf16(vu.y, xb)
                 + dot8_u4_bf16(vu.z, xc) + dot8_u4_bf16(vu.w, xd);
        acc_u = fmaf(du, scu, acc_u);
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
        float silu_g = acc_g / (1.0f + __expf(-acc_g));
        y[row] = f32_to_bf16(silu_g * acc_u);
    }
}

__global__ void w4a16_swiglu_m2_bf16(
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
    const uint4* x0     = reinterpret_cast<const uint4*>(x);
    const uint4* x1     = reinterpret_cast<const uint4*>(x + K);

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int i = lane; i < vec_iters; i += 32) {
        int base = i << 2;
        uint4 x0a = __ldg(x0 + base);     uint4 x1a = __ldg(x1 + base);
        uint4 x0b = __ldg(x0 + base + 1); uint4 x1b = __ldg(x1 + base + 1);
        uint4 x0c = __ldg(x0 + base + 2); uint4 x1c = __ldg(x1 + base + 2);
        uint4 x0d = __ldg(x0 + base + 3); uint4 x1d = __ldg(x1 + base + 3);

        uint4 vg  = __ldg(wg32 + i);
        float scg = __ldg(sg_row + (i >> 2));
        float dg0 = 0.0f, dg1 = 0.0f;
        dot8_u4_bf16_m2(vg.x, x0a, x1a, dg0, dg1);
        dot8_u4_bf16_m2(vg.y, x0b, x1b, dg0, dg1);
        dot8_u4_bf16_m2(vg.z, x0c, x1c, dg0, dg1);
        dot8_u4_bf16_m2(vg.w, x0d, x1d, dg0, dg1);
        g0 = fmaf(dg0, scg, g0);
        g1 = fmaf(dg1, scg, g1);

        uint4 vu  = __ldg(wu32 + i);
        float scu = __ldg(su_row + (i >> 2));
        float du0 = 0.0f, du1 = 0.0f;
        dot8_u4_bf16_m2(vu.x, x0a, x1a, du0, du1);
        dot8_u4_bf16_m2(vu.y, x0b, x1b, du0, du1);
        dot8_u4_bf16_m2(vu.z, x0c, x1c, du0, du1);
        dot8_u4_bf16_m2(vu.w, x0d, x1d, du0, du1);
        u0 = fmaf(du0, scu, u0);
        u1 = fmaf(du1, scu, u1);
    }
    g0 = warp_sum(g0); u0 = warp_sum(u0);
    g1 = warp_sum(g1); u1 = warp_sum(u1);
    if (lane == 0) {
        y[row]     = f32_to_bf16((g0 / (1.0f + __expf(-g0))) * u0);
        y[N + row] = f32_to_bf16((g1 / (1.0f + __expf(-g1))) * u1);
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

__global__ void w8a16_swiglu_m2_bf16(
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
    const uint4* x0v  = reinterpret_cast<const uint4*>(x);
    const uint4* x1v  = reinterpret_cast<const uint4*>(x + K);
    const int vec_iters = K >> 4;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int i = lane; i < vec_iters; i += 32) {
        int4  vg  = __ldg(wg16 + i);
        int4  vu  = __ldg(wu16 + i);
        uint4 x0a = __ldg(x0v + (i << 1));
        uint4 x0b = __ldg(x0v + (i << 1) + 1);
        uint4 x1a = __ldg(x1v + (i << 1));
        uint4 x1b = __ldg(x1v + (i << 1) + 1);
        g0 += dot4_s8_bf16(vg.x, x0a.x, x0a.y) + dot4_s8_bf16(vg.y, x0a.z, x0a.w)
            + dot4_s8_bf16(vg.z, x0b.x, x0b.y) + dot4_s8_bf16(vg.w, x0b.z, x0b.w);
        u0 += dot4_s8_bf16(vu.x, x0a.x, x0a.y) + dot4_s8_bf16(vu.y, x0a.z, x0a.w)
            + dot4_s8_bf16(vu.z, x0b.x, x0b.y) + dot4_s8_bf16(vu.w, x0b.z, x0b.w);
        g1 += dot4_s8_bf16(vg.x, x1a.x, x1a.y) + dot4_s8_bf16(vg.y, x1a.z, x1a.w)
            + dot4_s8_bf16(vg.z, x1b.x, x1b.y) + dot4_s8_bf16(vg.w, x1b.z, x1b.w);
        u1 += dot4_s8_bf16(vu.x, x1a.x, x1a.y) + dot4_s8_bf16(vu.y, x1a.z, x1a.w)
            + dot4_s8_bf16(vu.z, x1b.x, x1b.y) + dot4_s8_bf16(vu.w, x1b.z, x1b.w);
    }
    float scg = sg[row], scu = su[row];
    g0 = warp_sum(g0) * scg; u0 = warp_sum(u0) * scu;
    g1 = warp_sum(g1) * scg; u1 = warp_sum(u1) * scu;
    if (lane == 0) {
        y[row]     = f32_to_bf16((g0 / (1.0f + __expf(-g0))) * u0);
        y[N + row] = f32_to_bf16((g1 / (1.0f + __expf(-g1))) * u1);
    }
}

// ===========================================================================
// 4. Fused Quantized lm_head + 2-Stage GPU Argmax (ZERO vocab logit write!)
//    Each block (4 warps) evaluates 16 vocab rows and emits 1 winning (val, idx).
// ===========================================================================

__global__ void w8a16_lmhead_argmax_s1(
    const unsigned short* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ scale,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_idxs,
    int V,
    int K
) {
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int base_row = (blockIdx.x << 4) + (warp_id << 2);
    const uint4* x8    = reinterpret_cast<const uint4*>(x);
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
            acc += dot4_s8_bf16(wv.x, xa.x, xa.y);
            acc += dot4_s8_bf16(wv.y, xa.z, xa.w);
            acc += dot4_s8_bf16(wv.z, xb.x, xb.y);
            acc += dot4_s8_bf16(wv.w, xb.z, xb.w);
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

    // Warp reduce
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
// 5. Ultra-Fast Warp-Specialized RMSNorm (K=128 zero-barrier + K=2048 1-read uint4)
// ===========================================================================

// Dedicated zero-barrier 1-warp-per-head RMSNorm for K == 128 (q_norm / k_norm!).
// Grid: ceil(M / 4), Block: 128 (4 warps = 4 heads per CTA).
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

    float sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3)));
    sq = warp_sum(sq);
    float inv_rms = __shfl_sync(0xFFFFFFFFu, rsqrtf(sq * (1.0f / 128.0f) + eps), 0);

    uint2 wv = __ldg(w4 + lane);
    unsigned short o0 = f32_to_bf16(f0 * inv_rms * bf16_to_f32((unsigned short)(wv.x & 0xFFFFu)));
    unsigned short o1 = f32_to_bf16(f1 * inv_rms * bf16_to_f32((unsigned short)(wv.x >> 16)));
    unsigned short o2 = f32_to_bf16(f2 * inv_rms * bf16_to_f32((unsigned short)(wv.y & 0xFFFFu)));
    unsigned short o3 = f32_to_bf16(f3 * inv_rms * bf16_to_f32((unsigned short)(wv.y >> 16)));
    uint2 ov;
    ov.x = ((unsigned int)o0) | (((unsigned int)o1) << 16);
    ov.y = ((unsigned int)o2) | (((unsigned int)o3) << 16);
    y4[lane] = ov;
}

// Single-read register-cached 128-bit RMSNorm for K == 2048 (reads x ONCE instead of twice!).
// Grid: M, Block: 256 -> each thread owns 8 contiguous BF16 values (1 uint4).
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
// 6. GPU-side Decode Step Advance (enables K-token unrolled CUDA Graphs!)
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

} // extern "C"
"#;

// ---------------------------------------------------------------------------
// Minimal CUDA Driver API + NVRTC FFI Types

type CuResult = c_int;
type NvrtcResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type NvrtcProgram = *mut c_void;

const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type FnCuCtxGetDevice = unsafe extern "C" fn(*mut CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleGetFunction = unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;

type FnNvrtcCreateProgram = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> NvrtcResult;
type FnNvrtcCompileProgram = unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult;
type FnNvrtcGetPtxSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type FnNvrtcGetPtx = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
type FnNvrtcGetCubinSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type FnNvrtcGetCubin = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
type FnNvrtcGetProgramLogSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type FnNvrtcGetProgramLog = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
type FnNvrtcDestroyProgram = unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult;

struct GpuEngine {
    cu_launch_kernel: FnCuLaunchKernel,
    // W8A16
    fn_w8_m1: CuFunction,
    fn_w8_m2: CuFunction,
    fn_w8_dequant: CuFunction,
    fn_w8_swiglu_m1: CuFunction,
    fn_w8_swiglu_m2: CuFunction,
    fn_w8_lmhead_s1: CuFunction,
    // W4A16
    fn_w4_m1: CuFunction,
    fn_w4_m2: CuFunction,
    fn_w4_mb: CuFunction,
    fn_w4_dequant: CuFunction,
    fn_w4_swiglu_m1: CuFunction,
    fn_w4_swiglu_m2: CuFunction,
    fn_w4_lmhead_s1: CuFunction,
    // Shared argmax, RMSNorm, decode advance
    fn_argmax_s2: CuFunction,
    fn_rmsnorm: CuFunction,
    fn_rmsnorm_k128: CuFunction,
    fn_rmsnorm_k2048: CuFunction,
    fn_decode_advance: CuFunction,
    arch_label: String,
    _module: CuModule,
}

unsafe impl Send for GpuEngine {}
unsafe impl Sync for GpuEngine {}

static ENGINE: OnceLock<GpuEngine> = OnceLock::new();
static INIT_LOCK: Mutex<()> = Mutex::new(());

fn load_wide_dll(path: &str) -> Result<HMODULE, String> {
    let mut wide: Vec<u16> = path.encode_utf16().collect();
    wide.push(0);
    let h = unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) }
        .map_err(|e| format!("LoadLibraryW({path}) failed: {e}"))?;
    Ok(h)
}

unsafe fn get_sym<T>(h: HMODULE, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = GetProcAddress(h, windows::core::PCSTR(c.as_ptr() as *const u8))
        .ok_or_else(|| format!("GetProcAddress({name}) not found"))?;
    Ok(std::mem::transmute_copy(&p))
}

unsafe fn load_fn(
    get_fn: FnCuModuleGetFunction,
    module: CuModule,
    name: &str,
) -> Result<CuFunction, String> {
    let mut f: CuFunction = ptr::null_mut();
    let s = CString::new(name).unwrap();
    let rc = get_fn(&mut f, module, s.as_ptr());
    if rc != 0 || f.is_null() {
        return Err(format!("cuModuleGetFunction({name}) failed rc={rc}"));
    }
    Ok(f)
}

fn write_err(buf: *mut c_char, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
}

fn init_inner(nvrtc_path: &str) -> Result<GpuEngine, String> {
    let h_cuda = load_wide_dll("nvcuda.dll")?;
    let h_nvrtc = load_wide_dll(nvrtc_path)?;

    unsafe {
        let cu_ctx_get_current: FnCuCtxGetCurrent = get_sym(h_cuda, "cuCtxGetCurrent")?;
        let cu_ctx_get_device: FnCuCtxGetDevice = get_sym(h_cuda, "cuCtxGetDevice")?;
        let cu_device_get_attr: FnCuDeviceGetAttribute = get_sym(h_cuda, "cuDeviceGetAttribute")?;
        let cu_module_load_data: FnCuModuleLoadData = get_sym(h_cuda, "cuModuleLoadData")?;
        let cu_module_get_fn: FnCuModuleGetFunction = get_sym(h_cuda, "cuModuleGetFunction")?;
        let cu_launch_kernel: FnCuLaunchKernel = get_sym(h_cuda, "cuLaunchKernel")?;

        let nvrtc_create: FnNvrtcCreateProgram = get_sym(h_nvrtc, "nvrtcCreateProgram")?;
        let nvrtc_compile: FnNvrtcCompileProgram = get_sym(h_nvrtc, "nvrtcCompileProgram")?;
        let nvrtc_get_ptx_size: FnNvrtcGetPtxSize = get_sym(h_nvrtc, "nvrtcGetPTXSize")?;
        let nvrtc_get_ptx: FnNvrtcGetPtx = get_sym(h_nvrtc, "nvrtcGetPTX")?;
        let nvrtc_get_cubin_size: Option<FnNvrtcGetCubinSize> = get_sym(h_nvrtc, "nvrtcGetCUBINSize").ok();
        let nvrtc_get_cubin: Option<FnNvrtcGetCubin> = get_sym(h_nvrtc, "nvrtcGetCUBIN").ok();
        let nvrtc_log_size: FnNvrtcGetProgramLogSize = get_sym(h_nvrtc, "nvrtcGetProgramLogSize")?;
        let nvrtc_log: FnNvrtcGetProgramLog = get_sym(h_nvrtc, "nvrtcGetProgramLog")?;
        let nvrtc_destroy: FnNvrtcDestroyProgram = get_sym(h_nvrtc, "nvrtcDestroyProgram")?;

        let mut ctx: CuContext = ptr::null_mut();
        let rc = cu_ctx_get_current(&mut ctx);
        if rc != 0 || ctx.is_null() {
            return Err(format!("No active CUDA context (cuCtxGetCurrent rc={rc}); init torch CUDA first"));
        }

        let mut dev: CuDevice = 0;
        let rc = cu_ctx_get_device(&mut dev);
        if rc != 0 {
            return Err(format!("cuCtxGetDevice failed rc={rc}"));
        }
        let mut major: c_int = 8;
        let mut minor: c_int = 0;
        let _ = cu_device_get_attr(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        let _ = cu_device_get_attr(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        let src_c = CString::new(VOICE_CUDA_SRC).unwrap();
        let name_c = CString::new("voice_kernels_v2.cu").unwrap();
        let mut prog: NvrtcProgram = ptr::null_mut();
        let rc = nvrtc_create(&mut prog, src_c.as_ptr(), name_c.as_ptr(), 0, ptr::null(), ptr::null());
        if rc != 0 {
            return Err(format!("nvrtcCreateProgram failed rc={rc}"));
        }

        // Try native SASS CUBIN for the user's exact GPU arch first; fallback to PTX if NVRTC is older than GPU.
        let use_cubin = nvrtc_get_cubin_size.is_some() && nvrtc_get_cubin.is_some();
        let mut arch_flag = if use_cubin {
            format!("--gpu-architecture=sm_{major}{minor}")
        } else {
            format!("--gpu-architecture=compute_{major}{minor}")
        };
        let opt0 = CString::new(arch_flag.as_str()).unwrap();
        let opt1 = CString::new("--use_fast_math").unwrap();
        let opts = [opt0.as_ptr(), opt1.as_ptr()];
        let mut comp_rc = nvrtc_compile(prog, opts.len() as c_int, opts.as_ptr());

        // Portable fallback: if user's GPU is newer than bundled NVRTC (or Turing sm_75 fallback),
        // compile portable compute_80/compute_75 PTX so nvcuda.dll JIT-compiles natively!
        if comp_rc != 0 && major >= 7 {
            let _ = nvrtc_destroy(&mut prog);
            let _ = nvrtc_create(&mut prog, src_c.as_ptr(), name_c.as_ptr(), 0, ptr::null(), ptr::null());
            arch_flag = if major >= 8 { "compute_80" } else { "compute_75" }.to_string();
            let fb_arg = format!("--gpu-architecture={arch_flag}");
            let fb0 = CString::new(fb_arg.as_str()).unwrap();
            let fb_opts = [fb0.as_ptr(), opt1.as_ptr()];
            comp_rc = nvrtc_compile(prog, fb_opts.len() as c_int, fb_opts.as_ptr());
        }

        if comp_rc != 0 {
            let mut lsz: usize = 0;
            let _ = nvrtc_log_size(prog, &mut lsz);
            let mut log_buf = vec![0u8; lsz.max(1)];
            if lsz > 0 {
                let _ = nvrtc_log(prog, log_buf.as_mut_ptr() as *mut c_char);
            }
            let _ = nvrtc_destroy(&mut prog);
            let msg = String::from_utf8_lossy(&log_buf);
            return Err(format!("nvrtcCompileProgram({arch_flag}) failed rc={comp_rc}: {msg}"));
        }

        let mut binary: Vec<u8> = Vec::new();
        let mut loaded_cubin = false;
        if arch_flag.starts_with("--gpu-architecture=sm_") {
            if let (Some(get_sz), Some(get_bin)) = (nvrtc_get_cubin_size, nvrtc_get_cubin) {
                let mut sz: usize = 0;
                if get_sz(prog, &mut sz) == 0 && sz > 0 {
                    binary.resize(sz, 0);
                    if get_bin(prog, binary.as_mut_ptr() as *mut c_char) == 0 {
                        loaded_cubin = true;
                    }
                }
            }
        }
        if !loaded_cubin {
            let mut sz: usize = 0;
            let rc = nvrtc_get_ptx_size(prog, &mut sz);
            if rc != 0 || sz == 0 {
                let _ = nvrtc_destroy(&mut prog);
                return Err(format!("nvrtcGetPTXSize failed rc={rc}"));
            }
            binary.resize(sz, 0);
            let rc = nvrtc_get_ptx(prog, binary.as_mut_ptr() as *mut c_char);
            if rc != 0 {
                let _ = nvrtc_destroy(&mut prog);
                return Err(format!("nvrtcGetPTX failed rc={rc}"));
            }
        }
        let _ = nvrtc_destroy(&mut prog);

        let mut module: CuModule = ptr::null_mut();
        let rc = cu_module_load_data(&mut module, binary.as_ptr() as *const c_void);
        if rc != 0 || module.is_null() {
            return Err(format!("cuModuleLoadData failed rc={rc} (len={})", binary.len()));
        }

        let mode = if loaded_cubin { "native SASS CUBIN" } else { "PTX JIT" };
        Ok(GpuEngine {
            cu_launch_kernel,
            fn_w8_m1: load_fn(cu_module_get_fn, module, "w8a16_gemv_m1_bf16")?,
            fn_w8_m2: load_fn(cu_module_get_fn, module, "w8a16_gemv_m2_bf16")?,
            fn_w8_dequant: load_fn(cu_module_get_fn, module, "w8_dequant_bf16")?,
            fn_w8_swiglu_m1: load_fn(cu_module_get_fn, module, "w8a16_swiglu_m1_bf16")?,
            fn_w8_swiglu_m2: load_fn(cu_module_get_fn, module, "w8a16_swiglu_m2_bf16")?,
            fn_w8_lmhead_s1: load_fn(cu_module_get_fn, module, "w8a16_lmhead_argmax_s1")?,
            fn_w4_m1: load_fn(cu_module_get_fn, module, "w4a16_gemv_m1_bf16")?,
            fn_w4_m2: load_fn(cu_module_get_fn, module, "w4a16_gemv_m2_bf16")?,
            fn_w4_mb: load_fn(cu_module_get_fn, module, "w4a16_gemv_mb_bf16")?,
            fn_w4_dequant: load_fn(cu_module_get_fn, module, "w4_dequant_bf16")?,
            fn_w4_swiglu_m1: load_fn(cu_module_get_fn, module, "w4a16_swiglu_m1_bf16")?,
            fn_w4_swiglu_m2: load_fn(cu_module_get_fn, module, "w4a16_swiglu_m2_bf16")?,
            fn_w4_lmhead_s1: load_fn(cu_module_get_fn, module, "w4a16_lmhead_argmax_s1")?,
            fn_argmax_s2: load_fn(cu_module_get_fn, module, "argmax_reduce_s2")?,
            fn_rmsnorm: load_fn(cu_module_get_fn, module, "rmsnorm_bf16")?,
            fn_rmsnorm_k128: load_fn(cu_module_get_fn, module, "rmsnorm_k128_bf16")?,
            fn_rmsnorm_k2048: load_fn(cu_module_get_fn, module, "rmsnorm_k2048_bf16")?,
            fn_decode_advance: load_fn(cu_module_get_fn, module, "decode_advance_i64")?,
            arch_label: format!("sm_{major}{minor} ({mode}, v2, {} B)", binary.len()),
            _module: module,
        })
    }
}

// ---------------------------------------------------------------------------
// Lock-Free C ABI Exports

#[no_mangle]
pub extern "C" fn voice_gpu_init(
    nvrtc_dll_path: *const c_char,
    out_info: *mut c_char,
    out_info_len: usize,
) -> i32 {
    if nvrtc_dll_path.is_null() {
        write_err(out_info, out_info_len, "null nvrtc path");
        return -1;
    }
    let path_str = match unsafe { CStr::from_ptr(nvrtc_dll_path) }.to_str() {
        Ok(s) => s,
        Err(_) => {
            write_err(out_info, out_info_len, "invalid utf8 nvrtc path");
            return -2;
        }
    };

    if let Some(eng) = ENGINE.get() {
        write_err(out_info, out_info_len, &eng.arch_label);
        return 0;
    }
    let _guard = INIT_LOCK.lock().unwrap();
    if let Some(eng) = ENGINE.get() {
        write_err(out_info, out_info_len, &eng.arch_label);
        return 0;
    }
    match init_inner(path_str) {
        Ok(eng) => {
            write_err(out_info, out_info_len, &eng.arch_label);
            let _ = ENGINE.set(eng);
            0
        }
        Err(e) => {
            write_err(out_info, out_info_len, &e);
            -3
        }
    }
}

#[no_mangle]
pub extern "C" fn voice_gpu_w8a16_gemv_bf16(
    x_ptr: u64,
    w_ptr: u64,
    scale_ptr: u64,
    bias_ptr: u64,
    y_ptr: u64,
    m: i32,
    n: i32,
    k: i32,
    stream_ptr: u64,
) -> i32 {
    let Some(eng) = ENGINE.get() else { return -1 };
    let grid_x = ((n as u32) + 3) / 4;
    if grid_x == 0 || k <= 0 {
        return 0;
    }
    let mut p_x = x_ptr;
    let mut p_w = w_ptr;
    let mut p_s = scale_ptr;
    let mut p_b = bias_ptr;
    let mut p_y = y_ptr;
    let mut p_n = n;
    let mut p_k = k;
    let mut params: [*mut c_void; 7] = [
        &mut p_x as *mut u64 as *mut c_void,
        &mut p_w as *mut u64 as *mut c_void,
        &mut p_s as *mut u64 as *mut c_void,
        &mut p_b as *mut u64 as *mut c_void,
        &mut p_y as *mut u64 as *mut c_void,
        &mut p_n as *mut i32 as *mut c_void,
        &mut p_k as *mut i32 as *mut c_void,
    ];
    let func = if m == 2 { eng.fn_w8_m2 } else { eng.fn_w8_m1 };
    unsafe {
        (eng.cu_launch_kernel)(func, grid_x, 1, 1, 128, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
    }
}

#[no_mangle]
pub extern "C" fn voice_gpu_w8_dequant_bf16(
    w_ptr: u64,
    scale_ptr: u64,
    out_ptr: u64,
    n: i32,
    k: i32,
    stream_ptr: u64,
) -> i32 {
    let Some(eng) = ENGINE.get() else { return -1 };
    if n <= 0 || k <= 0 {
        return 0;
    }
    let block_x: u32 = 256;
    let cols = if (k & 7) == 0 { (k >> 3) as u32 } else { k as u32 };
    let grid_x = (cols + block_x - 1) / block_x;
    let grid_y = (n as u32).min(65535);
    let mut p_w = w_ptr;
    let mut p_s = scale_ptr;
    let mut p_o = out_ptr;
    let mut p_n = n;
    let mut p_k = k;
    let mut params: [*mut c_void; 5] = [
        &mut p_w as *mut u64 as *mut c_void,
        &mut p_s as *mut u64 as *mut c_void,
        &mut p_o as *mut u64 as *mut c_void,
        &mut p_n as *mut i32 as *mut c_void,
        &mut p_k as *mut i32 as *mut c_void,
    ];
    unsafe {
        (eng.cu_launch_kernel)(eng.fn_w8_dequant, grid_x, grid_y, 1, block_x, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
    }
}

#[no_mangle]
pub extern "C" fn voice_gpu_w4a16_gemv_bf16(
    x_ptr: u64,
    w_ptr: u64,
    scale_ptr: u64,
    bias_ptr: u64,
    y_ptr: u64,
    m: i32,
    n: i32,
    k: i32,
    stream_ptr: u64,
) -> i32 {
    let Some(eng) = ENGINE.get() else { return -1 };
    if m > 8 || (k & 127) != 0 {
        return -2;
    }
    let grid_x = ((n as u32) + 3) / 4;
    if grid_x == 0 || k <= 0 || m <= 0 {
        return 0;
    }
    let mut p_x = x_ptr;
    let mut p_w = w_ptr;
    let mut p_s = scale_ptr;
    let mut p_b = bias_ptr;
    let mut p_y = y_ptr;
    let mut p_m = m;
    let mut p_n = n;
    let mut p_k = k;

    if m == 1 || m == 2 {
        let mut params: [*mut c_void; 7] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
        ];
        let func = if m == 2 { eng.fn_w4_m2 } else { eng.fn_w4_m1 };
        unsafe {
            (eng.cu_launch_kernel)(func, grid_x, 1, 1, 128, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
        }
    } else {
        let mut params: [*mut c_void; 8] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_s as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_m as *mut i32 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
        ];
        unsafe {
            (eng.cu_launch_kernel)(eng.fn_w4_mb, grid_x, 1, 1, 128, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
        }
    }
}

#[no_mangle]
pub extern "C" fn voice_gpu_w4_dequant_bf16(
    w_ptr: u64,
    scale_ptr: u64,
    out_ptr: u64,
    n: i32,
    k: i32,
    stream_ptr: u64,
) -> i32 {
    let Some(eng) = ENGINE.get() else { return -1 };
    if (k & 127) != 0 {
        return -2;
    }
    if n <= 0 || k <= 0 {
        return 0;
    }
    let k8 = (k >> 3) as u32;
    let block_x: u32 = 256;
    let grid_x = (k8 + block_x - 1) / block_x;
    let grid_y = (n as u32).min(65535);
    let mut p_w = w_ptr;
    let mut p_s = scale_ptr;
    let mut p_o = out_ptr;
    let mut p_n = n;
    let mut p_k = k;
    let mut params: [*mut c_void; 5] = [
        &mut p_w as *mut u64 as *mut c_void,
        &mut p_s as *mut u64 as *mut c_void,
        &mut p_o as *mut u64 as *mut c_void,
        &mut p_n as *mut i32 as *mut c_void,
        &mut p_k as *mut i32 as *mut c_void,
    ];
    unsafe {
        (eng.cu_launch_kernel)(eng.fn_w4_dequant, grid_x, grid_y, 1, block_x, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
    }
}

#[no_mangle]
pub extern "C" fn voice_gpu_swiglu_bf16(
    x_ptr: u64,
    wg_ptr: u64,
    sg_ptr: u64,
    wu_ptr: u64,
    su_ptr: u64,
    y_ptr: u64,
    m: i32,
    n: i32,
    k: i32,
    bits: i32,
    stream_ptr: u64,
) -> i32 {
    let Some(eng) = ENGINE.get() else { return -1 };
    let grid_x = ((n as u32) + 3) / 4;
    if grid_x == 0 || k <= 0 {
        return 0;
    }
    let mut p_x = x_ptr;
    let mut p_wg = wg_ptr;
    let mut p_sg = sg_ptr;
    let mut p_wu = wu_ptr;
    let mut p_su = su_ptr;
    let mut p_y = y_ptr;
    let mut p_n = n;
    let mut p_k = k;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut u64 as *mut c_void,
        &mut p_wg as *mut u64 as *mut c_void,
        &mut p_sg as *mut u64 as *mut c_void,
        &mut p_wu as *mut u64 as *mut c_void,
        &mut p_su as *mut u64 as *mut c_void,
        &mut p_y as *mut u64 as *mut c_void,
        &mut p_n as *mut i32 as *mut c_void,
        &mut p_k as *mut i32 as *mut c_void,
    ];
    let func = match (bits, m) {
        (4, 2) => eng.fn_w4_swiglu_m2,
        (4, _) => eng.fn_w4_swiglu_m1,
        (_, 2) => eng.fn_w8_swiglu_m2,
        (_, _) => eng.fn_w8_swiglu_m1,
    };
    unsafe {
        (eng.cu_launch_kernel)(func, grid_x, 1, 1, 128, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
    }
}

#[no_mangle]
pub extern "C" fn voice_gpu_lmhead_argmax_bf16(
    x_ptr: u64,
    w_ptr: u64,
    scale_ptr: u64,
    tmp_vals_ptr: u64,
    tmp_idxs_ptr: u64,
    out_tok_ptr: u64,
    vocab: i32,
    k: i32,
    bits: i32,
    stream_ptr: u64,
) -> i32 {
    let Some(eng) = ENGINE.get() else { return -1 };
    let num_blks = ((vocab as u32) + 15) / 16;
    if num_blks == 0 || k <= 0 {
        return 0;
    }
    let mut p_x = x_ptr;
    let mut p_w = w_ptr;
    let mut p_s = scale_ptr;
    let mut p_tv = tmp_vals_ptr;
    let mut p_ti = tmp_idxs_ptr;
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
    let fn_s1 = if bits == 4 { eng.fn_w4_lmhead_s1 } else { eng.fn_w8_lmhead_s1 };
    let rc1 = unsafe {
        (eng.cu_launch_kernel)(fn_s1, num_blks, 1, 1, 128, 1, 1, 0, stream_ptr as CuStream, p1.as_mut_ptr(), ptr::null_mut())
    };
    if rc1 != 0 {
        return rc1;
    }

    let mut p_out = out_tok_ptr;
    let mut p_nb = num_blks as i32;
    let mut p2: [*mut c_void; 4] = [
        &mut p_tv as *mut u64 as *mut c_void,
        &mut p_ti as *mut u64 as *mut c_void,
        &mut p_out as *mut u64 as *mut c_void,
        &mut p_nb as *mut i32 as *mut c_void,
    ];
    unsafe {
        (eng.cu_launch_kernel)(eng.fn_argmax_s2, 1, 1, 1, 256, 1, 1, 0, stream_ptr as CuStream, p2.as_mut_ptr(), ptr::null_mut())
    }
}

#[no_mangle]
pub extern "C" fn voice_gpu_rmsnorm_bf16(
    x_ptr: u64,
    w_ptr: u64,
    y_ptr: u64,
    m: i32,
    k: i32,
    eps: f32,
    stream_ptr: u64,
) -> i32 {
    let Some(eng) = ENGINE.get() else { return -1 };
    if m <= 0 || k <= 0 {
        return 0;
    }
    let mut p_x = x_ptr;
    let mut p_w = w_ptr;
    let mut p_y = y_ptr;
    let mut p_m = m;
    let mut p_k = k;
    let mut p_e = eps;

    if k == 128 {
        let grid_x = ((m as u32) + 3) / 4;
        let mut params: [*mut c_void; 5] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_m as *mut i32 as *mut c_void,
            &mut p_e as *mut f32 as *mut c_void,
        ];
        unsafe {
            (eng.cu_launch_kernel)(eng.fn_rmsnorm_k128, grid_x, 1, 1, 128, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
        }
    } else if k == 2048 {
        let mut params: [*mut c_void; 4] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_e as *mut f32 as *mut c_void,
        ];
        unsafe {
            (eng.cu_launch_kernel)(eng.fn_rmsnorm_k2048, m as u32, 1, 1, 256, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
        }
    } else {
        let mut params: [*mut c_void; 5] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
            &mut p_e as *mut f32 as *mut c_void,
        ];
        unsafe {
            (eng.cu_launch_kernel)(eng.fn_rmsnorm, m as u32, 1, 1, 256, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
        }
    }
}

#[no_mangle]
pub extern "C" fn voice_gpu_decode_advance_i64(
    dec_next_ptr: u64,
    dec_tok_ptr: u64,
    dec_pos_ptr: u64,
    out_buf_ptr: u64,
    slot: i32,
    stream_ptr: u64,
) -> i32 {
    let Some(eng) = ENGINE.get() else { return -1 };
    let mut p_n = dec_next_ptr;
    let mut p_t = dec_tok_ptr;
    let mut p_p = dec_pos_ptr;
    let mut p_o = out_buf_ptr;
    let mut p_s = slot;
    let mut params: [*mut c_void; 5] = [
        &mut p_n as *mut u64 as *mut c_void,
        &mut p_t as *mut u64 as *mut c_void,
        &mut p_p as *mut u64 as *mut c_void,
        &mut p_o as *mut u64 as *mut c_void,
        &mut p_s as *mut i32 as *mut c_void,
    ];
    unsafe {
        (eng.cu_launch_kernel)(eng.fn_decode_advance, 1, 1, 1, 1, 1, 1, 0, stream_ptr as CuStream, params.as_mut_ptr(), ptr::null_mut())
    }
}
