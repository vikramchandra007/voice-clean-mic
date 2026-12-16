//! Portable header-free CUDA C kernels (`sm_75..sm_120+`) for NVIDIA Nemotron-3-Diarization.
//!
//! Compiled at runtime via [`voice_ai::cuda_driver::NvrtcCompiler`] with native SASS CUBIN and
//! automatic portable PTX JIT fallback across Turing, Ampere, Ada, Hopper, and Blackwell GPUs.
//!
//! Implemented kernels (F32 activations, F32 & BF16 weights):
//! - `gemm_f32`: 16x16 shared-memory coalesced tiled GEMM `C = A * B^T + bias`
//! - `gemm_bf16w_f32`: 16x16 tiled GEMM with BF16 weights (`~189 MiB` model VRAM) & F32 accumulate
//! - `layernorm_f32`: Two-pass warp-reduced LayerNorm (`eps = 1e-5`)
//! - `rope_f32`: Half-split Rotary Positional Embedding (`theta = 10000.0`)
//! - `mha_bidir_f32`: Bidirectional 8-head online-softmax FlashAttention (`head_dim = 64`, `O(1)` scratch)
//! - `gelu_f32`: Exact erf GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`)
//! - `relu_f32`: ReLU activation for the classification head
//! - `conv1d_k3_f32` / `conv1d_k3_bf16w_f32`: Sub-pixel upsampler `Conv1d(192 -> 1536, k=3, pad=1)`
//! - `sigmoid_f32`: Elementwise sigmoid
//! - `residual_add_f32`: In-place residual addition `y += x`

use std::ffi::c_void;
use std::sync::Arc;

use voice_ai::cuda_driver::{
    force_nvrtc_enabled, CudaDevice, CudaError, CudaFunction, CudaModule, CudaStream, Dim3,
    LaunchConfig, NvrtcCompiler,
};

/// Pre-compiled portable `compute_75` (`.target sm_75`) PTX for all 11 Nemotron-3-Diarization
/// kernels (strict IEEE FP32 math, zero `--use_fast_math`). Loaded directly by `nvcuda.dll` with
/// ZERO NVRTC DLL required at runtime!
pub const NEMOTRON_PTX_COMPUTE75: &[u8] = include_bytes!("../ptx/nemotron_compute75.ptx");

/// Header-free portable CUDA C source for all Nemotron-3-Diarization GPU kernels.
pub const NEMOTRON_CUDA_KERNELS_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_all_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// ===========================================================================
// 1. Tiled Shared-Memory GEMM: C[M, N] = A[M, K] * B[N, K]^T + bias[N]
// ===========================================================================

__global__ void gemm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M,
    int N,
    int K
) {
    __shared__ float As[16][17];
    __shared__ float Bs[16][17];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row   = blockIdx.y * 16 + ty;
    const int col   = blockIdx.x * 16 + tx;
    const int b_row = blockIdx.x * 16 + ty;

    float acc = 0.0f;
    for (int t = 0; t < K; t += 16) {
        const int k_idx = t + tx;
        As[ty][tx] = (row < M && k_idx < K)
            ? A[(size_t)row * (size_t)K + (size_t)k_idx]
            : 0.0f;
        Bs[ty][tx] = (b_row < N && k_idx < K)
            ? B[(size_t)b_row * (size_t)K + (size_t)k_idx]
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(As[ty][i], Bs[tx][i], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        if (bias != nullptr) {
            acc += bias[col];
        }
        C[(size_t)row * (size_t)N + (size_t)col] = acc;
    }
}

__global__ void gemm_bf16w_f32(
    const float* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M,
    int N,
    int K
) {
    __shared__ float As[16][17];
    __shared__ float Bs[16][17];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row   = blockIdx.y * 16 + ty;
    const int col   = blockIdx.x * 16 + tx;
    const int b_row = blockIdx.x * 16 + ty;

    float acc = 0.0f;
    for (int t = 0; t < K; t += 16) {
        const int k_idx = t + tx;
        As[ty][tx] = (row < M && k_idx < K)
            ? A[(size_t)row * (size_t)K + (size_t)k_idx]
            : 0.0f;
        Bs[ty][tx] = (b_row < N && k_idx < K)
            ? bf16_to_f32(B[(size_t)b_row * (size_t)K + (size_t)k_idx])
            : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(As[ty][i], Bs[tx][i], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        if (bias != nullptr) {
            acc += bias[col];
        }
        C[(size_t)row * (size_t)N + (size_t)col] = acc;
    }
}

// ===========================================================================
// 2. LayerNorm (two-pass numerically stable mean & variance, 256 threads/row)
// ===========================================================================

__global__ void layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    const float* x_row = x + (size_t)row * (size_t)D;
    float* y_row = y + (size_t)row * (size_t)D;

    __shared__ float smem[32];

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        sum += x_row[d];
    }
    sum = warp_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; ++w) total += smem[w];
        smem[0] = total / (float)D;
    }
    __syncthreads();
    const float mean = smem[0];

    float var_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = x_row[d] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    var_sum = warp_sum(var_sum);
    if (lane == 0) smem[wid] = var_sum;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; ++w) total += smem[w];
        smem[0] = rsqrtf(total / (float)D + eps);
    }
    __syncthreads();
    const float inv_std = smem[0];

    for (int d = tid; d < D; d += blockDim.x) {
        float norm = (x_row[d] - mean) * inv_std;
        float val = norm * weight[d];
        if (bias != nullptr) val += bias[d];
        y_row[d] = val;
    }
}

// ===========================================================================
// 3. Half-Split Rotary Positional Embeddings (RoPE, theta = 10000.0)
// ===========================================================================

__global__ void rope_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    int seq_len,
    int num_heads,
    int head_dim,
    float theta,
    int pos_offset
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int i = threadIdx.x;
    const int half = head_dim >> 1;
    if (h >= num_heads || s >= seq_len || i >= half) return;

    const float inv_freq = expf(-logf(theta) * (float)(2 * i) / (float)head_dim);
    const float angle = (float)(s + pos_offset) * inv_freq;
    const float c = cosf(angle);
    const float sn = sinf(angle);

    const size_t base = ((size_t)s * (size_t)num_heads + (size_t)h) * (size_t)head_dim;

    const float q0 = q[base + i];
    const float q1 = q[base + i + half];
    q[base + i]        = fmaf(q0, c, -q1 * sn);
    q[base + i + half] = fmaf(q1, c,  q0 * sn);

    if (k != nullptr) {
        const float k0 = k[base + i];
        const float k1 = k[base + i + half];
        k[base + i]        = fmaf(k0, c, -k1 * sn);
        k[base + i + half] = fmaf(k1, c,  k0 * sn);
    }
}

// ===========================================================================
// 4. Bidirectional Multi-Head Self-Attention (1 warp / (head, query_pos))
// ===========================================================================

__global__ void mha_bidir_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int seq_len,
    int num_heads,
    int head_dim,
    float scale
) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int lane = threadIdx.x;
    if (h >= num_heads || qi >= seq_len || lane >= 32) return;

    const size_t stride = (size_t)num_heads * (size_t)head_dim;
    const size_t h_off = (size_t)h * (size_t)head_dim;
    const size_t q_base = (size_t)qi * stride + h_off;

    if (head_dim == 64) {
        const float q0 = Q[q_base + lane];
        const float q1 = Q[q_base + lane + 32];

        float m = 0.0f;
        float l = 0.0f;
        float o0 = 0.0f;
        float o1 = 0.0f;

        for (int ki = 0; ki < seq_len; ++ki) {
            const size_t kv_base = (size_t)ki * stride + h_off;
            float dot = fmaf(q0, K[kv_base + lane], q1 * K[kv_base + lane + 32]);
            dot = warp_all_sum(dot);
            const float score = dot * scale;

            const float v0 = V[kv_base + lane];
            const float v1 = V[kv_base + lane + 32];

            if (ki == 0) {
                m = score;
                l = 1.0f;
                o0 = v0;
                o1 = v1;
            } else {
                const float m_new = fmaxf(m, score);
                const float alpha = expf(m - m_new);
                const float p = expf(score - m_new);
                l = fmaf(l, alpha, p);
                o0 = fmaf(o0, alpha, p * v0);
                o1 = fmaf(o1, alpha, p * v1);
                m = m_new;
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        O[q_base + lane]      = o0 * inv_l;
        O[q_base + lane + 32] = o1 * inv_l;
    } else {
        // General fallback supporting any head_dim <= 256.
        float q_reg[8];
        float o_reg[8];
        int n_chunks = 0;
        for (int d = lane; d < head_dim; d += 32) {
            q_reg[n_chunks] = Q[q_base + d];
            o_reg[n_chunks] = 0.0f;
            n_chunks++;
        }

        float m = 0.0f;
        float l = 0.0f;

        for (int ki = 0; ki < seq_len; ++ki) {
            const size_t kv_base = (size_t)ki * stride + h_off;
            float dot = 0.0f;
            int c = 0;
            for (int d = lane; d < head_dim; d += 32) {
                dot = fmaf(q_reg[c], K[kv_base + d], dot);
                c++;
            }
            dot = warp_all_sum(dot);
            const float score = dot * scale;

            if (ki == 0) {
                m = score;
                l = 1.0f;
                c = 0;
                for (int d = lane; d < head_dim; d += 32) {
                    o_reg[c] = V[kv_base + d];
                    c++;
                }
            } else {
                const float m_new = fmaxf(m, score);
                const float alpha = expf(m - m_new);
                const float p = expf(score - m_new);
                l = fmaf(l, alpha, p);
                c = 0;
                for (int d = lane; d < head_dim; d += 32) {
                    o_reg[c] = fmaf(o_reg[c], alpha, p * V[kv_base + d]);
                    c++;
                }
                m = m_new;
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        int c = 0;
        for (int d = lane; d < head_dim; d += 32) {
            O[q_base + d] = o_reg[c] * inv_l;
            c++;
        }
    }
}

// ===========================================================================
// 5. Activations & Residual Add (GELU, ReLU, Sigmoid, Residual Add)
// ===========================================================================

__global__ void gelu_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = x[idx];
    y[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
}

__global__ void relu_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = x[idx];
    y[idx] = (v > 0.0f) ? v : 0.0f;
}

__global__ void sigmoid_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    y[idx] = 1.0f / (1.0f + expf(-x[idx]));
}

__global__ void residual_add_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    y[idx] += x[idx];
}

// ===========================================================================
// 6. Sub-Pixel Upsampler Conv1d (kernel_size = 3, padding = 1, stride = 1)
//    x: [seq_len, c_in], w: [c_out, c_in, 3], y: [seq_len, c_out]
// ===========================================================================

__global__ void conv1d_k3_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int seq_len,
    int c_in,
    int c_out
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int oc      = (blockIdx.x << 2) + warp_id;
    const int t       = blockIdx.y;
    if (oc >= c_out || t >= seq_len) return;

    const float* w_oc = w + (size_t)oc * (size_t)c_in * 3;
    const float* x_prev = (t > 0) ? (x + (size_t)(t - 1) * (size_t)c_in) : nullptr;
    const float* x_curr = x + (size_t)t * (size_t)c_in;
    const float* x_next = (t + 1 < seq_len) ? (x + (size_t)(t + 1) * (size_t)c_in) : nullptr;

    float acc = 0.0f;
    for (int ic = lane; ic < c_in; ic += 32) {
        const size_t wb = (size_t)ic * 3;
        if (x_prev != nullptr) acc = fmaf(x_prev[ic], w_oc[wb + 0], acc);
        acc = fmaf(x_curr[ic], w_oc[wb + 1], acc);
        if (x_next != nullptr) acc = fmaf(x_next[ic], w_oc[wb + 2], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[oc];
        y[(size_t)t * (size_t)c_out + (size_t)oc] = acc;
    }
}

__global__ void conv1d_k3_bf16w_f32(
    const float* __restrict__ x,
    const unsigned short* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int seq_len,
    int c_in,
    int c_out
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int oc      = (blockIdx.x << 2) + warp_id;
    const int t       = blockIdx.y;
    if (oc >= c_out || t >= seq_len) return;

    const unsigned short* w_oc = w + (size_t)oc * (size_t)c_in * 3;
    const float* x_prev = (t > 0) ? (x + (size_t)(t - 1) * (size_t)c_in) : nullptr;
    const float* x_curr = x + (size_t)t * (size_t)c_in;
    const float* x_next = (t + 1 < seq_len) ? (x + (size_t)(t + 1) * (size_t)c_in) : nullptr;

    float acc = 0.0f;
    for (int ic = lane; ic < c_in; ic += 32) {
        const size_t wb = (size_t)ic * 3;
        if (x_prev != nullptr) acc = fmaf(x_prev[ic], bf16_to_f32(w_oc[wb + 0]), acc);
        acc = fmaf(x_curr[ic], bf16_to_f32(w_oc[wb + 1]), acc);
        if (x_next != nullptr) acc = fmaf(x_next[ic], bf16_to_f32(w_oc[wb + 2]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[oc];
        y[(size_t)t * (size_t)c_out + (size_t)oc] = acc;
    }
}

} // extern "C"
"#;

/// Compiled CUDA kernel handles for Nemotron-3-Diarization.
pub struct NemotronKernels {
    _module: CudaModule,
    pub arch_target: String,
    pub is_cubin: bool,
    pub fn_gemm_f32: CudaFunction,
    pub fn_gemm_bf16w_f32: CudaFunction,
    pub fn_layernorm_f32: CudaFunction,
    pub fn_rope_f32: CudaFunction,
    pub fn_mha_bidir_f32: CudaFunction,
    pub fn_gelu_f32: CudaFunction,
    pub fn_relu_f32: CudaFunction,
    pub fn_sigmoid_f32: CudaFunction,
    pub fn_residual_add_f32: CudaFunction,
    pub fn_conv1d_k3_f32: CudaFunction,
    pub fn_conv1d_k3_bf16w_f32: CudaFunction,
}

impl NemotronKernels {
    fn from_module(
        module: CudaModule,
        arch_target: String,
        is_cubin: bool,
    ) -> Result<Self, CudaError> {
        Ok(Self {
            fn_gemm_f32: module.get_function("gemm_f32")?,
            fn_gemm_bf16w_f32: module.get_function("gemm_bf16w_f32")?,
            fn_layernorm_f32: module.get_function("layernorm_f32")?,
            fn_rope_f32: module.get_function("rope_f32")?,
            fn_mha_bidir_f32: module.get_function("mha_bidir_f32")?,
            fn_gelu_f32: module.get_function("gelu_f32")?,
            fn_relu_f32: module.get_function("relu_f32")?,
            fn_sigmoid_f32: module.get_function("sigmoid_f32")?,
            fn_residual_add_f32: module.get_function("residual_add_f32")?,
            fn_conv1d_k3_f32: module.get_function("conv1d_k3_f32")?,
            fn_conv1d_k3_bf16w_f32: module.get_function("conv1d_k3_bf16w_f32")?,
            arch_target,
            is_cubin,
            _module: module,
        })
    }

    /// Load the pre-compiled embedded portable `compute_75` PTX directly via `nvcuda.dll`
    /// with ZERO NVRTC DLL required at runtime.
    pub fn load_embedded_ptx(device: &Arc<CudaDevice>) -> Result<Self, CudaError> {
        let module = CudaModule::load_ptx(device, NEMOTRON_PTX_COMPUTE75)?;
        Self::from_module(module, "compute_75".to_string(), false)
    }

    /// Preferred runtime loader: loads embedded portable `compute_75` PTX directly via
    /// `nvcuda.dll` first, falling back to NVRTC ONLY when `VOICE_FORCE_NVRTC=1`.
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

    /// Compile [`NEMOTRON_CUDA_KERNELS_SRC`] via NVRTC for the active NVIDIA GPU (`sm_75..sm_120+`).
    pub fn compile_and_load(device: &CudaDevice, nvrtc: &NvrtcCompiler) -> Result<Self, CudaError> {
        let props = device.properties();
        // Compile with strict IEEE FP32 math (no --use_fast_math) for bit-accurate erf/exp/sin/cos.
        let compiled = nvrtc.compile_for_arch(
            NEMOTRON_CUDA_KERNELS_SRC,
            "voice_nemotron_kernels.cu",
            props.compute_major,
            props.compute_minor,
            &[],
        )?;
        let module = device.load_module(&compiled.bytes)?;
        Self::from_module(module, compiled.arch_target, compiled.is_cubin)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gemm_f32(
        &self,
        a: u64,
        b: u64,
        bias: u64,
        c: u64,
        m: i32,
        n: i32,
        k: i32,
        bf16_weights: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if m <= 0 || n <= 0 || k <= 0 {
            return Ok(());
        }
        let mut p_a = a;
        let mut p_b = b;
        let mut p_bias = bias;
        let mut p_c = c;
        let mut p_m = m;
        let mut p_n = n;
        let mut p_k = k;
        let mut args: [*mut c_void; 7] = [
            &mut p_a as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_bias as *mut u64 as *mut c_void,
            &mut p_c as *mut u64 as *mut c_void,
            &mut p_m as *mut i32 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(n as u32, 16), Dim3::ceil_div(m as u32, 16)),
            block: Dim3::d2(16, 16),
            shared_mem_bytes: 0,
        };
        let func = if bf16_weights {
            &self.fn_gemm_bf16w_f32
        } else {
            &self.fn_gemm_f32
        };
        unsafe { func.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_layernorm_f32(
        &self,
        x: u64,
        weight: u64,
        bias: u64,
        y: u64,
        m: i32,
        d: i32,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if m <= 0 || d <= 0 {
            return Ok(());
        }
        let mut p_x = x;
        let mut p_w = weight;
        let mut p_b = bias;
        let mut p_y = y;
        let mut p_m = m;
        let mut p_d = d;
        let mut p_eps = eps;
        let mut args: [*mut c_void; 7] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_m as *mut i32 as *mut c_void,
            &mut p_d as *mut i32 as *mut c_void,
            &mut p_eps as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d1(m as u32),
            block: Dim3::d1(256),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_layernorm_f32.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_f32(
        &self,
        q: u64,
        k: u64,
        seq_len: i32,
        num_heads: i32,
        head_dim: i32,
        theta: f32,
        pos_offset: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if seq_len <= 0 || num_heads <= 0 || head_dim <= 0 {
            return Ok(());
        }
        let mut p_q = q;
        let mut p_k = k;
        let mut p_s = seq_len;
        let mut p_h = num_heads;
        let mut p_hd = head_dim;
        let mut p_th = theta;
        let mut p_off = pos_offset;
        let mut args: [*mut c_void; 7] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_s as *mut i32 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_th as *mut f32 as *mut c_void,
            &mut p_off as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(num_heads as u32, seq_len as u32),
            block: Dim3::d1((head_dim / 2) as u32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_rope_f32.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mha_bidir_f32(
        &self,
        q: u64,
        k: u64,
        v: u64,
        o: u64,
        seq_len: i32,
        num_heads: i32,
        head_dim: i32,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if seq_len <= 0 || num_heads <= 0 || head_dim <= 0 {
            return Ok(());
        }
        let mut p_q = q;
        let mut p_k = k;
        let mut p_v = v;
        let mut p_o = o;
        let mut p_s = seq_len;
        let mut p_h = num_heads;
        let mut p_hd = head_dim;
        let mut p_sc = scale;
        let mut args: [*mut c_void; 8] = [
            &mut p_q as *mut u64 as *mut c_void,
            &mut p_k as *mut u64 as *mut c_void,
            &mut p_v as *mut u64 as *mut c_void,
            &mut p_o as *mut u64 as *mut c_void,
            &mut p_s as *mut i32 as *mut c_void,
            &mut p_h as *mut i32 as *mut c_void,
            &mut p_hd as *mut i32 as *mut c_void,
            &mut p_sc as *mut f32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(num_heads as u32, seq_len as u32),
            block: Dim3::d1(32),
            shared_mem_bytes: 0,
        };
        unsafe { self.fn_mha_bidir_f32.launch(cfg, stream, &mut args) }
    }

    pub fn launch_gelu_f32(
        &self,
        x: u64,
        y: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if n <= 0 {
            return Ok(());
        }
        let mut p_x = x;
        let mut p_y = y;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig::linear(n as u32, 256);
        unsafe { self.fn_gelu_f32.launch(cfg, stream, &mut args) }
    }

    pub fn launch_relu_f32(
        &self,
        x: u64,
        y: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if n <= 0 {
            return Ok(());
        }
        let mut p_x = x;
        let mut p_y = y;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig::linear(n as u32, 256);
        unsafe { self.fn_relu_f32.launch(cfg, stream, &mut args) }
    }

    pub fn launch_sigmoid_f32(
        &self,
        x: u64,
        y: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if n <= 0 {
            return Ok(());
        }
        let mut p_x = x;
        let mut p_y = y;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig::linear(n as u32, 256);
        unsafe { self.fn_sigmoid_f32.launch(cfg, stream, &mut args) }
    }

    pub fn launch_residual_add_f32(
        &self,
        y: u64,
        x: u64,
        n: i32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if n <= 0 {
            return Ok(());
        }
        let mut p_y = y;
        let mut p_x = x;
        let mut p_n = n;
        let mut args: [*mut c_void; 3] = [
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig::linear(n as u32, 256);
        unsafe { self.fn_residual_add_f32.launch(cfg, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_conv1d_k3_f32(
        &self,
        x: u64,
        w: u64,
        bias: u64,
        y: u64,
        seq_len: i32,
        c_in: i32,
        c_out: i32,
        bf16_weights: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if seq_len <= 0 || c_in <= 0 || c_out <= 0 {
            return Ok(());
        }
        let mut p_x = x;
        let mut p_w = w;
        let mut p_b = bias;
        let mut p_y = y;
        let mut p_s = seq_len;
        let mut p_ci = c_in;
        let mut p_co = c_out;
        let mut args: [*mut c_void; 7] = [
            &mut p_x as *mut u64 as *mut c_void,
            &mut p_w as *mut u64 as *mut c_void,
            &mut p_b as *mut u64 as *mut c_void,
            &mut p_y as *mut u64 as *mut c_void,
            &mut p_s as *mut i32 as *mut c_void,
            &mut p_ci as *mut i32 as *mut c_void,
            &mut p_co as *mut i32 as *mut c_void,
        ];
        let cfg = LaunchConfig {
            grid: Dim3::d2(Dim3::ceil_div(c_out as u32, 4), seq_len as u32),
            block: Dim3::d1(128),
            shared_mem_bytes: 0,
        };
        let func = if bf16_weights {
            &self.fn_conv1d_k3_bf16w_f32
        } else {
            &self.fn_conv1d_k3_f32
        };
        unsafe { func.launch(cfg, stream, &mut args) }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust CPU Reference Implementations (used for CPU & GPU cross-checks)

pub fn cpu_gemm_f32(a: &[f32], b: &[f32], bias: Option<&[f32]>, m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for row in 0..m {
        let a_row = &a[row * k..(row + 1) * k];
        for col in 0..n {
            let b_row = &b[col * k..(col + 1) * k];
            let mut acc = 0.0f32;
            for i in 0..k {
                acc = a_row[i].mul_add(b_row[i], acc);
            }
            if let Some(bv) = bias {
                acc += bv[col];
            }
            c[row * n + col] = acc;
        }
    }
    c
}

pub fn cpu_layernorm_f32(x: &[f32], w: &[f32], b: Option<&[f32]>, m: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0.0f32; m * d];
    for row in 0..m {
        let xr = &x[row * d..(row + 1) * d];
        let yr = &mut y[row * d..(row + 1) * d];
        let mean: f32 = xr.iter().sum::<f32>() / (d as f32);
        let var: f32 = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv_std = 1.0f32 / (var + eps).sqrt();
        for i in 0..d {
            let mut val = (xr[i] - mean) * inv_std * w[i];
            if let Some(bv) = b {
                val += bv[i];
            }
            yr[i] = val;
        }
    }
    y
}

pub fn cpu_rope_f32(
    q: &mut [f32],
    k: Option<&mut [f32]>,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    theta: f32,
    pos_offset: usize,
) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (-theta.ln() * (2 * i) as f32 / head_dim as f32).exp())
        .collect();
    let mut k_opt = k;
    for s in 0..seq_len {
        let pos = (s + pos_offset) as f32;
        for h in 0..num_heads {
            let base = (s * num_heads + h) * head_dim;
            for i in 0..half {
                let angle = pos * inv_freq[i];
                let c = angle.cos();
                let sn = angle.sin();
                let q0 = q[base + i];
                let q1 = q[base + i + half];
                q[base + i] = q0 * c - q1 * sn;
                q[base + i + half] = q1 * c + q0 * sn;
                if let Some(ref mut kv) = k_opt {
                    let k0 = kv[base + i];
                    let k1 = kv[base + i + half];
                    kv[base + i] = k0 * c - k1 * sn;
                    kv[base + i + half] = k1 * c + k0 * sn;
                }
            }
        }
    }
}

pub fn cpu_mha_bidir_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let stride = num_heads * head_dim;
    let mut out = vec![0.0f32; seq_len * stride];
    let mut scores = vec![0.0f32; seq_len];
    for qi in 0..seq_len {
        for h in 0..num_heads {
            let q_base = qi * stride + h * head_dim;
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq_len {
                let k_base = ki * stride + h * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[k_base + d];
                }
                let sc = dot * scale;
                scores[ki] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_e = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                sum_e += *sc;
            }
            let inv_sum = 1.0 / sum_e;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for ki in 0..seq_len {
                    let v_base = ki * stride + h * head_dim;
                    acc += (scores[ki] * inv_sum) * v[v_base + d];
                }
                out[q_base + d] = acc;
            }
        }
    }
    out
}

pub fn cpu_gelu_f32(x: &[f32]) -> Vec<f32> {
    // Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7) for pure-Rust reference.
    fn erf_approx(x: f64) -> f64 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                + 0.254829592)
                * t
                * (-ax * ax).exp();
        sign * y
    }
    x.iter()
        .map(|&v| {
            let vf = v as f64;
            (0.5 * vf * (1.0 + erf_approx(vf * std::f64::consts::FRAC_1_SQRT_2))) as f32
        })
        .collect()
}

pub fn cpu_conv1d_k3_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    seq_len: usize,
    c_in: usize,
    c_out: usize,
) -> Vec<f32> {
    let mut y = vec![0.0f32; seq_len * c_out];
    for t in 0..seq_len {
        for oc in 0..c_out {
            let mut acc = bias.map_or(0.0f32, |b| b[oc]);
            let w_oc = &w[oc * c_in * 3..(oc + 1) * c_in * 3];
            for ic in 0..c_in {
                let wb = ic * 3;
                if t > 0 {
                    acc += x[(t - 1) * c_in + ic] * w_oc[wb];
                }
                acc += x[t * c_in + ic] * w_oc[wb + 1];
                if t + 1 < seq_len {
                    acc += x[(t + 1) * c_in + ic] * w_oc[wb + 2];
                }
            }
            y[t * c_out + oc] = acc;
        }
    }
    y
}

pub fn cpu_sigmoid_f32(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| 1.0f32 / (1.0f32 + (-v).exp())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_kernel_source_exports_all_required_entrypoints() {
        for name in [
            "gemm_f32",
            "gemm_bf16w_f32",
            "layernorm_f32",
            "rope_f32",
            "mha_bidir_f32",
            "gelu_f32",
            "relu_f32",
            "conv1d_k3_f32",
            "conv1d_k3_bf16w_f32",
            "sigmoid_f32",
            "residual_add_f32",
        ] {
            assert!(
                NEMOTRON_CUDA_KERNELS_SRC.contains(&format!("__global__ void {name}(")),
                "missing CUDA kernel entrypoint {name}"
            );
        }
    }

    #[test]
    fn cpu_reference_ops_sanity() {
        // GEMM
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let b = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0]; // 2x3
        let c = cpu_gemm_f32(&a, &b, Some(&[0.5, -0.5]), 2, 2, 3);
        assert_eq!(c, vec![4.5, 1.5, 10.5, 4.5]);

        // LayerNorm
        let ln = cpu_layernorm_f32(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4], Some(&[0.0; 4]), 1, 4, 1e-5);
        let mean: f32 = ln.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5);

        // RoPE preserves L2 norm
        let mut q = (0..128).map(|i| ((i as f32) * 0.13).sin()).collect::<Vec<_>>();
        let norm_before: f32 = q.iter().map(|v| v * v).sum::<f32>().sqrt();
        cpu_rope_f32(&mut q, None, 2, 1, 64, 10_000.0, 0);
        let norm_after: f32 = q.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_before - norm_after).abs() < 1e-5);

        // GELU & Sigmoid
        let g = cpu_gelu_f32(&[-2.0, 0.0, 2.0]);
        assert!((g[0] - (-0.045_500_26)).abs() < 1e-5);
        assert_eq!(g[1], 0.0);
        assert!((g[2] - 1.954_499_7).abs() < 1e-5);

        let s = cpu_sigmoid_f32(&[-10.0, 0.0, 10.0]);
        assert!((s[1] - 0.5).abs() < 1e-6);

        // Conv1d k=3 center-tap identity
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // seq=3, c_in=2
        let mut w = vec![0.0f32; 2 * 2 * 3];
        w[0 * 6 + 0 * 3 + 1] = 1.0;
        w[1 * 6 + 1 * 3 + 1] = 1.0;
        let y = cpu_conv1d_k3_f32(&x, &w, None, 3, 2, 2);
        assert_eq!(y, x);
    }

    #[test]
    #[ignore = "Requires RTX GPU token from coordinator"]
    fn gpu_kernels_match_cpu_reference() {
        use voice_ai::cuda_driver::{CudaDevice, CudaDriver};
        use voice_ai::safetensors::f32_to_bf16;

        let driver = CudaDriver::load_and_init().expect("load CUDA driver");
        let dev = CudaDevice::new(driver, 0).expect("open GPU 0");
        let kernels = NemotronKernels::load_auto(&dev, None).expect("load embedded PTX kernels");
        let stream = dev.create_stream().expect("create stream");

        let f32_as_bytes = |v: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
        };
        let read_f32 = |buf: &voice_ai::cuda_driver::DeviceBuffer, len: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; len];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4) };
            buf.copy_to_host(dst).expect("DtoH");
            out
        };

        // 1. gemm_f32 + gemm_bf16w_f32 on non-tile-multiple shapes (M=19, N=37, K=65)
        let (m, n, k) = (19usize, 37usize, 65usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.031).sin()).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.017).cos()).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.02 - 0.3).collect();
        let ref_c = cpu_gemm_f32(&a, &b, Some(&bias), m, n, k);

        let d_a = dev.upload_bytes(f32_as_bytes(&a)).unwrap();
        let d_b = dev.upload_bytes(f32_as_bytes(&b)).unwrap();
        let d_bias = dev.upload_bytes(f32_as_bytes(&bias)).unwrap();
        let d_c = dev.alloc_bytes(m * n * 4).unwrap();
        kernels
            .launch_gemm_f32(
                d_a.device_ptr(),
                d_b.device_ptr(),
                d_bias.device_ptr(),
                d_c.device_ptr(),
                m as i32,
                n as i32,
                k as i32,
                false,
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let gpu_c = read_f32(&d_c, m * n);
        let max_gemm = ref_c
            .iter()
            .zip(&gpu_c)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_gemm < 1e-4, "gemm_f32 max diff = {max_gemm}");

        let b_bf16: Vec<u16> = b.iter().map(|&v| f32_to_bf16(v)).collect();
        let b_bf16_bytes =
            unsafe { std::slice::from_raw_parts(b_bf16.as_ptr() as *const u8, b_bf16.len() * 2) };
        let d_b16 = dev.upload_bytes(b_bf16_bytes).unwrap();
        kernels
            .launch_gemm_f32(
                d_a.device_ptr(),
                d_b16.device_ptr(),
                d_bias.device_ptr(),
                d_c.device_ptr(),
                m as i32,
                n as i32,
                k as i32,
                true,
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let gpu_c16 = read_f32(&d_c, m * n);
        let max_gemm16 = ref_c
            .iter()
            .zip(&gpu_c16)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_gemm16 < 5e-2, "gemm_bf16w_f32 max diff = {max_gemm16}");

        // 2. layernorm_f32 (M=11, D=512)
        let (lm, ld) = (11usize, 512usize);
        let lx: Vec<f32> = (0..lm * ld).map(|i| ((i as f32) * 0.07).sin() * 2.5).collect();
        let lw: Vec<f32> = (0..ld).map(|i| 0.8 + ((i as f32) * 0.01).cos() * 0.2).collect();
        let lb: Vec<f32> = (0..ld).map(|i| ((i as f32) * 0.02).sin() * 0.1).collect();
        let ref_ln = cpu_layernorm_f32(&lx, &lw, Some(&lb), lm, ld, 1e-5);
        let d_lx = dev.upload_bytes(f32_as_bytes(&lx)).unwrap();
        let d_lw = dev.upload_bytes(f32_as_bytes(&lw)).unwrap();
        let d_lb = dev.upload_bytes(f32_as_bytes(&lb)).unwrap();
        let d_ly = dev.alloc_bytes(lm * ld * 4).unwrap();
        kernels
            .launch_layernorm_f32(
                d_lx.device_ptr(),
                d_lw.device_ptr(),
                d_lb.device_ptr(),
                d_ly.device_ptr(),
                lm as i32,
                ld as i32,
                1e-5,
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let gpu_ln = read_f32(&d_ly, lm * ld);
        let max_ln = ref_ln
            .iter()
            .zip(&gpu_ln)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_ln < 1e-5, "layernorm_f32 max diff = {max_ln}");

        // 3. rope_f32 + mha_bidir_f32 (S=17, H=8, D=64)
        let (s_len, nh, hd) = (17usize, 8usize, 64usize);
        let mut rq: Vec<f32> = (0..s_len * nh * hd).map(|i| ((i as f32) * 0.05).sin()).collect();
        let mut rk: Vec<f32> = (0..s_len * nh * hd).map(|i| ((i as f32) * 0.04).cos()).collect();
        let rv: Vec<f32> = (0..s_len * nh * hd).map(|i| ((i as f32) * 0.03).sin()).collect();
        let d_rq = dev.upload_bytes(f32_as_bytes(&rq)).unwrap();
        let d_rk = dev.upload_bytes(f32_as_bytes(&rk)).unwrap();
        let d_rv = dev.upload_bytes(f32_as_bytes(&rv)).unwrap();
        let d_ro = dev.alloc_bytes(rq.len() * 4).unwrap();

        cpu_rope_f32(&mut rq, Some(&mut rk), s_len, nh, hd, 10_000.0, 0);
        let ref_attn = cpu_mha_bidir_f32(&rq, &rk, &rv, s_len, nh, hd, 1.0 / (hd as f32).sqrt());

        kernels
            .launch_rope_f32(
                d_rq.device_ptr(),
                d_rk.device_ptr(),
                s_len as i32,
                nh as i32,
                hd as i32,
                10_000.0,
                0,
                &stream,
            )
            .unwrap();
        kernels
            .launch_mha_bidir_f32(
                d_rq.device_ptr(),
                d_rk.device_ptr(),
                d_rv.device_ptr(),
                d_ro.device_ptr(),
                s_len as i32,
                nh as i32,
                hd as i32,
                1.0 / (hd as f32).sqrt(),
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let gpu_attn = read_f32(&d_ro, ref_attn.len());
        let max_attn = ref_attn
            .iter()
            .zip(&gpu_attn)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_attn < 1e-5, "rope+mha_bidir_f32 max diff = {max_attn}");

        // 4. conv1d_k3_f32 (S=9, c_in=192, c_out=32)
        let (cs, ci, co) = (9usize, 192usize, 32usize);
        let cx: Vec<f32> = (0..cs * ci).map(|i| ((i as f32) * 0.02).sin()).collect();
        let cw: Vec<f32> = (0..co * ci * 3).map(|i| ((i as f32) * 0.011).cos()).collect();
        let cb: Vec<f32> = (0..co).map(|i| (i as f32) * 0.01).collect();
        let ref_conv = cpu_conv1d_k3_f32(&cx, &cw, Some(&cb), cs, ci, co);
        let d_cx = dev.upload_bytes(f32_as_bytes(&cx)).unwrap();
        let d_cw = dev.upload_bytes(f32_as_bytes(&cw)).unwrap();
        let d_cb = dev.upload_bytes(f32_as_bytes(&cb)).unwrap();
        let d_cy = dev.alloc_bytes(cs * co * 4).unwrap();
        kernels
            .launch_conv1d_k3_f32(
                d_cx.device_ptr(),
                d_cw.device_ptr(),
                d_cb.device_ptr(),
                d_cy.device_ptr(),
                cs as i32,
                ci as i32,
                co as i32,
                false,
                &stream,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let gpu_conv = read_f32(&d_cy, cs * co);
        let max_conv = ref_conv
            .iter()
            .zip(&gpu_conv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_conv < 1e-4, "conv1d_k3_f32 max diff = {max_conv}");

        // 5. gelu_f32 & sigmoid_f32
        let gx: Vec<f32> = (-200..200).map(|i| i as f32 * 0.03).collect();
        let ref_gelu = cpu_gelu_f32(&gx);
        let ref_sig = cpu_sigmoid_f32(&gx);
        let d_gx = dev.upload_bytes(f32_as_bytes(&gx)).unwrap();
        let d_gy = dev.alloc_bytes(gx.len() * 4).unwrap();
        kernels
            .launch_gelu_f32(d_gx.device_ptr(), d_gy.device_ptr(), gx.len() as i32, &stream)
            .unwrap();
        stream.synchronize().unwrap();
        let gpu_gelu = read_f32(&d_gy, gx.len());
        let max_gelu = ref_gelu
            .iter()
            .zip(&gpu_gelu)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_gelu < 1e-5, "gelu_f32 max diff = {max_gelu}");

        kernels
            .launch_sigmoid_f32(d_gx.device_ptr(), d_gy.device_ptr(), gx.len() as i32, &stream)
            .unwrap();
        stream.synchronize().unwrap();
        let gpu_sig = read_f32(&d_gy, gx.len());
        let max_sig = ref_sig
            .iter()
            .zip(&gpu_sig)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_sig < 1e-6, "sigmoid_f32 max diff = {max_sig}");
    }

    #[test]
    fn embedded_compute75_ptx_contains_all_11_nemotron_entries() {
        let ptx = std::str::from_utf8(NEMOTRON_PTX_COMPUTE75)
            .expect("embedded nemotron_compute75.ptx must be valid UTF-8");
        assert!(ptx.len() > 5_000, "unexpectedly small embedded PTX: {} bytes", ptx.len());
        assert!(ptx.contains(".version "), "missing .version header");
        assert!(ptx.contains(".target sm_75"), "missing .target sm_75 header");
        let entry_count = ptx
            .lines()
            .filter(|l| l.trim_start().starts_with(".visible .entry "))
            .count();
        assert_eq!(entry_count, 11, "expected all 11 Nemotron kernel entries in embedded PTX");
        for name in [
            "gemm_f32",
            "gemm_bf16w_f32",
            "layernorm_f32",
            "rope_f32",
            "mha_bidir_f32",
            "gelu_f32",
            "relu_f32",
            "sigmoid_f32",
            "residual_add_f32",
            "conv1d_k3_f32",
            "conv1d_k3_bf16w_f32",
        ] {
            assert!(
                ptx.contains(&format!(".visible .entry {name}(")),
                "embedded Nemotron PTX missing kernel {name}"
            );
        }
    }
}
