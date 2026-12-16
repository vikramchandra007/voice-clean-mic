//! 100% Pure-Rust Zero-Python NVIDIA Nemotron-3-Diarization 8-Speaker Streaming EEND Runtime.
//!
//! Built on [`voice_ai::safetensors`] and [`voice_ai::cuda_driver`] with portable CUDA C kernels
//! targeting `sm_75..sm_120+` via NVRTC native SASS CUBIN + PTX JIT fallback.
//!
//! Modules:
//! - [`features`]: Exact pure-Rust [`features::NemotronMel128`] log-Mel feature extractor
//!   (`16 kHz`, preemphasis `0.97`, symmetric Hann `400`, radix-2 FFT `512`, `128` Slaney mel
//!   bins, `ln(mel + 2^-24)`, streaming `very_low_latency` `[6, 2]` chunking).
//! - [`kernels`]: Portable header-free CUDA C kernels (`gemm_f32`, `gemm_bf16w_f32`,
//!   `layernorm_f32`, `rope_f32`, `mha_bidir_f32`, `gelu_f32`, `relu_f32`, `conv1d_k3_f32`,
//!   `conv1d_k3_bf16w_f32`, `sigmoid_f32`, `residual_add_f32`).
//! - [`nemotron3`]: Complete 417-tensor [`nemotron3::Nemotron3Diarizer`], Arrival-Order
//!   [`nemotron3::SpeakerCache`] + FIFO streaming state, and non-overlapping turn resolver
//!   (`extract_speaker_segments`).

pub mod features;
pub mod kernels;
pub mod nemotron3;

pub use features::{
    MelFeatures, NemotronMel128, StreamingChunkSlice, StreamingMode, NEMOTRON_HOP_LENGTH,
    NEMOTRON_LOG_ZERO_GUARD, NEMOTRON_NUM_MELS, NEMOTRON_N_FFT, NEMOTRON_PREEMPHASIS,
    NEMOTRON_SAMPLE_RATE, NEMOTRON_SUBSAMPLING_FACTOR, NEMOTRON_WIN_LENGTH,
};
pub use kernels::{NemotronKernels, NEMOTRON_CUDA_KERNELS_SRC, NEMOTRON_PTX_COMPUTE75};
pub use nemotron3::{
    extract_raw_speaker_spans, find_cached_nemotron3_dir, merge_speaker_spans,
    resolve_non_overlapping_turns, verify_nemotron3_safetensors, Nemotron3AudioConfig,
    Nemotron3Config, Nemotron3Diarizer, Nemotron3HeadConfig, Nemotron3StreamingConfig,
    NemotronError, NemotronVerificationReport, SpeakerCache, SpeakerSpan, WeightPrecision,
    NEMOTRON3_DEFAULT_THRESHOLD, NEMOTRON3_EXPECTED_PARAMS, NEMOTRON3_EXPECTED_TENSORS,
};
