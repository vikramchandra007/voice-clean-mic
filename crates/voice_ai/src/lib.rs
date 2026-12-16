//! Pure-Rust Zero-Python AI Runtime Foundation for Voice.
//!
//! Modules:
//! - [`safetensors`]: Zero-dependency pure-Rust safetensors reader (file + mmap).
//! - [`pth_reader`]: Safe, non-executing pure-Rust PyTorch ZIP `.pth` tensor extractor.
//! - [`cuda_driver`]: Dynamic `nvcuda.dll` CUDA Driver API + NVRTC wrapper (all NVIDIA GPUs).
//! - [`kernels`]: Shared auditable portable CUDA C kernel suite (W8A16/W4A16 GEMV, fused SwiGLU,
//!   fused quantized `lm_head` argmax, RMSNorm, RoPE, GQA KV-cache attention, `decode_advance_i64`)
//!   and CPU weight quantizers (W8 per-channel & W4-MSE group-128).
//! - [`hymt`]: End-to-end `HY-MT1.5-1.8B` runtime (config, HunYuan template, tokenizer, W8A16
//!   backbone + W8 fused SwiGLU + W4-MSE `lm_head` argmax + `step4_graph` translator).
//! - [`qwen3_asr`]: Pure-Rust 128-bin Slaney log-Mel extractor, `Qwen3AsrConfig`, 707-tensor
//!   safetensors verifier, and exact `<|im_start|>` audio prompt formatter.
//! - [`vad_diar`]: Pure-Rust `tract-onnx` CPU inference for Silero VAD v5 and WeSpeaker CAM++_LM
//!   speaker voiceprints (with pure-Rust 80-bin Kaldi log-fbank extractor).

pub mod cohere_asr;
pub mod cuda_driver;
pub mod hymt;
pub mod kernels;
pub mod pth_reader;
pub mod qwen3_asr;
pub mod safetensors;
pub mod vad_diar;
