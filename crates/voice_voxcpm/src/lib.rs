//! 100% Pure-Rust Zero-Python VoxCPM2 48 kHz Voice Cloning Engine.
//!
//! Built on top of [`voice_ai`]'s zero-dependency `safetensors`, non-executing `pth_reader`,
//! dynamic `nvcuda.dll` + NVRTC `cuda_driver`, and W4-MSE / W8A16 weight quantizers.
//!
//! Modules:
//! - [`config`]: `VoxCpm2Config`, `AudioVaeConfig`, `VoxCpm2Tokenizer` (with exact
//!   `mask_multichar_chinese_tokens` single-char CJK splitting), and error types.
//! - [`weights`]: Exhaustive 577-tensor `model.safetensors` + 312-tensor `audiovae.pth`
//!   verifiers, CPU `weight_norm` pre-folding (`g * v / ||v||_2`), LongRoPE, FSQ, and CFM math.
//! - [`voxcpm_kernels`]: Portable header-free CUDA C kernels (`sm_75..sm_120+`) covering
//!   AudioVAEV2 FP32 convolutions/Snake1d + VoxCPM2 W4-MSE/W8A16 GEMV/GEMM/SwiGLU/RMSNorm/
//!   LongRoPE/GQA/CFM/FSQ, fully CUDA-Graph capturable.
//! - [`audiovae`]: Pure-Rust GPU [`audiovae::AudioVaeV2`] (`encode_16k`, `decode_48k`, and
//!   CUDA-Graphed stateful zero-click `decode_48k_streaming`).
//! - [`voxcpm2`]: Complete [`voxcpm2::VoxCpm2GpuEngine`] with the winning `#78` zero-degradation
//!   profile (**W4-MSE** on `base_lm`, `residual_lm`, `feat_encoder`; **W8A16** on
//!   `feat_decoder.estimator` and projections; `kv_max_len = 1024`; full CUDA Graphs) and
//!   streaming 48 kHz voice cloning (`encode_ref_16k`, `generate_streaming`).

pub mod audiovae;
pub mod config;
pub mod voxcpm2;
pub mod voxcpm_kernels;
pub mod weights;

pub use audiovae::AudioVaeV2;
pub use config::{
    AudioVaeConfig, AudioVaeError, VoxCpm2Config, VoxCpm2Error, VoxCpm2Tokenizer,
    DEFAULT_KV_MAX_LEN,
};
pub use voxcpm2::{
    PromptCacheMode, VoicePromptCache, VoxCpm2GpuEngine, VoxCpm2PromptCache, VoxCpm2Stats,
    VoxGenStats,
};
pub use voxcpm_kernels::VoxCpmKernels;
pub use weights::{
    verify_voxcpm2_safetensors, weight_norm_fold, AudioVaeWeightsCpu,
};

#[cfg(test)]
mod integration_tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Arc;
    use voice_ai::cuda_driver::{CudaDevice, CudaDriver};
    use voice_ai::qwen3_asr::read_wav_mono_resampled;
    use voice_ai::safetensors::find_hf_cached_file;
    use voice_ai::vad_diar::{cosine_similarity, CamPlusPlusExtractor};

    fn downsample_48k_to_16k(pcm_48k: &[f32]) -> Vec<f32> {
        let n = pcm_48k.len() / 3;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let c = i * 3 + 1;
            let get = |idx: isize| -> f32 {
                let cl = idx.clamp(0, (pcm_48k.len() as isize) - 1) as usize;
                pcm_48k[cl]
            };
            out.push(
                0.1 * get(c as isize - 2)
                    + 0.2 * get(c as isize - 1)
                    + 0.4 * get(c as isize)
                    + 0.2 * get(c as isize + 1)
                    + 0.1 * get(c as isize + 2),
            );
        }
        out
    }

    #[test]
    #[ignore = "GPU zero-NVRTC embedded compute_75 PTX load + VoxCPM2 CAM++ speaker timbre cosine (EN/JA/TH)"]
    fn gpu_voxcpm2_portable_ptx_and_campp_timbre_cosine() {
        let cfg_path = find_hf_cached_file("models--openbmb--VoxCPM2", "config.json")
            .expect("VoxCPM2 snapshot not found in HF cache");
        let snap_dir = cfg_path.parent().unwrap();
        let campp_path = find_hf_cached_file(
            "models--Wespeaker--wespeaker-voxceleb-campplus-LM",
            "voxceleb_CAM++_LM.onnx",
        )
        .expect("voxceleb_CAM++_LM.onnx not found in HF cache");

        let driver = CudaDriver::load_and_init().expect("load nvcuda.dll");
        let dev = CudaDevice::new(driver, 0).expect("open CUDA device 0");

        // 1. Verify statically embedded compute_75 PTX loads cleanly via nvcuda.dll with ZERO NVRTC
        let ptx_kernels = VoxCpmKernels::load_embedded_ptx(&dev)
            .expect("load embedded compute_75 PTX via nvcuda.dll");
        eprintln!(
            "[VoxCPM2 Embedded PTX] compute_75 PTX = {} bytes, loaded OK ({})",
            voxcpm_kernels::VOXCPM_PTX_COMPUTE75.len(),
            ptx_kernels.arch_target
        );
        drop(ptx_kernels);

        // 2. Load VoxCPM2 on GPU (zero-NVRTC embedded PTX + parallel CPU packing) and clone EN/JA/TH
        let t_load = std::time::Instant::now();
        let mut engine = VoxCpm2GpuEngine::load(Arc::clone(&dev), snap_dir, DEFAULT_KV_MAX_LEN)
            .expect("load VoxCpm2GpuEngine via embedded PTX");
        let load_s = t_load.elapsed().as_secs_f64();
        eprintln!(
            "[VoxCPM2 Embedded-PTX Fast Load] {:.2}s | alloc={:.1} MB",
            load_s,
            engine.allocated_vram_bytes() as f64 / (1024.0 * 1024.0)
        );

        let ref_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("before-after-samples")
            .join("6 DeepFilterNet demo clip - B after Voice.wav");
        let ref_16k = read_wav_mono_resampled(&ref_path, 16_000)
            .expect("read real reference wav")
            .0;
        let ref_clean_16k = voxcpm2::preprocess_ref_16k(&ref_16k);
        let prompt_cache = engine.encode_ref_16k(&ref_16k).expect("encode_ref_16k");

        engine.set_seed(7);
        let _ = engine
            .generate_48k("Warmup.", Some(&prompt_cache), 6, 2.0)
            .expect("warmup");

        let cases = [
            ("English", "Good morning, the pure Rust voice cloning engine is running live at forty eight kilohertz."),
            ("Japanese", "おはようございます。今日もよろしくお願いします。"),
            ("Thai", "สวัสดีครับ วันนี้อากาศดีมากเลยครับ"),
        ];
        let mut clips_16k = Vec::new();
        for (idx, &(lang, text)) in cases.iter().enumerate() {
            engine.set_seed(100 + idx as u64);
            let (pcm_48k, stats) = engine
                .generate_48k(text, Some(&prompt_cache), 6, 2.0)
                .expect("generate_48k");
            eprintln!(
                "[VoxCPM2 Optimized 48kHz {lang}] patches={} dur={:.2}s TTFA={:.1}ms total={:.1}ms RTF={:.3}",
                stats.patches_generated,
                stats.samples_48k as f64 / 48000.0,
                stats.ttfa_ms,
                stats.total_ms,
                stats.rtf
            );
            clips_16k.push((lang, downsample_48k_to_16k(&pcm_48k)));
        }
        drop(engine);

        // 3. Measure pure-Rust CAM++ speaker timbre cosine similarity
        let campp = CamPlusPlusExtractor::from_onnx_path(&campp_path).expect("load CAM++ ONNX");
        let ref_emb = campp
            .extract_embedding(&ref_clean_16k)
            .expect("extract ref CAM++ emb");
        let mut cos_sum = 0.0f32;
        let mut en_cos = 0.0f32;
        for (lang, wav16) in &clips_16k {
            let gen_emb = campp.extract_embedding(wav16).expect("extract gen CAM++ emb");
            let cos = cosine_similarity(&ref_emb, &gen_emb);
            cos_sum += cos;
            if *lang == "English" {
                en_cos = cos;
            }
            eprintln!("[CAM++ Timbre Cosine {lang}] cos={cos:.4}");
            assert!(
                cos > 0.15,
                "{lang}: CAM++ speaker timbre cosine unexpectedly low ({cos:.4})"
            );
        }
        let avg_cos = cos_sum / clips_16k.len() as f32;
        eprintln!("[CAM++ Timbre Cosine Average (EN/JA/TH)] avg_cos={avg_cos:.4} (EN same-lang={en_cos:.4})");
        assert!(
            en_cos > 0.35,
            "Same-language English CAM++ speaker timbre cosine too low ({en_cos:.4})"
        );
        assert!(
            avg_cos > 0.25,
            "Average EN/JA/TH CAM++ speaker timbre cosine too low ({avg_cos:.4})"
        );
    }
}
