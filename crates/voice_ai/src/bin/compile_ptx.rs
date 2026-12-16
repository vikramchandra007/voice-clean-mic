//! Pure-CPU Offline Portable PTX Compiler (`compile_ptx`).
//!
//! Uses `nvrtc64_*.dll` strictly on CPU (ZERO CUDA driver init, ZERO GPU context!) to pre-compile:
//! - `voice_ai::kernels::VOICE_AI_CUDA_KERNELS_SRC` -> `crates/voice_ai/ptx/voice_ai_compute75.ptx`
//! - `voice_nemotron`'s `NEMOTRON_CUDA_KERNELS_SRC` -> `crates/voice_nemotron/ptx/nemotron_compute75.ptx`
//!
//! Targeting virtual architecture `compute_75` (PTX `.target sm_75`), which Windows' signed
//! `C:\Windows\System32\nvcuda.dll` JIT-compiles natively across ALL NVIDIA RTX 20/30/40/50+
//! GPUs (Turing, Ampere, Ada, Hopper, Blackwell, and future architectures) with ZERO NVRTC DLL
//! required at runtime!

use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use voice_ai::cuda_driver::NvrtcCompiler;
use voice_ai::kernels::VOICE_AI_CUDA_KERNELS_SRC;

const VOICE_AI_EXPECTED_ENTRIES: &[&str] = &[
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
];

const NEMOTRON_EXPECTED_ENTRIES: &[&str] = &[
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
];

fn locate_nvrtc_dll(repo_root: &Path) -> Option<PathBuf> {
    if let Some(p) = NvrtcCompiler::discover_dll_path() {
        return Some(p);
    }
    let venv_torch_lib = repo_root
        .join("translator")
        .join(".venv")
        .join("Lib")
        .join("site-packages")
        .join("torch")
        .join("lib");
    if let Ok(rd) = fs::read_dir(&venv_torch_lib) {
        let mut matches: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| {
                        let low = n.to_ascii_lowercase();
                        low.starts_with("nvrtc64_")
                            && low.ends_with(".dll")
                            && !low.contains("builtins")
                            && !low.contains(".alt.")
                    })
            })
            .collect();
        matches.sort();
        if let Some(p) = matches.pop() {
            return Some(p);
        }
    }
    None
}

/// Extract a Rust `pub const <CONST_NAME>: &str = r#"... "#;` raw string literal from a `.rs` file.
fn extract_rust_raw_str_const(rs_path: &Path, const_name: &str) -> Result<String, String> {
    let text = fs::read_to_string(rs_path)
        .map_err(|e| format!("failed to read {}: {e}", rs_path.display()))?;
    let marker = format!("const {const_name}: &str = r#\"");
    let start = text
        .find(&marker)
        .ok_or_else(|| format!("could not find `{marker}` in {}", rs_path.display()))?
        + marker.len();
    let end_rel = text[start..]
        .find("\"#;")
        .ok_or_else(|| format!("unterminated raw string for `{const_name}` in {}", rs_path.display()))?;
    Ok(text[start..start + end_rel].to_string())
}

fn compile_and_verify_ptx(
    nvrtc: &NvrtcCompiler,
    cuda_src: &str,
    prog_name: &str,
    extra_opts: &[&str],
    out_path: &Path,
    expected_entries: &[&str],
) -> Result<(usize, usize), String> {
    let bin = nvrtc
        .compile_ptx(cuda_src, prog_name, "compute_75", extra_opts)
        .map_err(|e| format!("NVRTC compute_75 compile failed for {prog_name}: {e}"))?;
    if bin.is_cubin {
        return Err(format!("expected portable PTX for {prog_name}, got CUBIN"));
    }

    // Strip any trailing NUL bytes so the saved .ptx file is clean UTF-8 text;
    // CudaModule::load_ptx automatically appends the trailing NUL when calling cuModuleLoadData.
    let mut trimmed = bin.bytes;
    while trimmed.last() == Some(&0) {
        trimmed.pop();
    }
    let ptx_text = String::from_utf8(trimmed)
        .map_err(|e| format!("generated PTX for {prog_name} is not valid UTF-8: {e}"))?;

    if !ptx_text.contains(".version ") {
        return Err(format!("{prog_name} PTX missing `.version` header"));
    }
    if !ptx_text.contains(".target sm_75") {
        return Err(format!("{prog_name} PTX missing `.target sm_75` header"));
    }

    let entry_count = ptx_text
        .lines()
        .filter(|l| l.trim_start().starts_with(".visible .entry "))
        .count();
    for &name in expected_entries {
        let needle = format!(".visible .entry {name}(");
        let needle_ws = format!(".visible .entry {name} ");
        let needle_nl = format!(".visible .entry {name}\n");
        let needle_cr = format!(".visible .entry {name}\r");
        if !ptx_text.contains(&needle)
            && !ptx_text.contains(&needle_ws)
            && !ptx_text.contains(&needle_nl)
            && !ptx_text.contains(&needle_cr)
        {
            return Err(format!(
                "{prog_name} PTX missing expected kernel `.visible .entry {name}`"
            ));
        }
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(out_path, ptx_text.as_bytes())
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    Ok((ptx_text.len(), entry_count))
}

fn main() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = crate_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("crates/voice_ai must reside under <repo>/crates/voice_ai")
        .to_path_buf();

    let nvrtc_path = locate_nvrtc_dll(&repo_root).unwrap_or_else(|| {
        eprintln!(
            "ERROR: nvrtc64_*.dll not found (checked VOICE_NVRTC_DLL, CUDA_PATH\\bin, PATH, and translator/.venv/Lib/site-packages/torch/lib)"
        );
        process::exit(1);
    });
    println!("Loading NVRTC on CPU (zero CUDA context): {}", nvrtc_path.display());
    let nvrtc = NvrtcCompiler::load(&nvrtc_path).unwrap_or_else(|e| {
        eprintln!("ERROR: failed to load NVRTC DLL: {e}");
        process::exit(1);
    });

    // 1. Compile voice_ai::kernels::VOICE_AI_CUDA_KERNELS_SRC -> crates/voice_ai/ptx/voice_ai_compute75.ptx
    let voice_ai_out = crate_dir.join("ptx").join("voice_ai_compute75.ptx");
    let (ai_bytes, ai_entries) = compile_and_verify_ptx(
        &nvrtc,
        VOICE_AI_CUDA_KERNELS_SRC,
        "voice_ai_kernels.cu",
        &["--use_fast_math"],
        &voice_ai_out,
        VOICE_AI_EXPECTED_ENTRIES,
    )
    .unwrap_or_else(|e| {
        eprintln!("ERROR: {e}");
        process::exit(1);
    });
    println!(
        "OK voice_ai_compute75.ptx -> {} bytes, {} .visible .entry kernels (expected {}) [{}]",
        ai_bytes,
        ai_entries,
        VOICE_AI_EXPECTED_ENTRIES.len(),
        voice_ai_out.display()
    );

    // 2. Compile voice_nemotron::kernels::NEMOTRON_CUDA_KERNELS_SRC -> crates/voice_nemotron/ptx/nemotron_compute75.ptx
    // Strict IEEE FP32 math (NO --use_fast_math) matching NemotronKernels::compile_and_load!
    let nemotron_rs = repo_root
        .join("crates")
        .join("voice_nemotron")
        .join("src")
        .join("kernels.rs");
    let nemotron_src = extract_rust_raw_str_const(&nemotron_rs, "NEMOTRON_CUDA_KERNELS_SRC")
        .unwrap_or_else(|e| {
            eprintln!("ERROR: {e}");
            process::exit(1);
        });
    let nemotron_out = repo_root
        .join("crates")
        .join("voice_nemotron")
        .join("ptx")
        .join("nemotron_compute75.ptx");
    let (nemo_bytes, nemo_entries) = compile_and_verify_ptx(
        &nvrtc,
        &nemotron_src,
        "voice_nemotron_kernels.cu",
        &[],
        &nemotron_out,
        NEMOTRON_EXPECTED_ENTRIES,
    )
    .unwrap_or_else(|e| {
        eprintln!("ERROR: {e}");
        process::exit(1);
    });
    println!(
        "OK nemotron_compute75.ptx -> {} bytes, {} .visible .entry kernels (expected {}) [{}]",
        nemo_bytes,
        nemo_entries,
        NEMOTRON_EXPECTED_ENTRIES.len(),
        nemotron_out.display()
    );
}
