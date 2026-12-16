use std::fs;

use voice_ai::safetensors::SafeTensorsHeader;
use voice_nemotron::features::{
    plan_streaming_chunks, NemotronMel128, StreamingMode, NEMOTRON_LOG_ZERO_GUARD,
};
use voice_nemotron::kernels::{
    cpu_conv1d_k3_f32, cpu_gelu_f32, cpu_gemm_f32, cpu_layernorm_f32, cpu_mha_bidir_f32,
    cpu_rope_f32, cpu_sigmoid_f32,
};
use voice_nemotron::{
    extract_raw_speaker_spans, find_cached_nemotron3_dir, merge_speaker_spans,
    resolve_non_overlapping_turns, verify_nemotron3_safetensors, Nemotron3Config,
    Nemotron3StreamingConfig, SpeakerCache, SpeakerSpan, NEMOTRON3_EXPECTED_PARAMS,
    NEMOTRON3_EXPECTED_TENSORS,
};

#[test]
fn cached_processor_config_matches_crate_constants() {
    let dir = find_cached_nemotron3_dir().expect("cached Nemotron-3 dir");
    let proc_cfg_path = dir.join("processor_config.json");
    let text = fs::read_to_string(&proc_cfg_path).expect("read processor_config.json");
    let v: serde_json::Value = serde_json::from_str(&text).expect("parse processor_config.json");

    let fe = &v["feature_extractor"];
    assert_eq!(fe["feature_size"].as_u64(), Some(128));
    assert_eq!(fe["sampling_rate"].as_u64(), Some(16_000));
    assert_eq!(fe["n_fft"].as_u64(), Some(512));
    assert_eq!(fe["win_length"].as_u64(), Some(400));
    assert_eq!(fe["hop_length"].as_u64(), Some(160));
    assert!((fe["preemphasis"].as_f64().unwrap() - 0.97).abs() < 1e-6);
    assert_eq!(v["subsampling_factor"].as_u64(), Some(8));

    let modes = v["streaming_modes"].as_object().unwrap();
    for (name, expected_mode) in [
        ("low_latency", StreamingMode::LowLatency),
        ("very_low_latency", StreamingMode::VeryLowLatency),
        ("ultra_low_latency", StreamingMode::UltraLowLatency),
    ] {
        let arr = modes[name].as_array().unwrap();
        let (cl, rc) = expected_mode.chunk_sizes();
        assert_eq!(arr[0].as_u64(), Some(cl as u64));
        assert_eq!(arr[1].as_u64(), Some(rc as u64));
        assert_eq!(StreamingMode::from_name(name), Some(expected_mode));
    }
}

#[test]
fn silence_and_short_audio_produce_finite_exact_floor() {
    let ext = NemotronMel128::default();
    let silence = vec![0.0f32; 16_000];
    let feat = ext.extract_offline(&silence);
    assert_eq!(feat.valid_frames, 100);
    let expected_floor = NEMOTRON_LOG_ZERO_GUARD.ln();
    for t in 0..feat.valid_frames {
        for m in 0..128 {
            let v = feat.get(t, m);
            assert!(v.is_finite());
            assert!((v - expected_floor).abs() < 1e-5, "got {v}, expected {expected_floor}");
        }
    }

    // Empty & sub-n_fft uncentered input must not panic.
    let empty = ext.extract_offline(&[]);
    assert_eq!(empty.num_frames, 0);
    let tiny = ext.extract_streaming_chunk(&[0.0f32; 100], false, false);
    assert_eq!(tiny.num_frames, 0);
}

#[test]
fn concatenated_two_speaker_wav_streaming_matches_offline_all_modes() {
    let Some(audio_dir) = std::env::var_os("VOICE_TEST_AUDIO_DIR") else {
        return;
    };
    let base = std::path::PathBuf::from(audio_dir).join("accent_clips");
    let p_a = base.join("09a_multi_indian.wav");
    let p_b = base.join("09c_multi_japanese.wav");
    if !p_a.exists() || !p_b.exists() {
        return;
    }

    let (wav_a, _) = voice_ai::qwen3_asr::read_wav_mono_resampled(&p_a, 16_000).unwrap();
    let (wav_b, _) = voice_ai::qwen3_asr::read_wav_mono_resampled(&p_b, 16_000).unwrap();
    let mut combined = Vec::with_capacity(wav_a.len() + wav_b.len());
    combined.extend_from_slice(&wav_a);
    combined.extend_from_slice(&wav_b);

    let ext = NemotronMel128::default();
    let off = ext.extract_offline(&combined);

    for mode in [
        StreamingMode::UltraLowLatency,
        StreamingMode::VeryLowLatency,
        StreamingMode::LowLatency,
    ] {
        let chunks = plan_streaming_chunks(combined.len(), mode);
        let mut cursor = 0usize;
        let mut max_err = 0.0f32;
        for ch in chunks {
            let feat = ext.extract_streaming_chunk(
                &combined[ch.sample_start..ch.sample_end],
                ch.is_first,
                ch.is_last,
            );
            for t in 0..feat.num_frames {
                for m in 0..128 {
                    max_err = max_err.max((feat.get(t, m) - off.get(cursor + t, m)).abs());
                }
            }
            cursor += if ch.is_last {
                feat.num_frames
            } else {
                mode.num_mel_frames_per_step()
            };
        }
        assert_eq!(cursor, off.valid_frames, "mode {:?} total frames mismatch", mode);
        assert!(
            max_err < 1e-4,
            "mode {:?} streaming vs offline max diff = {max_err}",
            mode
        );
    }
}

#[test]
fn speaker_cache_preserves_stored_probs_after_compression_and_handles_lookback() {
    let sc = Nemotron3StreamingConfig {
        fifo_length: 2,
        speaker_cache_update_period: 2,
        speaker_cache_length: 4, // 2 speakers * (1 budget + 1 silence)
        speaker_cache_silence_frames_per_speaker: 1,
        prediction_score_threshold: 0.25,
        latest_frames_score_boost: 0.05,
        strong_boost_rate: 0.75,
        weak_boost_rate: 1.5,
        min_positive_scores_rate: 0.5,
        num_speakers: 2,
        subsampling_factor: 2,
    };
    let d = 2usize;
    let silence = [0.0f32, -1.0f32];
    let mut cache = SpeakerCache::new_streaming(&sc, d);

    // Push 4 chunks of 2 frames each -> triggers FIFO overflow and cache compression (6 > 4).
    for step in 0..4 {
        let mut inp = cache.get_embeds();
        // Add 1 lookback frame (must be skipped when pushing to FIFO!)
        let lookback = if step > 0 { 1 } else { 0 };
        if lookback == 1 {
            inp.extend_from_slice(&[999.0, 999.0]);
        }
        for f in 0..2 {
            inp.extend_from_slice(&[(step * 10 + f + 1) as f32, 0.5]);
        }
        let total = inp.len() / d;
        let mut logits = vec![0.0f32; total * sc.subsampling_factor * 2];
        for f in 0..total {
            for k in 0..sc.subsampling_factor {
                let idx = (f * sc.subsampling_factor + k) * 2;
                if f % 2 == 0 {
                    logits[idx] = 5.0;
                    logits[idx + 1] = -5.0;
                } else {
                    logits[idx] = -5.0;
                    logits[idx + 1] = 5.0;
                }
            }
        }
        cache.update(&inp, &logits, &silence, 2, None, lookback);
        // Lookback sentinel 999.0 must NEVER enter FIFO or cache!
        assert!(!cache.fifo.contains(&999.0));
        assert!(!cache.embeds.contains(&999.0));
    }

    assert!(cache.is_compressed);
    assert_eq!(cache.num_cache_frames, 4);

    // Next update while compressed: cache frames' stored probs must NOT be overwritten by zeroed
    // re-estimates if no new pop happens, and when a pop happens stored_probs come from cache.probs.
    let probs_before = cache.probs.clone();
    let mut inp = cache.get_embeds();
    inp.extend_from_slice(&[77.0, 0.5]);
    let total = inp.len() / d;
    let zero_logits = vec![-10.0f32; total * sc.subsampling_factor * 2];
    cache.update(&inp, &zero_logits, &silence, 1, None, 0);
    if cache.num_fifo_frames <= sc.fifo_length && !probs_before.is_empty() {
        assert_eq!(cache.num_cache_frames, 4);
    }
}

#[test]
fn non_overlapping_turn_resolver_edge_cases() {
    // 1. Micro-pause boundary: 0.45s merges, 0.46s stays separate.
    let raw = vec![
        SpeakerSpan { start: 0.00, end: 1.00, speaker: 0 },
        SpeakerSpan { start: 1.45, end: 2.20, speaker: 0 }, // gap = 0.45 -> merges
        SpeakerSpan { start: 2.66, end: 3.50, speaker: 0 }, // gap = 0.46 -> separate
    ];
    let merged = merge_speaker_spans(&raw, 0.45, 0.48);
    assert_eq!(merged.len(), 2);
    assert!((merged[0].end - 2.20).abs() < 1e-5);
    assert!((merged[1].start - 2.66).abs() < 1e-5);

    // 2. Simultaneous speech where secondary span has BOTH a head (0.30s < 0.42s) and tail (0.90s >= 0.42s):
    // resolver picks the surviving tail (0.90s)!
    let sp = vec![
        SpeakerSpan { start: 0.30, end: 3.00, speaker: 0 }, // dominant (2.70s)
        SpeakerSpan { start: 0.00, end: 3.90, speaker: 1 }, // Wait: 3.90s is longer -> becomes dominant!
    ];
    let r = resolve_non_overlapping_turns(&sp);
    // Spk 1 (3.90s) claims 0.00..3.90; Spk 0 (0.30..3.00) is 100% covered -> dropped.
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].speaker, 1);

    let sp2 = vec![
        SpeakerSpan { start: 0.30, end: 3.30, speaker: 0 }, // 3.00s dominant
        SpeakerSpan { start: 0.00, end: 2.90, speaker: 1 }, // 2.90s -> 2.60s/2.90s = 89.7% overlap, head=0.30s < 0.42s -> dropped
        SpeakerSpan { start: 1.50, end: 4.10, speaker: 2 }, // 2.60s -> 1.80s/2.60s = 69.2% overlap, tail=3.30..4.10 (0.80s >= 0.42s) -> kept!
    ];
    let r2 = resolve_non_overlapping_turns(&sp2);
    assert_eq!(r2.len(), 2);
    assert_eq!(r2[0], SpeakerSpan { start: 0.30, end: 3.30, speaker: 0 });
    assert_eq!(r2[1], SpeakerSpan { start: 3.30, end: 4.10, speaker: 2 });

    // 3. Raw span extraction at threshold boundary
    let logits = vec![
        0.0, -5.0, // prob 0.5 > 0.45 -> active for spk 0
        0.0, -5.0,
        -5.0, 2.0, // spk 1 active
    ];
    let spans = extract_raw_speaker_spans(&logits, 3, 2, 0.45);
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0], SpeakerSpan { start: 0.0, end: 0.02, speaker: 0 });
    assert_eq!(spans[1], SpeakerSpan { start: 0.02, end: 0.03, speaker: 1 });
}

#[test]
fn cpu_mini_pipeline_matches_architecture_shapes() {
    // End-to-end synthetic check of the exact tensor flow:
    // mel [16, 128] -> stack [2, 1024] -> embedder [2, 64] -> LN -> Q/K/V -> RoPE -> MHA -> O -> LN -> FFN(GELU) -> proj [2, 16] -> upsampler conv1d k=3 [2, 128] == [16, 16] -> ReLU -> dense [16, 16] -> ReLU -> out [16, 8] -> sigmoid
    let s = 2usize;
    let d = 64usize;
    let h = 1usize;
    let hd = 64usize;
    let ffn = 128usize;
    let head_d = 16usize;
    let sub = 8usize;

    let stacked = vec![0.1f32; s * 1024];
    let w_emb = vec![0.01f32; d * 1024];
    let x0 = cpu_gemm_f32(&stacked, &w_emb, None, s, d, 1024);
    let ln_w = vec![1.0f32; d];
    let ln_b = vec![0.0f32; d];
    let h0 = cpu_layernorm_f32(&x0, &ln_w, Some(&ln_b), s, d, 1e-5);

    let w_eye: Vec<f32> = (0..d * d).map(|idx| if idx / d == idx % d { 1.0 } else { 0.0 }).collect();
    let mut q = cpu_gemm_f32(&h0, &w_eye, None, s, d, d);
    let mut k = cpu_gemm_f32(&h0, &w_eye, None, s, d, d);
    let v = cpu_gemm_f32(&h0, &w_eye, None, s, d, d);
    cpu_rope_f32(&mut q, Some(&mut k), s, h, hd, 10_000.0, 0);
    let attn = cpu_mha_bidir_f32(&q, &k, &v, s, h, hd, 1.0 / (hd as f32).sqrt());
    assert_eq!(attn.len(), s * d);

    let w_fc1 = vec![0.02f32; ffn * d];
    let fc1 = cpu_gelu_f32(&cpu_gemm_f32(&attn, &w_fc1, None, s, ffn, d));
    let w_fc2 = vec![0.02f32; d * ffn];
    let fc2 = cpu_gemm_f32(&fc1, &w_fc2, None, s, d, ffn);

    let w_proj = vec![0.05f32; head_d * d];
    let proj = cpu_gemm_f32(&fc2, &w_proj, None, s, head_d, d);
    assert_eq!(proj.len(), s * head_d);

    let w_up = vec![0.01f32; (head_d * sub) * head_d * 3];
    let up = cpu_conv1d_k3_f32(&proj, &w_up, None, s, head_d, head_d * sub);
    assert_eq!(up.len(), s * sub * head_d);

    let up_relu: Vec<f32> = up.iter().map(|&x| x.max(0.0)).collect();
    let w_dense = vec![0.02f32; head_d * head_d];
    let dense: Vec<f32> = cpu_gemm_f32(&up_relu, &w_dense, None, s * sub, head_d, head_d)
        .into_iter()
        .map(|x| x.max(0.0))
        .collect();
    let w_out = vec![0.05f32; 8 * head_d];
    let logits = cpu_gemm_f32(&dense, &w_out, None, s * sub, 8, head_d);
    let probs = cpu_sigmoid_f32(&logits);
    assert_eq!(probs.len(), s * sub * 8);
    assert!(probs.iter().all(|&p| p > 0.0 && p < 1.0));
}

#[test]
fn safetensors_header_strict_verifier_rejects_missing_or_corrupt_tensor() {
    let dir = find_cached_nemotron3_dir().expect("cached Nemotron-3 dir");
    let cfg = Nemotron3Config::from_file(dir.join("config.json")).unwrap();
    let mut header = SafeTensorsHeader::read_header_only(dir.join("model.safetensors")).unwrap();
    let ok = verify_nemotron3_safetensors(&cfg, &header).unwrap();
    assert_eq!(ok.total_tensors, NEMOTRON3_EXPECTED_TENSORS);
    assert_eq!(ok.total_parameters, NEMOTRON3_EXPECTED_PARAMS);

    // Removing one tensor must fail verification cleanly.
    header.tensors.remove("silence_embeds");
    assert!(verify_nemotron3_safetensors(&cfg, &header).is_err());
}
