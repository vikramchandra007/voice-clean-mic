//! Streaming Silero VAD v5 Endpointing State Machine (`VadEndpoint`).
//!
//! 100% pure-Rust port of `VadEndpoint` from `translator/worker.py`, built on top of
//! [`voice_ai::vad_diar::SileroVad`] (`0.171 ms/frame` CPU `tract-onnx`):
//! - 256 ms pre-roll (8 x 32 ms frames)
//! - Hysteresis (`start = 0.45`, `keep = 0.25`)
//! - Soft-AGC pre-gain (up to 6.5x / +15.5–16.3 dB when far-end speakers are quiet)
//! - Layer 1 Acoustic Speaker-Bleed Shield (raises ch=0 mic trigger threshold when `farend_rms >= 0.010`)
//! - Adaptive fast-trail endpointing (`320 ms` mic / `352 ms` incoming)
//! - Smart run-on monologue valley splitter (`5.28 s` soft / `6.88 s` hard)
//! - Periodic ~900 ms live draft emission
//! - Smart Early-Trigger Speculation (`speech_frames >= 12` & `clean_silence_frames == 5` = 160 ms)

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use voice_ai::vad_diar::{SileroVad, VadDiarError, SILERO_WINDOW_SAMPLES};

pub const ASR_RATE: usize = 16_000;
pub const VAD_WINDOW: usize = SILERO_WINDOW_SAMPLES; // 512 samples = 32 ms at 16 kHz
pub const PRE_ROLL_FRAMES: usize = 8; // 8 * 32 ms = 256 ms pre-roll

/// Silero VAD v5 ONNX model embedded directly into the binary so standalone `Voice.exe` works
/// from ANY working directory with zero external `assets/silero_vad.onnx` file required.
pub const EMBEDDED_SILERO_VAD_ONNX: &[u8] = include_bytes!("../../../assets/silero_vad.onnx");

/// Frame-level 16 kHz (512-sample / 32 ms) speech probability detector backend.
pub trait VadDetector: Send {
    /// Evaluate speech probability in `[0.0, 1.0]` for one 512-sample 16 kHz mono frame.
    fn process_frame_512(&mut self, frame_512: &[f32]) -> Result<f32, String>;
    /// Reset internal recurrent state.
    fn reset(&mut self);
}

impl VadDetector for SileroVad {
    fn process_frame_512(&mut self, frame_512: &[f32]) -> Result<f32, String> {
        SileroVad::process_frame_512(self, frame_512).map_err(|e| e.to_string())
    }

    fn reset(&mut self) {
        SileroVad::reset(self);
    }
}

/// Convenience newtype wrapper around [`SileroVad`] for ergonomic construction.
pub struct SileroVadDetector(pub SileroVad);

impl SileroVadDetector {
    pub fn from_onnx_path<P: AsRef<Path>>(path: P) -> Result<Self, VadDiarError> {
        Ok(Self(SileroVad::from_onnx_path(path)?))
    }

    pub fn from_onnx_bytes(bytes: &[u8]) -> Result<Self, VadDiarError> {
        Ok(Self(SileroVad::from_onnx_bytes(bytes)?))
    }

    /// Construct Silero VAD v5 directly from [`EMBEDDED_SILERO_VAD_ONNX`] (zero external files!).
    pub fn from_embedded() -> Result<Self, VadDiarError> {
        Self::from_onnx_bytes(EMBEDDED_SILERO_VAD_ONNX)
    }
}

impl VadDetector for SileroVadDetector {
    fn process_frame_512(&mut self, frame_512: &[f32]) -> Result<f32, String> {
        self.0.process_frame_512(frame_512).map_err(|e| e.to_string())
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

/// Lock-free atomic mirror of a channel's live VAD state so the worker thread can abort or
/// discard in-flight speculative ASR+MT the instant speech resumes.
#[derive(Debug, Default)]
pub struct VadLiveState {
    in_speech: AtomicBool,
    cur_utt_id: AtomicU64,
    speech_frames: AtomicUsize,
}

impl VadLiveState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[inline]
    pub fn update(&self, in_speech: bool, cur_utt_id: u64, speech_frames: usize) {
        self.cur_utt_id.store(cur_utt_id, Ordering::Release);
        self.speech_frames.store(speech_frames, Ordering::Release);
        self.in_speech.store(in_speech, Ordering::Release);
    }

    #[inline]
    pub fn in_speech(&self) -> bool {
        self.in_speech.load(Ordering::Acquire)
    }

    #[inline]
    pub fn cur_utt_id(&self) -> u64 {
        self.cur_utt_id.load(Ordering::Acquire)
    }

    #[inline]
    pub fn speech_frames(&self) -> usize {
        self.speech_frames.load(Ordering::Acquire)
    }

    /// True if the exact `(utt_id, spec_speech_frames)` utterance is still waiting silently or
    /// already finalized (i.e., speech did NOT resume and advance `speech_frames`).
    #[inline]
    pub fn is_speculation_still_valid(&self, utt_id: u64, spec_speech_frames: usize) -> bool {
        let in_sp = self.in_speech();
        let cur_id = self.cur_utt_id();
        let cur_sf = self.speech_frames();
        !(in_sp && cur_id == utt_id && cur_sf != spec_speech_frames)
    }
}

/// Events emitted by [`VadEndpoint`] while consuming 16 kHz audio frames.
#[derive(Debug, Clone)]
pub enum VadOutput {
    /// UI activity indicator transition (`"listening"` or `"idle"`).
    Stage { channel: u8, stage: &'static str },
    /// Per-frame RMS reading (used by ch=1 to feed Layer 1 Acoustic Speaker-Bleed Shield).
    FrameRms { channel: u8, rms: f32 },
    /// Live draft (`is_final = false`) or finalized utterance (`is_final = true`).
    Utterance {
        channel: u8,
        utt_id: u64,
        audio: Vec<f32>,
        is_final: bool,
        speech_frames: usize,
    },
    /// Smart Early-Trigger Speculation fired at 160 ms (5 frames) of unmistakable silence.
    Speculate {
        channel: u8,
        utt_id: u64,
        speech_frames: usize,
        audio: Vec<f32>,
    },
}

#[inline]
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Streaming Silero VAD v5 endpointer with pre-roll, hysteresis, Soft-AGC, Layer 1 speaker-bleed
/// shield, adaptive fast-trail endpointing, run-on valley splitting, and early-trigger speculation.
pub struct VadEndpoint {
    channel: u8,
    vad: Box<dyn VadDetector>,
    pending: Vec<f32>,
    pre_roll: VecDeque<Vec<f32>>,
    speech_chunks: Vec<Vec<f32>>,
    chunk_rms: Vec<f32>,
    chunk_prob: Vec<f32>,
    in_speech: bool,
    speech_frames: usize,
    silence_frames: usize,
    clean_silence_frames: usize,
    frames_since_draft: usize,
    spec_speech_frames: usize,
    cur_utt_id: u64,
    silence_ms: u32,
    speculation_enabled: bool,

    pub start_thresh: f32,
    pub keep_thresh: f32,
    pub start_rms: f32,
    pub keep_rms: f32,
    pub final_rms: f32,
    pub min_speech_frames: usize,
    pub soft_max_frames: usize,
    pub max_frames: usize,
    pub draft_interval_frames: usize,

    live_state: Arc<VadLiveState>,
}

impl VadEndpoint {
    /// Create a [`VadEndpoint`] backed by any [`VadDetector`] (e.g. [`SileroVad`] or a test mock).
    pub fn new(channel: u8, vad: Box<dyn VadDetector>) -> Self {
        Self {
            channel,
            vad,
            pending: Vec::new(),
            pre_roll: VecDeque::with_capacity(PRE_ROLL_FRAMES + 1),
            speech_chunks: Vec::new(),
            chunk_rms: Vec::new(),
            chunk_prob: Vec::new(),
            in_speech: false,
            speech_frames: 0,
            silence_frames: 0,
            clean_silence_frames: 0,
            frames_since_draft: 0,
            spec_speech_frames: 0,
            cur_utt_id: 0,
            silence_ms: 380,
            speculation_enabled: true,

            start_thresh: 0.45,
            keep_thresh: 0.25,
            start_rms: if channel == 0 { 0.0026 } else { 0.0020 },
            keep_rms: if channel == 0 { 0.0014 } else { 0.0012 },
            final_rms: if channel == 0 { 0.0024 } else { 0.0020 },
            min_speech_frames: 8,       // ~256 ms
            soft_max_frames: 165,       // ~5.28 s
            max_frames: 215,            // ~6.88 s hard cap
            draft_interval_frames: 28,  // ~900 ms

            live_state: VadLiveState::new(),
        }
    }

    /// Construct a production [`VadEndpoint`] directly from `assets/silero_vad.onnx`.
    pub fn from_silero_onnx<P: AsRef<Path>>(channel: u8, onnx_path: P) -> Result<Self, VadDiarError> {
        let silero = SileroVad::from_onnx_path(onnx_path)?;
        Ok(Self::new(channel, Box::new(silero)))
    }

    /// Construct a production [`VadEndpoint`] directly from the embedded [`EMBEDDED_SILERO_VAD_ONNX`]
    /// bytes so standalone `Voice.exe` runs from any directory without external asset files.
    pub fn from_embedded_silero(channel: u8) -> Result<Self, VadDiarError> {
        let silero = SileroVad::from_onnx_bytes(EMBEDDED_SILERO_VAD_ONNX)?;
        Ok(Self::new(channel, Box::new(silero)))
    }

    pub fn channel(&self) -> u8 {
        self.channel
    }

    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    pub fn cur_utt_id(&self) -> u64 {
        self.cur_utt_id
    }

    pub fn speech_frames(&self) -> usize {
        self.speech_frames
    }

    pub fn live_state(&self) -> Arc<VadLiveState> {
        Arc::clone(&self.live_state)
    }

    pub fn set_silence_ms(&mut self, ms: u32) {
        self.silence_ms = ms.clamp(200, 1200);
    }

    pub fn silence_ms(&self) -> u32 {
        self.silence_ms
    }

    pub fn set_speculation_enabled(&mut self, enabled: bool) {
        self.speculation_enabled = enabled;
    }

    /// Reset endpointing state and Silero recurrent hidden state. Returns `Some(Stage::idle)` if
    /// an active utterance was interrupted.
    pub fn reset(&mut self) -> Option<VadOutput> {
        self.vad.reset();
        self.pending.clear();
        self.pre_roll.clear();
        self.speech_chunks.clear();
        self.chunk_rms.clear();
        self.chunk_prob.clear();
        let was_speaking = self.in_speech;
        self.in_speech = false;
        self.speech_frames = 0;
        self.silence_frames = 0;
        self.clean_silence_frames = 0;
        self.frames_since_draft = 0;
        self.spec_speech_frames = 0;
        self.sync_live_state();
        if was_speaking {
            Some(VadOutput::Stage {
                channel: self.channel,
                stage: "idle",
            })
        } else {
            None
        }
    }

    #[inline]
    fn sync_live_state(&self) {
        self.live_state
            .update(self.in_speech, self.cur_utt_id, self.speech_frames);
    }

    /// Push little-endian signed 16-bit 16 kHz PCM bytes into the streaming endpointer.
    pub fn push_pcm16<F>(&mut self, pcm_bytes: &[u8], farend_rms: f32, alloc_id: &mut F) -> Vec<VadOutput>
    where
        F: FnMut() -> u64,
    {
        let mut samples = Vec::with_capacity(pcm_bytes.len() / 2);
        for chunk in pcm_bytes.chunks_exact(2) {
            let v = i16::from_le_bytes([chunk[0], chunk[1]]);
            samples.push(v as f32 * (1.0 / 32768.0));
        }
        self.push_f32(&samples, farend_rms, alloc_id)
    }

    /// Push 16 kHz mono `f32` samples into the streaming endpointer.
    pub fn push_f32<F>(&mut self, samples: &[f32], farend_rms: f32, alloc_id: &mut F) -> Vec<VadOutput>
    where
        F: FnMut() -> u64,
    {
        let mut outputs = Vec::new();
        if samples.is_empty() && self.pending.len() < VAD_WINDOW {
            return outputs;
        }
        self.pending.extend_from_slice(samples);
        let mut pos = 0usize;
        while self.pending.len() - pos >= VAD_WINDOW {
            let frame = self.pending[pos..pos + VAD_WINDOW].to_vec();
            pos += VAD_WINDOW;
            self.process_frame_internal(frame, farend_rms, alloc_id, &mut outputs);
        }
        if pos > 0 {
            self.pending.drain(..pos);
        }
        outputs
    }

    /// Process exactly one 512-sample (32 ms) 16 kHz frame directly.
    pub fn process_frame<F>(
        &mut self,
        frame: &[f32],
        farend_rms: f32,
        alloc_id: &mut F,
    ) -> Vec<VadOutput>
    where
        F: FnMut() -> u64,
    {
        if frame.len() == VAD_WINDOW && self.pending.is_empty() {
            let mut outputs = Vec::new();
            self.process_frame_internal(frame.to_vec(), farend_rms, alloc_id, &mut outputs);
            outputs
        } else {
            self.push_f32(frame, farend_rms, alloc_id)
        }
    }

    fn concat_chunks(chunks: &[Vec<f32>]) -> Vec<f32> {
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for c in chunks {
            out.extend_from_slice(c);
        }
        out
    }

    fn process_frame_internal<F>(
        &mut self,
        frame: Vec<f32>,
        farend_rms: f32,
        alloc_id: &mut F,
        outputs: &mut Vec<VadOutput>,
    ) where
        F: FnMut() -> u64,
    {
        let rms = compute_rms(&frame);
        outputs.push(VadOutput::FrameRms {
            channel: self.channel,
            rms,
        });

        // Layer 1 Acoustic Speaker-Bleed Shield:
        // When far-end callers are actively playing on speakers/headset (ch=1), raise mic trigger
        // threshold above acoustic bleed while keeping full sensitivity when speakers are quiet.
        let bleed_guard = self.channel == 0 && farend_rms >= 0.010;
        let eff_start_rms = if bleed_guard {
            self.start_rms.max(0.0085).max(farend_rms * 0.26)
        } else {
            self.start_rms
        };
        let eff_keep_rms = if bleed_guard {
            self.keep_rms.max(0.0055).max(farend_rms * 0.18)
        } else {
            self.keep_rms
        };

        let prob = if rms < 0.0005 || (bleed_guard && !self.in_speech && rms < eff_start_rms) {
            0.0
        } else {
            // Soft-AGC pre-gain (up to 6.5x / +16.3 dB when speakers are quiet; disabled during bleed!)
            let vad_gain = if bleed_guard {
                1.0
            } else {
                (0.06 / rms.max(0.006)).clamp(1.0, 6.5)
            };
            if vad_gain > 1.05 {
                let mut scaled = [0.0f32; VAD_WINDOW];
                for (dst, &src) in scaled.iter_mut().zip(frame.iter()) {
                    *dst = (src * vad_gain).clamp(-0.98, 0.98);
                }
                self.vad.process_frame_512(&scaled).unwrap_or(0.0)
            } else {
                self.vad.process_frame_512(&frame).unwrap_or(0.0)
            }
        };

        let sil_limit = ((self.silence_ms as f32 / 32.0).round() as usize).max(6);

        if !self.in_speech {
            if self.pre_roll.len() == PRE_ROLL_FRAMES {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(frame);
            if prob >= self.start_thresh && rms >= eff_start_rms {
                self.in_speech = true;
                self.cur_utt_id = alloc_id();
                self.speech_chunks = self.pre_roll.iter().cloned().collect();
                self.chunk_rms = self.speech_chunks.iter().map(|c| compute_rms(c)).collect();
                self.chunk_prob = vec![0.0; self.speech_chunks.len()];
                self.speech_frames = 1;
                self.silence_frames = 0;
                self.clean_silence_frames = 0;
                self.frames_since_draft = 0;
                self.spec_speech_frames = 0;
                self.sync_live_state();
                outputs.push(VadOutput::Stage {
                    channel: self.channel,
                    stage: "listening",
                });
            }
            return;
        }

        // Currently in speech
        self.speech_chunks.push(frame);
        self.chunk_rms.push(rms);
        self.chunk_prob.push(prob);

        if prob >= self.keep_thresh && rms >= eff_keep_rms {
            self.speech_frames += 1;
            self.silence_frames = 0;
            self.clean_silence_frames = 0;
            self.sync_live_state();
        } else {
            self.silence_frames += 1;
            if prob < 0.12 && rms < 0.0014_f32.max(eff_keep_rms) {
                self.clean_silence_frames += 1;
            } else {
                self.clean_silence_frames = 0;
            }
        }

        // Periodic live draft emission (~900 ms)
        self.frames_since_draft += 1;
        if self.silence_frames == 0
            && self.speech_frames >= 24
            && self.frames_since_draft >= self.draft_interval_frames
        {
            self.frames_since_draft = 0;
            let audio = Self::concat_chunks(&self.speech_chunks);
            outputs.push(VadOutput::Utterance {
                channel: self.channel,
                utt_id: self.cur_utt_id,
                audio,
                is_final: false,
                speech_frames: self.speech_frames,
            });
        }

        // Adaptive Fast-Trail Endpointing: finalize at 320 ms (mic) / 352 ms (incoming)
        // of unmistakable dead silence so rapid mid-sentence breaths never slice off word endings.
        let fast_frames: usize = if self.channel == 0 { 10 } else { 11 };
        let fast_trail_done = self.speech_frames >= 16
            && self.clean_silence_frames >= fast_frames
            && sil_limit > fast_frames;
        if self.silence_frames >= sil_limit || fast_trail_done {
            let trim_tail = self.silence_frames.saturating_sub(4);
            let keep_len = self.speech_chunks.len().saturating_sub(trim_tail);
            let valid = self.speech_frames >= self.min_speech_frames && keep_len > 0;
            let audio = if valid {
                Some(Self::concat_chunks(&self.speech_chunks[..keep_len]))
            } else {
                None
            };
            let utt_id = self.cur_utt_id;
            let final_speech_frames = self.speech_frames;

            self.in_speech = false;
            self.speech_chunks.clear();
            self.chunk_rms.clear();
            self.chunk_prob.clear();
            self.pre_roll.clear();
            self.speech_frames = 0;
            self.silence_frames = 0;
            self.clean_silence_frames = 0;
            self.spec_speech_frames = 0;
            self.vad.reset();
            self.sync_live_state();

            if let Some(a) = audio {
                if compute_rms(&a) >= self.final_rms {
                    outputs.push(VadOutput::Utterance {
                        channel: self.channel,
                        utt_id,
                        audio: a,
                        is_final: true,
                        speech_frames: final_speech_frames,
                    });
                    return;
                }
            }
            outputs.push(VadOutput::Stage {
                channel: self.channel,
                stage: "idle",
            });
            return;
        }

        // Smart Early-Trigger Speculation: at 160 ms (5 frames) of unmistakable silence,
        // emit speculative trigger keyed by (channel, utt_id, speech_frames).
        if self.speculation_enabled
            && self.speech_frames >= 12
            && self.clean_silence_frames == 5
            && self.spec_speech_frames != self.speech_frames
            && self.speech_chunks.len() < self.soft_max_frames
        {
            self.spec_speech_frames = self.speech_frames;
            let keep_len = if self.speech_chunks.len() > 3 {
                self.speech_chunks.len() - 3
            } else {
                self.speech_chunks.len()
            };
            if keep_len > 0 {
                let spec_audio = Self::concat_chunks(&self.speech_chunks[..keep_len]);
                if compute_rms(&spec_audio) >= self.final_rms {
                    outputs.push(VadOutput::Speculate {
                        channel: self.channel,
                        utt_id: self.cur_utt_id,
                        speech_frames: self.speech_frames,
                        audio: spec_audio,
                    });
                }
            }
        }

        // Smart run-on monologue splitter: >= 5.28 s soft valley cut, >= 6.88 s hard weighted-valley cap.
        let soft_valley_cut =
            self.speech_chunks.len() >= self.soft_max_frames && prob < 0.28 && rms < 0.018;
        if soft_valley_cut || self.speech_chunks.len() >= self.max_frames {
            let split_idx = if soft_valley_cut {
                self.speech_chunks.len() - 1
            } else {
                let len = self.chunk_rms.len();
                let search_start = len.saturating_sub(48).max(len / 2);
                let rms_slice = &self.chunk_rms[search_start..];
                let prob_slice = &self.chunk_prob[search_start..];
                let rms_max = rms_slice
                    .iter()
                    .copied()
                    .fold(0.0f32, f32::max)
                    + 1e-6;
                let mut best_rel = 0usize;
                let mut best_score = f32::INFINITY;
                for (i, (&r, &p)) in rms_slice.iter().zip(prob_slice.iter()).enumerate() {
                    let score = 0.6 * (r / rms_max) + 0.4 * p;
                    if score < best_score {
                        best_score = score;
                        best_rel = i;
                    }
                }
                search_start + best_rel
            };

            let tail_chunks = self.speech_chunks.split_off(split_idx);
            let tail_rms = self.chunk_rms.split_off(split_idx);
            let tail_prob = self.chunk_prob.split_off(split_idx);
            let head_chunks = std::mem::replace(&mut self.speech_chunks, tail_chunks);
            self.chunk_rms = tail_rms;
            self.chunk_prob = tail_prob;

            let utt_id = self.cur_utt_id;
            let split_speech_frames = self.speech_frames;
            self.cur_utt_id = alloc_id();
            self.frames_since_draft = 0;
            self.spec_speech_frames = 0;
            self.sync_live_state();

            if !head_chunks.is_empty() {
                let audio = Self::concat_chunks(&head_chunks);
                if compute_rms(&audio) >= self.final_rms {
                    outputs.push(VadOutput::Utterance {
                        channel: self.channel,
                        utt_id,
                        audio,
                        is_final: true,
                        speech_frames: split_speech_frames,
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Deterministic RMS-driven mock VAD detector for exact frame-by-frame CPU testing.
    struct EnergyMockVad {
        threshold: f32,
        last_seen_rms: Arc<std::sync::Mutex<Vec<f32>>>,
    }

    impl EnergyMockVad {
        fn new(threshold: f32) -> (Self, Arc<std::sync::Mutex<Vec<f32>>>) {
            let log = Arc::new(std::sync::Mutex::new(Vec::new()));
            (
                Self {
                    threshold,
                    last_seen_rms: Arc::clone(&log),
                },
                log,
            )
        }
    }

    impl VadDetector for EnergyMockVad {
        fn process_frame_512(&mut self, frame_512: &[f32]) -> Result<f32, String> {
            let r = compute_rms(frame_512);
            self.last_seen_rms.lock().unwrap().push(r);
            if r >= self.threshold {
                Ok(0.92)
            } else {
                Ok(0.02)
            }
        }

        fn reset(&mut self) {}
    }

    fn make_frame(amp: f32) -> Vec<f32> {
        vec![amp; VAD_WINDOW]
    }

    #[test]
    fn normal_finalize_fast_trail_and_speculative_hit() {
        let (mock, _) = EnergyMockVad::new(0.02);
        let mut vad = VadEndpoint::new(0, Box::new(mock));
        vad.set_silence_ms(450); // sil_limit = 14 > fast_frames (10 = 320 ms)
        let live = vad.live_state();

        let mut next_id = 1u64;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // 4 pre-roll silent frames
        for _ in 0..4 {
            let evs = vad.process_frame(&make_frame(0.0), 0.0, &mut alloc);
            assert!(evs.iter().all(|e| matches!(e, VadOutput::FrameRms { .. })));
        }

        // 18 speech frames (~576 ms)
        let mut saw_listening = false;
        for _ in 0..18 {
            for ev in vad.process_frame(&make_frame(0.10), 0.0, &mut alloc) {
                if matches!(ev, VadOutput::Stage { channel: 0, stage: "listening" }) {
                    saw_listening = true;
                }
            }
        }
        assert!(saw_listening);
        assert!(live.in_speech());
        assert_eq!(live.speech_frames(), 18);

        // 5 clean silence frames (160 ms) -> MUST emit Smart Early-Trigger Speculation!
        let mut spec_event = None;
        for _ in 0..5 {
            for ev in vad.process_frame(&make_frame(0.0), 0.0, &mut alloc) {
                if let VadOutput::Speculate { channel, utt_id, speech_frames, audio } = ev {
                    spec_event = Some((channel, utt_id, speech_frames, audio.len()));
                }
            }
        }
        let (sc, sid, ssf, slen) = spec_event.expect("expected speculative trigger at 160 ms silence");
        assert_eq!((sc, sid, ssf), (0, 1, 18));
        assert!(slen > 18 * VAD_WINDOW);
        assert!(live.is_speculation_still_valid(sid, ssf));

        // 5 more clean silence frames (total 10 = 320 ms mic fast-trail) -> finalizes with EXACT same key -> HIT!
        let mut final_event = None;
        for _ in 0..5 {
            for ev in vad.process_frame(&make_frame(0.0), 0.0, &mut alloc) {
                if let VadOutput::Utterance { channel, utt_id, is_final: true, speech_frames, .. } = ev {
                    final_event = Some((channel, utt_id, speech_frames));
                }
            }
        }
        let (fc, fid, fsf) = final_event.expect("expected fast-trail finalize at 320 ms");
        assert_eq!((fc, fid, fsf), (sc, sid, ssf), "speculative key must match final utterance for HIT");
        assert!(!live.in_speech());
    }

    #[test]
    fn mid_sentence_200ms_hesitation_invalidates_speculation_to_miss() {
        let (mock, _) = EnergyMockVad::new(0.02);
        let mut vad = VadEndpoint::new(0, Box::new(mock));
        vad.set_silence_ms(450);
        let live = vad.live_state();
        let mut next_id = 10u64;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // 14 speech frames
        for _ in 0..14 {
            vad.process_frame(&make_frame(0.10), 0.0, &mut alloc);
        }

        // 6 silence frames (~192 ms ≈ 200 ms hesitation): triggers speculation on frame 5 (sf=14)
        let mut spec_sf = None;
        for _ in 0..6 {
            for ev in vad.process_frame(&make_frame(0.0), 0.0, &mut alloc) {
                if let VadOutput::Speculate { utt_id, speech_frames, .. } = ev {
                    assert_eq!(utt_id, 10);
                    spec_sf = Some(speech_frames);
                }
            }
        }
        let spec_sf = spec_sf.expect("speculation should fire at 160 ms");
        assert_eq!(spec_sf, 14);
        assert!(live.is_speculation_still_valid(10, spec_sf));

        // Speaker resumes talking after 200 ms hesitation for 6 more frames -> INVALIDATES speculation immediately!
        for _ in 0..6 {
            vad.process_frame(&make_frame(0.10), 0.0, &mut alloc);
        }
        assert!(
            !live.is_speculation_still_valid(10, spec_sf),
            "resumed speech must invalidate active speculation immediately"
        );
        assert_eq!(live.speech_frames(), 20);

        // Now complete silence for 10 frames (320 ms) -> finalizes with sf=20 != 14 (MISS!)
        let mut final_sf = None;
        for _ in 0..10 {
            for ev in vad.process_frame(&make_frame(0.0), 0.0, &mut alloc) {
                if let VadOutput::Utterance { utt_id, is_final: true, speech_frames, .. } = ev {
                    assert_eq!(utt_id, 10);
                    final_sf = Some(speech_frames);
                }
            }
        }
        assert_eq!(final_sf, Some(20));
        assert_ne!(final_sf.unwrap(), spec_sf, "resumed speech must cause speculative MISS");
    }

    #[test]
    fn run_on_monologue_soft_valley_and_hard_cap_split() {
        // 1. Soft valley split at >= 165 frames (5.28 s)
        let (mock, _) = EnergyMockVad::new(0.02);
        let mut vad = VadEndpoint::new(1, Box::new(mock));
        let mut next_id = 1u64;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        let mut drafts = 0usize;
        for _ in 0..165 {
            for ev in vad.process_frame(&make_frame(0.10), 0.0, &mut alloc) {
                if matches!(ev, VadOutput::Utterance { is_final: false, .. }) {
                    drafts += 1;
                }
            }
        }
        assert!(drafts >= 4, "expected periodic ~900 ms drafts during long monologue, got {drafts}");

        // Next frame is a quiet breath dip (rms=0.002 < 0.018, boosted 0.013 < 0.02 -> prob=0.02 < 0.28)
        // -> instant soft valley split!
        let split_evs = vad.process_frame(&make_frame(0.002), 0.0, &mut alloc);
        let soft_split = split_evs.iter().find_map(|ev| match ev {
            VadOutput::Utterance { utt_id, is_final: true, audio, .. } => Some((*utt_id, audio.len())),
            _ => None,
        });
        assert!(soft_split.is_some(), "expected soft valley split at >= 165 frames");
        assert_eq!(soft_split.unwrap().0, 1);
        assert_eq!(vad.cur_utt_id(), 2, "monologue continuation must advance to new utt_id");

        // 2. Hard cap weighted-valley split at 215 frames (6.88 s) even with continuous loud speech
        let (mock2, _) = EnergyMockVad::new(0.02);
        let mut vad2 = VadEndpoint::new(0, Box::new(mock2));
        let mut hard_split_len = None;
        for i in 0..220 {
            // Put a deliberate relative dip at frame 190 (still >= 0.025 so soft cut won't trigger)
            let amp = if i == 190 { 0.025 } else { 0.12 };
            for ev in vad2.process_frame(&make_frame(amp), 0.0, &mut alloc) {
                if let VadOutput::Utterance { is_final: true, audio, .. } = ev {
                    hard_split_len = Some(audio.len() / VAD_WINDOW);
                }
            }
            if hard_split_len.is_some() {
                break;
            }
        }
        let cut_frames = hard_split_len.expect("expected hard-cap split at max_frames=215");
        assert!(
            (185..=200).contains(&cut_frames),
            "hard cap should cut right at the lowest-energy valley around frame 190, got {cut_frames}"
        );
    }

    #[test]
    fn layer1_acoustic_bleed_shield_and_soft_agc() {
        let (mock, seen_rms) = EnergyMockVad::new(0.03);
        let mut vad = VadEndpoint::new(0, Box::new(mock));
        let mut next_id = 1u64;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // Case A: Far-end caller loud (farend_rms = 0.08 -> eff_start_rms = 0.08 * 0.26 = 0.0208)
        // Acoustic bleed on mic at rms=0.015 MUST be blocked (and Soft-AGC bypassed -> VAD not even called!)
        for _ in 0..10 {
            vad.process_frame(&make_frame(0.015), 0.08, &mut alloc);
        }
        assert!(!vad.in_speech(), "Layer 1 bleed shield must block quiet speaker bleed on mic");
        assert!(seen_rms.lock().unwrap().is_empty(), "blocked bleed frames must skip VAD inference");

        // Case B: Speakers go quiet (farend_rms = 0.0) -> quiet user speech (rms=0.008) gets Soft-AGC
        // boost (gain = 0.06/0.008 = 6.5x capped -> boosted rms ~0.052 >= 0.03) and triggers immediately!
        vad.process_frame(&make_frame(0.008), 0.0, &mut alloc);
        assert!(vad.in_speech(), "Soft-AGC must boost quiet mic speech when speakers are silent");
        let boosted = *seen_rms.lock().unwrap().last().unwrap();
        assert!(boosted > 0.045, "expected Soft-AGC boosted frame rms > 0.045, got {boosted}");
    }

    #[test]
    fn real_silero_onnx_vad_endpoint_cpu() {
        let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = crate_dir.parent().and_then(|p| p.parent());
        let Some(root) = root else { return };
        let onnx_path = root.join("assets").join("silero_vad.onnx");
        if !onnx_path.is_file() {
            return;
        }
        let mut vad = VadEndpoint::from_silero_onnx(0, &onnx_path)
            .expect("load real silero_vad.onnx on CPU");
        let mut id = 1u64;
        let mut alloc = || {
            let v = id;
            id += 1;
            v
        };
        // Silence must stay idle
        let zeros = vec![0.0f32; VAD_WINDOW * 10];
        let evs = vad.push_f32(&zeros, 0.0, &mut alloc);
        assert!(!vad.in_speech());
        assert!(evs.iter().all(|e| matches!(e, VadOutput::FrameRms { .. })));

        // Real speech clip + trailing silence must trigger listening, speculation, and finalization on CPU!
        let sample_wav = root
            .join("before-after-samples")
            .join("6 DeepFilterNet demo clip - B after Voice.wav");
        if sample_wav.is_file() {
            if let Ok((pcm_16k, _)) = voice_ai::qwen3_asr::read_wav_mono_resampled(&sample_wav, 16_000) {
                let clip_len = pcm_16k.len().min(ASR_RATE * 3);
                let mut stream = pcm_16k[..clip_len].to_vec();
                stream.extend(vec![0.0f32; ASR_RATE]); // 1.0s clean silence tail
                let out = vad.push_f32(&stream, 0.0, &mut alloc);
                let saw_listening = out
                    .iter()
                    .any(|e| matches!(e, VadOutput::Stage { stage: "listening", .. }));
                let saw_final = out
                    .iter()
                    .any(|e| matches!(e, VadOutput::Utterance { is_final: true, .. }));
                assert!(saw_listening, "real Silero ONNX VAD should enter listening on speech WAV");
                assert!(saw_final, "real Silero ONNX VAD should finalize speech WAV after silence tail");
            }
        }
    }

    #[test]
    fn embedded_silero_vad_loads_from_bytes_and_runs_cpu_inference() {
        assert!(
            EMBEDDED_SILERO_VAD_ONNX.len() > 100_000,
            "embedded silero_vad.onnx unexpectedly small: {} bytes",
            EMBEDDED_SILERO_VAD_ONNX.len()
        );
        let mut vad = VadEndpoint::from_embedded_silero(0)
            .expect("construct VadEndpoint from embedded silero_vad.onnx bytes");
        let mut id = 1u64;
        let mut alloc = || {
            let v = id;
            id += 1;
            v
        };
        let zeros = vec![0.0f32; VAD_WINDOW * 6];
        let evs = vad.push_f32(&zeros, 0.0, &mut alloc);
        assert!(!vad.in_speech());
        assert_eq!(evs.len(), 6);
    }
}
