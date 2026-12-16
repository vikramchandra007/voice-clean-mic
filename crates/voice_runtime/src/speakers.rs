//! Multi-Speaker Diarization (`SpeakerTracker`) and Cross-Channel Acoustic Speaker-Bleed Shield
//! (Layers 1, 2, and 3).
//!
//! 100% pure-Rust port of `MultiSpeakerDiarizer` and bleed-shield logic from `translator/worker.py`,
//! directly integrating:
//! - [`voice_nemotron::Nemotron3Diarizer`] & [`voice_nemotron::resolve_non_overlapping_turns`]
//! - [`voice_ai::vad_diar::CamPlusPlusExtractor`] & [`voice_ai::vad_diar::cosine_similarity`]

use std::collections::{BTreeSet, HashSet, VecDeque};
use std::time::{Duration, Instant};

use voice_ai::vad_diar::{
    active_speech_duration_secs, cosine_similarity, CamPlusPlusExtractor,
};
use voice_nemotron::{
    merge_speaker_spans, resolve_non_overlapping_turns, Nemotron3Diarizer, SpeakerSpan,
    NEMOTRON3_DEFAULT_THRESHOLD,
};

use crate::vad::{compute_rms, ASR_RATE};

const MAX_SPEAKER_EXEMPLARS: usize = 6;
const PROVISIONAL_TTL: Duration = Duration::from_secs(30);

/// 512-dim L2-normalized speaker voiceprint extractor backend (implemented by [`CamPlusPlusExtractor`]).
pub trait VoiceprintExtractor: Send + Sync {
    fn extract_embedding(&self, audio_16k: &[f32]) -> Option<Vec<f32>>;
}

impl VoiceprintExtractor for CamPlusPlusExtractor {
    fn extract_embedding(&self, audio_16k: &[f32]) -> Option<Vec<f32>> {
        CamPlusPlusExtractor::extract_embedding(self, audio_16k).ok()
    }
}

/// Multi-speaker EEND turn segmenter backend (implemented by [`Nemotron3Diarizer`]).
pub trait TurnSegmenter: Send {
    fn segment_turns(&mut self, audio_16k: &[f32], threshold: f32) -> Vec<SpeakerSpan>;
}

impl TurnSegmenter for Nemotron3Diarizer {
    fn segment_turns(&mut self, audio_16k: &[f32], threshold: f32) -> Vec<SpeakerSpan> {
        self.extract_speaker_segments(audio_16k, threshold)
            .unwrap_or_default()
    }
}

/// Persistent active speaker profile in [`SpeakerTracker`].
#[derive(Debug, Clone)]
pub struct SpeakerProfile {
    pub id: u32,
    pub centroid: Vec<f32>,
    pub count: u32,
    pub last_seen: Instant,
    pub anchor_dur: f32,
    /// Up to 6 diverse L2-normalized exemplar embeddings from clean active-speech turns so
    /// expressive pitch/tone/emotion changes (e.g., tonal Chinese/Thai) stay locked to the same speaker.
    exemplars: Vec<Vec<f32>>,
}

impl SpeakerProfile {
    fn new(id: u32, emb: Vec<f32>, now: Instant, anchor_dur: f32) -> Self {
        Self {
            id,
            exemplars: vec![emb.clone()],
            centroid: emb,
            count: 1,
            last_seen: now,
            anchor_dur,
        }
    }

    /// Diverse exemplar embeddings stored for this speaker (up to 6).
    pub fn exemplars(&self) -> &[Vec<f32>] {
        &self.exemplars
    }

    /// Best similarity against either the running EMA centroid or any stored clean exemplar.
    fn similarity(&self, emb: &[f32]) -> f32 {
        let mut best = cosine_similarity(emb, &self.centroid);
        for ex in &self.exemplars {
            let s = cosine_similarity(emb, ex);
            if s > best {
                best = s;
            }
        }
        best
    }

    /// Add a clean diverse exemplar embedding (preserving index 0 as the primary anchor).
    fn maybe_add_exemplar(&mut self, emb: &[f32]) {
        let max_ex_sim = self
            .exemplars
            .iter()
            .map(|ex| cosine_similarity(emb, ex))
            .fold(-1.0f32, f32::max);
        if max_ex_sim >= 0.86 {
            return;
        }
        if self.exemplars.len() < MAX_SPEAKER_EXEMPLARS {
            self.exemplars.push(emb.to_vec());
            return;
        }
        // Replace the non-anchor exemplar most redundant with the running centroid.
        let mut replace_idx = 1usize;
        let mut highest_redundancy = -1.0f32;
        for (i, ex) in self.exemplars.iter().enumerate().skip(1) {
            let red = cosine_similarity(ex, &self.centroid);
            if red > highest_redundancy {
                highest_redundancy = red;
                replace_idx = i;
            }
        }
        self.exemplars[replace_idx] = emb.to_vec();
    }
}

#[derive(Debug, Clone)]
struct ProvisionalSpeaker {
    emb: Vec<f32>,
    active_dur: f32,
    seen_at: Instant,
}

fn l2_normalize(v: &[f32]) -> Option<Vec<f32>> {
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm < 1e-8 || !norm.is_finite() {
        return None;
    }
    let inv = (1.0 / norm) as f32;
    Some(v.iter().map(|&x| x * inv).collect())
}

/// Hybrid 8-speaker diarization tracker:
/// - Stage 1: [`TurnSegmenter`] ([`Nemotron3Diarizer`]) detects rapid 0 ms speaker handoffs and
///   resolves simultaneous overlaps into non-overlapping dominant turns, verified by CAM++ so
///   single-speaker monologues are never shattered into micro-fragments.
/// - Stage 2: [`VoiceprintExtractor`] ([`CamPlusPlusExtractor`]) provides persistent 512-dim
///   speaker re-ID across turns (centroid + diverse exemplars + provisional hysteresis) and a
///   strictly verified sliding-window fallback.
pub struct SpeakerTracker {
    max_speakers: usize,
    extractor: Option<Box<dyn VoiceprintExtractor>>,
    segmenter: Option<Box<dyn TurnSegmenter>>,
    speakers: Vec<SpeakerProfile>,
    last_speaker_id: u32,
    provisional: Option<ProvisionalSpeaker>,
}

impl SpeakerTracker {
    pub fn new(
        max_speakers: usize,
        extractor: Option<Box<dyn VoiceprintExtractor>>,
        segmenter: Option<Box<dyn TurnSegmenter>>,
    ) -> Self {
        Self {
            max_speakers: max_speakers.max(1),
            extractor,
            segmenter,
            speakers: Vec::new(),
            last_speaker_id: 1,
            provisional: None,
        }
    }

    /// True if at least one diarization backend (CAM++ or Nemotron-3) is loaded.
    pub fn is_ready(&self) -> bool {
        self.extractor.is_some() || self.segmenter.is_some()
    }

    pub fn has_extractor(&self) -> bool {
        self.extractor.is_some()
    }

    pub fn has_segmenter(&self) -> bool {
        self.segmenter.is_some()
    }

    pub fn speakers(&self) -> &[SpeakerProfile] {
        &self.speakers
    }

    pub fn last_speaker_id(&self) -> u32 {
        self.last_speaker_id
    }

    /// Clear active speaker bank and reset tracking to `Speaker 1`.
    pub fn reset(&mut self) {
        self.speakers.clear();
        self.last_speaker_id = 1;
        self.provisional = None;
    }

    /// Extract an L2-normalized voiceprint via the configured [`VoiceprintExtractor`].
    pub fn extract_embedding(&self, audio_16k: &[f32]) -> Option<Vec<f32>> {
        let ext = self.extractor.as_ref()?;
        let emb = ext.extract_embedding(audio_16k)?;
        l2_normalize(&emb)
    }

    /// Find the closest tracked incoming speaker `(speaker_id, cosine_similarity)` for `emb`.
    pub fn best_speaker_similarity(&self, emb: &[f32]) -> Option<(u32, f32)> {
        let mut best: Option<(u32, f32)> = None;
        for spk in &self.speakers {
            let sim = spk.similarity(emb);
            if best.is_none_or(|(_, b)| sim > b) {
                best = Some((spk.id, sim));
            }
        }
        best
    }

    /// Resolve raw or partially merged speaker spans into clean non-overlapping dominant turns
    /// using [`voice_nemotron::merge_speaker_spans`] and [`voice_nemotron::resolve_non_overlapping_turns`].
    pub fn resolve_turns(raw_spans: &[SpeakerSpan]) -> Vec<SpeakerSpan> {
        let merged = merge_speaker_spans(raw_spans, 0.45, 0.48);
        resolve_non_overlapping_turns(&merged)
    }

    /// Split a mono 16 kHz utterance into non-overlapping speaker turns `(audio_slice, opt_emb)`
    /// via Stage 1 (Nemotron-3 EEND + CAM++ verification/merge) or hardened Stage 2 (CAM++
    /// active-speech sliding-window fallback).
    pub fn split_by_speaker_change(&mut self, audio_16k: &[f32]) -> Vec<(Vec<f32>, Option<Vec<f32>>)> {
        let n = audio_16k.len();
        let dur = n as f32 / ASR_RATE as f32;
        let total_active = active_speech_duration_secs(audio_16k);
        let mut nemo_confirmed_single_speaker = false;

        // Stage 1: NVIDIA Nemotron-3-Diarization (rapid 0 ms speaker handoffs + overlap resolver)
        if self.segmenter.is_some() && dur >= 1.6 {
            let raw_segs = self
                .segmenter
                .as_mut()
                .map(|seg| seg.segment_turns(audio_16k, NEMOTRON3_DEFAULT_THRESHOLD))
                .unwrap_or_default();
            let distinct_spks: BTreeSet<usize> = raw_segs.iter().map(|s| s.speaker).collect();

            if distinct_spks.len() == 1 {
                let nemo_cov: f32 = raw_segs.iter().map(SpeakerSpan::duration).sum();
                if nemo_cov >= dur * 0.40 || nemo_cov >= total_active * 0.55 {
                    nemo_confirmed_single_speaker = true;
                }
            } else if distinct_spks.len() >= 2 {
                let resolved = Self::resolve_turns(&raw_segs);
                let min_seg_samples = (ASR_RATE as f32 * 0.45) as usize;

                #[derive(Clone)]
                struct CandSeg {
                    start: usize,
                    end: usize,
                    spk: usize,
                    active_s: f32,
                    emb: Option<Vec<f32>>,
                }

                let mut cands: Vec<CandSeg> = Vec::new();
                for sg in &resolved {
                    let a = ((sg.start - 0.04).max(0.0) * ASR_RATE as f32) as usize;
                    let b = (((sg.end + 0.04) * ASR_RATE as f32) as usize).min(n);
                    if b > a && (b - a) >= min_seg_samples {
                        let slice = &audio_16k[a..b];
                        cands.push(CandSeg {
                            start: a,
                            end: b,
                            spk: sg.speaker,
                            active_s: active_speech_duration_secs(slice),
                            emb: self.extract_embedding(slice),
                        });
                    }
                }

                // Ensure soft trailing speech wasn't missed by Nemotron (e.g. quiet Thai syllables)
                if let Some(last_end) = resolved.iter().map(|s| s.end).reduce(f32::max) {
                    if dur - last_end >= 0.85 {
                        let start_idx = ((last_end * ASR_RATE as f32) as usize).min(n);
                        if n > start_idx {
                            let tail = &audio_16k[start_idx..];
                            if compute_rms(tail) >= 0.008 {
                                cands.push(CandSeg {
                                    start: start_idx,
                                    end: n,
                                    spk: usize::MAX,
                                    active_s: active_speech_duration_secs(tail),
                                    emb: self.extract_embedding(tail),
                                });
                            }
                        }
                    }
                }

                // Verify Nemotron splits with CAM++: merge adjacent segments that belong to the
                // same speaker or tiny (< 0.75s active) micro-fragments that match their neighbor!
                if self.extractor.is_some() && cands.len() >= 2 {
                    loop {
                        let mut merged_any = false;
                        let mut i = 0usize;
                        while i + 1 < cands.len() {
                            let a = &cands[i];
                            let b = &cands[i + 1];
                            let same_nemo = a.spk == b.spk && a.spk != usize::MAX;
                            let sim = match (&a.emb, &b.emb) {
                                (Some(ea), Some(eb)) => Some(cosine_similarity(ea, eb)),
                                _ => None,
                            };
                            let either_micro = a.active_s < 0.75 || b.active_s < 0.75;
                            let should_merge = if same_nemo {
                                // Same Nemotron speaker track: keep merged unless CAM++ sees an
                                // unmistakable distinct voice on both full-length halves.
                                !(a.active_s >= 1.1
                                    && b.active_s >= 1.1
                                    && sim.is_some_and(|s| s < 0.32))
                            } else if sim.is_some_and(|s| s >= 0.50) {
                                // CAM++ strongly confirms identical speaker across the boundary!
                                true
                            } else if either_micro {
                                // Never shatter a monologue into tiny sub-second fragments
                                // ("Hmm.", "Alright.") unless CAM++ sees an unmistakable voice change.
                                sim.is_none_or(|s| s >= 0.34)
                            } else {
                                false
                            };

                            if should_merge {
                                let new_start = a.start;
                                let new_end = b.end;
                                let new_spk = if a.active_s >= b.active_s { a.spk } else { b.spk };
                                let slice = &audio_16k[new_start..new_end];
                                cands[i] = CandSeg {
                                    start: new_start,
                                    end: new_end,
                                    spk: new_spk,
                                    active_s: active_speech_duration_secs(slice),
                                    emb: self.extract_embedding(slice),
                                };
                                cands.remove(i + 1);
                                merged_any = true;
                            } else {
                                i += 1;
                            }
                        }
                        if !merged_any || cands.len() < 2 {
                            break;
                        }
                    }
                }

                if cands.len() == 1 {
                    // CAM++ verified all Nemotron pieces belong to ONE speaker -> keep full clip intact!
                    return vec![(audio_16k.to_vec(), self.extract_embedding(audio_16k))];
                }

                let covered: f32 = cands
                    .iter()
                    .map(|c| (c.end - c.start) as f32 / ASR_RATE as f32)
                    .sum();
                if cands.len() >= 2 && covered >= dur * 0.45 {
                    return cands
                        .into_iter()
                        .map(|c| (audio_16k[c.start..c.end].to_vec(), c.emb))
                        .collect();
                }
            }
        }

        // Stage 2: Hardened CAM++_LM active-speech sliding-window fallback
        // When Nemotron-3 explicitly confirmed a single speaker, require overwhelming acoustic
        // evidence before overriding it so single-speaker monologues NEVER get shattered!
        let min_active = if nemo_confirmed_single_speaker { 3.2 } else { 2.8 };
        if self.extractor.is_none() || dur < 3.0 || total_active < min_active {
            return vec![(audio_16k.to_vec(), self.extract_embedding(audio_16k))];
        }

        let win = (ASR_RATE as f32 * 1.5) as usize; // 24_000 (1.5s stable voiceprint window)
        let hop = (ASR_RATE as f32 * 0.50) as usize; // 8_000 (0.50s hop)
        let mut centers = Vec::new();
        let mut embs = Vec::new();
        let mut pos = 0usize;
        while pos + win <= n {
            let slice = &audio_16k[pos..pos + win];
            if active_speech_duration_secs(slice) >= 0.90 {
                if let Some(e) = self.extract_embedding(slice) {
                    centers.push(pos + win / 2);
                    embs.push(e);
                }
            }
            pos += hop;
        }
        if embs.len() < 3 {
            return vec![(audio_16k.to_vec(), self.extract_embedding(audio_16k))];
        }

        let cand_thresh = if nemo_confirmed_single_speaker { 0.24 } else { 0.32 };
        let verify_thresh = if nemo_confirmed_single_speaker { 0.30 } else { 0.38 };

        let mut split_points = Vec::new();
        let min_gap_samples = (ASR_RATE as f32 * 1.3) as usize;
        let min_tail_samples = (ASR_RATE as f32 * 1.1) as usize;
        let margin_700 = (ASR_RATE as f32 * 0.7) as usize;
        let search_rad = (ASR_RATE as f32 * 0.25) as usize;
        let mut last_split = 0usize;

        for i in 0..(embs.len() - 2) {
            let sim = cosine_similarity(&embs[i], &embs[i + 2]);
            if sim < cand_thresh {
                let cand = (centers[i] + centers[i + 2]) / 2;
                if cand >= last_split + min_gap_samples && n.saturating_sub(cand) >= min_tail_samples
                {
                    let lo = (last_split + margin_700).max(cand.saturating_sub(search_rad));
                    let hi = n.saturating_sub(margin_700).min(cand + search_rad);
                    let mut best_cut = cand;
                    if hi > lo + 640 {
                        let step = 320usize;
                        let mut best_energy = f32::INFINITY;
                        let mut k = lo;
                        while k + step <= hi {
                            let e: f32 = audio_16k[k..k + step]
                                .iter()
                                .map(|&x| x * x)
                                .sum::<f32>()
                                / step as f32;
                            if e < best_energy {
                                best_energy = e;
                                best_cut = k + step / 2;
                            }
                            k += step;
                        }
                    }

                    let left_slice = &audio_16k[last_split..best_cut];
                    let right_end = n.min(best_cut + (ASR_RATE as f32 * 3.0) as usize);
                    let right_slice = &audio_16k[best_cut..right_end];
                    if active_speech_duration_secs(left_slice) < 1.0
                        || active_speech_duration_secs(right_slice) < 1.0
                    {
                        continue;
                    }

                    let e_left = self.extract_embedding(left_slice);
                    let e_right = self.extract_embedding(right_slice);
                    if let (Some(el), Some(er)) = (e_left, e_right) {
                        if cosine_similarity(&el, &er) < verify_thresh {
                            // Never split if both halves already clearly belong to the same known speaker!
                            let same_known = match (
                                self.best_speaker_similarity(&el),
                                self.best_speaker_similarity(&er),
                            ) {
                                (Some((id_l, sim_l)), Some((id_r, sim_r))) => {
                                    id_l == id_r && sim_l >= 0.48 && sim_r >= 0.48
                                }
                                _ => false,
                            };
                            if !same_known {
                                split_points.push(best_cut);
                                last_split = best_cut;
                            }
                        }
                    }
                }
            }
        }

        if split_points.is_empty() {
            return vec![(audio_16k.to_vec(), self.extract_embedding(audio_16k))];
        }

        let mut cuts = Vec::with_capacity(split_points.len() + 2);
        cuts.push(0);
        cuts.extend_from_slice(&split_points);
        cuts.push(n);

        let min_seg = (ASR_RATE as f32 * 0.65) as usize;
        let mut segments: Vec<(usize, usize, Option<Vec<f32>>)> = Vec::new();
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b > a && (b - a) >= min_seg {
                let emb = self.extract_embedding(&audio_16k[a..b]);
                segments.push((a, b, emb));
            }
        }

        // Final safeguard: merge any adjacent resulting segments that still match in CAM++
        let mut idx = 0usize;
        while idx + 1 < segments.len() {
            let should_merge = match (&segments[idx].2, &segments[idx + 1].2) {
                (Some(ea), Some(eb)) => cosine_similarity(ea, eb) >= 0.44,
                _ => false,
            };
            if should_merge {
                let new_a = segments[idx].0;
                let new_b = segments[idx + 1].1;
                let emb = self.extract_embedding(&audio_16k[new_a..new_b]);
                segments[idx] = (new_a, new_b, emb);
                segments.remove(idx + 1);
            } else {
                idx += 1;
            }
        }

        if segments.len() <= 1 {
            vec![(audio_16k.to_vec(), self.extract_embedding(audio_16k))]
        } else {
            segments
                .into_iter()
                .map(|(a, b, emb)| (audio_16k[a..b].to_vec(), emb))
                .collect()
        }
    }

    fn enroll_or_evict(&mut self, emb: Vec<f32>, active_dur: f32, now: Instant) -> (u32, String) {
        self.provisional = None;
        if self.speakers.len() < self.max_speakers {
            let new_id = (self.speakers.len() + 1) as u32;
            self.speakers
                .push(SpeakerProfile::new(new_id, emb, now, active_dur));
            self.last_speaker_id = new_id;
            (new_id, format!("Speaker {new_id}"))
        } else {
            let oldest_idx = self
                .speakers
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_seen)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let sid = self.speakers[oldest_idx].id;
            self.speakers[oldest_idx] = SpeakerProfile::new(sid, emb, now, active_dur);
            self.last_speaker_id = sid;
            (sid, format!("Speaker {sid}"))
        }
    }

    fn update_matched_speaker(
        &mut self,
        idx: usize,
        emb: &[f32],
        best_sim: f32,
        active_dur: f32,
        update: bool,
        now: Instant,
    ) -> (u32, String) {
        let spk = &mut self.speakers[idx];
        if update {
            spk.last_seen = now;
            if active_dur >= 1.20 && (best_sim >= 0.46 || spk.anchor_dur < 1.6) {
                let alpha = if spk.anchor_dur < 1.35 && active_dur >= 1.8 {
                    0.50f32
                } else if spk.anchor_dur < 1.8 && active_dur >= 2.0 {
                    0.38f32
                } else if spk.count < 5 {
                    0.20f32
                } else {
                    0.10f32
                };
                let mut blended: Vec<f32> = spk
                    .centroid
                    .iter()
                    .zip(emb.iter())
                    .map(|(&c, &e)| (1.0 - alpha) * c + alpha * e)
                    .collect();
                if let Some(normed) = l2_normalize(&blended) {
                    blended = normed;
                }
                spk.centroid = blended;
                spk.count += 1;
                spk.anchor_dur = spk.anchor_dur.max(active_dur);
                if active_dur >= 1.25 && best_sim >= 0.48 {
                    spk.maybe_add_exemplar(emb);
                }
            }
        }
        let sid = spk.id;
        if update {
            self.last_speaker_id = sid;
        }
        (sid, format!("Speaker {sid}"))
    }

    /// Match a voiceprint against the active speaker bank and return `(speaker_id, "Speaker N")`.
    pub fn identify(
        &mut self,
        audio_16k: &[f32],
        emb: Option<Vec<f32>>,
        update: bool,
    ) -> (u32, String) {
        self.identify_at(audio_16k, emb, update, Instant::now())
    }

    /// Deterministic clock-injected variant of [`Self::identify`] for unit tests.
    pub fn identify_at(
        &mut self,
        audio_16k: &[f32],
        emb: Option<Vec<f32>>,
        update: bool,
        now: Instant,
    ) -> (u32, String) {
        if self.extractor.is_none() && emb.is_none() {
            return (1, "Speaker 1".to_string());
        }
        let emb = match emb.and_then(|e| l2_normalize(&e)) {
            Some(e) => e,
            None => match self.extract_embedding(audio_16k) {
                Some(e) => e,
                None => {
                    let sid = self.last_speaker_id;
                    return (sid, format!("Speaker {sid}"));
                }
            },
        };

        let active_dur = active_speech_duration_secs(audio_16k);

        // Expire stale provisional candidate
        if let Some(ref prov) = self.provisional {
            if now.saturating_duration_since(prov.seen_at) > PROVISIONAL_TTL {
                self.provisional = None;
            }
        }

        // First-speaker bootstrap: never lock in a noisy micro-fragment (< 0.90s active speech)
        // as Speaker 1's permanent anchor; wait for the first substantive sentence.
        if self.speakers.is_empty() {
            if !update || active_dur < 0.90 {
                return (1, "Speaker 1".to_string());
            }
            return self.enroll_or_evict(emb, active_dur, now);
        }

        // Score against every existing speaker (centroid + diverse exemplars)
        let mut best_idx: Option<usize> = None;
        let mut best_sim = -1.0f32;
        let mut last_idx: Option<usize> = None;
        let mut last_sim = -1.0f32;
        for (idx, spk) in self.speakers.iter().enumerate() {
            let sim = spk.similarity(&emb);
            if spk.id == self.last_speaker_id {
                last_idx = Some(idx);
                last_sim = sim;
            }
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }
        let best_idx = best_idx.expect("speakers is non-empty");

        // 1. Short-utterance anti-explosion guard (< 1.20s active speech):
        //    Short fragments ("Hmm.", "Alright.", "His.") MUST NEVER mint a new Speaker N
        //    and MUST NEVER corrupt existing centroids!
        if active_dur < 1.20 {
            let chosen_idx = if self.speakers.len() == 1 {
                best_idx
            } else if best_sim >= 0.34 {
                if let Some(li) = last_idx {
                    if last_sim >= 0.30 && (best_sim - last_sim) < 0.05 {
                        li
                    } else {
                        best_idx
                    }
                } else {
                    best_idx
                }
            } else if let Some(li) = last_idx {
                if last_sim >= 0.20 || best_sim < 0.25 {
                    li
                } else {
                    best_idx
                }
            } else {
                best_idx
            };

            let sid = self.speakers[chosen_idx].id;
            if update && best_sim >= 0.44 {
                self.speakers[chosen_idx].last_seen = now;
            }
            if update && best_sim >= 0.34 {
                self.last_speaker_id = sid;
            }
            return (sid, format!("Speaker {sid}"));
        }

        // 2. Match threshold calibrated on active-speech multi-window CAM++_LM
        let mut eff_thresh = if active_dur >= 1.50 { 0.45 } else { 0.42 };
        let cand = &self.speakers[best_idx];
        if cand.anchor_dur < 1.35
            && now.saturating_duration_since(cand.last_seen) < Duration::from_secs(8)
        {
            eff_thresh = 0.36;
        }

        if best_sim >= eff_thresh {
            return self.update_matched_speaker(best_idx, &emb, best_sim, active_dur, update, now);
        }

        // 3. Draft mode (`update == false`) NEVER mutates the speaker bank!
        if !update {
            if best_sim >= 0.34 {
                let sid = self.speakers[best_idx].id;
                return (sid, format!("Speaker {sid}"));
            }
            let sid = if self.speakers.len() < self.max_speakers {
                (self.speakers.len() + 1) as u32
            } else {
                self.last_speaker_id
            };
            return (sid, format!("Speaker {sid}"));
        }

        // 4. Medium-short utterance guard (1.20s..1.50s active speech):
        //    Only mint a new speaker if unmistakably distinct (`best_sim < 0.30`) OR matches a
        //    pending provisional candidate cleanly; otherwise assign to closest existing speaker
        //    without corrupting centroids!
        if active_dur < 1.50 {
            if best_sim < 0.30 {
                return self.enroll_or_evict(emb, active_dur, now);
            }
            if let Some(ref prov) = self.provisional {
                if cosine_similarity(&emb, &prov.emb) >= 0.52 && best_sim < 0.38 {
                    let merged = l2_normalize(
                        &prov
                            .emb
                            .iter()
                            .zip(emb.iter())
                            .map(|(&a, &b)| 0.5 * a + 0.5 * b)
                            .collect::<Vec<f32>>(),
                    )
                    .unwrap_or(emb);
                    return self.enroll_or_evict(merged, active_dur.max(prov.active_dur), now);
                }
            }
            let sid = self.speakers[best_idx].id;
            return (sid, format!("Speaker {sid}"));
        }

        // 5. Substantive utterance (`active_dur >= 1.50s`) below match threshold:
        //    - Clearly distinct voice (`best_sim < clear_enroll_thresh`) -> enroll immediately!
        //    - Ambiguous gray zone (`clear_enroll_thresh <= best_sim < eff_thresh`) -> require
        //      provisional confirmation (2 consistent turns) so a single emotional/noisy sentence
        //      never creates a ghost speaker!
        let clear_enroll_thresh = if active_dur >= 2.10 { 0.37 } else { 0.34 };
        if best_sim < clear_enroll_thresh {
            return self.enroll_or_evict(emb, active_dur, now);
        }

        // Gray zone: check if this confirms a pending provisional candidate
        if let Some(ref prov) = self.provisional {
            if cosine_similarity(&emb, &prov.emb) >= 0.52 {
                let merged = l2_normalize(
                    &prov
                        .emb
                        .iter()
                        .zip(emb.iter())
                        .map(|(&a, &b)| 0.5 * a + 0.5 * b)
                        .collect::<Vec<f32>>(),
                )
                .unwrap_or(emb);
                return self.enroll_or_evict(merged, active_dur.max(prov.active_dur), now);
            }
        }

        // First ambiguous outlier: record provisional candidate, assign to best existing speaker
        // without corrupting its centroid!
        self.provisional = Some(ProvisionalSpeaker {
            emb,
            active_dur,
            seen_at: now,
        });
        let sid = self.speakers[best_idx].id;
        (sid, format!("Speaker {sid}"))
    }
}

// ---------------------------------------------------------------------------
// Cross-Channel Acoustic Speaker-Bleed Shield (Layers 1, 2, and 3)

const BLEED_STOPWORDS: &[&str] = &["the", "and", "that", "this", "you", "for", "with"];

fn extract_bleed_words(text: &str) -> HashSet<String> {
    let low = text.to_lowercase();
    let mut words = HashSet::new();
    let mut start: Option<usize> = None;
    let mut push = |tok: &str| {
        if tok.len() >= 3 && !BLEED_STOPWORDS.contains(&tok) {
            words.insert(tok.to_string());
        }
    };
    for (idx, ch) in low.char_indices() {
        if ch.is_ascii_lowercase() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            push(&low[s..idx]);
        }
    }
    if let Some(s) = start {
        push(&low[s..]);
    }
    words
}

/// 3-Layer Cross-Channel Acoustic Speaker-Bleed Shield:
/// - **Layer 1**: Rolling 320 ms far-end speaker RMS window (fed into mic `VadEndpoint`).
/// - **Layer 2**: 6-second incoming transcript word-overlap deduplication on outgoing mic.
/// - **Layer 3**: 512-dim CAM++ voiceprint comparison rejecting far-end callers bleeding into mic
///   while letting the real user speak simultaneously over far-end audio.
#[derive(Debug, Default)]
pub struct AcousticBleedShield {
    farend_rms_win: VecDeque<f32>,
    last_farend_active: Option<Instant>,
    user_voice_emb: Option<Vec<f32>>,
    recent_incoming_texts: VecDeque<(Instant, HashSet<String>)>,
}

impl AcousticBleedShield {
    pub fn new() -> Self {
        Self {
            farend_rms_win: VecDeque::with_capacity(10),
            last_farend_active: None,
            user_voice_emb: None,
            recent_incoming_texts: VecDeque::with_capacity(12),
        }
    }

    /// Record a 32 ms incoming speaker frame RMS (Layer 1).
    pub fn note_farend_rms(&mut self, rms: f32) {
        self.note_farend_rms_at(rms, Instant::now());
    }

    pub fn note_farend_rms_at(&mut self, rms: f32, now: Instant) {
        if self.farend_rms_win.len() >= 10 {
            self.farend_rms_win.pop_front();
        }
        self.farend_rms_win.push_back(rms);
        if rms >= 0.008 {
            self.last_farend_active = Some(now);
        }
    }

    /// Rolling 320 ms peak RMS of far-end playback (consumed by ch=0 `VadEndpoint` Layer 1).
    pub fn farend_rms(&self) -> f32 {
        self.farend_rms_win
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
    }

    /// Set or clear the user's 512-dim CAM++ reference voiceprint (Layer 3).
    pub fn set_user_voiceprint(&mut self, emb: Option<Vec<f32>>) {
        self.user_voice_emb = emb.and_then(|e| l2_normalize(&e));
    }

    pub fn user_voiceprint(&self) -> Option<&[f32]> {
        self.user_voice_emb.as_deref()
    }

    /// Record a transcribed incoming caller sentence for Layer 2 transcript bleed dedup.
    pub fn record_incoming_text(&mut self, text: &str) {
        self.record_incoming_text_at(text, Instant::now());
    }

    pub fn record_incoming_text_at(&mut self, text: &str, now: Instant) {
        let words = extract_bleed_words(text);
        if words.is_empty() {
            return;
        }
        if self.recent_incoming_texts.len() >= 12 {
            self.recent_incoming_texts.pop_front();
        }
        self.recent_incoming_texts.push_back((now, words));
    }

    /// Layer 2: Returns `true` when an outgoing mic transcript overlaps `>= 50%` (and `>= 2` words)
    /// with a recent incoming caller transcript within the active speaker bleed window.
    pub fn is_bleed_transcript(&self, text: &str) -> bool {
        self.is_bleed_transcript_at(text, Instant::now())
    }

    pub fn is_bleed_transcript_at(&self, text: &str, now: Instant) -> bool {
        let Some(last_active) = self.last_farend_active else {
            return false;
        };
        if now.saturating_duration_since(last_active) > Duration::from_secs(5) {
            return false;
        }
        let words = extract_bleed_words(text);
        if words.len() < 2 {
            return false;
        }
        for (ts, inc_words) in &self.recent_incoming_texts {
            if now.saturating_duration_since(*ts) > Duration::from_secs(6) || inc_words.is_empty() {
                continue;
            }
            let overlap = words.intersection(inc_words).count();
            let denom = words.len().min(inc_words.len());
            if overlap >= 2 && (overlap as f32 / denom as f32) >= 0.50 {
                return true;
            }
        }
        false
    }

    /// Layer 3: Uses CAM++ voiceprints to reject far-end Discord callers bleeding into the mic
    /// (`best_inc_sim >= 0.44 && best_inc_sim > user_sim + 0.12`).
    pub fn is_bleed_voiceprint(&self, audio_16k: &[f32], tracker: &SpeakerTracker) -> bool {
        self.is_bleed_voiceprint_at(audio_16k, tracker, Instant::now())
    }

    pub fn is_bleed_voiceprint_at(
        &self,
        audio_16k: &[f32],
        tracker: &SpeakerTracker,
        now: Instant,
    ) -> bool {
        let Some(last_active) = self.last_farend_active else {
            return false;
        };
        if now.saturating_duration_since(last_active) > Duration::from_millis(3500) {
            return false;
        }
        let Some(user_emb) = self.user_voice_emb.as_deref() else {
            return false;
        };
        if !tracker.has_extractor() {
            return false;
        }
        let Some(emb) = tracker.extract_embedding(audio_16k) else {
            return false;
        };
        let user_sim = cosine_similarity(&emb, user_emb);
        let Some((_, best_inc_sim)) = tracker.best_speaker_similarity(&emb) else {
            return false;
        };
        best_inc_sim >= 0.44 && best_inc_sim > user_sim + 0.12
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic mock voiceprint extractor encoding the clip's mean sample sign/amplitude
    /// into orthogonal unit vectors so CPU tests can control cosine similarities cleanly!
    struct SignatureVoiceprintExtractor;

    impl VoiceprintExtractor for SignatureVoiceprintExtractor {
        fn extract_embedding(&self, audio_16k: &[f32]) -> Option<Vec<f32>> {
            if audio_16k.len() < 3200 {
                return None;
            }
            // Use DC/sign bucket of audio_16k to produce deterministic 4-dim unit voiceprints:
            //   mean in (0.05..0.15) -> Speaker A [1, 0, 0, 0]
            //   mean in (0.15..0.25) -> Speaker B [0, 1, 0, 0]
            //   mean in (0.25..0.35) -> Speaker C [0, 0, 1, 0]
            //   mean in (0.35..0.55) -> User      [0, 0, 0, 1]
            let mean: f32 = audio_16k.iter().sum::<f32>() / audio_16k.len() as f32;
            if mean < 0.01 {
                return None;
            }
            let v = if mean < 0.15 {
                vec![1.0, 0.0, 0.0, 0.0]
            } else if mean < 0.25 {
                vec![0.0, 1.0, 0.0, 0.0]
            } else if mean < 0.35 {
                vec![0.0, 0.0, 1.0, 0.0]
            } else {
                vec![0.0, 0.0, 0.0, 1.0]
            };
            Some(v)
        }
    }

    struct FixedTurnSegmenter(Vec<SpeakerSpan>);

    impl TurnSegmenter for FixedTurnSegmenter {
        fn segment_turns(&mut self, _audio_16k: &[f32], _threshold: f32) -> Vec<SpeakerSpan> {
            self.0.clone()
        }
    }

    #[test]
    fn speaker_bank_reid_ema_update_and_eviction() {
        let mut tracker = SpeakerTracker::new(
            2,
            Some(Box::new(SignatureVoiceprintExtractor)),
            None,
        );
        let t0 = Instant::now();
        let clip_a = vec![0.10f32; ASR_RATE * 2]; // 2.0s Speaker A
        let clip_b = vec![0.20f32; ASR_RATE * 2]; // 2.0s Speaker B
        let clip_c = vec![0.30f32; ASR_RATE * 2]; // 2.0s Speaker C

        let (id1, lbl1) = tracker.identify_at(&clip_a, None, true, t0);
        assert_eq!((id1, lbl1.as_str()), (1, "Speaker 1"));

        let (id2, lbl2) = tracker.identify_at(&clip_b, None, true, t0 + Duration::from_secs(1));
        assert_eq!((id2, lbl2.as_str()), (2, "Speaker 2"));

        // Re-ID Speaker A cleanly
        let (id1_again, _) = tracker.identify_at(&clip_a, None, true, t0 + Duration::from_secs(2));
        assert_eq!(id1_again, 1);
        assert_eq!(tracker.speakers()[0].count, 2);

        // Draft mode (`update=false`) does NOT mutate the speaker bank!
        let (draft_id, _) = tracker.identify_at(&clip_c, None, false, t0 + Duration::from_secs(3));
        assert_eq!(tracker.speakers().len(), 2);
        assert_eq!(draft_id, 1); // falls back to last_speaker_id when full

        // Eviction: Speaker 2 is oldest (last seen t0+1s vs Speaker 1 at t0+2s) -> Speaker C takes slot 2
        let (evicted_id, _) = tracker.identify_at(&clip_c, None, true, t0 + Duration::from_secs(4));
        assert_eq!(evicted_id, 2);
        assert_eq!(tracker.speakers().len(), 2);

        tracker.reset();
        assert!(tracker.speakers().is_empty());
        assert_eq!(tracker.last_speaker_id(), 1);
    }

    #[test]
    fn non_overlapping_turn_merge_and_campp_sliding_window_fallback() {
        // 1. Stage 1 Nemotron-3 turn resolution + trailing soft speech capture
        let raw_spans = vec![
            SpeakerSpan { start: 0.0, end: 1.2, speaker: 0 },
            SpeakerSpan { start: 1.5, end: 2.5, speaker: 0 }, // 0.3s gap <= 0.45s -> merges to 0.0..2.5!
            SpeakerSpan { start: 1.2, end: 3.6, speaker: 1 }, // >45% overlap with Spk 0 (2.5s > 2.4s) -> trimmed to 2.5..3.6!
        ];
        let mut tracker = SpeakerTracker::new(
            8,
            Some(Box::new(SignatureVoiceprintExtractor)),
            Some(Box::new(FixedTurnSegmenter(raw_spans))),
        );
        // 5.0s total clip: 0..2.5s Spk A (0.10), 2.5..3.6s Spk B (0.20), 3.6..5.0s soft trailing speech (0.02)
        let mut clip = vec![0.10f32; (ASR_RATE as f32 * 2.5) as usize];
        clip.extend(vec![0.20f32; (ASR_RATE as f32 * 1.1) as usize]);
        clip.extend(vec![0.02f32; (ASR_RATE as f32 * 1.4) as usize]);

        let segs = tracker.split_by_speaker_change(&clip);
        assert_eq!(
            segs.len(),
            3,
            "expected 2 non-overlapping Nemotron turns + 1 soft trailing segment"
        );

        // 2. Stage 2 CAM++ sliding-window fallback (no Nemotron segmenter)
        let mut cam_only = SpeakerTracker::new(
            8,
            Some(Box::new(SignatureVoiceprintExtractor)),
            None,
        );
        let mut handoff = vec![0.10f32; ASR_RATE * 2]; // 2.0s Speaker A
        handoff.extend(vec![0.001f32; 1600]);          // 100 ms quiet breath valley
        handoff.extend(vec![0.20f32; ASR_RATE * 2]);   // 2.0s Speaker B

        let cam_segs = cam_only.split_by_speaker_change(&handoff);
        assert_eq!(cam_segs.len(), 2, "CAM++ sliding window must split back-to-back speakers");
        let (s1, _) = cam_only.identify(&cam_segs[0].0, cam_segs[0].1.clone(), true);
        let (s2, _) = cam_only.identify(&cam_segs[1].0, cam_segs[1].1.clone(), true);
        assert_ne!(s1, s2, "split segments must belong to distinct speakers");
    }

    #[test]
    fn acoustic_bleed_shield_layer2_transcript_and_layer3_voiceprint() {
        let mut shield = AcousticBleedShield::new();
        let mut tracker = SpeakerTracker::new(
            8,
            Some(Box::new(SignatureVoiceprintExtractor)),
            None,
        );
        let t0 = Instant::now();

        // Register incoming Speaker 1 (0.10) and User voiceprint (0.40)
        let caller_clip = vec![0.10f32; ASR_RATE * 2];
        let user_clip = vec![0.40f32; ASR_RATE * 2];
        let _ = tracker.identify_at(&caller_clip, None, true, t0);
        shield.set_user_voiceprint(tracker.extract_embedding(&user_clip));

        // Far-end speakers active at t0
        shield.note_farend_rms_at(0.06, t0);
        assert!((shield.farend_rms() - 0.06).abs() < 1e-6);
        shield.record_incoming_text_at("Everyone rush mid lane right now before the timer runs out", t0);

        // Layer 2: acoustic bleed matching incoming caller's words within 5s -> DROPPED!
        assert!(shield.is_bleed_transcript_at(
            "rush mid lane right now",
            t0 + Duration::from_secs(1)
        ));
        // Unrelated user speech -> ALLOWED!
        assert!(!shield.is_bleed_transcript_at(
            "Grab some coffee tomorrow morning",
            t0 + Duration::from_secs(1)
        ));
        // Stale (>5s after far-end went silent) -> ALLOWED!
        assert!(!shield.is_bleed_transcript_at(
            "rush mid lane right now",
            t0 + Duration::from_secs(6)
        ));

        // Layer 3: caller voice bleeding into mic -> REJECTED!
        assert!(shield.is_bleed_voiceprint_at(
            &caller_clip,
            &tracker,
            t0 + Duration::from_secs(1)
        ));
        // Actual user speaking over far-end audio -> ALLOWED!
        assert!(!shield.is_bleed_voiceprint_at(
            &user_clip,
            &tracker,
            t0 + Duration::from_secs(1)
        ));
        // Stale (>3.5s after far-end active) -> ALLOWED!
        assert!(!shield.is_bleed_voiceprint_at(
            &caller_clip,
            &tracker,
            t0 + Duration::from_secs(4)
        ));
    }

    #[test]
    fn short_clips_never_mint_new_speakers_and_false_nemotron_splits_merge() {
        let mut tracker = SpeakerTracker::new(
            8,
            Some(Box::new(SignatureVoiceprintExtractor)),
            None,
        );
        let t0 = Instant::now();
        let spk1 = vec![0.10f32; ASR_RATE * 2]; // 2.0s Speaker A
        let short_diff = vec![0.20f32; (ASR_RATE as f32 * 0.65) as usize]; // 0.65s short fragment!

        // 1. Short micro-fragment before any anchor does not permanently lock a noisy Speaker 1
        let (init_id, _) = tracker.identify_at(&short_diff, None, true, t0);
        assert_eq!(init_id, 1);
        assert!(tracker.speakers().is_empty());

        // 2. First real sentence anchors Speaker 1
        let (id1, _) = tracker.identify_at(&spk1, None, true, t0 + Duration::from_secs(1));
        assert_eq!(id1, 1);
        assert_eq!(tracker.speakers().len(), 1);

        // 3. Repeated short < 1.2s clips with totally different embeddings MUST NOT mint Speaker 2..8!
        for k in 0..8 {
            let (sid, _) = tracker.identify_at(
                &short_diff,
                None,
                true,
                t0 + Duration::from_secs(2 + k),
            );
            assert_eq!(sid, 1, "short clip #{k} must stay on Speaker 1");
            assert_eq!(tracker.speakers().len(), 1, "short clips must never mint new speakers");
        }
        // Centroid of Speaker 1 must remain completely uncorrupted!
        assert_eq!(tracker.speakers()[0].centroid, vec![1.0, 0.0, 0.0, 0.0]);

        // 4. False Nemotron-3 split on single-speaker audio MUST be merged back by CAM++ verification!
        let false_spans = vec![
            SpeakerSpan { start: 0.0, end: 1.5, speaker: 0 },
            SpeakerSpan { start: 1.5, end: 2.1, speaker: 1 }, // phantom 0.6s micro-split
            SpeakerSpan { start: 2.1, end: 4.0, speaker: 0 },
        ];
        let mut hybrid = SpeakerTracker::new(
            8,
            Some(Box::new(SignatureVoiceprintExtractor)),
            Some(Box::new(FixedTurnSegmenter(false_spans))),
        );
        let single_spk_clip = vec![0.10f32; ASR_RATE * 4]; // 4.0s all Speaker A
        let segs = hybrid.split_by_speaker_change(&single_spk_clip);
        assert_eq!(
            segs.len(),
            1,
            "CAM++ verification must merge Nemotron phantom splits on single-speaker audio"
        );
    }

    #[test]
    fn provisional_hysteresis_blocks_single_outlier_and_promotes_consistent_speaker() {
        let mut tracker = SpeakerTracker::new(
            8,
            Some(Box::new(SignatureVoiceprintExtractor)),
            None,
        );
        let t0 = Instant::now();
        let clip_2s = vec![0.10f32; ASR_RATE * 2]; // 1.98s active speech
        // Anchor Speaker 1 at [1, 0, 0, 0]
        let (id1, _) = tracker.identify_at(&clip_2s, Some(vec![1.0, 0.0, 0.0, 0.0]), true, t0);
        assert_eq!(id1, 1);

        // Gray-zone outlier (cos = 0.40 with Speaker 1, between 0.35 and 0.45):
        // First hit should NOT mint Speaker 2 yet!
        let gray = vec![0.40f32, (1.0f32 - 0.16).sqrt(), 0.0, 0.0];
        let (g1, _) = tracker.identify_at(
            &clip_2s,
            Some(gray.clone()),
            true,
            t0 + Duration::from_secs(2),
        );
        assert_eq!(g1, 1, "single gray-zone outlier must not mint a ghost speaker");
        assert_eq!(tracker.speakers().len(), 1);

        // Second consistent turn from that same gray-zone voice -> promotes to Speaker 2!
        let (g2, _) = tracker.identify_at(
            &clip_2s,
            Some(gray),
            true,
            t0 + Duration::from_secs(5),
        );
        assert_eq!(g2, 2, "second consistent gray-zone turn must promote Speaker 2");
        assert_eq!(tracker.speakers().len(), 2);
    }

    #[test]
    #[ignore = "Live real-audio Suite A (16 single-speaker streams) + Suite B (2/3/4-speaker conversations)"]
    fn bench_suite_a_and_b_real_audio() {
        use std::collections::HashMap;
        use std::path::PathBuf;
        use voice_ai::qwen3_asr::read_wav_mono_resampled;
        use voice_ai::safetensors::find_hf_cached_file;
        use voice_nemotron::WeightPrecision;

        let onnx_path = find_hf_cached_file(
            "models--Wespeaker--wespeaker-voxceleb-campplus-LM",
            "voxceleb_CAM++_LM.onnx",
        )
        .expect("CAM++ onnx in HF cache");
        let campp = CamPlusPlusExtractor::from_onnx_path(&onnx_path).expect("load CAM++");
        let nemo = Nemotron3Diarizer::load_from_hf_cache(0, WeightPrecision::Bf16)
            .expect("load Nemotron-3");
        let mut tracker = SpeakerTracker::new(8, Some(Box::new(campp)), Some(Box::new(nemo)));

        let scratch = PathBuf::from(
            std::env::var_os("VOICE_TEST_AUDIO_DIR")
                .expect("set VOICE_TEST_AUDIO_DIR to directory containing accent_clips/ and large_scale_clips/"),
        );
        let samples = std::env::var_os("VOICE_TEST_SAMPLES_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .unwrap()
                    .parent()
                    .unwrap()
                    .join("before-after-samples")
            });

        let load = |p: PathBuf| -> Vec<f32> {
            let (wav, orig_sr) = read_wav_mono_resampled(&p, 16_000)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()));
            assert!(orig_sr >= 8_000, "invalid WAV sample rate {orig_sr}");
            wav
        };

        // =========================================================================
        // SUITE A: Single-Speaker Stability across 16 diverse single speakers!
        // =========================================================================
        let suite_a_clips: Vec<(&str, PathBuf)> = vec![
            ("05_mandarin_slang_fast", scratch.join("accent_clips/05_mandarin_slang_fast.wav")),
            ("B02_taiwan_mandarin", scratch.join("large_scale_clips/B02_taiwan_mandarin.wav")),
            ("B01_cantonese_slang", scratch.join("large_scale_clips/B01_cantonese_slang.wav")),
            ("09b_multi_mandarin", scratch.join("accent_clips/09b_multi_mandarin.wav")),
            ("09c_multi_japanese", scratch.join("accent_clips/09c_multi_japanese.wav")),
            ("09a_multi_indian", scratch.join("accent_clips/09a_multi_indian.wav")),
            ("10_user_monologue", scratch.join("accent_clips/10_user_monologue.wav")),
            ("1_user_usb_mic", samples.join("1 YOUR VOICE + typing, USB mic - B after Voice.wav")),
            ("2_user_headset_mic", samples.join("2 YOUR VOICE + typing, Zeb headset mic - B after Voice.wav")),
            ("6_deepfilternet_demo", samples.join("6 DeepFilterNet demo clip - B after Voice.wav")),
            ("06_thai_slang_fast", scratch.join("accent_clips/06_thai_slang_fast.wav")),
            ("B03_korean_slang_fast", scratch.join("large_scale_clips/B03_korean_slang_fast.wav")),
            ("B04_japanese_tilted", scratch.join("large_scale_clips/B04_japanese_tilted.wav")),
            ("A06_indian_female_ultra", scratch.join("large_scale_clips/A06_indian_female_ultra.wav")),
            ("A07_us_ultra_fast_40", scratch.join("large_scale_clips/A07_us_ultra_fast_40.wav")),
            ("E01_nonstop_30s", scratch.join("large_scale_clips/E01_nonstop_30s.wav")),
        ];

        // Realistic live-VAD chunk durations (including tiny 0.5s/0.8s/1.2s + long 4.5s/8.0s!)
        // Starts with a 0.6s micro-utterance to stress-test the bootstrap trap!
        let chunk_durs_s = [0.6f32, 2.5, 0.5, 1.2, 4.5, 0.8, 8.0, 1.5, 0.7, 3.2];
        let mut a_passed = 0usize;
        let mut a_total = 0usize;
        let mut a_total_false_splits = 0usize;
        let base_t = Instant::now();

        eprintln!("\n==================== SUITE A: SINGLE-SPEAKER STABILITY (16 CLIPS) ====================");
        for (name, path) in &suite_a_clips {
            let wav = load(path.clone());
            // Build a continuous ~25s stream of this single speaker (with 250 ms natural pauses between loops)
            let mut stream = Vec::new();
            while stream.len() < 16_000 * 26 {
                if !stream.is_empty() {
                    stream.extend(std::iter::repeat_n(0.0f32, 4_000));
                }
                stream.extend_from_slice(&wav);
            }

            tracker.reset();
            let mut pos = 0usize;
            let mut now = base_t;
            let mut emitted_spks: BTreeSet<u32> = BTreeSet::new();
            let mut chunks_in = 0usize;
            let mut segs_out = 0usize;

            for (ci, &d_s) in chunk_durs_s.iter().enumerate() {
                let len = (d_s * 16_000.0) as usize;
                if pos + len > stream.len() {
                    break;
                }
                // Add realistic 160 ms VAD pre-roll + 160 ms trail silence on odd chunks
                let mut chunk = Vec::new();
                if ci % 2 == 1 {
                    chunk.extend(std::iter::repeat_n(0.0f32, 2_560));
                }
                chunk.extend_from_slice(&stream[pos..pos + len]);
                if ci % 2 == 1 {
                    chunk.extend(std::iter::repeat_n(0.0f32, 2_560));
                }
                pos += len;
                chunks_in += 1;

                let segs = tracker.split_by_speaker_change(&chunk);
                segs_out += segs.len();
                for (seg_audio, seg_emb) in segs {
                    let (sid, _) = tracker.identify_at(&seg_audio, seg_emb, true, now);
                    emitted_spks.insert(sid);
                    now += Duration::from_millis((seg_audio.len() as u64 * 1000) / 16_000 + 300);
                }
            }

            let false_splits = segs_out.saturating_sub(chunks_in);
            a_total_false_splits += false_splits;
            a_total += 1;
            let ok = emitted_spks.len() == 1 && tracker.speakers().len() == 1 && false_splits == 0;
            if ok {
                a_passed += 1;
            }
            eprintln!(
                "  [SUITE A] {name:24}: chunks={chunks_in} -> segs={segs_out} (false_splits={false_splits}) | unique_spks={} bank={} | {}",
                emitted_spks.len(),
                tracker.speakers().len(),
                if ok { "PASS" } else { "FAIL" }
            );
        }
        eprintln!(
            "==> SUITE A SUMMARY: {a_passed}/{a_total} PERFECT (1.0 speaker, 0 false splits; total_false_splits={a_total_false_splits})\n"
        );

        // =========================================================================
        // SUITE B: Multi-Speaker Separation (2, 3, and 4 Speakers!)
        // =========================================================================
        eprintln!("==================== SUITE B: MULTI-SPEAKER SEPARATION ====================");

        let f01a = load(scratch.join("large_scale_clips/F01_spk1_a.wav"));
        let f01b = load(scratch.join("large_scale_clips/F01_spk1_b.wav"));
        let f02a = load(scratch.join("large_scale_clips/F02_spk2_a.wav"));
        let f02b = load(scratch.join("large_scale_clips/F02_spk2_b.wav"));
        let f03a = load(scratch.join("large_scale_clips/F03_spk3_a.wav"));
        let f03b = load(scratch.join("large_scale_clips/F03_spk3_b.wav"));
        let f04a = load(scratch.join("large_scale_clips/F04_spk4_a.wav"));
        let f04b = load(scratch.join("large_scale_clips/F04_spk4_b.wav"));
        let ind = load(scratch.join("accent_clips/09a_multi_indian.wav"));
        let zhf = load(scratch.join("accent_clips/09b_multi_mandarin.wav"));
        let jpm = load(scratch.join("accent_clips/09c_multi_japanese.wav"));
        let zhm = load(scratch.join("accent_clips/05_mandarin_slang_fast.wav"));
        let aus = load(scratch.join("accent_clips/08_aussie_noisy_quiet.wav"));
        let krm = load(scratch.join("large_scale_clips/B03_korean_slang_fast.wav"));

        let slice_mid = |w: &[f32], dur_s: f32| -> Vec<f32> {
            let n = ((dur_s * 16_000.0) as usize).min(w.len());
            let s = (w.len() - n) / 2;
            w[s..s + n].to_vec()
        };

        let mut run_conv = |label: &str, expected_spks: usize, turns: Vec<(usize, Vec<f32>)>| -> (usize, usize, usize, usize) {
            tracker.reset();
            let mut now = base_t;
            let mut gt_to_pred: HashMap<usize, u32> = HashMap::new();
            let mut pred_to_gt: HashMap<u32, usize> = HashMap::new();
            let mut correct = 0usize;
            let mut total = 0usize;
            let mut pred_spks: BTreeSet<u32> = BTreeSet::new();

            for (gt, audio) in turns {
                let segs = tracker.split_by_speaker_change(&audio);
                let mut chosen = None;
                for (sa, se) in segs {
                    let (sid, _) = tracker.identify_at(&sa, se, true, now);
                    pred_spks.insert(sid);
                    now += Duration::from_millis((sa.len() as u64 * 1000) / 16_000 + 350);
                    if chosen.as_ref().is_none_or(|(best_len, _)| sa.len() > *best_len) {
                        chosen = Some((sa.len(), sid));
                    }
                }
                let sid = chosen.unwrap().1;
                total += 1;
                if let Some(&mapped) = gt_to_pred.get(&gt) {
                    if mapped == sid {
                        correct += 1;
                    }
                } else if !pred_to_gt.contains_key(&sid) {
                    gt_to_pred.insert(gt, sid);
                    pred_to_gt.insert(sid, gt);
                    correct += 1;
                }
            }
            let bank = tracker.speakers().len();
            let acc = 100.0 * correct as f32 / total.max(1) as f32;
            eprintln!(
                "  [SUITE B] {label:38}: spks={}/{expected_spks} (bank={bank}) | turn_reid={correct}/{total} ({acc:.1}%)",
                pred_spks.len()
            );
            (pred_spks.len(), bank, correct, total)
        };

        let b1 = run_conv(
            "2spk_mixed_gender_with_0.6s_backch",
            2,
            vec![
                (0, f01a.clone()),
                (1, f02a.clone()),
                (0, slice_mid(&f01b, 0.65)),
                (1, f02b.clone()),
                (1, slice_mid(&f02a, 0.65)),
                (0, f01b.clone()),
                (1, f02a.clone()),
                (0, f01a.clone()),
            ],
        );
        let b2 = run_conv(
            "2spk_same_gender_male_us_in",
            2,
            vec![
                (0, f01a.clone()),
                (1, f03a.clone()),
                (0, f01b.clone()),
                (1, f03b.clone()),
                (0, f01a.clone()),
                (1, f03a.clone()),
            ],
        );
        let b3 = run_conv(
            "2spk_same_gender_sim_pitch_jp_kr",
            2,
            vec![
                (0, jpm.clone()),
                (1, krm.clone()),
                (0, jpm.clone()),
                (1, krm.clone()),
                (0, jpm.clone()),
                (1, krm.clone()),
            ],
        );
        let b4 = run_conv(
            "2spk_mandarin_plus_japanese",
            2,
            vec![
                (0, zhm.clone()),
                (1, jpm.clone()),
                (0, zhm.clone()),
                (1, jpm.clone()),
                (0, zhm.clone()),
                (1, jpm.clone()),
            ],
        );
        let b5 = run_conv(
            "2spk_indian_plus_aussie",
            2,
            vec![
                (0, ind.clone()),
                (1, aus.clone()),
                (0, ind.clone()),
                (1, aus.clone()),
                (0, ind.clone()),
                (1, aus.clone()),
            ],
        );
        let b6 = run_conv(
            "3spk_roundtable_F01_F02_F03",
            3,
            vec![
                (0, f01a.clone()),
                (1, f02a.clone()),
                (2, f03a.clone()),
                (0, f01b.clone()),
                (2, f03b.clone()),
                (1, f02b.clone()),
            ],
        );
        let b7 = run_conv(
            "3spk_multilang_in_zh_jp",
            3,
            vec![
                (0, ind.clone()),
                (1, zhf.clone()),
                (2, jpm.clone()),
                (0, ind.clone()),
                (2, jpm.clone()),
                (1, zhf.clone()),
            ],
        );
        let b8 = run_conv(
            "4spk_roundtable_F01_F02_F03_F04",
            4,
            vec![
                (0, f01a.clone()),
                (1, f02a.clone()),
                (2, f03a.clone()),
                (3, f04a.clone()),
                (1, f02b.clone()),
                (0, f01b.clone()),
                (3, f04b.clone()),
                (2, f03b.clone()),
            ],
        );

        let handoff_cases: Vec<(&str, usize, Vec<Vec<f32>>)> = vec![
            ("handoff_0ms_in_plus_jp", 2, vec![ind.clone(), jpm.clone()]),
            ("handoff_0ms_same_gender_m_F01_F03", 2, vec![f01a.clone(), f03a.clone()]),
            ("handoff_0ms_zh_m_plus_zh_f", 2, vec![zhm.clone(), zhf.clone()]),
            ("handoff_0ms_ABA_F01_F02_F01", 2, vec![f01a.clone(), f02a.clone(), f01b.clone()]),
        ];
        for (hname, exp_spks, parts) in handoff_cases {
            let mut combined = Vec::new();
            for p in &parts {
                combined.extend_from_slice(p);
            }
            tracker.reset();
            let segs = tracker.split_by_speaker_change(&combined);
            let mut ids = Vec::new();
            let mut now = base_t;
            for (sa, se) in segs {
                let (sid, _) = tracker.identify_at(&sa, se, true, now);
                ids.push(sid);
                now += Duration::from_secs(2);
            }
            let uniq: BTreeSet<u32> = ids.iter().copied().collect();
            eprintln!(
                "  [HANDOFF] {hname:38}: segs={} -> ids={ids:?} (unique={}/{exp_spks}, bank={})",
                ids.len(),
                uniq.len(),
                tracker.speakers().len()
            );
            assert_eq!(uniq.len(), exp_spks, "{hname}: wrong handoff speaker count");
            assert_eq!(tracker.speakers().len(), exp_spks, "{hname}: ghost speaker in bank");
        }

        assert_eq!(a_passed, a_total, "Suite A: expected 100% single-speaker stability");
        for (name, exp, (got_spks, bank, corr, tot)) in [
            ("B1", 2, b1),
            ("B2", 2, b2),
            ("B3", 2, b3),
            ("B4", 2, b4),
            ("B5", 2, b5),
            ("B6", 3, b6),
            ("B7", 3, b7),
            ("B8", 4, b8),
        ] {
            assert_eq!(got_spks, exp, "{name}: wrong speaker count (bank={bank})");
            assert_eq!(bank, exp, "{name}: ghost speaker in bank");
            assert!(
                (corr as f32 / tot as f32) >= 0.80,
                "{name}: turn re-ID {corr}/{tot} too low"
            );
        }
    }
}
