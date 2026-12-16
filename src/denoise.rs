//! Noise suppression core: DeepFilterNet3 (48 kHz, full-band) running on the CPU through `tract`.
//!
//! The model works on 10 ms hops (480 samples @ 48 kHz) with a 20 ms analysis window.
//! `Denoiser::process` takes one hop of noisy audio and returns one hop of cleaned audio,
//! delayed by `delay_samples()` (window overlap + model look-ahead).

use anyhow::{Context, Result};
use df::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Sample rate the model runs at. Everything inside the engine runs at this rate.
pub const MODEL_RATE: u32 = 48_000;

static MODEL_STANDARD: &[u8] = include_bytes!("../models/DeepFilterNet3_onnx.tar.gz");
static MODEL_LOW_LATENCY: &[u8] = include_bytes!("../models/DeepFilterNet3_ll_onnx.tar.gz");

/// Which DeepFilterNet3 network to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Model {
    /// DeepFilterNet3 with 2 frames (20 ms) of look-ahead: ~40 ms algorithmic latency.
    /// NOT used by the app: in live tests it swallowed the first ~0.5 s of speech after a quiet
    /// stretch (and up to 7 s after a cold start). Kept for the benchmark tool only.
    Standard,
    /// DeepFilterNet3 "ll" (no look-ahead, larger network): ~20 ms algorithmic latency.
    /// The app always uses this one: it never lost speech onsets in any test.
    #[default]
    LowLatency,
}

impl Model {
    pub fn label(self) -> &'static str {
        match self {
            Model::Standard => "DeepFilterNet3 (look-ahead)",
            Model::LowLatency => "DeepFilterNet3 (low-latency)",
        }
    }
}

/// Local-SNR gates that never trigger (the network's LSNR output is clamped to [-15, 35] dB):
/// every stage runs on every frame, exactly like the offline reference implementation.
pub const NO_GATING: (f32, f32, f32) = (-15.0, 35.0, 35.0);

/// Strength in percent (0..=100) -> DeepFilterNet attenuation limit in dB.
/// 100 % = no limit (the network removes as much noise as it can, silence between words is silent).
/// Lower values keep a little of the room in the signal, which some people find more natural.
pub fn strength_to_atten_db(strength_pct: f32) -> f32 {
    let s = strength_pct.clamp(0.0, 100.0);
    if s >= 99.5 {
        100.0 // libDF treats >= 100 dB as "unlimited"
    } else {
        // 0 % -> 6 dB of reduction, 99 % -> ~60 dB, roughly linear in dB (= perceptually even steps).
        6.0 + 0.545 * s
    }
}

#[derive(Clone)]
pub struct Denoiser {
    df: DfTract,
    hop: usize,
    delay: usize,
    noisy: Array2<f32>,
    enh: Array2<f32>,
    atten_db: f32,
    last_lsnr: f32,
}

impl Denoiser {
    /// `post_filter_beta`: DeepFilterNet's perceptual post-filter (0 = off, 0.02 = recommended).
    pub fn new(model: Model, post_filter_beta: f32) -> Result<Self> {
        Self::with_thresholds(model, post_filter_beta, Some(NO_GATING))
    }

    /// `thresholds` = (min_db, max_db_erb, max_db_df) local-SNR gates of libDF; None = libDF's
    /// defaults (-10, 30, 20), which we found to badly damage speech with DeepFilterNet3: skipping
    /// the deep-filter stage on "clean" frames leaves the voice band (< 4.8 kHz) to the ERB gains,
    /// which the network never trained to produce on their own. See test-audio/eval_results.txt.
    pub fn with_thresholds(model: Model, post_filter_beta: f32, thresholds: Option<(f32, f32, f32)>) -> Result<Self> {
        let bytes = match model {
            Model::Standard => MODEL_STANDARD,
            Model::LowLatency => MODEL_LOW_LATENCY,
        };
        // Test hook for candidate models (benchmark/research only): VOICE_MODEL_FILE=<model .tar.gz>
        // replaces the embedded low-latency model. The app never sets it.
        let override_bytes = match (model, std::env::var_os("VOICE_MODEL_FILE")) {
            (Model::LowLatency, Some(p)) => Some(std::fs::read(&p).with_context(|| format!("reading {p:?}"))?),
            _ => None,
        };
        let params = DfParams::from_bytes(override_bytes.as_deref().unwrap_or(bytes)).context("loading DeepFilterNet model")?;
        let mut rp = RuntimeParams::default_with_ch(1)
            .with_post_filter(post_filter_beta)
            .with_atten_lim(100.0);
        if let Some((a, b, c)) = thresholds {
            rp = rp.with_thresholds(a, b, c);
        }
        let df = DfTract::new(params, &rp).context("initialising DeepFilterNet")?;
        let hop = df.hop_size;
        // STFT overlap (window - hop) + model look-ahead frames. Verified by cross-correlation in
        // `voice-bench delay` (see README / test report).
        let delay = df.fft_size - df.hop_size + df.lookahead * df.hop_size;
        assert_eq!(df.sr as u32, MODEL_RATE);
        Ok(Self {
            df,
            hop,
            delay,
            noisy: Array2::zeros((1, hop)),
            enh: Array2::zeros((1, hop)),
            atten_db: 100.0,
            last_lsnr: 0.0,
        })
    }

    /// Samples per call to `process` (480 = 10 ms).
    pub fn hop_size(&self) -> usize {
        self.hop
    }

    /// Algorithmic delay between an input sample and the matching output sample, in samples.
    pub fn delay_samples(&self) -> usize {
        self.delay
    }

    pub fn set_atten_db(&mut self, db: f32) {
        if (db - self.atten_db).abs() > 0.05 {
            self.atten_db = db;
            self.df.set_atten_lim(db);
        }
    }

    pub fn set_post_filter(&mut self, beta: f32) {
        self.df.set_pf_beta(beta);
    }

    /// Local SNR estimate (dB) of the last processed frame, as reported by the network.
    pub fn last_lsnr(&self) -> f32 {
        self.last_lsnr
    }

    /// Process exactly one hop. `input.len() == output.len() == hop_size()`.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.hop);
        debug_assert_eq!(output.len(), self.hop);
        // The network was trained on [-1, 1] audio; keep NaN/inf from a broken driver out of it.
        for (d, &s) in self.noisy.iter_mut().zip(input) {
            *d = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        }
        match self.df.process(self.noisy.view(), self.enh.view_mut()) {
            Ok(lsnr) => {
                self.last_lsnr = lsnr;
                output.copy_from_slice(self.enh.as_slice().unwrap());
            }
            Err(e) => {
                log::error!("DeepFilterNet frame failed: {e:#}");
                output.fill(0.0);
            }
        }
    }
}
