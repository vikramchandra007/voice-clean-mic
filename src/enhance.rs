//! "Enhance": optional, gentle voice-clarity chain that keeps it *your* voice.
//!
//! Order (the usual broadcast/podcast chain): corrective EQ -> de-esser -> leveler -> compressor.
//! (The engine's safety limiter follows.)
//!
//! * Low-cut 75 Hz: removes boom from mic proximity and breath pops (below any voice fundamental
//!   that matters for intelligibility).
//! * -1.5 dB around 300 Hz (wide): less "mud"/boxiness from small rooms and headset mics.
//! * +2 dB around 3.2 kHz (wide): the 2-4 kHz band carries most of speech intelligibility.
//! * De-esser: only when "s"/"sh" sounds are harsh, turns the 5 kHz+ band down (max 6 dB).
//! * Leveler: slowly brings your speaking level to a steady target (about -20 dBFS RMS, roughly
//!   -18 LUFS for speech). It only adapts while you are talking, so pauses are never pumped up.
//! * Compressor: 2.5:1 above -16 dBFS with a soft knee, smoothing only the loudest peaks.
//!
//! The tonal changes are at most 2 dB and broad; there is no pitch shifting, formant change or
//! generated sound.

use crate::dsp::HighPass;

/// RBJ biquad (direct form II transposed).
#[derive(Clone)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn from(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0, z1: 0.0, z2: 0.0 }
    }

    pub fn peaking(rate: f32, f0: f32, q: f32, gain_db: f32) -> Self {
        let a = 10f32.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * f0 / rate;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q);
        Self::from(1.0 + alpha * a, -2.0 * c, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * c, 1.0 - alpha / a)
    }

    pub fn highpass(rate: f32, f0: f32, q: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * f0 / rate;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q);
        Self::from((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn flush_denormals(&mut self) {
        if self.z1.abs() < 1e-20 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-20 {
            self.z2 = 0.0;
        }
    }
}

fn coef(time_s: f32, rate: f32) -> f32 {
    1.0 - (-1.0 / (time_s * rate)).exp()
}

fn db(x: f32) -> f32 {
    10.0 * x.max(1e-20).log10()
}

pub struct Enhancer {
    rate: f32,
    // tone
    low_cut: HighPass,
    mud: Biquad,
    presence: Biquad,
    // de-esser
    sib_split: Biquad, // 2nd-order high-pass at 5 kHz, isolates sibilance
    sib_env: f32,
    full_env: f32,
    sib_gain: f32,
    // leveler
    speech_pow: f32, // smoothed speech power (only updated while speaking)
    have_level: bool,
    level_gain_db: f32,
    speech_time_s: f32,
    hold_s: f32,
    open: f32,
    // compressor
    comp_env_db: f32,
    // stats for tests/UI
    pub last_level_gain_db: f32,
    pub last_comp_gr_db: f32,
    pub last_deess_db: f32,
}

/// Leveler target: speech RMS while talking, dBFS.
pub const LEVEL_TARGET_DB: f32 = -20.0;
const LEVEL_MAX_BOOST_DB: f32 = 18.0;
const LEVEL_MAX_CUT_DB: f32 = -10.0;

impl Enhancer {
    pub fn new(rate: f32) -> Self {
        Self {
            rate,
            low_cut: HighPass::new(75.0, rate),
            mud: Biquad::peaking(rate, 300.0, 0.8, -1.5),
            presence: Biquad::peaking(rate, 3200.0, 0.8, 2.0),
            sib_split: Biquad::highpass(rate, 5000.0, 0.707),
            sib_env: 0.0,
            full_env: 0.0,
            sib_gain: 1.0,
            speech_pow: 0.0,
            have_level: false,
            level_gain_db: 0.0,
            speech_time_s: 0.0,
            hold_s: 0.0,
            open: 0.0,
            comp_env_db: -120.0,
            last_level_gain_db: 0.0,
            last_comp_gr_db: 0.0,
            last_deess_db: 0.0,
        }
    }

    /// Starts the leveler at a previously learned gain (remembered between app runs).
    pub fn set_level_gain_db(&mut self, db: f32) {
        self.level_gain_db = db.clamp(LEVEL_MAX_CUT_DB, LEVEL_MAX_BOOST_DB);
        if db != 0.0 {
            self.speech_time_s = 10.0; // already learned: no fast-learning phase
        }
    }

    /// The leveler's current gain (to remember it for next time).
    pub fn level_gain_db(&self) -> f32 {
        self.level_gain_db
    }

    /// Processes one block in place. `speech_conf_db` is the noise suppressor's local SNR
    /// estimate for this block (DeepFilterNet LSNR); it decides when the leveler may adapt.
    pub fn process(&mut self, buf: &mut [f32], speech_conf_db: f32) {
        let n = buf.len().max(1) as f32;

        // ---- 1. tone: low-cut, mud, presence ----
        self.low_cut.process(buf);
        for x in buf.iter_mut() {
            *x = self.presence.tick(self.mud.tick(*x));
        }
        self.mud.flush_denormals();
        self.presence.flush_denormals();

        // ---- 2. de-esser (split band, sample-accurate envelopes) ----
        let a_att = coef(0.001, self.rate);
        let a_rel = coef(0.060, self.rate);
        let mut max_red = 0.0f32;
        for x in buf.iter_mut() {
            let hi = self.sib_split.tick(*x);
            let hp = hi * hi;
            let fp = *x * *x;
            self.sib_env += (if hp > self.sib_env { a_att } else { a_rel }) * (hp - self.sib_env);
            self.full_env += (if fp > self.full_env { a_att } else { a_rel }) * (fp - self.full_env);
            // Sibilant when the >5 kHz band holds more than ~40 % of the energy and is loud enough.
            let ratio_db = db(self.sib_env) - db(self.full_env);
            let target = if db(self.sib_env) > -45.0 && ratio_db > -4.0 {
                10f32.powf(-((ratio_db + 4.0) * 1.5).min(6.0) / 20.0)
            } else {
                1.0
            };
            self.sib_gain += (if target < self.sib_gain { 0.2 } else { 0.002 }) * (target - self.sib_gain);
            // Turn only the high band down: x = low + hi*g  =>  x - hi*(1-g)
            *x -= hi * (1.0 - self.sib_gain);
            max_red = max_red.max(-20.0 * self.sib_gain.max(1e-6).log10());
        }
        self.sib_split.flush_denormals();
        self.last_deess_db = max_red;

        // ---- 3. leveler (adapts only while speaking) ----
        let pow = buf.iter().map(|x| x * x).sum::<f32>() / n;
        let lvl = db(pow);
        let speaking = speech_conf_db > 3.0 && lvl > -62.0;
        let dt = n / self.rate;
        if speaking {
            // ~300 ms integration of the speaking level
            let a = 1.0 - (-dt / 0.3).exp();
            if !self.have_level {
                self.speech_pow = pow;
                self.have_level = true;
            } else {
                self.speech_pow += a * (pow - self.speech_pow);
            }
            let want = (LEVEL_TARGET_DB - db(self.speech_pow)).clamp(LEVEL_MAX_CUT_DB, LEVEL_MAX_BOOST_DB);
            let err = want - self.level_gain_db;
            // Gentle when close (3 dB/s up, 8 dB/s down: never audible "pumping"), quicker when
            // far off (e.g. the first sentence of the day), proportional to the error.
            let mut rate = if err > 0.0 { 3.0 + 0.8 * err } else { 8.0 + 0.8 * -err };
            // First ~1.5 s of speech ever: learn your level 3x faster.
            if self.speech_time_s < 1.5 {
                rate *= 3.0;
            }
            self.speech_time_s += dt;
            let step = rate * dt;
            self.level_gain_db += err.clamp(-step, step);
            self.hold_s = 0.2;
        } else {
            self.hold_s -= dt;
        }
        // The boost only applies while you talk (and 0.2 s after): in pauses the gain glides back
        // to exactly 1, so Enhance never makes the background louder than without it.
        // Opens instantly on the first block of speech (the moment before is silence, so the step
        // is inaudible and the first consonant gets the full level), closes gently (100 ms).
        let opening = self.hold_s > 0.0 && self.open < 0.999;
        if self.hold_s > 0.0 {
            self.open = 1.0;
        } else {
            self.open += (1.0 - (-dt / 0.10).exp()) * (0.0 - self.open);
        }
        let applied = if self.level_gain_db > 0.0 { self.level_gain_db * self.open } else { self.level_gain_db };
        let g_from = if opening { applied } else { self.last_level_gain_db };
        let g_to = applied;
        self.last_level_gain_db = g_to;
        for (i, x) in buf.iter_mut().enumerate() {
            let g = g_from + (g_to - g_from) * (i as f32 + 1.0) / n;
            *x *= 10f32.powf(g / 20.0);
        }

        // ---- 4. compressor (soft knee, 2.5:1 above -16 dBFS) ----
        let att = coef(0.005, self.rate);
        let rel = coef(0.120, self.rate);
        const T: f32 = -16.0;
        const R: f32 = 2.5;
        const KNEE: f32 = 6.0;
        let mut max_gr = 0.0f32;
        for x in buf.iter_mut() {
            let lv = 20.0 * x.abs().max(1e-9).log10();
            self.comp_env_db += (if lv > self.comp_env_db { att } else { rel }) * (lv - self.comp_env_db);
            let e = self.comp_env_db;
            let over = e - T;
            let gr = if over <= -KNEE / 2.0 {
                0.0
            } else if over >= KNEE / 2.0 {
                over * (1.0 - 1.0 / R)
            } else {
                (1.0 - 1.0 / R) * (over + KNEE / 2.0).powi(2) / (2.0 * KNEE)
            };
            max_gr = max_gr.max(gr);
            *x *= 10f32.powf(-gr / 20.0);
        }
        if self.comp_env_db < -120.0 {
            self.comp_env_db = -120.0;
        }
        self.last_comp_gr_db = max_gr;
    }
}
