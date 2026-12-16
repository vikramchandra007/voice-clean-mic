//! Voice: a standalone real-time "Clean Mic" for Windows.
//!
//! * `denoise`  - DeepFilterNet3 noise suppression (CPU, via tract)
//! * `dsp`      - high-pass, delay line, limiter, drift-compensating resampler
//! * `audio`    - WASAPI capture/render (shared mode, low-latency where the driver allows)
//! * `engine`   - real-time threads, clock-drift control, device supervision/recovery
//! * `settings` - persisted settings and the "Start with Windows" switch
pub mod audio;
pub mod denoise;
pub mod dsp;
pub mod enhance;
pub mod engine;
pub mod logger;
pub mod pq_crypto;
pub mod selection;
pub mod settings;
pub mod translator;
