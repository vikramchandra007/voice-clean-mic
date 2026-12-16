# Voice

Voice is a Windows app that removes background noise from a microphone in real time. It runs the DeepFilterNet3 model on the CPU and sends the cleaned audio to a virtual audio cable (VB-CABLE), so Discord, games or OBS can use it like any other microphone. It was written to replace Voicemod's Clean Mic.

Everything runs locally. The app is written in Rust, and the model runs through tract, a Rust ONNX runtime, so no Python is needed to run it.

The repo also has a newer, separate part: live speech translation on an NVIDIA GPU (see [Live translation](#live-translation)). All the measurements below are for the noise removal.

## How it works

```text
microphone --WASAPI--> capture thread: downmix to mono, resample to 48 kHz
                       -> DeepFilterNet3 (10 ms steps) -> on/off fade -> safety limiter
                       -> one resampler per output --> CABLE Input (the virtual microphone)
                                                   --> headphones ("Hear myself", optional)
```

- Model: The app uses the low-latency version of DeepFilterNet3 (`models/DeepFilterNet3_ll_onnx.tar.gz`, built into the exe), which works in 10 ms steps at 48 kHz. The standard DeepFilterNet3 scores slightly higher offline, but it looks 40 ms ahead. In live tests it also swallowed about half a second of speech after a quiet stretch, and up to 7 s right after starting, so the app uses only the low-latency model.
- Two fixes to libDF, DeepFilterNet's Rust library (`vendor/deep_filter/src/tract.rs`, marked `VOICE PATCH`):
  1. Upstream skips the two decoder networks on frames whose local SNR is outside set limits. The decoders are stateful (GRUs and convolutions with history), so skipped frames leave them behind the encoder. With the standard model, this skipping dropped SI-SDR on the upstream demo clip from 15.1 dB to 5.9 dB. Voice always runs both decoders and only applies their output conditionally.
  2. Upstream stops processing after 5 frames below −70 dBFS. In a quiet room or with a low-gain microphone that is most of the time, so every word after a pause started with stale state. Voice always processes.

  On VoiceBank+DEMAND the two fixes raise PESQ from 2.51 to 3.05 for the low-latency model, and from 2.07 to 3.10 for the standard one.
- Clock drift: The microphone, VB-CABLE and the headphones each run on their own clock, at very slightly different speeds. Each output has its own resampler, and a PI controller steers that resampler's ratio to keep the output's buffer at a small, steady fill level. The audio never crackles from running dry, and the delay never creeps up, even after hours.
- Buffer safety margin: After a burst of underruns the margin goes up, then comes back down to the level that held before the burst within about 4 minutes. Before this fix it came down 0.5 ms every 2 minutes, so a 40 ms margin took about 2.5 hours to recover. Unit tests in `src/engine.rs` cover this.
- Smooth controls: The audio threads run in Windows' "Pro Audio" scheduling class (MMCSS). Turning the filter on or off cross-fades over 30 ms. The Strength slider changes the amount of noise reduction gradually (at most 6 dB per 10 ms), so neither makes a click.
- Enhance (optional, off by default): `src/enhance.rs` applies, in order:
  - a 75 Hz low-cut
  - −1.5 dB around 300 Hz and +2 dB around 3.2 kHz
  - a de-esser (at most 6 dB above 5 kHz)
  - a leveller towards about −18 LUFS that only adapts while you talk
  - a gentle 2.5:1 compressor

## Results

### VoiceBank+DEMAND (public test set, 824 clips)

| | PESQ | STOI | SI-SDR |
|---|---|---|---|
| Noisy input | 1.97 | 0.921 | 8.4 dB |
| RNNoise | 2.31 | 0.919 | 13.0 dB |
| DeepFilterNet3 low-latency, stock libDF | 2.51 | 0.930 | 17.2 dB |
| Voice (DeepFilterNet3 low-latency, fixed libDF) | 3.05 | 0.950 | 18.7 dB |
| DeepFilterNet3 standard, stock libDF | 2.07 | 0.863 | 9.2 dB |
| DeepFilterNet3 standard, fixed libDF | 3.10 | 0.945 | 18.9 dB |
| DPDFNet-2 (48 kHz) | 3.01 | 0.940 | 18.9 dB |
| DPDFNet-8 (48 kHz) | 2.92 | 0.933 | 19.0 dB |

These were scored with `tools/vb_eval.py`, which gives the published numbers for the noisy input (PESQ 1.97). The DeepFilterNet3 paper reports 3.17 for the standard model; it measured 3.10 here. The full table, with CSIG, CBAK and COVL, is in [docs/results/voicebank_demand.md](docs/results/voicebank_demand.md).

### Blind test on noise the models never saw (320 mixes)

Mixes: Clean speech from 40 speakers of the DNS Challenge, mixed with noise at 0, 5, 10 and 20 dB SNR:
- Set A is noise no model was trained on: recordings of a keyboard and a room through two different microphones, plus synthetic fan hum and typing.
- Set B is everyday sounds from ESC-50.

Scoring: Each output is compared with its clean original on:
- PESQ, ESTOI and SI-SDR
- DNSMOS, a model that predicts listener ratings
- voiceprint similarity from a WeSpeaker model (does it still sound like the same person)
- how much quieter the noise gets

The scripts are `tools/benchmark.py`, `tools/benchmark_rivals.py` and `tools/bench_report.py`. Means with 95 % bootstrap confidence intervals and paired Wilcoxon tests are in [docs/results/blind_benchmark.md](docs/results/blind_benchmark.md).

| All 320 mixes | PESQ | ESTOI | SI-SDR | DNSMOS | Voiceprint | Noise reduction |
|---|---|---|---|---|---|---|
| Noisy input | 1.57 | 0.804 | 7.8 dB | 2.53 | 0.934 | 0 dB |
| RNNoise | 1.92 | 0.836 | 10.8 dB | 2.90 | 0.908 | −14.6 dB |
| DeepFilterNet3 standard, fixed libDF | 2.49 | 0.898 | 12.0 dB | 3.26 | 0.885 | −32.2 dB |
| DPDFNet-2 | 2.65 | 0.920 | 18.1 dB | 3.26 | 0.896 | −38.6 dB |
| DPDFNet-8 | 2.78 | 0.927 | 18.6 dB | 3.26 | 0.905 | −40.6 dB |
| Voice | 2.80 | 0.916 | 17.8 dB | 3.27 | 0.902 | −30.5 dB |

In the report, Voice as shipped is the row "DFN3-LL, no rumble filter". The row named "Voice (DFN3-LL)" there still had a 35 Hz rumble filter. The filter was removed after this test: it changed nothing audible but lowered SI-SDR from 17.8 to 12.5 dB.

DPDFNet-8 ties with Voice on PESQ (p = 0.24) and removes more noise. But it looks 40 ms ahead and was too slow to run live on this PC.

These changes were tried on the same mixes and dropped:
- DeepFilterNet's post-filter: PESQ 2.80 → 2.61, voiceprint 0.902 → 0.884.
- A "pause cleaner" that turns the audio further down between words: PESQ 2.74 at −10 dB, 2.67 at −20 dB.
- The rumble filter above.
- Three fine-tuning runs (see [Limitations](#limitations)).

### Against Voicemod and SteelSeries Sonar

Neither app can process files offline, so both were measured from the outside (`tools/blackbox_rival.py`):
- 40 of the 320 mixes (5 per noise level and noise set) were played in real time into VB-CABLE, which the app used as its microphone.
- The app's own virtual microphone was recorded.
- Each clip was aligned to the original by cross-correlation and scored with the same code as above.

A plain pass-through over the same path scored the same as the original input, so the path itself changes nothing.

Settings tested:
- Voicemod V3's Clean Mic as installed, with its Background Noise Reduction off and then on.
- Sonar's ClearCast with the "Balanced" preset (ClearCast at 90 %).

Measured on 22 November 2026.

| Same 40 mixes | PESQ | ESTOI | DNSMOS | Voiceprint | Noise in pauses | Delay added |
|---|---|---|---|---|---|---|
| Noisy input | 1.54 | 0.79 | 2.50 | 0.91 | 0 dB | |
| Voicemod Clean Mic | 1.44 | 0.74 | 2.09 | 0.88 | +9.2 dB | about 85 ms |
| Voicemod Clean Mic + Background Noise Reduction | 1.60 | 0.80 | 2.91 | 0.80 | −20.7 dB | about 105 ms |
| SteelSeries Sonar ClearCast | 2.23 | 0.86 | 3.09 | 0.88 | −26.5 dB | about 150 ms |
| Voice | 2.79 | 0.91 | 3.26 | 0.87 | −29.6 dB | about 25–35 ms |

Voicemod's default Clean Mic made the pauses louder (+9.2 dB), because it raises the level of everything. All the score differences between Voice and Voicemod in this table are significant (paired Wilcoxon, p < 0.00001), except the voiceprint score against Voicemod's default mode, which is a tie.

### CPU use

On an Intel i9-10900, the model takes about 2.6 ms of one CPU core per 10 ms of audio, which is about 1 to 2 % of the whole CPU.

## Limitations

- Mouth sounds next to words: Quiet mouth sounds right next to words, such as sipping a drink, get through: the model treats them as part of the speech.
  - Three fine-tuning runs of the model (`tools/finetune/`) fixed most of that. In one test clip a sip went from −0.6 dB to −19.4 dB.
  - The cost was clipped word starts. Shipped, 15.1 % of the word starts after a pause lose more than 6 dB in their first 50 ms; after fine-tuning it was 20.1 %, 23.4 % and 28.9 %.
  - PESQ on the blind test also fell from 2.80 to 2.68.
  - So the original model was kept. Reports: [run 1](docs/results/finetune_run1.md), [run 2](docs/results/finetune_run2.md).
- Untested by hand: The tray menu and the recovery after a device is unplugged were not tested by hand.

## Live translation

This part was added in December 2026 and is separate from the noise removal.

How it runs: It needs an NVIDIA GPU and runs inside the same exe, with its own CUDA kernels: PTX built into the exe and loaded through the NVIDIA driver, so no CUDA toolkit is needed. The models are downloaded from Hugging Face the first time translation is turned on, into the usual Hugging Face cache. Set `HF_TOKEN` if a model needs a login.

Outgoing: Your cleaned microphone audio goes through these steps:
1. Silero VAD finds where you speak.
2. Speech recognition, with Cohere Transcribe 2.0 or Qwen3-ASR (chosen in the app).
3. Translation with Tencent's HY-MT1.5-1.8B.
4. Speech in your own voice with VoxCPM2, sent to the virtual microphone.

The voice sample VoxCPM2 copies is taken from your own microphone. It is only ever stored encrypted (`crates/voice_pqc`):
- X25519 + ML-KEM-1024 key exchange
- AES-256-GCM
- an ML-DSA-87 signature
- the key sealed with Windows DPAPI

Incoming: Audio from one app, or from all apps except Voice, becomes floating subtitles.
- It uses Windows process loopback, which needs Windows 11 or Windows 10 build 20348+.
- Speakers are told apart with NVIDIA's Nemotron-3 diarization model and CAM++ voiceprints.
- An optional English dub can play on the headphones.

Other features:
- Text highlighted in other apps can be translated too: select it, or press Alt+T.
- Slang glossaries for several languages, with optional web lookups for tooltips.

Measured so far: With Qwen3-ASR-1.7B, HY-MT1.5-1.8B, VoxCPM2 and the speaker models loaded, it takes about 30 s to load and uses about 7 GB of graphics memory on an RTX 5070 Ti. Its accuracy and delay have not been measured the way the noise removal's were.

## Building and running

Requirements:
- Windows 10 or 11 (64-bit)
- Rust with the MSVC toolchain
- [VB-CABLE](https://vb-audio.com/Cable/) (free; install it as administrator and restart)

Build and start:

```powershell
cargo build --release --bin voice
target\release\voice.exe
```

Setup: A microphone icon appears in the tray.
1. Pick your microphone, or leave it on the Windows default.
2. Leave "Send clean voice to" on `CABLE Input (VB-Audio Virtual Cable)`.
3. In Discord, a game or OBS, choose `CABLE Output (VB-Audio Virtual Cable)` as the input device.
4. Turn off that app's own noise suppression, so the two don't fight.

Files: Settings are kept in `%APPDATA%\Voice\settings.json`, and the log in `%APPDATA%\Voice\voice.log`. `update-voice.ps1` copies a new build to `dist\Voice\` and restarts it in the tray.

Tests and tools:

```powershell
cargo test --lib                                # 14 unit tests: buffer policy, settings, text selection, translation helpers, encryption
cargo build --release --features bench --bins   # adds voice-bench: offline DeepFilterNet vs RNNoise, quality, timing and delay
target\release\voice-probe.exe list             # voice-probe: lists devices, records, measures delay through the running app
```

The Python scripts in `tools/` produced the results above. Each one lists its inputs at the top.

## Layout

```text
src/main.rs             window (egui), tray icon, device lists, translation controls
src/engine.rs           real-time engine: capture and processing, outputs, drift control, buffer policy
src/audio.rs            WASAPI capture and playback, per-app loopback capture
src/denoise.rs          DeepFilterNet3 wrapper
src/dsp.rs              resampler, limiter, filters
src/enhance.rs          optional Enhance chain
src/settings.rs         settings file, Start with Windows
src/logger.rs           background log writer
src/translator.rs       connects the translation runtime to the app and the subtitles
src/selection.rs        translating highlighted text in other apps
src/pq_crypto.rs        re-exports voice_pqc
src/bin/bench.rs        voice-bench
src/bin/probe.rs        voice-probe
vendor/deep_filter/     libDF with the two VOICE PATCH fixes
models/                 DeepFilterNet3 models (low-latency and standard)
assets/                 icon, Silero VAD model
crates/voice_runtime/   translation runtime: voice activity, speakers, slang, scheduling, model downloads
crates/voice_ai/        CUDA kernels, speech recognition, the HY-MT translation model, CAM++ and Silero on the CPU
crates/voice_nemotron/  speaker diarization (Nemotron-3)
crates/voice_voxcpm/    VoxCPM2 speech synthesis
crates/voice_pqc/       encryption for the stored voice sample
crates/voice_gpu/       older GPU kernel crate, not used by the app
tools/                  benchmark, scoring and fine-tuning scripts (Python)
docs/results/           benchmark reports
```

## License

MIT (see [LICENSE](LICENSE)).

Third-party parts:
- DeepFilterNet (`vendor/deep_filter`, `models/`) is MIT / Apache-2.0.
- Silero VAD is MIT.
- The Rust dependencies are MIT and/or Apache-2.0.
- The translation models are downloaded from their own Hugging Face pages, under their own licenses.
- VB-CABLE is a separate product by VB-Audio and is not included.
