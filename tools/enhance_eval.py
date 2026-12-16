"""Does "Enhance" keep it your voice? Offline test of Voice with and without Enhance.

Usage: python -I tools/enhance_eval.py <project_dir> <dnsmos sig_bak_ovr.onnx>
Writes test-audio/enhance/* and prints a report (also saved to test-audio/enhance_results.txt).
"""
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

PROJ = os.path.abspath(sys.argv[1])
DNSMOS = sys.argv[2]
BENCH = os.path.join(PROJ, "target", "release", "voice-bench.exe")
OUT = os.path.join(PROJ, "test-audio", "enhance")
os.makedirs(OUT, exist_ok=True)
SR = 48000
DELAY = 480  # DeepFilterNet3-LL algorithmic delay

CLIPS = {
    "your voice, Zeb headset mic": "test-audio/voice_test2/Microphone__Zeb_SoundMX_.wav",
    "your voice, USB mic": "test-audio/voice_test2/Microphone__USB_PnP_Audio_Device_.wav",
    "clean studio speech": "test-audio/input/clean_freesound_33711.wav",
    "speech + typing (5 dB)": "test-audio/mixes/keyboard_snr5.wav",
    "speech + fan/hum (5 dB)": "test-audio/mixes/fan+hum_snr5.wav",
}

so = ort.SessionOptions()
so.intra_op_num_threads = 2
so.inter_op_num_threads = 1
SESS = ort.InferenceSession(DNSMOS, so, providers=["CPUExecutionProvider"])


def dnsmos(x48):
    x = resample_poly(x48, 1, 3).astype(np.float32)
    L = int(9.01 * 16000)
    while len(x) < L:
        x = np.append(x, x)
    res = []
    for i in range(int(np.floor(len(x) / 16000) - 9.01) + 1):
        seg = x[i * 16000:i * 16000 + L]
        if len(seg) < L:
            continue
        sig, bak, ovr = SESS.run(None, {"input_1": seg[None, :]})[0][0]
        res.append((np.poly1d([-0.08397278, 1.22083953, 0.0052439])(sig),
                    np.poly1d([-0.13166888, 1.60915514, -0.39604546])(bak),
                    np.poly1d([-0.06766283, 1.11546468, 0.04602535])(ovr)))
    return np.mean(res, axis=0)


def frames_db(x, n=480):
    k = len(x) // n
    return 10 * np.log10(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1) + 1e-20)


def third_octave_ltas(x, active):
    """Long-term spectrum (dB) in 1/3-octave bands 100 Hz - 10 kHz over speech frames."""
    n = 2048
    win = np.hanning(n)
    acc = np.zeros(n // 2 + 1)
    for i in range(0, len(x) - n, n // 2):
        if active[min(i // 480, len(active) - 1)]:
            acc += np.abs(np.fft.rfft(x[i:i + n] * win)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR)
    centers = 1000 * 2.0 ** (np.arange(-10, 11) / 3)  # 100 Hz .. 10 kHz
    out = []
    for c in centers:
        m = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        out.append(10 * np.log10(acc[m].sum() + 1e-20))
    return centers, np.array(out)


def run(src, dst, enhance):
    env = dict(os.environ)
    env.pop("ENHANCE", None)
    if enhance:
        env["ENHANCE"] = "1"
    subprocess.run([BENCH, "process", src, dst, "dfn3ll", "0.02"], check=True, capture_output=True, env=env)
    y = sf.read(dst, dtype="float32")[0]
    return np.concatenate([y[DELAY:], np.zeros(DELAY, np.float32)])


lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


for name, rel in CLIPS.items():
    src = os.path.join(PROJ, rel)
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    # Play the clip twice and judge only the second pass: in real use the leveler has long
    # settled on your voice; the first seconds of a cold start are not representative.
    half = len(x)
    x = np.concatenate([x, x])
    tag = "".join(c if c.isalnum() else "_" for c in name)
    mono = os.path.join(OUT, tag + "_in.wav")
    sf.write(mono, x, SR, subtype="FLOAT")
    plain = run(mono, os.path.join(OUT, tag + "_voice.wav"), False)
    enh = run(mono, os.path.join(OUT, tag + "_voice_enhance.wav"), True)
    m = min(len(plain), len(enh))
    plain, enh = plain[half:m], enh[half:m]
    ep, ee = frames_db(plain), frames_db(enh)
    active = ep > ep.max() - 30  # speech frames
    pause = ep < ep.max() - 50
    # loudness of speech and how steady it is (400 ms windows over speech)
    def speech_stats(e):
        lv = 10 * np.log10(np.mean(10 ** (e[active] / 10)))
        w = [10 * np.log10(np.mean(10 ** (e[i:i + 40][active[i:i + 40]] / 10)))
             for i in range(0, len(e) - 40, 40) if active[i:i + 40].sum() > 20]
        return lv, float(np.std(w)) if len(w) > 2 else float("nan")
    lp, sp = speech_stats(ep)
    le, se = speech_stats(ee)
    c, sp_plain = third_octave_ltas(plain, active)
    _, sp_enh = third_octave_ltas(enh, active)
    diff = sp_enh - sp_plain
    diff -= np.median(diff)  # remove the overall volume change; what's left = tone change
    band = (c >= 125) & (c <= 8000)
    s1, b1, o1 = dnsmos(plain)
    s2, b2, o2 = dnsmos(enh)
    def crest(y, a):
        mask = np.zeros(len(y), bool)
        r = np.repeat(a, 480)[:len(y)]
        mask[:len(r)] = r
        return 20 * np.log10(np.max(np.abs(y)) / (np.sqrt(np.mean(y[mask] ** 2)) + 1e-12))
    # pauses split: short gaps between words vs. real pauses (> 1 s away from any speech)
    from scipy.ndimage import binary_dilation
    far = pause & ~binary_dilation(active, iterations=100)
    say(f"== {name}")
    say(f"   speaking level      : {lp:6.1f} dBFS -> {le:6.1f} dBFS with Enhance (target -20)")
    say(f"   volume steadiness   : {sp:4.1f} dB -> {se:4.1f} dB spread between 0.4 s windows (lower = steadier)")
    say(f"   all quiet frames    : {np.mean(ep[pause]) if pause.any() else float('nan'):6.1f} -> {np.mean(ee[pause]) if pause.any() else float('nan'):6.1f} dBFS")
    if far.any():
        say(f"   real pauses (>1 s)  : {np.mean(ep[far]):6.1f} -> {np.mean(ee[far]):6.1f} dBFS (must not rise)")
    say(f"   peak-to-average     : {crest(plain, active):4.1f} -> {crest(enh, active):4.1f} dB")
    say(f"   tone change 125 Hz-8 kHz (1/3 octaves, volume removed): max {np.max(np.abs(diff[band])):.1f} dB")
    say("      " + "  ".join(f"{int(cc) if cc < 1000 else str(round(cc / 1000, 1)) + 'k'}:{d:+.1f}" for cc, d in zip(c, diff)))
    say(f"   DNSMOS SIG/BAK/OVRL : {s1:.2f}/{b1:.2f}/{o1:.2f} -> {s2:.2f}/{b2:.2f}/{o2:.2f}")

with open(os.path.join(PROJ, "test-audio", "enhance_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
