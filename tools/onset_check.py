"""Word-start check: does an engine cut the beginning of words that follow a pause?

For every speech onset in the clean references of the blind benchmark (speech after >= 150 ms of
silence), compares the engine's output energy with the clean voice in the first 50 ms and in
50-150 ms after the onset. 0 dB = fully kept; -6 dB = half the energy lost ("clipped onset").

Usage: python -I tools/onset_check.py <work_dir> "<engine name>=<output dir>=<delay samples>" ...
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

W = sys.argv[1]
engines = [a.split("=") for a in sys.argv[2:]]
items = json.load(open(os.path.join(W, "items.json")))
F = 480  # 10 ms


def frames_db(x):
    n = len(x) // F
    return 10 * np.log10(np.mean(x[: n * F].reshape(n, F) ** 2, 1) + 1e-12)


res = {e[0]: [] for e in engines}
for it in items:
    clean = sf.read(it["clean"], dtype="float32")[0] * it["scale"]
    ce = frames_db(clean)
    top = ce.max()
    speech, silent = ce > top - 35, ce < top - 50
    onsets = [t for t in range(15, len(ce) - 15) if speech[t] and silent[t - 15: t].all()]
    if not onsets:
        continue
    for name, d, delay in engines:
        y = sf.read(os.path.join(d, it["id"] + ".wav"), dtype="float32")[0][int(delay):]
        y = np.concatenate([y, np.zeros(max(0, len(clean) - len(y)), np.float32)])[: len(clean)]
        for t in onsets:
            for lo, hi, tag in ((0, 5, "0-50ms"), (5, 15, "50-150ms")):
                a, b = (t + lo) * F, (t + hi) * F
                kept = 10 * np.log10((np.mean(y[a:b] ** 2) + 1e-12) / (np.mean(clean[a:b] ** 2) + 1e-12))
                res[name].append((it["id"], t, tag, kept))

print(f"{'engine':34s} | onsets | 0-50 ms kept: mean / worst 5 % / cut(<-6 dB) | 50-150 ms kept: mean / worst 5 % / cut")
for name, rows in res.items():
    out = [name[:34].ljust(34)]
    a = np.array([r[3] for r in rows if r[2] == "0-50ms"])
    b = np.array([r[3] for r in rows if r[2] == "50-150ms"])
    out.append(f"{len(a):6d}")
    for v in (a, b):
        out.append(f"{np.mean(np.clip(v, -40, 10)):+6.2f} dB / {np.percentile(v, 5):+6.2f} dB / {np.mean(v < -6) * 100:4.1f} %")
    print(" | ".join(out))
