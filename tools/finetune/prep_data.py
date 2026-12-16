"""Prepare training audio at 48 kHz: ESC-50 clips (44.1 kHz) are resampled; VoiceBank is already 48 kHz.
Usage: python -I prep_data.py <esc_audio_dir> <keep.json> <out_dir>"""
import json, math, os, sys
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
src, meta, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
keep = json.load(open(meta))
n = 0
for f in keep:
    p = os.path.join(src, f)
    if not os.path.exists(p):
        continue
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 48000:
        g = math.gcd(sr, 48000)
        x = resample_poly(x, 48000 // g, sr // g).astype(np.float32)
    sf.write(os.path.join(out, f), x, 48000, subtype="FLOAT")
    n += 1
print("prepared", n, "clips ->", out)
