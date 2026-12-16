"""How much of a mouth/drink event placed in a gap right before a word survives, shipped vs fine-tuned?
Held-out speaker (p233) and held-out ESC source recordings only; no background noise (the failure case)."""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

from df.config import config

cfg, speech_dir, ev_dir, meta, *weights = sys.argv[1:]
config.load(cfg, allow_defaults=True)
from df.deepfilternet3 import init_model  # noqa: E402
from df.enhance import df_features  # noqa: E402
from df.model import ModelParams  # noqa: E402
from libdf import DF  # noqa: E402

P = ModelParams()
SR = 48000
rng = np.random.default_rng(7)
meta = json.load(open(meta))
cats = sys.argv[-1] if False else None
evs = [f for f, c in meta.items() if int(f.split("-")[1]) % 10 == 0 and c in ("drinking_sipping", "pouring_water", "water_drops", "can_opening")]
spk = sorted(f for f in os.listdir(speech_dir) if f.startswith("p233"))
db = lambda x: 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-15)
cases = []
for k in range(30):
    c = sf.read(os.path.join(speech_dir, spk[rng.integers(len(spk))]), dtype="float32")[0]
    c = c * 10 ** ((-35 - db(c[np.abs(c) > 1e-4])) / 20)
    e = 10 * np.log10(np.mean(c[: len(c) // 480 * 480].reshape(-1, 480) ** 2, 1) + 1e-12)
    sp = e > e.max() - 30
    onsets = [t for t in range(30, len(sp)) if sp[t] and not sp[t - 20: t].any()]
    t_on = onsets[0] if onsets else int(np.argmax(sp))
    ev = sf.read(os.path.join(ev_dir, evs[rng.integers(len(evs))]), dtype="float32")[0]
    fe = 10 * np.log10(np.mean(ev[: len(ev) // 480 * 480].reshape(-1, 480) ** 2, 1) + 1e-12)
    on = np.where(fe > fe.max() - 40)[0]
    ev = ev[on[0] * 480: (on[-1] + 1) * 480][: int(0.25 * SR)]
    ev = ev * 10 ** ((db(c[np.abs(c) > 1e-4]) + rng.uniform(-6, 3) - db(ev)) / 20)
    start = max(0, t_on * 480 - len(ev) - int(rng.uniform(0, 0.05) * SR))
    noise = np.zeros_like(c)
    noise[start: start + len(ev)] = ev[: len(noise) - start]
    cases.append((c, noise, slice(start, start + len(ev)), t_on))

for w in weights:
    model = init_model().cpu().eval()
    model.load_state_dict(torch.load(w, map_location="cpu"))
    ev_keep, onset_keep = [], []
    for c, noise, s, t_on in cases:
        x = (c + noise).astype(np.float32)
        df = DF(sr=P.sr, fft_size=P.fft_size, hop_size=P.hop_size, nb_bands=P.nb_erb, min_nb_erb_freqs=P.min_nb_freqs)
        with torch.no_grad():
            spec, fe, fs_ = df_features(torch.from_numpy(x)[None], df, P.nb_df, device="cpu")
            enh = model(spec, fe, fs_)[0]
        y = df.synthesis(torch.view_as_complex(enh.squeeze(1)).numpy())[0][480:]
        y = np.concatenate([y, np.zeros(len(x))])[: len(x)]
        quiet = np.abs(c[s]) < 10 ** (-60 / 20)  # samples of the event where the voice is silent
        ev_keep.append(db(y[s][quiet]) - db(noise[s][quiet]) if quiet.sum() > 480 else np.nan)
        o = slice(t_on * 480, t_on * 480 + 2400)
        onset_keep.append(db(y[o]) - db(c[o]))
    print(f"{os.path.basename(w):18s} event kept {np.nanmean(ev_keep):+.1f} dB (median {np.nanmedian(ev_keep):+.1f}) | "
          f"word start (first 50 ms) kept {np.mean(onset_keep):+.2f} dB")
