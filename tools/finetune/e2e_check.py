"""Whole-chain check: libdf features -> PyTorch DFN3-LL (imported weights) -> libdf synthesis,
compared with Voice's own Rust/tract output for the same file."""
import sys

import numpy as np
import soundfile as sf
import torch

from df.config import config

cfg, weights, wav_in, wav_voice = sys.argv[1:5]
config.load(cfg, allow_defaults=True)
from df.deepfilternet3 import init_model  # noqa: E402
from df.enhance import df_features  # noqa: E402
from df.model import ModelParams  # noqa: E402
from libdf import DF  # noqa: E402

p = ModelParams()
df = DF(sr=p.sr, fft_size=p.fft_size, hop_size=p.hop_size, nb_bands=p.nb_erb, min_nb_erb_freqs=p.min_nb_freqs)
model = init_model().cpu().eval()
model.load_state_dict(torch.load(weights, map_location="cpu"))
x = sf.read(wav_in, dtype="float32")[0]
audio = torch.from_numpy(x)[None]
with torch.no_grad():
    spec, erb_feat, spec_feat = df_features(audio, df, p.nb_df, device="cpu")
    enh = model(spec, erb_feat, spec_feat)[0]
y = df.synthesis(torch.view_as_complex(enh.squeeze(1)).numpy())[0]
v = sf.read(wav_voice, dtype="float32")[0]
n = min(len(y), len(v)) - 2000
best = max(range(0, 1500), key=lambda L: float(np.dot(y[L:L + n], v[:n])))
a, b = y[best:best + n], v[:n]
err = 10 * np.log10(np.sum(b ** 2) / np.sum((a - b) ** 2))
print(f"PyTorch output vs Voice output: lag {best} samples, agreement {err:.1f} dB "
      f"(>= 30 dB means the same processing; differences come only from float rounding)")
sf.write(wav_voice.replace(".wav", "_torch.wav"), y, 48000, subtype="FLOAT")
