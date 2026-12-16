"""Speaker "voiceprint" (WeSpeaker ResNet34, VoxCeleb) via ONNX, with a numpy re-implementation of
Kaldi 80-bin fbank features (as used by WeSpeaker). Used to check that processing keeps a voice
recognisably the same person: cosine similarity of voiceprints.
"""
import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

_SESS = None


def _session(model_path):
    global _SESS
    if _SESS is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        _SESS = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    return _SESS


def _mel_banks(n_mels=80, n_fft=512, sr=16000, low=20.0, high=8000.0):
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    mlo, mhi = mel(low), mel(high)
    centers = np.linspace(mlo, mhi, n_mels + 2)
    fft_mel = mel(np.arange(n_fft // 2 + 1) * sr / n_fft)
    banks = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        l, c, r = centers[m], centers[m + 1], centers[m + 2]
        up = (fft_mel - l) / (c - l)
        down = (r - fft_mel) / (r - c)
        banks[m] = np.maximum(0.0, np.minimum(up, down))
    return banks


_BANKS = _mel_banks()


def fbank(x16k):
    """Kaldi-style fbank: 25 ms hamming frames, 10 ms shift, DC removal, pre-emphasis 0.97,
    512-pt power spectrum, 80 mel bins (20-8000 Hz), log; then mean normalisation."""
    x = np.asarray(x16k, np.float64) * 32768.0
    n, s = 400, 160
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    k = 1 + (len(x) - n) // s
    idx = np.arange(n)[None, :] + s * np.arange(k)[:, None]
    fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * (1 - 0.97), fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    fr = fr * (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1)))
    p = np.abs(np.fft.rfft(fr, 512)) ** 2
    f = np.log(np.maximum(p @ _BANKS.T, np.finfo(np.float32).eps))
    return (f - f.mean(axis=0)).astype(np.float32)


def embed(x, sr, model_path):
    x16 = resample_poly(x, 1, sr // 16000) if sr != 16000 else x
    sess = _session(model_path)
    feats = fbank(x16)[None]
    e = sess.run(None, {sess.get_inputs()[0].name: feats})[0][0]
    return e / (np.linalg.norm(e) + 1e-12)


def similarity(a, b, sr, model_path):
    return float(np.dot(embed(a, sr, model_path), embed(b, sr, model_path)))
