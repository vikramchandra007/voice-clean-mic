"""DPDFNet (Ceva, Apache-2.0) 48 kHz streaming inference with ONNX Runtime + numpy only.

Mirrors the reference `onnx_model/infer_dpdfnet_onnx.py` (librosa STFT/ISTFT with center=True,
reflect padding, Vorbis window, input padded by one window, output advanced by 2 windows), but
with a numpy STFT so no librosa/PyTorch is needed. The network itself runs frame by frame with
its recurrent state carried between frames, exactly as in live streaming.
"""
import time

import numpy as np
import onnxruntime as ort


def vorbis_window(n):
    h = n / 2
    s = np.sin(0.5 * np.pi * (np.arange(n) + 0.5) / h)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


class DPDFNet:
    def __init__(self, onnx_path, threads=1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        meta = self.s.get_modelmeta().custom_metadata_map
        self.n_fft = int(meta["n_fft"])
        self.hop = int(meta["hop_length"])
        self.win = vorbis_window(self.n_fft)
        st = np.zeros(int(meta["state_size"]), np.float32)
        e = int(meta["erb_norm_state_size"])
        sp = int(meta["spec_norm_state_size"])
        st[:e] = np.array(meta["erb_norm_init"].split(","), np.float32)
        st[e:e + sp] = np.array(meta["spec_norm_init"].split(","), np.float32)
        self.init_state = st
        self.names = ([i.name for i in self.s.get_inputs()], [o.name for o in self.s.get_outputs()])
        self.frame_ms = []

    def stft(self, x):
        n, h = self.n_fft, self.hop
        xp = np.pad(x, (n // 2, n // 2), mode="reflect")
        k = 1 + (len(xp) - n) // h
        idx = np.arange(n)[None, :] + h * np.arange(k)[:, None]
        return np.fft.rfft(xp[idx] * self.win, axis=1)  # (frames, bins)

    def istft(self, spec):
        n, h = self.n_fft, self.hop
        k = spec.shape[0]
        frames = np.fft.irfft(spec, n=n, axis=1) * self.win
        y = np.zeros(n + h * (k - 1))
        wss = np.zeros_like(y)
        for t in range(k):
            y[t * h:t * h + n] += frames[t]
            wss[t * h:t * h + n] += self.win ** 2
        ok = wss > 1e-8
        y[ok] /= wss[ok]
        return y[n // 2: len(y) - n // 2]

    def process(self, x):
        """Enhance a whole 48 kHz mono signal; output is time-aligned with the input."""
        n = self.n_fft
        xp = np.pad(np.asarray(x, np.float32), (0, n))
        spec = self.stft(xp)
        (i_spec, i_state), (o_spec, o_state) = self.names
        state = self.init_state.copy()
        out = np.zeros_like(spec)
        for t in range(spec.shape[0]):
            f = np.stack([spec[t].real, spec[t].imag], axis=-1)[None, None].astype(np.float32)
            t0 = time.perf_counter()
            e, state = self.s.run([o_spec, o_state], {i_spec: f, i_state: state})
            self.frame_ms.append((time.perf_counter() - t0) * 1e3)
            out[t] = e[0, 0, :, 0] + 1j * e[0, 0, :, 1]
        y = self.istft(out).astype(np.float32)
        y = np.concatenate([y[2 * n:], np.zeros(2 * n, np.float32)])
        return y[:len(x)]


# Output samples are advanced by 2*n_fft = 1920 (40 ms) to align with the input: that is the
# algorithmic latency a live implementation would have (plus the 10 ms frame, like DeepFilterNet).
ALGORITHMIC_LATENCY_MS = 40.0
