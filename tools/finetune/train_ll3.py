"""RUN 3 = run 2 + word-start protection: targets only in frames where the clean voice is silent,
the first 150 ms after every pause->speech onset weighted 5x towards the shipped model, keep weight 3x.

RUN 2 (teacher-anchored): change only what is broken.

Everywhere except frames with an added mouth/desk event the new model is trained to reproduce the
shipped model (teacher) exactly; inside event frames it is trained towards the clean voice with a
4x penalty for removing voice. Original docstring follows.

Fine-tune Voice's DeepFilterNet3-LL (imported weights) so it also removes mouth/desk sounds that
sit right next to words, without losing anything it already does well.

Objective = DeepFilterNet's own training loss for this model (config.ini: multi-resolution
spectral loss 700/300, spectral mask loss 0.3, local-SNR loss 1e-3) + an L2 pull towards the
original weights. BatchNorm stays frozen as an identity so the result folds back into the
shipped ONNX graphs exactly (export_ll.py).

Data (all mixing happens on the fly, never touching the evaluation sets):
  --speech      folder of clean 48 kHz speech (VoiceBank train, speakers p###)
  --speech-noisy matching noisy folder (noise = noisy - clean is reused as background noise)
  --events      folder of ESC-50 clips + --events-meta keep.json (filename -> category)
"""
import argparse
import ctypes
import json
import math
import os
import random
import time

import numpy as np
import soundfile as sf
import torch

from df.config import config

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True)
ap.add_argument("--init", required=True)
ap.add_argument("--speech", required=True)
ap.add_argument("--speech-noisy", default="")
ap.add_argument("--events", required=True)
ap.add_argument("--events-meta", required=True)
ap.add_argument("--val-speakers", default="p233")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=8000)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--l2sp", type=float, default=0.05)
ap.add_argument("--p-mouth", type=float, default=0.4)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--val-every", type=int, default=500)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--snap-every", type=int, default=1000)
ap.add_argument("--f-under", type=float, default=4.0)
ap.add_argument("--w-event", type=float, default=1.0)
ap.add_argument("--w-keep", type=float, default=3.0)
ap.add_argument("--w-onset", type=float, default=5.0)
args = ap.parse_args()

config.load(args.cfg, allow_defaults=True)
from df.deepfilternet3 import init_model  # noqa: E402
from df.loss import Istft, Loss  # noqa: E402
from df.model import ModelParams  # noqa: E402
from df.utils import angle, as_complex, as_real, get_norm_alpha  # noqa: E402
from libdf import DF, erb, erb_norm, unit_norm  # noqa: E402

SR = 48000
LEN = 3 * SR
P = ModelParams()
MOUTH = {"drinking_sipping": 3.0, "pouring_water": 1.0, "can_opening": 1.0, "water_drops": 1.0,
         "brushing_teeth": 1.0, "mouse_click": 1.0, "keyboard_typing": 1.0, "clock_tick": 0.5,
         "door_wood_knock": 0.5, "glass_breaking": 0.5, "footsteps": 0.5}
SNRS = [-5, 0, 5, 10, 20, 40]


def idle():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x40)


def rms_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-12)


def active_part(x, sr):
    """Trim ESC clips (which are zero-padded to 5 s) to their non-silent span."""
    f = 480
    n = len(x) // f
    if n == 0:
        return x
    e = 10 * np.log10(np.mean(x[: n * f].reshape(n, f) ** 2, 1) + 1e-12)
    on = np.where(e > e.max() - 40)[0]
    return x[on[0] * f: (on[-1] + 1) * f] if len(on) else x


class Data(torch.utils.data.Dataset):
    def __init__(self, split, n):
        val = set(args.val_speakers.split(","))
        files = sorted(f for f in os.listdir(args.speech) if f.endswith(".wav"))
        is_val = lambda f: f.split("_")[0] in val
        self.speech = [f for f in files if is_val(f) == (split == "val")]
        meta = json.load(open(args.events_meta))
        # hold out ~10 % of ESC source recordings for validation
        src = lambda f: f.split("-")[1]
        hold = {s for s in {src(f) for f in meta} if int(s) % 10 == 0}  # stable across processes
        self.events = [(f, c) for f, c in sorted(meta.items()) if (src(f) in hold) == (split == "val")]
        self.mouth = [(f, c) for f, c in self.events if c in MOUTH]
        self.mouth_w = np.array([MOUTH[c] for _, c in self.mouth])
        self.mouth_w /= self.mouth_w.sum()
        self.split, self.n = split, n
        self.cache = {}

    def __len__(self):
        return self.n

    def load(self, path, trim=False):
        if trim and path in self.cache:
            return self.cache[path]
        x, sr = sf.read(path, dtype="float32")
        assert sr == SR, f"{path}: {sr} Hz (run prep_data.py first)"
        if x.ndim > 1:
            x = x.mean(1)
        if trim:  # only the short, trimmed mouth/desk events are cached (speech is read from disk)
            x = self.cache[path] = active_part(x, SR)
        return x

    def crop(self, x, rng):
        if len(x) >= LEN:
            s = rng.integers(0, len(x) - LEN + 1)
            return x[s: s + LEN].copy()
        out = np.zeros(LEN, np.float32)
        s = rng.integers(0, LEN - len(x) + 1)
        out[s: s + len(x)] = x
        return out

    def background(self, rng):
        """Background noise: recorded everyday sounds, synthetic room noise, or multi-talker babble."""
        kind = rng.random()
        if args.speech_noisy and kind < 0.3:
            f = self.speech[rng.integers(len(self.speech))]
            c = self.load(os.path.join(args.speech, f))
            nz = self.load(os.path.join(args.speech_noisy, f))
            n = min(len(c), len(nz))
            noise = nz[:n] - c[:n]
            return self.crop(np.tile(noise, int(np.ceil(LEN / max(n, 1))) + 1), rng)
        if kind < 0.45:  # recorded everyday sounds
            f, _ = self.events[rng.integers(len(self.events))]
            noise = self.load(os.path.join(args.events, f))
            return self.crop(np.tile(noise, int(np.ceil(LEN / max(len(noise), 1))) + 1), rng)
        if kind < 0.6:  # babble of 4-7 other utterances
            out = np.zeros(LEN, np.float32)
            for _ in range(rng.integers(4, 8)):
                g = self.crop(self.load(os.path.join(args.speech, self.speech[rng.integers(len(self.speech))])), rng)
                out += g / (np.sqrt(np.mean(g ** 2)) + 1e-6)
            return out
        # synthetic stationary room noise: random spectral slope + low-pass, optional mains hum / fan wobble
        spec = np.fft.rfft(rng.standard_normal(LEN))
        f = np.fft.rfftfreq(LEN, 1 / SR)
        f[0] = f[1]
        spec *= f ** (rng.uniform(-2.0, 0.3) / 2) / np.sqrt(1 + (f / rng.uniform(1500, 20000)) ** 4)
        n = np.fft.irfft(spec, LEN)
        n /= np.std(n) + 1e-9
        t = np.arange(LEN) / SR
        if rng.random() < 0.4:
            f0 = 50.0 if rng.random() < 0.5 else 60.0
            hum = sum(rng.uniform(0.1, 1) / k * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.3)) for k in range(1, 9))
            n += rng.uniform(0.3, 3) * hum / (np.std(hum) + 1e-9)
        if rng.random() < 0.3:
            n *= 1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.2, 3) * t)
        return n.astype(np.float32)

    def __getitem__(self, i):
        rng = np.random.default_rng((args.seed, i, 0 if self.split == "val" else int(time.time() * 1000) % 10 ** 9))
        f = self.speech[rng.integers(len(self.speech))]
        clean = self.crop(self.load(os.path.join(args.speech, f)), rng)
        act = np.abs(clean) > 1e-4
        sp_db = rms_db(clean[act]) if act.any() else -60
        level = rng.uniform(-50, -15)  # includes very quiet mics (the user's Zeb sits near -40)
        clean *= 10 ** ((level - sp_db) / 20)
        noise = np.zeros(LEN, np.float32)
        evn = np.zeros(LEN, np.float32)
        if rng.random() < 0.85:
            bg = self.background(rng)
            snr = SNRS[rng.integers(len(SNRS))]
            fr = bg[: LEN // 480 * 480].reshape(-1, 480)
            fe = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
            act_db = rms_db(fr[fe > fe.max() - 30])  # level of the sound while it is present
            noise += bg * 10 ** ((level - snr - act_db) / 20)
        if rng.random() < args.p_mouth and self.mouth:
            # 1-3 short mouth/desk events, preferably in the gaps right before/after words
            fr = 480
            nfr = LEN // fr
            e = 10 * np.log10(np.mean(clean.reshape(nfr, fr) ** 2, 1) + 1e-12)
            speech = e > e.max() - 30
            gaps = [t for t in range(nfr) if not speech[t] and (speech[max(0, t - 30): t + 30].any())]
            for _ in range(rng.integers(1, 4)):
                k = rng.choice(len(self.mouth), p=self.mouth_w)
                ev = self.load(os.path.join(args.events, self.mouth[k][0]), trim=True)
                dur = int(rng.uniform(0.15, 1.0) * SR)
                if len(ev) > dur:
                    s = rng.integers(0, len(ev) - dur + 1)
                    ev = ev[s: s + dur]
                ev = ev * np.hanning(len(ev)).astype(np.float32) ** 0.25
                rel = rng.uniform(-12, 6)  # event loudness vs. the voice
                ev = ev * 10 ** ((level + rel - rms_db(ev[np.abs(ev) > 1e-4]) if (np.abs(ev) > 1e-4).any() else 0) / 20)
                t0 = (gaps[rng.integers(len(gaps))] * fr - rng.integers(0, len(ev))) if gaps and rng.random() < 0.8 \
                    else rng.integers(-len(ev) // 2, LEN)
                a, b = max(0, t0), min(LEN, t0 + len(ev))
                if b > a:
                    evn[a:b] += ev[a - t0: b - t0]
        noisy = clean + noise + evn
        peak = np.abs(noisy).max()
        if peak > 0.99:
            clean, noisy, evn, noise = (v * 0.99 / peak for v in (clean, noisy, evn, noise))
        blk = lambda v: 10 * np.log10(np.mean(v.reshape(-1, 480) ** 2, 1) + 1e-12)
        eb, cb, nb = blk(evn), blk(clean), blk(noise)
        silent = cb < cb.max() - 45  # the clean voice is silent here
        m = (eb > np.maximum(cb, nb) - 6) & (eb > -75) & silent  # event dominates AND no voice
        m = (m | np.roll(m, 1) | np.roll(m, -1)) & silent
        sp = cb > cb.max() - 35
        sil = cb < cb.max() - 50
        o = np.zeros_like(m)
        for t in range(15, len(cb)):
            if sp[t] and sil[t - 15:t].all():
                o[max(0, t - 2): t + 15] = True  # word start after a pause (+20 ms before it)
        m = m & ~o

        df = DF(sr=P.sr, fft_size=P.fft_size, hop_size=P.hop_size, nb_bands=P.nb_erb, min_nb_erb_freqs=P.min_nb_freqs)
        a = get_norm_alpha(False)
        ns = df.analysis(noisy[None].astype(np.float32))
        df2 = DF(sr=P.sr, fft_size=P.fft_size, hop_size=P.hop_size, nb_bands=P.nb_erb, min_nb_erb_freqs=P.min_nb_freqs)
        cs = df2.analysis(clean[None].astype(np.float32))
        fe = erb_norm(erb(ns, df.erb_widths()), a)
        fs_ = unit_norm(ns[..., : P.nb_df], a)
        t = lambda z: torch.as_tensor(z)
        return t(ns), t(cs), t(fe.astype(np.float32)), t(fs_), t(m.astype(np.float32)), t(o.astype(np.float32))


def _worker_init(_):
    idle()


def main():
    idle()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    model = init_model().to(dev)
    model.load_state_dict(torch.load(args.init, map_location=dev))
    anchor = {k: v.detach().clone() for k, v in model.named_parameters()}
    teacher = init_model().to(dev)
    teacher.load_state_dict(torch.load(args.init, map_location=dev))
    teacher.eval()
    for q in teacher.parameters():
        q.requires_grad_(False)
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.weight.requires_grad_(False)  # stays 1: BN is a pure (trainable) bias, folds back exactly
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))
    state = DF(sr=P.sr, fft_size=P.fft_size, hop_size=P.hop_size, nb_bands=P.nb_erb, min_nb_erb_freqs=P.min_nb_freqs)
    istft = Istft(P.fft_size, P.hop_size, torch.as_tensor(state.fft_window().copy())).to(dev)
    losses = Loss(state, istft).to(dev)
    tr = torch.utils.data.DataLoader(Data("train", args.steps * args.batch), batch_size=args.batch,
                                     num_workers=args.workers, persistent_workers=True, worker_init_fn=_worker_init)
    va_ds = Data("val", 256)
    va = torch.utils.data.DataLoader(va_ds, batch_size=args.batch, num_workers=2, persistent_workers=True,
                                     worker_init_fn=_worker_init)

    G = 0.3

    def comp(z):  # power-law compressed complex spectrum (DeepFilterNet's loss domain)
        a = z.abs().clamp_min(1e-12)
        return a.pow(G), a.pow(G) * torch.exp(1j * angle.apply(z))

    def step(batch, train, stats=None):
        ns, cs, fe, fs_, m, o = [b.to(dev, non_blocking=True) for b in batch]
        noisy, clean = ns, cs
        T = noisy.shape[2]
        m = m[:, :T].reshape(m.shape[0], 1, T, 1)
        o = o[:, :T].reshape(o.shape[0], 1, T, 1)
        with torch.set_grad_enabled(train):
            enh = model(spec=as_real(noisy), feat_erb=fe, feat_spec=as_real(fs_))[0]
            with torch.no_grad():
                tea = teacher(spec=as_real(noisy), feat_erb=fe, feat_spec=as_real(fs_))[0]
            E, Tt = as_complex(enh), as_complex(tea)
            mE, cE = comp(E)
            mT, cT = comp(Tt)
            mC, cC = comp(clean)
            keep = 1 - m
            # 1) everywhere else: behave exactly like the shipped model
            d = (torch.view_as_real(cE - cT) ** 2).sum(-1) + (mE - mT) ** 2
            kw = keep * (1 + (args.w_onset - 1) * o)
            l_keep = (d * kw).sum() / (keep.sum() * d.shape[-1] + 1e-9)
            # 2) event frames: towards the clean voice, removing voice costs f_under x more
            w = torch.where(mE < mC, args.f_under, 1.0)
            de = w * (mE - mC) ** 2 + (torch.view_as_real(cE - cC) ** 2).sum(-1)
            l_ev = (de * m).sum() / (m.sum() * de.shape[-1] + 1e-9)
            err = 1000 * args.w_keep * l_keep + 1000 * args.w_event * l_ev
        if stats is not None:
            with torch.no_grad():
                pw = lambda z: (z.abs() ** 2)
                ev_in = (pw(noisy - clean) * m).sum()
                stats["ev_new"] += float((pw(E) * m * (mC < 1e-3)).sum())
                stats["ev_old"] += float((pw(Tt) * m * (mC < 1e-3)).sum())
                stats["ev_in"] += float((pw(noisy - clean) * m * (mC < 1e-3)).sum())
                stats["dev"] += float((pw(E - Tt) * keep).sum())
                stats["ref"] += float((pw(Tt) * keep).sum())
                stats["odev"] += float((pw(E - Tt) * o).sum())
                stats["oref"] += float((pw(Tt) * o).sum())
        return err

    def validate():
        model.eval()
        st = dict(ev_new=0.0, ev_old=0.0, ev_in=0.0, dev=0.0, ref=0.0, odev=0.0, oref=0.0)
        tot = n = 0
        for b in va:
            tot += float(step(b, False, st)) * b[0].shape[0]
            n += b[0].shape[0]
        model.train()
        for mm in bns:
            mm.eval()
        dbr = lambda a, b: 10 * np.log10((a + 1e-12) / (b + 1e-12))
        print(f"    val: event left {dbr(st['ev_new'], st['ev_in']):+.1f} dB (shipped {dbr(st['ev_old'], st['ev_in']):+.1f} dB) | "
              f"change vs shipped elsewhere {dbr(st['dev'], st['ref']):+.1f} dB | at word starts {dbr(st['odev'], st['oref']):+.1f} dB", flush=True)
        return tot / n

    model.train()
    for m in bns:
        m.eval()
    best = validate()
    print(f"start: validation loss {best:.4f}", flush=True)
    torch.save(model.state_dict(), args.out)
    t0, run = time.time(), []
    for s, batch in enumerate(tr):
        err = step(batch, True)
        reg = sum(((p - anchor[k]) ** 2).sum() for k, p in model.named_parameters() if p.requires_grad)
        total = err + args.l2sp * reg
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        run.append(float(err.detach()))
        if (s + 1) % args.val_every == 0 or s + 1 == args.steps:
            v = validate()
            tag = ""
            if v < best:
                best, tag = v, "  <- best, saved"
                torch.save(model.state_dict(), args.out)
            print(f"step {s + 1}: train {np.mean(run):.4f} | anchor {float(reg):.3e} | val {v:.4f}{tag} | "
                  f"{(time.time() - t0) / (s + 1):.2f} s/step", flush=True)
            run = []
        if (s + 1) % args.snap_every == 0:
            torch.save(model.state_dict(), args.out.replace('.pt', f'_step{s + 1}.pt'))
        if s + 1 >= args.steps:
            break
    print(f"done: best validation loss {best:.4f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
