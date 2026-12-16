"""Draws Voice's icon (same design as the in-app tray/window icon) into assets/voice.ico.

Usage: python -I tools/make_icon.py <project_dir>
"""
import os
import sys

import numpy as np
from PIL import Image


def draw(size, ss=4):
    n = size * ss
    y, x = np.mgrid[0:n, 0:n]
    x = (x + 0.5) / n
    y = (y + 0.5) / n
    ln = np.hypot

    def round_box(cx, cy, hw, hh, r):
        qx = np.abs(x - cx) - hw + r
        qy = np.abs(y - cy) - hh + r
        return ln(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r

    d_bg = ln(x - 0.5, y - 0.5) - 0.48
    capsule = round_box(0.5, 0.36, 0.115, 0.20, 0.115)
    arc = np.where(y >= 0.42, np.abs(ln(x - 0.5, y - 0.42) - 0.205) - 0.035, 1.0)
    stem = round_box(0.5, 0.71, 0.035, 0.08, 0.0)
    base = round_box(0.5, 0.79, 0.15, 0.035, 0.03)
    d_fg = np.minimum.reduce([capsule, arc, stem, base])
    a_bg = (d_bg < 0).astype(np.float32)
    a_fg = (d_fg < 0).astype(np.float32) * a_bg
    bg = np.array([22, 163, 74], np.float32)
    rgb = bg[None, None, :] * (1 - a_fg[..., None]) + 255 * a_fg[..., None]
    rgba = np.dstack([rgb, a_bg * 255]).astype(np.uint8)
    img = Image.fromarray(rgba, "RGBA")
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    proj = sys.argv[1]
    os.makedirs(os.path.join(proj, "assets"), exist_ok=True)
    big = draw(256)
    out = os.path.join(proj, "assets", "voice.ico")
    big.save(out, sizes=[(16, 16), (20, 20), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    big.save(os.path.join(proj, "assets", "voice-256.png"))
    print("wrote", out)
