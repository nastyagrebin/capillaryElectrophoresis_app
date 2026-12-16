#!/usr/bin/env python3
"""
Generate a multi-resolution Windows .ico app icon for CEtools using Matplotlib + Pillow.
Usage: python make_icon.py C:\\path\\to\\CEtools.ico
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image


def render_icon_png(out_png: Path, size_px: int = 512) -> None:
    dpi = 128
    fig_in = size_px / dpi
    fig = plt.figure(figsize=(fig_in, fig_in), dpi=dpi)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    bg = FancyBboxPatch(
        (0.06, 0.06), 0.88, 0.88,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor="#1e293b",
        edgecolor="#38bdf8",
        linewidth=3.0 * (size_px / 512.0),
    )
    ax.add_patch(bg)

    x = np.linspace(0.14, 0.86, 400)
    y_base = 0.28
    p1 = 0.22 * np.exp(-0.5 * ((x - 0.30) / 0.032) ** 2)
    p2 = 0.44 * np.exp(-0.5 * ((x - 0.46) / 0.038) ** 2)
    p3 = 0.31 * np.exp(-0.5 * ((x - 0.62) / 0.044) ** 2)
    p4 = 0.14 * np.exp(-0.5 * ((x - 0.74) / 0.048) ** 2)
    y = y_base + p1 + p2 + p3 + p4

    ax.fill_between(x, y_base, y, color="#38bdf8", alpha=0.22)
    ax.plot(x, y, color="#38bdf8", linewidth=11.0 * (size_px / 512.0), solid_capstyle="round")
    ax.plot([0.14, 0.86], [y_base, y_base], color="#94a3b8", linewidth=3.5 * (size_px / 512.0), alpha=0.65)

    ax.text(
        0.50, 0.165, "CEtools",
        ha="center", va="center",
        color="#f8fafc",
        fontsize=40.0 * (size_px / 512.0),
        fontweight="bold",
        fontfamily="sans-serif",
    )

    fig.savefig(out_png, dpi=dpi, transparent=True)
    plt.close(fig)


def build_ico(out_ico: Path) -> None:
    out_ico.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cetools_ico_") as tmp:
        master_png = Path(tmp) / "master_512.png"
        render_icon_png(master_png, 512)
        img = Image.open(master_png).convert("RGBA")
        sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
        img.save(out_ico, format="ICO", sizes=sizes)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("CEtools.ico")
    build_ico(target)
    print(f"Created icon: {target}")
