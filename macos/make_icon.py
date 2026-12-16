#!/usr/bin/env python3
"""
Generate a clean macOS .icns app icon for CEtools using Matplotlib + macOS iconutil.
Usage: python make_icon.py /path/to/AppIcon.icns
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def render_icon_png(out_png: Path, size_px: int = 1024) -> None:
    dpi = 256
    fig_in = size_px / dpi
    fig = plt.figure(figsize=(fig_in, fig_in), dpi=dpi)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Rounded macOS-style app background tile (deep slate-indigo)
    bg = FancyBboxPatch(
        (0.06, 0.06), 0.88, 0.88,
        boxstyle="round,pad=0.0,rounding_size=0.20",
        facecolor="#1e293b",
        edgecolor="#38bdf8",
        linewidth=3.0 * (size_px / 1024.0),
    )
    ax.add_patch(bg)

    # Subtle baseline
    x = np.linspace(0.14, 0.86, 400)
    y_base = 0.28
    # Stylized electropherogram peaks
    p1 = 0.22 * np.exp(-0.5 * ((x - 0.30) / 0.032) ** 2)
    p2 = 0.44 * np.exp(-0.5 * ((x - 0.46) / 0.038) ** 2)
    p3 = 0.31 * np.exp(-0.5 * ((x - 0.62) / 0.044) ** 2)
    p4 = 0.14 * np.exp(-0.5 * ((x - 0.74) / 0.048) ** 2)
    y = y_base + p1 + p2 + p3 + p4

    ax.fill_between(x, y_base, y, color="#38bdf8", alpha=0.22)
    ax.plot(x, y, color="#38bdf8", linewidth=11.0 * (size_px / 1024.0), solid_capstyle="round")
    ax.plot([0.14, 0.86], [y_base, y_base], color="#94a3b8", linewidth=3.5 * (size_px / 1024.0), alpha=0.65)

    # Label at bottom
    ax.text(
        0.50, 0.165, "CEtools",
        ha="center", va="center",
        color="#f8fafc",
        fontsize=40.0 * (size_px / 1024.0),
        fontweight="bold",
        fontfamily="Helvetica",
    )

    fig.savefig(out_png, dpi=dpi, transparent=True)
    plt.close(fig)


def build_icns(out_icns: Path) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="cetools_icon_"))
    try:
        iconset = tmp_dir / "AppIcon.iconset"
        iconset.mkdir(parents=True, exist_ok=True)
        master_png = tmp_dir / "master_1024.png"
        render_icon_png(master_png, 1024)

        sizes = [
            (16, "icon_16x16.png"),
            (32, "icon_16x16@2x.png"),
            (32, "icon_32x32.png"),
            (64, "icon_32x32@2x.png"),
            (128, "icon_128x128.png"),
            (256, "icon_128x128@2x.png"),
            (256, "icon_256x256.png"),
            (512, "icon_256x256@2x.png"),
            (512, "icon_512x512.png"),
            (1024, "icon_512x512@2x.png"),
        ]
        for sz, fname in sizes:
            dst = iconset / fname
            if sz == 1024:
                shutil.copy2(master_png, dst)
            else:
                subprocess.run(
                    ["sips", "-z", str(sz), str(sz), str(master_png), "--out", str(dst)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )

        out_icns.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(out_icns)],
            check=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("AppIcon.icns")
    build_icns(target)
    print(f"Created icon: {target}")
