#!/usr/bin/env python3
"""
nature_plate_style.py — Shared visual grammar for full-page Nature-subjournal ultra-dense plates.
  - Pure LIGHT / WHITE subplot canvases everywhere (ZERO black backgrounds!)
  - ZERO colored title boxes (clean bare bold lowercase panel letters + plain bold headers)
  - Ultra-tight margins & high data-to-ink ratio (no wasted whitespace inside or between panels)
  - Asymmetric, staggered editorial layouts (never monotonous 3-equal-column rows)
"""

from __future__ import annotations
import os

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Authoritative Deep Nature Palette (unified across Figs. 2-7, matching Fig. 6 signature style)
C_CRIMSON = "#9B1C1C"    # ProtGraft primary (deep oxblood-crimson)
C_RED_HI  = "#C81E1E"    # Crimson accent
C_NAVY    = "#1E3A5F"    # Frozen / reference primary (deep classic navy)
C_STEEL   = "#4B7299"    # Secondary slate-blue
C_TEAL    = "#0F766E"    # Delta-Orth / 3D SaProt / Locked safe
C_AMBER   = "#C26D13"    # No-Orth / unconstrained / rich copper-amber
C_VIOLET  = "#5B3E8E"    # LayerNorm / KGE / deep royal plum
C_SLATE   = "#64748B"    # Neutral slate
C_DARKBG  = "#FFFFFF"    # Strictly WHITE canvas (zero black backgrounds!)
C_HDR_DK  = "#FFFFFF"
C_HDR_MD  = "#FFFFFF"

# Clean fills & background tints matching the deep authoritative hues
C_CRIMSON_LT = "#FCA5A5"
C_NAVY_LT    = "#93C5FD"
C_TEAL_LT    = "#5EEAD4"
C_AMBER_LT   = "#FDBA74"
C_VIOLET_LT  = "#C4B5FD"
BG_ROSE      = "#FEF2F2"
BG_BLUE      = "#EFF6FF"
BG_TEAL      = "#ECFDF5"
BG_SLATE     = "#F8FAFC"

# Signature rich publication colormaps (matching Fig. 6 authoritative contrast!)
CMAP_WARM = LinearSegmentedColormap.from_list(
    "nat_warm", ["#FFFFFF", "#FEF3C7", "#FDBA74", "#F97316", "#B91C1C", "#7F1D1D"]
)
CMAP_COOL = LinearSegmentedColormap.from_list(
    "nat_cool", ["#FFFFFF", "#E0F2FE", "#7DD3FC", "#2B6CB0", "#1E3A5F", "#0F1E36"]
)
CMAP_PLUM = LinearSegmentedColormap.from_list(
    "nat_plum", ["#FFFFFF", "#F3E8FF", "#D8B4FE", "#7E57C2", "#5B3E8E", "#311B54"]
)
CMAP_ROSE = LinearSegmentedColormap.from_list(
    "nat_rose", ["#FFFFFF", "#FEE2E2", "#FCA5A5", "#DC2626", "#9B1C1C", "#5B0E14"]
)
CMAP_TEAL = LinearSegmentedColormap.from_list(
    "nat_teal", ["#FFFFFF", "#CCFBF1", "#5EEAD4", "#14B8A6", "#0F766E", "#134E4A"]
)
CMAP_DIV   = plt.get_cmap("RdBu_r")
CMAP_SCORE = plt.get_cmap("RdYlGn")
CMAP_REDS  = plt.get_cmap("Reds")
CMAP_GATE  = LinearSegmentedColormap.from_list(
    "nat_gate", ["#93C5FD", "#1E3A5F", "#C26D13", "#9B1C1C", "#5B0E14"]
)


def init_nature_rc():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 6.8,
        "axes.titlesize": 7.0,
        "axes.labelsize": 6.4,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.6,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.1,
        "ytick.major.size": 2.1,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.0,
        "axes.titlepad": 2.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def style_box(ax, lw=0.60, color="#334155"):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw)
        sp.set_color(color)


def draw_enclosure(fig, x0, y0, w, h, letter: str | None = None, lw=0.60, ec="#94A3B8", bg="none", letter_dx=0.0, letter_dy=0.0):
    """Subtle hairline panel grouping frame with bare bold lowercase panel letter (zero title box)."""
    rect = patches.FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="square,pad=0",
        transform=fig.transFigure,
        facecolor=bg, edgecolor=ec, linewidth=lw, zorder=1, clip_on=False,
    )
    fig.add_artist(rect)
    if letter:
        fig.text(
            x0 + 0.004 + letter_dx, y0 + h - 0.003 + letter_dy, letter,
            fontsize=11.0, fontweight="bold", ha="left", va="top", color="#0F172A", zorder=14,
        )


def header_bar(fig, x0, y0, w, h, text: str, bg=None, fg="#0F172A", ec=None, lw=0.0, fs=7.2):
    """Plain bold Nature-style section title beside panel letter (zero rectangle box)."""
    fig.text(
        x0 + 0.018, y0 + h * 0.50, text,
        fontsize=fs, fontweight="bold", ha="left", va="center", color="#0F172A", zorder=12,
    )


def header_on_ax(ax, text: str, bg=None, fg="#0F172A", fs=6.4, pad=2.0, h_frac=0.12):
    ax.set_title(text, fontsize=fs, fontweight="bold", color="#0F172A", pad=pad)


def paired_violin_strip(ax, groups: list, labels: list, colors: list, ylabel: str = "", ylim=None, show_stats: bool = True, pvals=None):
    """High-contrast crimson/navy violins on crisp white background with inner white IQR box + optional Mean/Median footer."""
    ax.set_facecolor("#FFFFFF")
    pos = np.arange(len(groups), dtype=float)
    parts = ax.violinplot(groups, positions=pos, widths=0.78, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(parts["bodies"], colors):
        body.set_facecolor(col)
        body.set_edgecolor("#1E293B")
        body.set_linewidth(0.60)
        body.set_alpha(0.88)
    for xi, arr in zip(pos, groups):
        arr = np.asarray(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 2:
            continue
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        lo, hi = np.percentile(arr, [5, 95])
        ax.plot([xi, xi], [lo, hi], color="#0F172A", lw=0.75, zorder=4)
        ax.add_patch(patches.Rectangle((xi - 0.11, q25), 0.22, max(q75 - q25, 1e-6),
                                       fc="white", ec="#0F172A", lw=0.60, zorder=5))
        ax.scatter([xi], [med], s=6.5, color="#0F172A", zorder=6)

    ax.set_xticks(pos)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    if show_stats:
        x_lbls = []
        for lb, arr in zip(labels, groups):
            arr = np.asarray(arr, dtype=float)
            arr = arr[np.isfinite(arr)]
            x_lbls.append(f"{lb}\nμ={np.mean(arr):.2f}\nM={np.median(arr):.2f}")
        ax.set_xticklabels(x_lbls, fontsize=5.3)
    else:
        ax.set_xticklabels(labels, fontsize=5.6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=6.1, fontweight="bold")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", ls=":", lw=0.40, alpha=0.55, color="#CBD5E1")
    style_box(ax, lw=0.60)


def light_density_field(ax, x, y, cmap="warm", gridsize=45, xlim=None, ylim=None, roi=None, roi_label="ROI"):
    """Crisp WHITE-background log-hexbin density field with soft tint & crimson ROI box (ZERO black background!)."""
    ax.set_facecolor("#F8FAFC")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if xlim is None:
        xlim = np.percentile(x, [1.0, 99.0])
    if ylim is None:
        ylim = np.percentile(y, [1.0, 99.0])
    cmap_map = {"warm": CMAP_WARM, "cool": CMAP_COOL, "plum": CMAP_PLUM, "rose": CMAP_ROSE, "teal": CMAP_TEAL}
    cm = cmap_map.get(cmap, cmap)
    ax.hexbin(x, y, gridsize=gridsize, cmap=cm, bins="log", mincnt=1,
              extent=[xlim[0], xlim[1], ylim[0], ylim[1]], linewidths=0.06, edgecolors="none")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, ls=":", lw=0.35, alpha=0.45, color="#CBD5E1")
    if roi is not None:
        rx, ry, rw, rh = roi
        ax.add_patch(patches.Rectangle((rx, ry), rw, rh, fill=False, ec=C_CRIMSON, lw=1.10, zorder=8))
        if roi_label:
            ax.text(rx + 0.02 * rw, ry + rh, roi_label, fontsize=5.2, fontweight="bold", color=C_CRIMSON,
                    ha="left", va="bottom", zorder=9,
                    bbox=dict(boxstyle="square,pad=0.10", fc="#FDF4F5", ec=C_CRIMSON, lw=0.45))
    style_box(ax, lw=0.58, color="#475569")
    return xlim, ylim


# Keep alias pointing strictly to light_density_field so no black canvas can ever appear
dark_density_field = light_density_field


def overlay_protein_badge(ax, name: str, x: float, y: float, zoom: float = 0.040,
                          label: str = "", color: str = "#0F172A", frameon: bool = True,
                          zorder: int = 8):
    """Overlay a tightly-cropped authentic 3D AlphaFoldDB protein ribbon render onto an axes."""
    from pathlib import Path
    from PIL import Image
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox, VPacker, TextArea

    p = Path(os.path.join(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])), "cache/protein_renders")) / f"{name}.png"
    if not p.exists():
        return
    im = Image.open(p).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    oi = OffsetImage(np.asarray(im), zoom=zoom, interpolation="lanczos")
    if label:
        ta = TextArea(label, textprops=dict(color=color, fontsize=4.2, fontweight="bold", ha="center"))
        box = VPacker(children=[oi, ta], align="center", pad=0.5, sep=1.0)
    else:
        box = oi
    ab = AnnotationBbox(
        box, (x, y), xycoords="axes fraction",
        frameon=frameon,
        bboxprops=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", lw=0.45, alpha=0.90),
        zorder=zorder, pad=0.06,
    )
    ax.add_artist(ab)
