#!/usr/bin/env python3
"""
09c_make_fig1_clean_plugin.py — High-Density, Bio-Rich First-Edition Layout of Figure 1:
  - Preserves the clean 3-panel structure (a. Biological motivation, b. Bio-KG construction,
    c. Protein-level GraphResidual plug-in architecture — NO Panel d, NO downstream spoilers!).
  - High visual & biological information density:
      a. Illustrates the Paralog-Interactome Paradox (ABCA1/ABCA4 same fold vs NDUFB3/NDUFV1
         complex partners), 4 pLM paradigms, and taller 4-layer isometric biological context
         across 20,659 human proteins.
      b. Shows exact database provenance & scale (BioGRID v4.4, Reactome, dbPTM, Open Targets
         22.11), labeled 4-channel adjacency matrix with masking, and evidence descriptor c.
      c. Shows 4-paradigm frozen pLM prior, ~1.00M trainable channel encoder with cold-start
         kNN fallback, 3D-style orthogonal projector Π_⊥ (U_k^T Δh_⊥ = 0), labeled confidence
         gate sigmoid (0-ch muted -> 4-ch active), extra-bold STIXSans formulas, and 3 plug-in
         architectural guarantees.
"""

from __future__ import annotations
import os

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
)

_LOCAL_SCRATCH = Path("./")
_REMOTE_ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
if _LOCAL_SCRATCH.exists():
    FIG = _LOCAL_SCRATCH / "figures"
    FONTS = _LOCAL_SCRATCH / "fonts"
else:
    FIG = _REMOTE_ROOT / "figures"
    FONTS = _REMOTE_ROOT / "fonts"
FIG.mkdir(parents=True, exist_ok=True)

if FONTS.exists():
    for _ttf in sorted(FONTS.glob("Arial*.ttf")) + sorted(FONTS.glob("Times_New_Roman*.ttf")):
        fm.fontManager.addfont(str(_ttf))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

# Soft academic pastel palette harmonized across Figures 1-13
C_INK     = "#1E293B"
C_SUB     = "#475569"
C_MUTED   = "#64748B"
C_BORDER  = "#CBD5E1"
C_CARD    = "#F8FAFC"
C_WHITE   = "#FFFFFF"

C_BLUE    = "#3A74B0"
C_BLUE_L  = "#E9F3FC"
C_BLUE_M  = "#7EAEDB"

C_CORAL   = "#D46454"
C_CORAL_L = "#FDF0EE"
C_CORAL_M = "#E69588"

C_AMBER   = "#D5953B"
C_AMBER_L = "#FFF9E6"
C_AMBER_B = "#D8B95B"

C_LAV     = "#846EB4"
C_LAV_L   = "#F3EFFB"
C_LAV_M   = "#B4A0DB"

C_SAGE    = "#4E9A74"
C_SAGE_L  = "#EDF7F1"
C_SAGE_M  = "#89C5A4"

C_TEAL    = "#3E8F96"
C_TEAL_L  = "#EBF7F8"


# ---------------------------------------------------------------------------
# Reusable crisp geometric & biological vector drawing primitives
# ---------------------------------------------------------------------------
def rbox(ax, x, y, w, h, fc=C_WHITE, ec=C_BORDER, lw=0.95, r=1.0, z=2, ls="-", alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, col=C_SUB, lw=1.35, style="-|>", ms=9.0, rad=0.0, ls="-", z=5):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=ms,
        color=col, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=z,
    )
    ax.add_patch(a)
    return a


def glossy_sphere(ax, cx, cy, r, col, ec=C_INK, lw=0.65, z=6):
    ax.add_patch(Circle((cx, cy), r, facecolor=col, edgecolor=ec, lw=lw, zorder=z))
    ax.add_patch(Circle((cx - 0.28 * r, cy + 0.28 * r), 0.30 * r, facecolor="white", edgecolor="none", alpha=0.52, zorder=z + 0.1))


def draw_snowflake(ax, cx, cy, r=1.05, col=C_BLUE, z=9):
    for k in range(3):
        ang = np.deg2rad(k * 60.0 + 30.0)
        dx, dy = r * np.cos(ang), r * np.sin(ang)
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=col, lw=1.15, solid_capstyle="round", zorder=z)
        for sgn in (-1, 1):
            bx, by = cx + sgn * 0.62 * dx, cy + sgn * 0.62 * dy
            for off in (-38, 38):
                a2 = ang + np.deg2rad(off)
                ax.plot([bx, bx + sgn * 0.36 * r * np.cos(a2)],
                        [by, by + sgn * 0.36 * r * np.sin(a2)], color=col, lw=0.85, zorder=z)
    ax.add_patch(Circle((cx, cy), 0.20 * r, facecolor="white", edgecolor=col, lw=0.75, zorder=z + 0.1))


def draw_flame(ax, cx, cy, s=1.05, z=9):
    pts_outer = np.array([
        [cx, cy - 0.88 * s],
        [cx - 0.58 * s, cy - 0.72 * s],
        [cx - 0.84 * s, cy - 0.22 * s],
        [cx - 0.68 * s, cy + 0.36 * s],
        [cx - 0.26 * s, cy + 0.78 * s],
        [cx + 0.04 * s, cy + 1.12 * s],
        [cx + 0.22 * s, cy + 0.68 * s],
        [cx + 0.48 * s, cy + 0.82 * s],
        [cx + 0.78 * s, cy + 0.28 * s],
        [cx + 0.82 * s, cy - 0.26 * s],
        [cx + 0.52 * s, cy - 0.74 * s],
    ])
    pts_inner = np.array([
        [cx, cy - 0.70 * s],
        [cx - 0.36 * s, cy - 0.52 * s],
        [cx - 0.44 * s, cy - 0.10 * s],
        [cx - 0.18 * s, cy + 0.34 * s],
        [cx + 0.04 * s, cy + 0.58 * s],
        [cx + 0.30 * s, cy + 0.24 * s],
        [cx + 0.42 * s, cy - 0.14 * s],
        [cx + 0.32 * s, cy - 0.54 * s],
    ])
    ax.add_patch(Polygon(pts_outer, closed=True, facecolor="#E66038", edgecolor="#9B2C1B", lw=0.7, joinstyle="round", zorder=z))
    ax.add_patch(Polygon(pts_inner, closed=True, facecolor="#FDE047", edgecolor="none", joinstyle="round", zorder=z + 0.1))


def draw_protein_ribbon(ax, cx, cy, scale=1.0, z=6, col_a=C_BLUE_M, col_b=C_SAGE_M, col_c=C_AMBER, col_c2=C_CORAL):
    s = scale
    ax.add_patch(Ellipse((cx + 0.1 * s, cy - 2.25 * s), 5.4 * s, 0.95 * s,
                         facecolor="#CBD5E1", alpha=0.40, edgecolor="none", zorder=z - 0.5))
    t = np.linspace(0, 1, 90)
    lx = cx + s * (-2.1 + 4.2 * t + 0.55 * np.sin(2.5 * np.pi * t))
    ly = cy + s * (-1.1 + 2.3 * np.sin(np.pi * t) - 0.45 * np.cos(3 * np.pi * t))
    ax.plot(lx, ly, color="#475569", lw=2.6 * s, solid_capstyle="round", zorder=z)
    ax.plot(lx, ly, color="#94A3B8", lw=1.3 * s, solid_capstyle="round", zorder=z + 0.05)

    th = np.linspace(0, 3.3 * np.pi, 110)
    hx = cx - 1.55 * s + 0.88 * s * np.cos(th)
    hy = cy - 1.55 * s + (th / (3.3 * np.pi)) * 3.05 * s + 0.16 * s * np.sin(th)
    for seg_i in range(len(th) - 1):
        front = np.sin(th[seg_i]) >= 0
        c_fill = col_a if front else "#29588A"
        zz = z + (0.55 if front else 0.25)
        ax.plot(hx[seg_i:seg_i + 2], hy[seg_i:seg_i + 2], color=C_INK, lw=4.2 * s, solid_capstyle="round", zorder=zz - 0.03)
        ax.plot(hx[seg_i:seg_i + 2], hy[seg_i:seg_i + 2], color=c_fill, lw=3.0 * s, solid_capstyle="round", zorder=zz)
        if front:
            ax.plot(hx[seg_i:seg_i + 2], hy[seg_i:seg_i + 2] + 0.06 * s, color="white", lw=0.75 * s, alpha=0.5, zorder=zz + 0.02)

    tb = np.linspace(0, 1, 32)
    bx = cx + 0.05 * s + 0.42 * s * np.sin(np.pi * tb)
    by = cy - 1.45 * s + 2.55 * s * tb
    ax.plot(bx, by, color=C_INK, lw=4.8 * s, solid_capstyle="butt", zorder=z + 0.72)
    ax.plot(bx, by, color=col_b, lw=3.6 * s, solid_capstyle="butt", zorder=z + 0.75)
    tip = np.array([
        [cx - 0.56 * s, cy + 0.88 * s],
        [cx + 0.70 * s, cy + 0.88 * s],
        [cx + 0.08 * s, cy + 1.82 * s],
    ])
    ax.add_patch(Polygon(tip, closed=True, facecolor=col_b, edgecolor=C_INK, lw=0.6, zorder=z + 0.82))

    th2 = np.linspace(0, 2.5 * np.pi, 90)
    hx2 = cx + 1.58 * s + 0.74 * s * np.cos(th2)
    hy2 = cy - 1.20 * s + (th2 / (2.5 * np.pi)) * 2.45 * s + 0.14 * s * np.sin(th2)
    for seg_i in range(len(th2) - 1):
        front = np.sin(th2[seg_i]) >= 0
        c_fill = col_c if front else col_c2
        zz = z + (1.05 if front else 0.85)
        ax.plot(hx2[seg_i:seg_i + 2], hy2[seg_i:seg_i + 2], color=C_INK, lw=3.9 * s, solid_capstyle="round", zorder=zz - 0.03)
        ax.plot(hx2[seg_i:seg_i + 2], hy2[seg_i:seg_i + 2], color=c_fill, lw=2.8 * s, solid_capstyle="round", zorder=zz)
    glossy_sphere(ax, cx + 1.82 * s, cy + 1.48 * s, 0.38 * s, C_LAV, ec=C_INK, lw=0.5, z=z + 1.35)


def draw_aa_chain(ax, x0, y0, residues=("M", "K", "L", "V", "A", "G"), step=1.72, r=0.68, z=6):
    cols = [C_BLUE_M, C_AMBER, C_SAGE_M, C_CORAL_M, C_LAV_M, "#7BC0C6"]
    ax.plot([x0, x0 + (len(residues) - 1) * step], [y0, y0], color=C_SUB, lw=1.3, zorder=z - 0.2)
    for i, res in enumerate(residues):
        cx = x0 + i * step
        glossy_sphere(ax, cx, y0, r, cols[i % len(cols)], ec=C_INK, lw=0.6, z=z)
        ax.text(cx, y0 - 0.02, res, ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_INK, zorder=z + 0.5)


def draw_nn_icon(ax, x, y, w, h, layers=(3, 4, 3), node_col=C_BLUE_M, ec=C_BLUE, z=6):
    xs = np.linspace(x + 0.14 * w, x + 0.86 * w, len(layers))
    coords = []
    for xi, nl in zip(xs, layers):
        ys = np.linspace(y + 0.16 * h, y + 0.84 * h, nl)
        coords.append([(xi, yi) for yi in ys])
    for l_i in range(len(coords) - 1):
        for p1 in coords[l_i]:
            for p2 in coords[l_i + 1]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#94A3B8", lw=0.62, alpha=0.85, zorder=z)
    rad = min(w, h) * 0.072
    for l_i, pts in enumerate(coords):
        nc = node_col if l_i < len(coords) - 1 else ec
        for px, py in pts:
            glossy_sphere(ax, px, py, rad, nc, ec=C_INK, lw=0.48, z=z + 0.3)


def draw_vec_bars(ax, x, y, n=6, w=0.86, h=2.45, gap=0.13, cols=None, z=6):
    if cols is None:
        cols = [C_BLUE_M, "#A6CBEB", C_BLUE_M, "#BFD9F2", "#8FB8DF", "#A6CBEB"]
    tot = n * w + (n - 1) * gap
    rbox(ax, x - 0.24, y - 0.24, tot + 0.48, h + 0.48, fc=C_WHITE, ec="#94A3B8", lw=0.75, r=0.42, z=z - 0.2)
    for i in range(n):
        xi = x + i * (w + gap)
        rbox(ax, xi, y, w, h, fc=cols[i % len(cols)], ec=C_INK, lw=0.52, r=0.16, z=z)


def draw_dna_helix(ax, cx, cy, w=3.2, h=1.15, col1=C_CORAL, col2=C_AMBER, z=6):
    t = np.linspace(0, 2.0 * np.pi, 40)
    xs = cx - w / 2 + (t / (2.0 * np.pi)) * w
    y1 = cy + (h / 2) * np.sin(t)
    y2 = cy - (h / 2) * np.sin(t)
    for k in range(3, len(t) - 2, 5):
        ax.plot([xs[k], xs[k]], [y1[k], y2[k]], color="#94A3B8", lw=0.65, zorder=z)
    ax.plot(xs, y1, color=col1, lw=1.45, zorder=z + 0.2)
    ax.plot(xs, y2, color=col2, lw=1.45, zorder=z + 0.2)


def draw_ptm_lollipop(ax, x, y, dx=0.0, dy=1.25, label="P", col=C_LAV, r=0.50, z=7):
    ax.plot([x, x + dx], [y, y + dy], color=C_INK, lw=0.95, zorder=z)
    glossy_sphere(ax, x + dx, y + dy, r, col, ec=C_INK, lw=0.58, z=z + 0.2)
    ax.text(x + dx, y + dy - 0.02, label, ha="center", va="center", fontsize=5.0, fontweight="bold", color="white", zorder=z + 0.5)


def draw_docked_complex(ax, cx, cy, s=1.0, col1=C_BLUE_M, col2=C_TEAL, trimer=False, z=6):
    ax.add_patch(Ellipse((cx - 0.65 * s, cy + 0.08 * s), 1.75 * s, 1.32 * s, angle=18, facecolor=col1, edgecolor=C_INK, lw=0.62, zorder=z))
    ax.add_patch(Ellipse((cx + 0.65 * s, cy - 0.08 * s), 1.65 * s, 1.28 * s, angle=-22, facecolor=col2, edgecolor=C_INK, lw=0.62, zorder=z + 0.1))
    if trimer:
        ax.add_patch(Ellipse((cx + 0.05 * s, cy + 0.68 * s), 1.35 * s, 1.05 * s, angle=6, facecolor=C_AMBER, edgecolor=C_INK, lw=0.58, zorder=z + 0.15))
    ax.plot([cx - 0.05 * s, cx + 0.08 * s], [cy - 0.40 * s, cy + 0.42 * s], color="#FDE68A", lw=1.35 * s, alpha=0.88, zorder=z + 0.22)


def draw_db_stack_icon(ax, cx, cy, w=2.55, h=3.25, fc=C_BLUE_L, ec=C_BLUE, z=5):
    """Draw a classic 3-tier stacked 3D database disc icon (BioRender / Nature style)."""
    # 3 stacked elliptical discs from bottom to top
    disc_h = h * 0.28
    ell_h = h * 0.24
    for tier in range(3):
        ty = cy - h * 0.34 + tier * (h * 0.28)
        # Side band
        ax.add_patch(Rectangle((cx - w / 2, ty), w, disc_h, facecolor=fc, edgecolor="none", zorder=z + tier * 0.2))
        # Bottom rim arc
        ax.add_patch(Ellipse((cx, ty), w, ell_h, facecolor=fc, edgecolor=ec, lw=0.72, zorder=z + tier * 0.2 - 0.02))
        # Vertical side outlines
        ax.plot([cx - w / 2, cx - w / 2], [ty, ty + disc_h], color=ec, lw=0.72, zorder=z + tier * 0.2 + 0.05)
        ax.plot([cx + w / 2, cx + w / 2], [ty, ty + disc_h], color=ec, lw=0.72, zorder=z + tier * 0.2 + 0.05)
        # Top cap
        top_fc = "white" if tier == 2 else fc
        ax.add_patch(Ellipse((cx, ty + disc_h), w, ell_h, facecolor=top_fc, edgecolor=ec, lw=0.72, zorder=z + tier * 0.2 + 0.08))
    # Subtle highlight bar on top disc
    ax.plot([cx - w * 0.24, cx + w * 0.24], [cy + h * 0.49, cy + h * 0.49], color=ec, lw=0.6, alpha=0.45, zorder=z + 0.8)


def draw_db_card(ax, x, y, w, h, fc, ec, title, scale_tag, icon_type, z=5):
    """Draw a rich Bio-DB source card: tinted left stripe + 3-disc DB stack + bio motif."""
    rbox(ax, x, y, w, h, fc=C_WHITE, ec=ec, lw=0.92, r=0.70, z=z)
    # Soft colored left accent zone holding the 3-tier DB stack
    rbox(ax, x + 0.28, y + 0.28, 3.35, h - 0.56, fc=fc, ec="none", lw=0.0, r=0.48, z=z + 0.1)
    draw_db_stack_icon(ax, x + 1.95, y + h * 0.50, w=2.25, h=min(3.5, h * 0.60), fc=fc, ec=ec, z=z + 0.3)
    # Crisp title + verified data scale
    ax.text(x + 4.15, y + h * 0.66, title, ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=z + 0.5)
    ax.text(x + 4.15, y + h * 0.27, scale_tag, ha="left", va="center", fontsize=5.65, fontweight="bold", color=ec, zorder=z + 0.5)
    # Larger biological motif on right side
    ix, iy = x + w - 1.95, y + h * 0.50
    if icon_type == "ppi":
        draw_docked_complex(ax, ix, iy, s=0.62, col1=C_BLUE_M, col2=C_TEAL, trimer=True, z=z + 0.5)
    elif icon_type == "pathway":
        pts_p = [(-0.95, 0.0), (-0.05, 0.58), (-0.05, -0.58), (0.95, 0.0)]
        ax.plot([ix - 0.95, ix - 0.05, ix + 0.95], [iy, iy + 0.58, iy], color=C_SAGE, lw=0.95, zorder=z + 0.4)
        ax.plot([ix - 0.95, ix - 0.05, ix + 0.95], [iy, iy - 0.58, iy], color=C_SAGE, lw=0.95, zorder=z + 0.4)
        for dx, dy in pts_p:
            glossy_sphere(ax, ix + dx, iy + dy, 0.34, C_SAGE_M, ec=C_INK, lw=0.48, z=z + 0.6)
    elif icon_type == "ptm":
        ax.plot([ix - 1.15, ix + 1.15], [iy - 0.48, iy - 0.48], color=C_SUB, lw=1.6, solid_capstyle="round", zorder=z + 0.4)
        draw_ptm_lollipop(ax, ix - 0.55, iy - 0.48, dy=1.08, label="P", col=C_LAV, r=0.39, z=z + 0.5)
        draw_ptm_lollipop(ax, ix + 0.15, iy - 0.48, dy=0.90, label="Ub", col=C_AMBER, r=0.37, z=z + 0.5)
        draw_ptm_lollipop(ax, ix + 0.78, iy - 0.48, dy=1.02, label="Ac", col=C_TEAL, r=0.35, z=z + 0.5)
    elif icon_type == "disease":
        draw_dna_helix(ax, ix, iy, w=2.25, h=1.02, col1=C_CORAL, col2=C_AMBER, z=z + 0.5)


def draw_mini_adj_slice(ax, x, y, sz, fc_bg, active_col, label, masked=False, z=5):
    """Draw one miniature typed N x N adjacency matrix slice for the stacked 4-channel tensor."""
    rbox(ax, x, y, sz, sz, fc=fc_bg, ec=active_col, lw=0.85, r=0.25, z=z)
    step = sz / 4.0
    # Sparse typed entries inside the slice
    pattern = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (0, 3)]
    for ri in range(4):
        for cj in range(4):
            rx, ry = x + cj * step, y + (3 - ri) * step
            is_on = (ri, cj) in pattern
            ax.add_patch(Rectangle((rx, ry), step, step,
                                   facecolor=active_col if is_on else "white",
                                   edgecolor="#CBD5E1", lw=0.35, alpha=0.82 if is_on else 0.75, zorder=z + 0.1))
    if masked:
        # Red translucent diagonal lock/mask stripe across target channel
        ax.plot([x + 0.35, x + sz - 0.35], [y + 0.35, y + sz - 0.35], color=C_CORAL, lw=1.45, zorder=z + 0.3)
        ax.plot([x + 0.35, x + sz - 0.35], [y + sz - 0.35, y + 0.35], color=C_CORAL, lw=1.45, zorder=z + 0.3)
    ax.text(x + sz + 0.35, y + sz - 0.65, label, ha="left", va="center", fontsize=5.3, fontweight="bold", color=active_col, zorder=z + 0.5)


def make_fig1() -> None:
    fig = plt.figure(figsize=(15.6, 8.9))
    ax = fig.add_axes([0.006, 0.010, 0.988, 0.980])
    ax.set_xlim(0, 156)
    ax.set_ylim(0, 89)
    ax.axis("off")

    # =========================================================================
    # TOP HEADER BAR
    # =========================================================================
    ax.text(1.4, 86.5, "Fig. 1 | Overview of GraphResidual orthogonal plug-in adaptation.", ha="left", va="center",
            fontsize=11.4, fontweight="bold", color=C_INK)
    ax.plot([1.2, 154.8], [84.6, 84.6], color="#E2E8F0", lw=0.9)

    ax.add_patch(Circle((97.2, 86.5), 0.90, facecolor=C_WHITE, edgecolor=C_INK, lw=0.9, zorder=5))
    ax.text(97.2, 86.45, "×", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_INK, zorder=6)
    ax.text(98.7, 86.5, "Gated scale", ha="left", va="center", fontsize=7.4, color=C_SUB)

    ax.add_patch(Circle((110.8, 86.5), 0.90, facecolor=C_WHITE, edgecolor=C_INK, lw=0.9, zorder=5))
    ax.text(110.8, 86.48, "+", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_INK, zorder=6)
    ax.text(112.3, 86.5, "Residual add", ha="left", va="center", fontsize=7.4, color=C_SUB)

    draw_snowflake(ax, 125.6, 86.5, r=0.92, col=C_BLUE, z=6)
    ax.text(127.2, 86.5, "Frozen pLM", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C_BLUE)

    draw_flame(ax, 140.2, 86.5, s=0.90, z=6)
    ax.text(141.8, 86.5, "Trainable plug-in", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#C24129")

    # =========================================================================
    # PANEL a — BIOLOGICAL MOTIVATION (High-Density Paradox + 4-Layer Context)
    # y = 51.8 .. 83.4
    # =========================================================================
    rbox(ax, 1.2, 51.8, 153.6, 31.6, fc=C_CARD, ec=C_BORDER, lw=1.0, r=1.4, z=1)
    ax.text(2.5, 81.6, "a", ha="left", va="center", fontsize=11.0, fontweight="bold", color=C_INK, zorder=5)
    ax.text(4.7, 81.6, "Biological motivation: bridging isolated sequence/fold grammar with in vivo cellular context",
            ha="left", va="center", fontsize=9.4, fontweight="bold", color=C_INK, zorder=5)

    # --- Left sub-box (x = 2.6..69.6, y = 53.0..79.8): Frozen pLM + Paralog-Interactome Paradox ---
    rbox(ax, 2.6, 53.0, 67.0, 26.8, fc=C_WHITE, ec="#C9DCF0", lw=0.95, r=1.1, z=2)
    ax.text(4.0, 78.2, "Sequence- / fold-only pLM representations (isolated protein)", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=C_BLUE, zorder=5)

    # Upper track: 3D Protein -> AA/3Di -> Frozen pLM -> h_seq -> Fold/Stab
    draw_protein_ribbon(ax, 7.8, 70.8, scale=1.02, z=6)
    ax.text(7.8, 66.4, "3D Protein", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_INK, zorder=7)
    arrow(ax, 11.1, 71.0, 13.0, 71.0, col=C_SUB, lw=1.2, ms=7.5)

    draw_aa_chain(ax, 14.1, 71.8, residues=("M", "K", "L", "V", "A", "G"), step=1.68, r=0.66, z=6)
    ax.text(18.3, 69.2, "Sequence / 3Di tokens", ha="center", va="center", fontsize=6.3, color=C_MUTED, zorder=6)
    # 4 paradigm mini-tags right under AA chain
    for pi_t, (ptxt, pcol) in enumerate([("MLM", C_BLUE), ("AR", C_LAV), ("3D", C_SAGE), ("KG", C_AMBER)]):
        rbox(ax, 13.4 + pi_t * 2.55, 66.1, 2.30, 1.85, fc=C_CARD, ec=pcol, lw=0.65, r=0.35, z=5)
        ax.text(14.55 + pi_t * 2.55, 67.02, ptxt, ha="center", va="center", fontsize=5.2, fontweight="bold", color=pcol, zorder=6)

    arrow(ax, 23.7, 71.4, 25.6, 71.4, col=C_SUB, lw=1.2, ms=7.5)

    # Frozen pLM Backbone card
    rbox(ax, 25.9, 65.4, 21.0, 11.4, fc=C_BLUE_L, ec=C_BLUE, lw=1.05, r=0.85, z=3)
    draw_snowflake(ax, 27.5, 75.4, r=0.74, col=C_BLUE, z=7)
    ax.text(28.8, 75.4, "Frozen pLM Backbone", ha="left", va="center", fontsize=7.1, fontweight="bold", color=C_BLUE, zorder=7)
    draw_nn_icon(ax, 26.8, 66.2, 10.6, 8.0, layers=(3, 4, 4, 3), node_col=C_BLUE_M, ec=C_BLUE, z=6)
    rbox(ax, 38.2, 66.5, 3.8, 7.6, fc=C_WHITE, ec=C_BLUE, lw=0.75, r=0.42, z=5)
    ax.text(40.1, 70.3, "Self-Attn", ha="center", va="center", rotation=90, fontsize=6.2, fontweight="bold", color=C_INK, zorder=6)
    rbox(ax, 42.5, 66.5, 3.4, 7.6, fc="#FEF4D8", ec=C_AMBER, lw=0.75, r=0.42, z=5)
    ax.text(44.2, 70.3, "Pool", ha="center", va="center", rotation=90, fontsize=6.2, fontweight="bold", color=C_INK, zorder=6)

    arrow(ax, 47.1, 71.2, 49.0, 71.2, col=C_SUB, lw=1.2, ms=7.5)

    draw_vec_bars(ax, 49.6, 70.0, n=6, w=0.82, h=2.45, gap=0.11, z=6)
    ax.text(52.4, 67.6, r"$\mathbf{h}_{\mathbf{seq}} \in \mathbb{R}^{\mathbf{d}}$", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=C_INK, zorder=7)

    arrow(ax, 55.6, 71.2, 57.3, 71.2, col=C_SUB, lw=1.15, ms=7.2)

    # Intrinsic fold/stability readout mini-card
    rbox(ax, 57.7, 66.2, 10.7, 10.0, fc="#F8FAFC", ec="#94A3B8", lw=0.8, r=0.65, z=4)
    ax.text(63.05, 74.9, "Intrinsic Grammar", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_BLUE, zorder=6)
    for bi, (blbl, bw, bc) in enumerate([("3D fold", 5.4, C_BLUE_M), ("Homology", 4.6, C_SAGE_M), ("Stability", 3.8, C_AMBER)]):
        by = 72.5 - bi * 2.25
        ax.text(58.3, by + 0.45, blbl, ha="left", va="center", fontsize=5.3, fontweight="bold", color=C_SUB, zorder=6)
        rbox(ax, 62.6, by, bw * 0.92, 0.92, fc=bc, ec=C_INK, lw=0.42, r=0.18, z=5)

    # --- Lower track inside Left Card: THE PARALOG-INTERACTOME PARADOX (High biological density!) ---
    # Box 1: Paralog Confusion
    rbox(ax, 4.0, 54.1, 31.4, 9.8, fc="#FEF6F5", ec="#E8B4AC", lw=0.85, r=0.75, z=3)
    ax.text(5.2, 62.6, "Paralog confusion (same fold, divergent biology)", ha="left", va="center",
            fontsize=6.3, fontweight="bold", color=C_CORAL, zorder=6)
    # Two matching 3D fold ribbons overlapping inside one embedding circle!
    ax.add_patch(Ellipse((11.2, 57.6), 11.4, 5.2, facecolor="white", edgecolor=C_CORAL, ls="--", lw=0.85, zorder=4))
    draw_protein_ribbon(ax, 8.6, 57.7, scale=0.58, z=6)
    draw_protein_ribbon(ax, 13.7, 57.7, scale=0.58, z=6)
    ax.text(11.2, 57.6, "≈", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_CORAL, zorder=8)
    ax.text(18.0, 59.5, "ABCA1 (cholesterol efflux)", ha="left", va="center", fontsize=5.9, fontweight="bold", color=C_INK, zorder=6)
    ax.text(18.0, 57.4, "ABCA4 (retinal transport)", ha="left", va="center", fontsize=5.9, fontweight="bold", color=C_INK, zorder=6)
    ax.text(18.0, 55.3, "Collapsed in raw pLM space", ha="left", va="center", fontsize=5.7, style="italic", color=C_CORAL, zorder=6)

    # Box 2: Complex Blindness
    rbox(ax, 36.8, 54.1, 31.6, 9.8, fc="#F3F8FD", ec="#B8D4EE", lw=0.85, r=0.75, z=3)
    ax.text(38.0, 62.6, "Complex blindness (distinct folds, shared machine)", ha="left", va="center",
            fontsize=6.3, fontweight="bold", color=C_BLUE, zorder=6)
    draw_protein_ribbon(ax, 40.6, 57.8, scale=0.56, z=6, col_a=C_BLUE_M, col_b=C_TEAL, col_c=C_BLUE_M, col_c2=C_BLUE)
    ax.plot([43.1, 47.4], [57.8, 57.8], color=C_CORAL, lw=1.1, ls=":", zorder=5)
    ax.text(45.25, 59.0, "?", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_CORAL, zorder=6)
    draw_protein_ribbon(ax, 50.0, 57.8, scale=0.56, z=6, col_a=C_SAGE_M, col_b=C_AMBER, col_c=C_LAV_M, col_c2=C_LAV)
    ax.text(53.4, 59.5, "NDUFB3 – NDUFV1", ha="left", va="center", fontsize=5.9, fontweight="bold", color=C_INK, zorder=6)
    ax.text(53.4, 57.4, "Mitochondrial Complex I", ha="left", va="center", fontsize=5.8, color=C_SUB, zorder=6)
    ax.text(53.4, 55.3, "Distant in sequence space", ha="left", va="center", fontsize=5.7, style="italic", color=C_BLUE, zorder=6)

    # --- Center Biological Gap Column (x = 70.4..77.6, y = 53.0..79.8) ---
    rbox(ax, 70.5, 53.6, 7.0, 25.6, fc="#FFF5F4", ec="#E8B4AC", lw=0.9, ls="--", r=0.85, z=2)
    ax.add_patch(Circle((74.0, 74.8), 2.15, facecolor=C_CORAL_L, edgecolor=C_CORAL, lw=1.35, zorder=5))
    ax.text(74.0, 74.75, "×", ha="center", va="center", fontsize=13.5, fontweight="bold", color=C_CORAL, zorder=6)
    ax.text(74.0, 69.8, "Missing\ncellular\ncontext", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_CORAL, zorder=6)
    for gi_c, glbl in enumerate(["Complexes", "Pathways", "PTM state", "Disease"]):
        rbox(ax, 71.1, 64.4 - gi_c * 2.55, 5.8, 1.95, fc=C_WHITE, ec="#E8B4AC", lw=0.65, r=0.38, z=4)
        ax.text(74.0, 65.38 - gi_c * 2.55, glbl, ha="center", va="center", fontsize=5.4, fontweight="bold", color=C_SUB, zorder=5)
    # Disconnected node pair at bottom
    glossy_sphere(ax, 72.1, 55.0, 0.68, C_BLUE_M, ec=C_INK, lw=0.5, z=6)
    ax.plot([73.0, 75.0], [55.0, 55.0], color=C_CORAL, lw=1.0, ls=":", zorder=5)
    glossy_sphere(ax, 75.9, 55.0, 0.68, C_CORAL_M, ec=C_INK, lw=0.5, z=6)

    # --- Right sub-box (x = 78.4..153.4, y = 53.0..79.8): Taller 4-Layer System Context ---
    rbox(ax, 78.4, 53.0, 75.0, 26.8, fc=C_WHITE, ec="#C9DCF0", lw=0.95, r=1.1, z=2)
    ax.text(80.0, 78.2, "System-level heterogeneous biological context", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=C_INK, zorder=5)
    rbox(ax, 123.8, 76.9, 28.2, 2.5, fc="#EEF4FA", ec="#B8D4EE", lw=0.75, r=0.55, z=4)
    ax.text(137.9, 78.15, "20,659 Human Proteins · 4 Coupled Layers", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=C_BLUE, zorder=5)

    # 4 taller isometric planes spanning y = 58.6 .. 73.6
    planes = [
        ("Disease / Phenotype", "Open Targets", 73.6, C_CORAL_L, C_CORAL, C_CORAL_M),
        ("PTM Modifications",   "dbPTM sites",  69.0, C_LAV_L,   C_LAV,   C_LAV_M),
        ("Signaling Pathways",  "Reactome",     64.4, C_SAGE_L,  C_SAGE,  C_SAGE_M),
        ("Protein Complexes",   "BioGRID PPI",  59.8, C_BLUE_L,  C_BLUE,  C_BLUE_M),
    ]
    for pi, (plbl, psrc, py, pfc, pec, pnc) in enumerate(planes):
        rbox(ax, 79.6, py - 1.45, 14.5, 2.9, fc=pfc, ec=pec, lw=0.82, r=0.48, z=4)
        ax.text(86.85, py + 0.42, plbl, ha="center", va="center", fontsize=6.1, fontweight="bold", color=pec, zorder=5)
        ax.text(86.85, py - 0.72, psrc, ha="center", va="center", fontsize=5.3, color=C_MUTED, zorder=5)

        poly = np.array([
            [95.4, py - 1.50], [134.0, py - 1.50], [138.2, py + 1.42], [99.6, py + 1.42]
        ])
        ax.add_patch(Polygon(poly, closed=True, facecolor=pfc, edgecolor=pec, lw=0.88, alpha=0.76, zorder=3 + pi * 0.01))

        if pi == 0:  # Disease layer: DNA helix + variant spark + phenotype nodes
            draw_dna_helix(ax, 103.2, py + 0.05, w=4.8, h=1.30, col1=C_CORAL, col2=C_AMBER, z=5)
            pts = [(112.0, py + 0.30), (121.0, py - 0.35), (130.5, py + 0.25)]
            ax.plot([106.0, 112.0, 121.0, 130.5], [py + 0.05, py + 0.30, py - 0.35, py + 0.25], color=C_CORAL, lw=0.95, alpha=0.85, zorder=4.5)
            for px, pyi in pts:
                glossy_sphere(ax, px, pyi, 0.78, C_CORAL_M, ec=C_INK, lw=0.55, z=6)
            ax.text(112.0, py + 0.30, "V", ha="center", va="center", fontsize=5.0, fontweight="bold", color="white", zorder=7)
            ax.text(121.0, py - 0.35, "D", ha="center", va="center", fontsize=5.0, fontweight="bold", color="white", zorder=7)
            ax.text(130.5, py + 0.25, "T", ha="center", va="center", fontsize=5.0, fontweight="bold", color="white", zorder=7)
        elif pi == 1:  # PTM layer: polypeptide + P / Ub / Ac / Me lollipops
            ax.plot([100.2, 133.2], [py - 0.50, py - 0.16], color=C_SUB, lw=1.9, solid_capstyle="round", zorder=4.5)
            draw_ptm_lollipop(ax, 104.2, py - 0.45, dy=1.35, label="P", col=C_LAV, r=0.54, z=6)
            draw_ptm_lollipop(ax, 113.0, py - 0.36, dy=1.35, label="Ub", col=C_AMBER, r=0.54, z=6)
            draw_ptm_lollipop(ax, 121.8, py - 0.27, dy=1.35, label="Ac", col=C_LAV, r=0.54, z=6)
            draw_ptm_lollipop(ax, 130.0, py - 0.19, dy=1.28, label="Me", col=C_TEAL, r=0.52, z=6)
        elif pi == 2:  # Signaling pathways: branched directional cascade
            pts = [(101.2, py - 0.22), (109.8, py + 0.45), (118.6, py - 0.32), (127.6, py + 0.38), (133.6, py - 0.12)]
            for k in range(len(pts) - 1):
                arrow(ax, pts[k][0] + 0.72, pts[k][1], pts[k + 1][0] - 0.72, pts[k + 1][1], col=C_SAGE, lw=1.2, ms=7.2, z=5)
            for px, pyi in pts:
                glossy_sphere(ax, px, pyi, 0.72, C_SAGE_M, ec=C_INK, lw=0.55, z=6)
        else:  # Physical PPI complexes: docked dimers + trimer
            pts = [(104.2, py - 0.08), (116.8, py + 0.06), (129.4, py - 0.06)]
            ax.plot([pts[0][0], pts[1][0], pts[2][0]], [pts[0][1], pts[1][1], pts[2][1]], color=C_BLUE, lw=1.0, alpha=0.82, zorder=4.5)
            draw_docked_complex(ax, pts[0][0], pts[0][1], s=0.86, col1=C_BLUE_M, col2=C_TEAL, z=6)
            draw_docked_complex(ax, pts[1][0], pts[1][1], s=0.90, col1=C_BLUE, col2=C_BLUE_M, trimer=True, z=6)
            draw_docked_complex(ax, pts[2][0], pts[2][1], s=0.86, col1=C_TEAL, col2=C_SAGE_M, z=6)

    # Inter-layer vertical dashed couplings
    cross_links = [
        ((104.2, 59.8), (101.2, 64.2)), ((109.8, 64.8), (104.2, 68.6)), ((104.2, 69.9), (112.0, 73.9)),
        ((116.8, 60.0), (118.6, 64.1)), ((118.6, 64.1), (113.0, 68.7)), ((113.0, 70.0), (121.0, 73.3)),
        ((129.4, 59.8), (127.6, 64.8)), ((127.6, 64.8), (130.0, 68.8)), ((130.0, 70.1), (130.5, 73.8)),
    ]
    for (x1, y1), (x2, y2) in cross_links:
        ax.plot([x1, x2], [y1, y2], color="#64748B", lw=0.85, ls="--", alpha=0.72, zorder=4.2)

    # Framed compact Entity Legend box on far right of Panel a
    rbox(ax, 139.4, 58.2, 12.8, 17.4, fc="#F8FAFC", ec="#CBD5E1", lw=0.75, r=0.65, z=3)
    ax.text(145.8, 74.3, "Bio Entities", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_SUB, zorder=5)
    leg_items = [
        ("Complex", C_BLUE_M, "ppi"),
        ("Pathway", C_SAGE_M, "path"),
        ("PTM site", C_LAV, "ptm"),
        ("Disease", C_CORAL_M, "dis"),
    ]
    for li, (ll, lc, lt) in enumerate(leg_items):
        ly = 71.3 - li * 3.65
        if lt == "ppi":
            draw_docked_complex(ax, 141.6, ly, s=0.52, col1=C_BLUE_M, col2=C_TEAL, z=6)
        elif lt == "path":
            glossy_sphere(ax, 141.6, ly, 0.66, C_SAGE_M, ec=C_INK, lw=0.52, z=6)
        elif lt == "ptm":
            draw_ptm_lollipop(ax, 141.6, ly - 0.58, dy=0.95, label="P", col=C_LAV, r=0.40, z=6)
        else:
            glossy_sphere(ax, 141.6, ly, 0.66, C_CORAL_M, ec=C_INK, lw=0.52, z=6)
        ax.text(143.6, ly, ll, ha="left", va="center", fontsize=6.6, fontweight="bold", color=C_INK, zorder=6)

    # Bottom caption pill (Right)
    rbox(ax, 84.0, 54.0, 64.0, 2.9, fc="#F1F5F9", ec="#CBD5E1", lw=0.75, r=0.65, z=4)
    ax.text(116.0, 55.45, "Couples multi-layer in vivo complexes, pathways, modifications & disease roles",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=C_SUB, zorder=5)

    # =========================================================================
    # PANEL b — CONSTRUCTION OF THE HETEROGENEOUS BIOLOGICAL GRAPH
    # Bottom-Left: x = 1.2..59.8, y = 1.2..50.2
    # =========================================================================
    rbox(ax, 1.2, 1.2, 58.6, 49.0, fc=C_CARD, ec=C_BORDER, lw=1.0, r=1.4, z=1)
    ax.text(2.5, 48.4, "b", ha="left", va="center", fontsize=11.0, fontweight="bold", color=C_INK, zorder=5)
    ax.text(4.7, 48.4, "Construction of the heterogeneous biological graph", ha="left", va="center",
            fontsize=9.2, fontweight="bold", color=C_INK, zorder=5)

    # Sub-box 1: Curated bio-databases (Classic 3-tier DB disc stacks + verified scale!)
    rbox(ax, 2.4, 5.8, 18.8, 40.6, fc=C_WHITE, ec="#C9DCF0", lw=0.9, r=1.0, z=2)
    ax.text(11.8, 44.6, "Curated bio-databases", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_INK, zorder=5)
    dbs = [
        ("BioGRID v4.4",       "76.0K PPIs ('22)",  C_BLUE_L,  C_BLUE,  "ppi"),
        ("Reactome",           "2,295 pathways",    C_SAGE_L,  C_SAGE,  "pathway"),
        ("dbPTM",              "556K PTM sites",    C_LAV_L,   C_LAV,   "ptm"),
        ("Open Targets 22.11", "292K gene–trait",   C_CORAL_L, C_CORAL, "disease"),
    ]
    db_ys = []
    for di, (dt, dtag, dfc, dec, dico) in enumerate(dbs):
        dy = 35.4 - di * 8.45
        db_ys.append((dy + 3.45, dec))
        draw_db_card(ax, 3.1, dy, 17.4, 6.9, dfc, dec, dt, dtag, dico, z=4)
    rbox(ax, 3.3, 6.9, 17.0, 2.35, fc="#EEF4FA", ec="#B8D4EE", lw=0.65, r=0.45, z=4)
    ax.text(11.8, 8.08, "20,659 Swiss-Prot proteins", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_BLUE, zorder=5)

    # 4 colored converging tributary arrows flowing from DB cards into the visual pipeline!
    for dy_c, dec in db_ys:
        arrow(ax, 20.6, dy_c, 22.8, dy_c, col=dec, lw=1.1, ms=6.8, z=6)

    # Sub-box 2: Visual 3-Stage Harmonization, Leak-Lock Barrier & Stacked Channel Tensor A_1..A_4
    rbox(ax, 23.0, 5.8, 17.2, 40.6, fc=C_AMBER_L, ec=C_AMBER_B, lw=0.9, r=1.0, z=2)
    ax.text(31.6, 44.4, "Harmonization &\nanti-leakage pipeline", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_INK, zorder=5)

    # Stage 1: Visual ID Harmonization Funnel (4 colored inputs -> unified Swiss-Prot hub)
    rbox(ax, 23.8, 34.4, 15.6, 7.2, fc=C_WHITE, ec="#E2CFA0", lw=0.8, r=0.65, z=3)
    ax.text(31.6, 40.3, "1. UniProt ID harmonization", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_INK, zorder=5)
    hub_x, hub_y = 33.4, 36.9
    for fi, fc_dot in enumerate([C_BLUE_M, C_SAGE_M, C_LAV_M, C_CORAL_M]):
        fx, fy = 25.4, 38.9 - fi * 1.32
        ax.plot([fx, hub_x - 2.3], [fy, hub_y], color=fc_dot, lw=0.95, alpha=0.85, zorder=4)
        glossy_sphere(ax, fx, fy, 0.42, fc_dot, ec=C_INK, lw=0.45, z=6)
    rbox(ax, 30.8, 35.4, 7.9, 3.0, fc=C_BLUE_L, ec=C_BLUE, lw=0.75, r=0.45, z=5)
    ax.text(34.75, 36.9, "20,659 IDs\ndedup + alias", ha="center", va="center", fontsize=5.2, fontweight="bold", color=C_BLUE, zorder=6)

    arrow(ax, 31.6, 34.2, 31.6, 32.5, col=C_AMBER, lw=1.2, ms=7.2, z=6)

    # Stage 2: Visual Leak-Lock Split & Masking Barrier (Temporal Cut + <30% Cluster Cut)
    rbox(ax, 23.8, 24.4, 15.6, 8.0, fc=C_WHITE, ec="#E2CFA0", lw=0.8, r=0.65, z=3)
    ax.text(31.6, 31.2, "2. Strict leakage barriers", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_INK, zorder=5)
    # Mini visual timeline: 2022 Train | 2026 Test
    rbox(ax, 24.5, 27.9, 6.4, 2.1, fc=C_BLUE_L, ec=C_BLUE, lw=0.65, r=0.3, z=4)
    ax.text(27.7, 28.95, "≤2022 KG", ha="center", va="center", fontsize=5.2, fontweight="bold", color=C_BLUE, zorder=5)
    ax.plot([31.6, 31.6], [27.5, 30.3], color=C_CORAL, lw=1.6, zorder=6)
    rbox(ax, 32.3, 27.9, 6.4, 2.1, fc=C_CORAL_L, ec=C_CORAL, lw=0.65, r=0.3, z=4)
    ax.text(35.5, 28.95, "2026 Test", ha="center", va="center", fontsize=5.2, fontweight="bold", color=C_CORAL, zorder=5)
    # Mini visual homology clusters (<30% id) + zero-target mask pill
    for ci_s, (cx_s, ccol_s) in enumerate([(25.8, C_SAGE_M), (27.8, C_BLUE_M), (29.8, C_LAV_M)]):
        ax.add_patch(Circle((cx_s, 26.0), 0.72, facecolor=ccol_s, alpha=0.45, edgecolor=C_INK, lw=0.5, zorder=5))
    ax.text(27.8, 24.9, "<30% cluster", ha="center", va="center", fontsize=4.9, fontweight="bold", color=C_SUB, zorder=6)
    rbox(ax, 31.5, 25.0, 7.3, 2.1, fc="#FEE2E2", ec=C_CORAL, lw=0.65, r=0.35, z=5)
    ax.text(35.15, 26.05, "0-target mask", ha="center", va="center", fontsize=5.1, fontweight="bold", color=C_CORAL, zorder=6)

    arrow(ax, 31.6, 24.2, 31.6, 22.5, col=C_AMBER, lw=1.2, ms=7.2, z=6)

    # Stage 3: 4 Stacked Offset Typed Adjacency Matrix Slices (A_PPI, A_PW, A_PTM, A_Dis)
    rbox(ax, 23.8, 6.7, 15.6, 15.7, fc=C_WHITE, ec="#E2CFA0", lw=0.8, r=0.65, z=3)
    ax.text(31.6, 21.3, "3. Typed channel matrices", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_INK, zorder=5)
    slice_specs = [
        (24.6, 15.6, C_BLUE_L,  C_BLUE,  "A_PPI",        False, 5.0),
        (25.8, 14.0, C_SAGE_L,  C_SAGE,  "A_PW",         False, 5.5),
        (27.0, 12.4, C_LAV_L,   C_LAV,   "A_PTM",        False, 6.0),
        (28.2, 10.8, C_CORAL_L, C_CORAL, "A_Dis (mask)", True,  6.5),
    ]
    for sx_m, sy_m, sbg, scol, slbl, smask, sz_z in slice_specs:
        draw_mini_adj_slice(ax, sx_m, sy_m, 4.1, sbg, scol, slbl, masked=smask, z=sz_z)
    ax.text(31.6, 8.9, r"$\mathbf{A}_{\mathbf{r}}$  SVD / Nyström $\rightarrow\;\mathbb{R}^{\mathbf{64}}$",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_INK, zorder=7)
    ax.text(31.6, 7.35, "(× = masked target channel)", ha="center", va="center", fontsize=5.3, color=C_CORAL, zorder=7)

    arrow(ax, 40.4, 26.4, 41.8, 26.4, col=C_SUB, lw=1.25, ms=8.0)

    # Sub-box 3: Resulting Heterogeneous Bio-KG + Evidence Vector c
    rbox(ax, 42.0, 5.8, 16.6, 40.6, fc=C_WHITE, ec="#C9DCF0", lw=0.9, r=1.0, z=2)
    ax.text(50.3, 44.4, "Heterogeneous\nBio-KG", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_INK, zorder=5)

    cx_g, cy_g = 50.3, 31.0
    ax.add_patch(Circle((cx_g, cy_g), 2.30, facecolor=C_BLUE_L, edgecolor=C_BLUE, lw=1.2, zorder=4))
    draw_protein_ribbon(ax, cx_g, cy_g + 0.1, scale=0.60, z=6)

    kg_nodes = [
        (44.8, 37.6, "ppi",     C_BLUE_M,  C_BLUE,  "binds"),
        (55.6, 37.6, "ptm",     C_LAV,     C_LAV,   "PTM"),
        (56.0, 26.2, "pathway", C_SAGE_M,  C_SAGE,  "in_PW"),
        (44.8, 25.0, "disease", C_CORAL_M, C_CORAL, "trait"),
        (50.4, 21.8, "ppi2",    C_TEAL,    C_TEAL,  "co-cplx"),
    ]
    for nx, ny, ntype, ncol, ecol, elbl in kg_nodes:
        ax.plot([cx_g, nx], [cy_g, ny], color=ecol, lw=1.35, alpha=0.85, zorder=3.5)
        mx_e, my_e = 0.40 * cx_g + 0.60 * nx, 0.40 * cy_g + 0.60 * ny
        ax.text(mx_e, my_e, elbl, ha="center", va="center", fontsize=5.0, fontweight="bold", color=ecol,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90), zorder=5.5)
    ax.plot([44.8, 56.0], [37.6, 26.2], color="#94A3B8", lw=0.75, ls="--", zorder=3)
    ax.plot([56.0, 50.4], [26.2, 21.8], color=C_SAGE, lw=0.85, zorder=3)
    ax.plot([44.8, 50.4], [25.0, 21.8], color=C_CORAL, lw=0.85, zorder=3)

    draw_docked_complex(ax, 44.8, 37.6, s=0.68, col1=C_BLUE_M, col2=C_TEAL, z=7)
    draw_ptm_lollipop(ax, 55.0, 36.6, dx=0.52, dy=1.20, label="P", col=C_LAV, r=0.58, z=7)
    glossy_sphere(ax, 56.0, 26.2, 1.08, C_SAGE_M, ec=C_INK, lw=0.62, z=7)
    ax.text(56.0, 26.2, "PW", ha="center", va="center", fontsize=5.0, fontweight="bold", color=C_INK, zorder=8)
    glossy_sphere(ax, 44.8, 25.0, 1.08, C_CORAL_M, ec=C_INK, lw=0.62, z=7)
    draw_dna_helix(ax, 44.8, 25.0, w=1.45, h=0.68, col1="white", col2="#FEF08A", z=8)
    glossy_sphere(ax, 50.4, 21.8, 0.96, C_BLUE_M, ec=C_INK, lw=0.62, z=7)

    # Graph tuple badge + Evidence vector c descriptor!
    rbox(ax, 43.2, 14.6, 14.2, 3.5, fc=C_SAGE_L, ec=C_SAGE, lw=0.95, r=0.55, z=5)
    ax.text(50.3, 16.35, r"$\mathbf{G = (V, E, R)}$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_INK, zorder=6)
    rbox(ax, 43.2, 7.2, 14.2, 6.2, fc=C_AMBER_L, ec=C_AMBER_B, lw=0.85, r=0.55, z=5)
    ax.text(50.3, 11.7, "Evidence descriptor", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_INK, zorder=6)
    ax.text(50.3, 9.2, r"$\mathbf{c} = [\mathbf{m},\, \log(\mathbf{1+deg}),\, \mathbf{s}_{\mathbf{kNN}}]$",
            ha="center", va="center", fontsize=6.1, fontweight="bold", color="#92400E", zorder=6)

    # Bottom shared entity legend for Panel b
    b_leg = [("Protein / PPI", C_BLUE_M), ("Pathway", C_SAGE_M), ("PTM", C_LAV), ("Disease", C_CORAL_M)]
    for bi, (bl, bc) in enumerate(b_leg):
        bx = 4.5 + bi * 14.0
        glossy_sphere(ax, bx, 3.4, 0.68, bc, ec=C_INK, lw=0.55, z=6)
        ax.text(bx + 1.2, 3.4, bl, ha="left", va="center", fontsize=6.9, fontweight="bold", color=C_INK, zorder=6)

    # =========================================================================
    # PANEL c — PROTEIN-LEVEL GRAPHRESIDUAL PLUG-IN ARCHITECTURE (HERO!)
    # Bottom-Right: x = 61.2..154.8, y = 1.2..50.2
    # =========================================================================
    rbox(ax, 61.2, 1.2, 93.6, 49.0, fc=C_CARD, ec=C_BORDER, lw=1.0, r=1.4, z=1)
    ax.text(62.5, 48.4, "c", ha="left", va="center", fontsize=11.0, fontweight="bold", color=C_INK, zorder=5)
    ax.text(64.7, 48.4, "Protein-level GraphResidual plug-in architecture (unified 1.00M-parameter interface)",
            ha="left", va="center", fontsize=9.2, fontweight="bold", color=C_INK, zorder=5)

    # ---- Left Column inside Panel c: Dual Inputs ----
    # 1) Upper-Left: Frozen pLM Prior + 4 Paradigm Pills
    rbox(ax, 62.6, 27.6, 36.6, 18.8, fc=C_WHITE, ec="#C5D9EE", lw=0.95, r=1.0, z=2)
    ax.text(63.9, 44.8, "Frozen pLM prior (0 backbone weights updated)", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=C_BLUE, zorder=5)

    draw_protein_ribbon(ax, 66.8, 39.2, scale=0.68, z=6)
    draw_aa_chain(ax, 64.3, 33.4, residues=("M", "K", "L", "V"), step=1.68, r=0.60, z=6)
    ax.text(66.8, 31.1, "1D / 3D input", ha="center", va="center", fontsize=6.1, color=C_MUTED, zorder=6)

    arrow(ax, 70.4, 37.0, 72.0, 37.0, col=C_SUB, lw=1.2, ms=7.5)

    rbox(ax, 72.3, 31.4, 16.4, 11.4, fc=C_BLUE_L, ec=C_BLUE, lw=1.05, r=0.82, z=3)
    draw_snowflake(ax, 73.8, 41.4, r=0.72, col=C_BLUE, z=7)
    ax.text(75.0, 41.4, "Frozen pLM", ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_BLUE, zorder=7)
    draw_nn_icon(ax, 72.9, 32.3, 8.2, 7.6, layers=(3, 4, 3), node_col=C_BLUE_M, ec=C_BLUE, z=6)
    rbox(ax, 81.5, 32.5, 3.0, 7.2, fc=C_WHITE, ec=C_BLUE, lw=0.75, r=0.38, z=5)
    ax.text(83.0, 36.1, "Transf.", ha="center", va="center", rotation=90, fontsize=6.0, fontweight="bold", color=C_INK, zorder=6)
    rbox(ax, 85.0, 32.5, 2.9, 7.2, fc="#FEF4D8", ec=C_AMBER, lw=0.75, r=0.38, z=5)
    ax.text(86.45, 36.1, "Pool", ha="center", va="center", rotation=90, fontsize=6.0, fontweight="bold", color=C_INK, zorder=6)

    arrow(ax, 88.9, 37.0, 90.6, 37.0, col=C_SUB, lw=1.2, ms=7.5)

    draw_vec_bars(ax, 91.2, 35.8, n=5, w=0.86, h=2.4, gap=0.13, z=6)
    ax.text(93.8, 40.1, r"$\mathbf{h}_{\mathbf{seq}}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_BLUE, zorder=7)
    ax.text(93.8, 33.4, "Frozen\nembedding", ha="center", va="center", fontsize=6.0, color=C_SUB, zorder=6)

    # 4 Backbone-Paradigm Selector Pills filling bottom of Frozen card cleanly!
    p_pills = [("ESM-2 (MLM)", C_BLUE), ("ProGen2 (AR)", C_LAV), ("SaProt (3D)", C_SAGE), ("ProtBERT / KeAP", C_AMBER)]
    for pi_b, (pl, pc) in enumerate(p_pills):
        px = 63.6 + pi_b * 8.75
        rbox(ax, px, 28.4, 8.35, 2.05, fc="#F8FAFC", ec=pc, lw=0.7, r=0.40, z=4)
        ax.text(px + 4.175, 29.42, pl, ha="center", va="center", fontsize=5.3, fontweight="bold", color=pc, zorder=5)

    # 2) Lower-Left: Trainable Multi-Channel Relational Context Encoder
    rbox(ax, 62.6, 2.8, 36.6, 23.4, fc=C_WHITE, ec="#B9DFC8", lw=0.95, r=1.0, z=2)
    ax.text(63.9, 24.6, "Multi-channel relational context", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=C_SAGE, zorder=5)
    rbox(ax, 86.2, 23.4, 12.1, 2.3, fc="#FEF2EE", ec="#E69588", lw=0.7, r=0.45, z=4)
    ax.text(92.25, 24.55, "~1.00M trainable", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#C24129", zorder=5)

    # Bio-KG ego + Cold-Start kNN fallback
    rbox(ax, 63.7, 10.6, 8.7, 11.6, fc=C_SAGE_L, ec=C_SAGE, lw=0.85, r=0.72, z=3)
    ax.text(68.05, 20.8, "Bio-KG ego", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_SAGE, zorder=6)
    ec_x, ec_y = 68.05, 15.2
    for nx, ny, nc in [(65.5, 17.8, C_BLUE_M), (70.6, 17.8, C_LAV), (65.5, 12.6, C_CORAL_M), (70.6, 12.6, C_SAGE_M)]:
        ax.plot([ec_x, nx], [ec_y, ny], color=C_SUB, lw=1.0, zorder=4)
        glossy_sphere(ax, nx, ny, 0.70, nc, ec=C_INK, lw=0.52, z=6)
    glossy_sphere(ax, ec_x, ec_y, 0.94, C_BLUE, ec=C_INK, lw=0.62, z=7)

    rbox(ax, 63.7, 4.0, 8.7, 5.2, fc="#F1F5F9", ec="#94A3B8", lw=0.8, ls="--", r=0.62, z=3)
    ax.text(68.05, 7.6, "Cold-start (0-ch)", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_INK, zorder=5)
    ax.text(68.05, 5.5, "pLM kNN fallback", ha="center", va="center", fontsize=5.6, color=C_SUB, zorder=5)

    arrow(ax, 72.6, 15.6, 74.0, 15.6, col=C_SUB, lw=1.2, ms=7.5)
    arrow(ax, 72.6, 6.7, 74.2, 10.8, col="#64748B", lw=1.0, ls="--", ms=7.0)

    # Trainable Channel Encoders + Cross-Channel Attention
    rbox(ax, 74.3, 4.8, 15.3, 17.4, fc=C_SAGE_L, ec=C_SAGE, lw=1.05, r=0.82, z=3)
    draw_flame(ax, 75.8, 20.7, s=0.72, z=7)
    ax.text(77.1, 20.7, "Channel Enc.", ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_SAGE, zorder=7)
    draw_nn_icon(ax, 74.9, 9.8, 7.6, 8.8, layers=(3, 4, 3), node_col=C_SAGE_M, ec=C_SAGE, z=6)
    rbox(ax, 82.8, 10.0, 3.0, 8.6, fc=C_WHITE, ec=C_SAGE, lw=0.75, r=0.38, z=5)
    ax.text(84.3, 14.3, "Rel-Attn", ha="center", va="center", rotation=90, fontsize=6.0, fontweight="bold", color=C_INK, zorder=6)
    rbox(ax, 86.2, 10.0, 2.7, 8.6, fc=C_LAV_L, ec=C_LAV, lw=0.75, r=0.38, z=5)
    ax.text(87.55, 14.3, "Proj→d", ha="center", va="center", rotation=90, fontsize=5.9, fontweight="bold", color=C_INK, zorder=6)
    for k_c, (ch_l, ch_c) in enumerate([("PPI", C_BLUE_M), ("PW", C_SAGE_M), ("PTM", C_LAV_M), ("Dis", C_CORAL_M)]):
        rbox(ax, 75.0 + k_c * 3.48, 5.8, 3.15, 2.5, fc=ch_c, ec=C_INK, lw=0.45, r=0.35, z=6)
        ax.text(76.58 + k_c * 3.48, 7.05, ch_l, ha="center", va="center", fontsize=5.3, fontweight="bold", color=C_INK, zorder=7)

    arrow(ax, 89.8, 14.6, 91.3, 14.6, col=C_SUB, lw=1.2, ms=7.5)

    draw_vec_bars(ax, 91.7, 13.4, n=5, w=0.86, h=2.4, gap=0.13,
                  cols=[C_SAGE_M, C_AMBER, C_LAV_M, C_CORAL_M, C_SAGE_M], z=6)
    ax.text(94.3, 17.8, r"$\mathbf{r}_{\mathbf{graph}}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_SAGE, zorder=7)
    ax.text(94.3, 10.8, "Raw graph\ncontext", ha="center", va="center", fontsize=6.0, color=C_SUB, zorder=6)

    # ---- Right Hero Box inside Panel c: Orthogonal Evidence-Gated Residual Fusion ----
    rbox(ax, 100.6, 2.8, 52.8, 43.6, fc=C_WHITE, ec="#B9CDE3", lw=1.05, r=1.1, z=2)
    ax.text(102.0, 44.8, "Orthogonal evidence-gated residual fusion", ha="left", va="center",
            fontsize=8.1, fontweight="bold", color=C_INK, zorder=5)
    draw_flame(ax, 151.4, 44.8, s=0.82, z=7)

    # TOP FROZEN SKIP HIGHWAY (NO OUTER LAYERNORM!)
    rbox(ax, 102.0, 39.2, 29.8, 2.6, fc=C_BLUE_L, ec="#B8D4EE", lw=0.7, r=0.5, z=4)
    ax.text(116.9, 40.5, r"Untouched frozen prior $\mathbf{h}_{\mathbf{seq}}$ (no outer LayerNorm)",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_BLUE, zorder=6)
    ax.plot([97.4, 132.4], [38.2, 38.2], color=C_BLUE, lw=2.2, zorder=5)
    arrow(ax, 132.0, 38.2, 134.5, 38.2, col=C_BLUE, lw=2.2, ms=9.5, z=6)

    # 1) Orthogonal Subspace Projector Π_⊥ (Tall, rich geometric intuition!)
    rbox(ax, 102.0, 15.2, 16.4, 21.8, fc=C_TEAL_L, ec=C_TEAL, lw=1.05, r=0.85, z=3)
    ax.text(110.2, 35.4, r"Orthogonal Proj.  $\mathbf{\Pi}_{\perp}$", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=C_TEAL, zorder=6)
    # 2D shaded protected sequence subspace plane U_k
    plane_u = np.array([[103.1, 21.2], [115.2, 21.2], [117.3, 24.8], [105.2, 24.8]])
    ax.add_patch(Polygon(plane_u, closed=True, facecolor=C_BLUE_L, edgecolor=C_BLUE, lw=0.9, alpha=0.92, zorder=4))
    ax.text(115.2, 22.4, r"$\mathbf{U}_{\mathbf{k}}$", ha="right", va="center", fontsize=7.8, fontweight="bold", color=C_BLUE, zorder=6)
    ox, oy = 108.2, 22.9
    arrow(ax, ox, oy, ox + 5.4, oy, col=C_BLUE, lw=1.35, ms=7.0, z=6)
    arrow(ax, ox, oy, ox + 4.6, oy + 8.4, col="#94A3B8", lw=1.25, ls="--", ms=7.0, z=5.5)
    arrow(ax, ox, oy, ox, oy + 8.6, col=C_TEAL, lw=2.1, ms=8.5, z=7)
    ax.plot([ox, ox + 1.05, ox + 1.05], [oy + 1.05, oy + 1.05, oy], color=C_INK, lw=0.9, zorder=6.5)
    ax.plot([ox + 4.6, ox], [oy + 8.4, oy + 8.4], color=C_TEAL, lw=0.8, ls=":", zorder=5)
    ax.text(ox + 5.0, oy + 8.0, r"$\mathbf{r}$", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C_MUTED, zorder=7)
    ax.text(ox - 0.65, oy + 6.0, r"$\mathbf{\Delta h}_{\perp}$", ha="right", va="center", fontsize=8.4, fontweight="bold", color=C_TEAL, zorder=7)
    # Exact algebraic invariant badge inside bottom of Π_⊥
    rbox(ax, 103.0, 16.2, 14.4, 3.8, fc=C_WHITE, ec=C_TEAL, lw=0.7, r=0.45, z=5)
    ax.text(110.2, 18.8, r"$\mathbf{U}_{\mathbf{k}}^{\top}\mathbf{\Delta h}_{\perp} = \mathbf{0}$", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C_TEAL, zorder=6)
    ax.text(110.2, 17.0, "Locks top-k pLM PCs", ha="center", va="center", fontsize=5.8, color=C_SUB, zorder=6)

    arrow(ax, 97.4, 14.8, 101.8, 22.8, col=C_SAGE, lw=1.6, ms=8.5, rad=-0.12, z=6)

    # 2) Evidence Confidence Gate g(c) (Labeled sigmoid: 0-ch muted -> 4-ch active!)
    rbox(ax, 119.8, 23.6, 13.0, 13.4, fc=C_AMBER_L, ec=C_AMBER_B, lw=0.95, r=0.8, z=3)
    ax.text(126.3, 35.6, "Confidence Gate", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=6)
    draw_nn_icon(ax, 120.3, 27.6, 5.2, 6.4, layers=(2, 3, 2), node_col=C_AMBER, ec="#B45309", z=6)
    sx = np.linspace(-3.5, 3.5, 40)
    sy = 1.0 / (1.0 + np.exp(-sx))
    ax.plot(126.8 + (sx + 3.5) / 7.0 * 4.8, 28.1 + sy * 5.2, color=C_INK, lw=1.45, zorder=6)
    ax.plot([126.6, 131.8], [28.1, 28.1], color="#94A3B8", lw=0.65, zorder=5)
    ax.plot([126.8, 126.8], [27.9, 33.7], color="#94A3B8", lw=0.65, zorder=5)
    ax.text(127.0, 27.2, "0-ch muted", ha="left", va="center", fontsize=5.0, fontweight="bold", color=C_CORAL, zorder=6)
    ax.text(131.9, 33.7, "4-ch active", ha="right", va="center", fontsize=5.0, fontweight="bold", color=C_BLUE, zorder=6)
    rbox(ax, 120.6, 24.4, 11.4, 2.1, fc=C_WHITE, ec=C_AMBER_B, lw=0.65, r=0.35, z=5)
    ax.text(126.3, 25.45, r"Input: evidence $\mathbf{c}$", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_SUB, zorder=6)

    # Scalar gate g
    ax.add_patch(Circle((136.4, 29.8), 1.80, facecolor=C_LAV_L, edgecolor=C_LAV, lw=1.25, zorder=6))
    ax.text(136.4, 29.75, r"$\mathbf{g}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_LAV, zorder=7)
    arrow(ax, 133.0, 29.8, 134.4, 29.8, col=C_AMBER, lw=1.35, ms=8.0, z=6)

    # Multiply node (x)
    ax.add_patch(Circle((136.4, 20.2), 1.65, facecolor=C_WHITE, edgecolor=C_INK, lw=1.15, zorder=6))
    ax.text(136.4, 20.15, "×", ha="center", va="center", fontsize=11.0, fontweight="bold", color=C_INK, zorder=7)
    arrow(ax, 136.4, 27.8, 136.4, 22.0, col=C_LAV, lw=1.4, ms=8.0, z=6)
    arrow(ax, 118.6, 20.2, 134.5, 20.2, col=C_TEAL, lw=1.65, ms=8.5, z=6)
    ax.text(126.3, 21.6, r"$\mathbf{\Delta h}_{\perp}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL, zorder=7)

    # Residual Add (+) on frozen skip rail
    ax.add_patch(Circle((136.4, 38.2), 1.75, facecolor=C_WHITE, edgecolor=C_INK, lw=1.25, zorder=7))
    ax.text(136.4, 38.18, "+", ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_INK, zorder=8)
    arrow(ax, 138.0, 20.4, 138.0, 36.6, col=C_TEAL, lw=1.65, ms=8.5, rad=0.22, z=6)

    # Output Adapted Embedding z -> Task Head -> Conceptual Biological Readouts
    arrow(ax, 138.3, 38.2, 141.6, 38.2, col=C_INK, lw=1.65, ms=8.5, z=6)
    draw_vec_bars(ax, 142.2, 36.9, n=6, w=0.86, h=2.5, gap=0.13,
                  cols=[C_BLUE_M, C_BLUE, C_TEAL, C_BLUE_M, C_LAV_M, C_SAGE_M], z=6)
    ax.text(145.2, 41.2, r"$\mathbf{z}$  (Adapted)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_INK, zorder=7)

    arrow(ax, 145.2, 36.4, 145.2, 32.8, col=C_SUB, lw=1.3, ms=8.0, z=6)
    rbox(ax, 141.0, 28.0, 9.6, 4.4, fc="#EEF2FF", ec="#6366F1", lw=0.95, r=0.62, z=4)
    ax.text(145.8, 30.2, "Task Head", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_INK, zorder=6)
    arrow(ax, 145.8, 27.8, 145.8, 24.4, col=C_SUB, lw=1.25, ms=7.5, z=6)

    # Biological Readout Card (conceptual downstream families — ZERO score spoilers!)
    rbox(ax, 141.0, 15.2, 11.4, 9.0, fc="#F8FAFC", ec="#94A3B8", lw=0.82, r=0.65, z=4)
    ax.text(146.7, 22.9, r"Readout $\mathbf{\hat{y}}$", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_INK, zorder=6)
    for bi, (rlbl, rcol) in enumerate([("GO Function", C_BLUE), ("Physical PPI", C_TEAL), ("Pathway", C_SAGE), ("Variant/Trait", C_CORAL)]):
        ry = 20.8 - bi * 1.65
        ax.add_patch(Circle((142.1, ry), 0.36, facecolor=rcol, edgecolor="none", zorder=6))
        ax.text(142.9, ry, rlbl, ha="left", va="center", fontsize=5.6, fontweight="bold", color=C_SUB, zorder=6)

    # ---- BOTTOM HERO FORMULA BOX + 3 ARCHITECTURAL GUARANTEE CHIPS ----
    rbox(ax, 102.0, 4.0, 37.8, 9.6, fc=C_AMBER_L, ec=C_AMBER_B, lw=1.25, r=0.9, z=4)
    ax.text(120.9, 10.65,
            r"$\mathbf{z} \;=\; \mathbf{h}_{\mathbf{seq}} \;+\; \mathbf{g}(\mathbf{c}) \cdot \mathbf{\Pi}_{\perp}\!\left(\mathbf{r}_{\mathbf{graph}}\right)$",
            ha="center", va="center", fontsize=11.4, fontweight="bold", color="#0F172A", zorder=6)
    ax.text(120.9, 6.55,
            r"$\mathbf{\Pi}_{\perp}(\mathbf{r}) = \mathbf{r} - \mathbf{U}_{\mathbf{k}} \mathbf{U}_{\mathbf{k}}^{\top} \mathbf{r}, \quad \mathbf{g}(\mathbf{c}) = \boldsymbol{\sigma}\!\left(\mathbf{MLP}(\mathbf{c})\right) \in [\mathbf{0}, \mathbf{1}]$",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1E293B", zorder=6)

    # 3 Architectural Guarantee Chips with crisp vector checkmarks (zero missing glyphs!)
    rbox(ax, 140.8, 4.0, 11.6, 9.6, fc="#F0FDF4", ec="#86EFAC", lw=0.9, r=0.8, z=4)
    ax.text(146.6, 12.2, "Plug-In Properties", ha="center", va="center", fontsize=6.1, fontweight="bold", color="#166534", zorder=6)
    for gi_p, ptxt in enumerate([r"Exact $\mathbf{U}_{\mathbf{k}}$ lock", "Cold-start safe", "Hot-swap update"]):
        py_p = 9.8 - gi_p * 2.25
        ckx = 141.9
        ax.add_patch(Circle((ckx, py_p), 0.48, facecolor=C_SAGE, alpha=0.22, edgecolor=C_SAGE, lw=0.65, zorder=5.5))
        ax.plot([ckx - 0.22, ckx - 0.03, ckx + 0.25], [py_p - 0.02, py_p - 0.20, py_p + 0.20], color=C_SAGE, lw=1.1, solid_capstyle="round", zorder=6)
        ax.text(142.85, py_p, ptxt, ha="left", va="center", fontsize=5.7, fontweight="bold", color=C_INK, zorder=6)

    for ext in ("pdf", "png"):
        out = FIG / f"fig1_architecture_overview.{ext}"
        fig.savefig(out, dpi=320, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved high-density bio-rich Fig. 1 -> {FIG}/fig1_architecture_overview.{{pdf,png}}", flush=True)


if __name__ == "__main__":
    make_fig1()
