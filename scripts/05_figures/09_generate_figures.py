#!/usr/bin/env python3
"""
09_generate_figures.py — HieraPTM / Nature-grade strictly aligned, high-density
publication figures (Fig. 2 through Fig. 6):
  - Strict master GridSpec column/row alignment + aligned figure-rail panel letters (A-F)
  - High-impact HieraPTM visual motifs:
      * Fig. 2 (6 panels A-F): Cross-paradigm anisotropy violins + 7x4 cosine heatmap w/ marginal Δ
        + Raw-cosine trap KDE + PC 1-64 orthogonal partitioning + 7-pLM paired geometry trajectories
        + Residual norm-ratio scale-matching violins
      * Fig. 3 (5 panels A-E): 7x6 relative-gain heatmap w/ marginal mean sidebar + ProtBERT vs KeAP
        comparison + 4-paradigm radar row w/ shared legend + Cold vs Obs arrow-lift + Bubble dot-matrix
      * Fig. 4 (6 panels A-F): Pareto frontier w/ optimal zone + 2026 Hot-Swap (both & 1-unseen)
        + Forgetting vs compute (no GPU model name) + HGT/RGAT GNN bars + Resource log-tile matrix
        + 5x5 2026 Hot-Swap PPI Rank-Transition Matrix
      * Fig. 5 (6 panels A-F): ClinVar 2026 forest plot + BioPlex 3.0 AP-MS transfer + 4-backbone LORO
        heatmap + Sequence->3D->KG complementarity + ClinVar 2026 Alluvial/Sankey decision transition flow
        + Multi-assay BioPlex/HuRI gain summary
      * Fig. 6 (6 panels A-F): 4x6 Stage x Pathway UMAP Evolution Matrix (HieraPTM Fig. 4 style!)
        + Reactome quintile rescue vs harm + Gate calibration violins + Real vs Shuffled gate &
        channel composition + Named paralog separation + Named BioPlex/HuRI novel PPI rank rescues
  - Zero 'V2', zero 'M5'/'B0' internal codes, zero 'Single 4090D', genuine macOS Arial typography.
"""

from __future__ import annotations
import os

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
from scipy.stats import gaussian_kde


def silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Exact Euclidean silhouette score in pure NumPy (zero sklearn memory overhead)."""
    X = np.asarray(X, dtype=np.float32)
    labels = np.asarray(labels)
    D = np.sqrt(np.maximum(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1), 0.0))
    out = np.zeros(len(X), dtype=np.float32)
    uniq = np.unique(labels)
    for u in uniq:
        m = labels == u
        n_u = int(m.sum())
        a = D[np.ix_(m, m)].sum(axis=1) / max(n_u - 1, 1)
        b = np.full(n_u, np.inf, dtype=np.float32)
        for v in uniq:
            if v == u:
                continue
            mv = labels == v
            b = np.minimum(b, D[np.ix_(m, mv)].mean(axis=1))
        out[m] = (b - a) / np.maximum(np.maximum(a, b), 1e-8)
    return out

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
RES = ROOT / "results"
FIG = ROOT / "figures"
FONTS = ROOT / "fonts"
FIG.mkdir(parents=True, exist_ok=True)

for _ttf in sorted(FONTS.glob("Arial*.ttf")):
    fm.fontManager.addfont(str(_ttf))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.cal": "Arial",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.72,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.9,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

# Cohesive HieraPTM / Nature editorial palette
C_OURS   = "#35699A"
C_OURS_L = "#7DA8CF"
C_CORAL  = "#D26552"
C_CORAL_L = "#EBA79A"
C_SAGE   = "#559476"
C_SAGE_L = "#9CC7B1"
C_LAV    = "#8571B0"
C_LAV_L  = "#BFAFD9"
C_AMBER  = "#D6983E"
C_TEAL   = "#3E9197"
C_PINK   = "#C26D8A"
C_GRAY   = "#8E9AA7"
C_LGRAY  = "#E2E8F0"
C_DARK   = "#1E293B"


def load_json(name: str) -> Dict:
    return json.loads((RES / name).read_text())


def load_backbone_merged(bb: str) -> Dict:
    if bb in ("protbert", "keap", "esm2_650m"):
        return load_json(f"mvp_{bb}_v4.json")["methods"]
    base = load_json(f"mvp_{bb}_v3.json")["methods"]
    eo_path = RES / f"mvp_{bb}_exactorth.json"
    if eo_path.exists():
        eo = load_json(eo_path.name)["methods"]
        if "M5_GraphResidualV2" in eo:
            base["M5_GraphResidualV2"] = eo["M5_GraphResidualV2"]
    return base


def load_wi_best() -> Dict:
    p3 = RES / "weight_injection_esm2_150m_3seed.json"
    if p3.exists():
        d3 = json.loads(p3.read_text()).get("methods", {})
        if all(k in d3 for k in ("B0_Frozen", "M1_KG_FullFT", "M2_KG_LoRA", "M3_GraphPrefix", "M5_GraphResidualV2")):
            return d3
    return load_json("weight_injection_esm2_150m_s1.json")["methods"]


def ms(vals: List[float]) -> Tuple[float, float]:
    a = np.asarray(vals, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.7, colors=C_DARK)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.48, alpha=0.38, color="#94A3B8")
        ax.set_axisbelow(True)


def stamp_aligned_letters(fig, row_col_axes: List[Tuple[str, object, int, int]], col_pad=0.045, row_pad: float = 0.016):
    """Align panel letters onto exact shared column X-rails and row Y-rails (HieraPTM alignment)."""
    fig.canvas.draw()
    col_x = {}
    row_y = {}
    for _, ax, r, c in row_col_axes:
        bb = ax.get_position()
        col_x[c] = min(col_x.get(c, 1.0), bb.x0)
        row_y[r] = max(row_y.get(r, 0.0), bb.y1)
    for letter, ax, r, c in row_col_axes:
        cp = col_pad.get(c, 0.045) if isinstance(col_pad, dict) else col_pad
        x_fig = max(0.006, col_x[c] - cp)
        y_fig = min(0.992, row_y[r] + row_pad)
        fig.text(x_fig, y_fig, letter, fontsize=12.5, fontweight="bold", color=C_DARK, ha="left", va="bottom")


def draw_sankey_flow(ax, n_w_resc, n_w_imp, n_w_wors, n_c_str, n_c_weak, n_c_harm,
                     title="Prediction-State Transitions", left_lbl="Before\n(Frozen)", right_lbl="After\n(ProtGraft)"):
    """Draw a HieraPTM Fig. 5H-style smooth cubic-Bezier Alluvial/Sankey decision transition diagram."""
    ax.set_xlim(-0.36, 1.62)
    ax.set_ylim(-0.05, 1.24)
    ax.axis("off")

    tot = max(n_w_resc + n_w_imp + n_w_wors + n_c_str + n_c_weak + n_c_harm, 1)
    f_wr = n_w_resc / tot
    f_wi = n_w_imp / tot
    f_ww = n_w_wors / tot
    f_cs = n_c_str / tot
    f_cw = n_c_weak / tot
    f_ch = n_c_harm / tot

    f_wrong = f_wr + f_wi + f_ww
    f_corr = f_cs + f_cw + f_ch

    # Left bars: Correct (bottom 0..f_corr), Wrong (top f_corr+gap..1+gap)
    gap = 0.04
    w_bar = 0.075
    xL, xR = 0.04, 0.90

    # Left blocks
    y_c0, y_c1 = 0.0, f_corr
    y_w0, y_w1 = f_corr + gap, 1.0 + gap
    ax.add_patch(Rectangle((xL, y_c0), w_bar, f_corr, facecolor=C_SAGE, edgecolor=C_DARK, lw=0.6, zorder=4))
    ax.add_patch(Rectangle((xL, y_w0), w_bar, f_wrong, facecolor="#C9B4D4", edgecolor=C_DARK, lw=0.6, zorder=4))
    ax.text(xL - 0.03, (y_c0 + y_c1) / 2, f"Correct\n{100*f_corr:.1f}%", ha="right", va="center", fontsize=6.9, fontweight="bold", color=C_SAGE)
    ax.text(xL - 0.03, (y_w0 + y_w1) / 2, f"Wrong\n{100*f_wrong:.1f}%", ha="right", va="center", fontsize=6.9, fontweight="bold", color=C_LAV)

    # Right 6 sub-blocks from top to bottom matching HieraPTM Fig. 5H order!
    specs = [
        ("Rescued",             f_wr, C_OURS,    "wrong", True),
        ("Wrong improved",      f_wi, C_OURS_L,  "wrong", False),
        ("Wrong worsened",      f_ww, "#B5C0CC", "wrong", False),
        ("Correct strengthened",f_cs, C_SAGE,    "corr",  True),
        ("Correct weakened",    f_cw, "#C6B2D6", "corr",  False),
        ("Harmed",              f_ch, C_CORAL,   "corr",  True),
    ]
    # Enforce tiny min visual height for thin slices (Harmed/Rescued) while keeping proportions truthful
    vis_h = [max(s[1], 0.022) for s in specs]
    scale_r = (1.0 + gap - 5 * 0.016) / sum(vis_h)
    vis_h = [v * scale_r for v in vis_h]

    # Track left source cursors (top-down inside wrong and top-down inside correct)
    cur_w = y_w1
    cur_c = y_c1
    cur_r = 1.0 + gap
    for (slbl, frac, col, src, bold_f), vh in zip(specs, vis_h):
        r_top = cur_r
        r_bot = cur_r - vh
        cur_r = r_bot - 0.016

        if src == "wrong":
            l_top = cur_w
            l_bot = cur_w - frac
            cur_w = l_bot
        else:
            l_top = cur_c
            l_bot = cur_c - frac
            cur_c = l_bot

        # Smooth cubic Bezier alluvial ribbon
        x0, x1 = xL + w_bar, xR
        xm1, xm2 = x0 + 0.42 * (x1 - x0), x0 + 0.58 * (x1 - x0)
        verts = [
            (x0, l_top), (xm1, l_top), (xm2, r_top), (x1, r_top),
            (x1, r_bot), (xm2, r_bot), (xm1, l_bot), (x0, l_bot), (x0, l_top),
        ]
        codes = [
            MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
        ]
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=col, edgecolor="none", alpha=0.58, zorder=2))
        ax.add_patch(Rectangle((xR, r_bot), w_bar, vh, facecolor=col, edgecolor=C_DARK, lw=0.55, zorder=4))
        ax.text(xR + w_bar + 0.03, (r_top + r_bot) / 2, f"{slbl} ({100*frac:.1f}%)",
                ha="left", va="center", fontsize=6.4, fontweight="bold" if bold_f else "normal",
                color=C_OURS if slbl == "Rescued" else (C_CORAL if slbl == "Harmed" else C_DARK))

    ax.text(xL + w_bar / 2, 1.07, left_lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)
    ax.text(xR + w_bar / 2, 1.07, right_lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)
    ax.set_title(title, pad=8)


def save_fig(fig, stem: str, pdf_dpi: int = 300):
    import gc
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    gc.collect()
    fig.savefig(FIG / f"{stem}.pdf", dpi=pdf_dpi, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    gc.collect()
    print(f"Saved {FIG / stem}.{{pdf,png}}", flush=True)


# ==============================================================================
# FIGURE 2 (6 Aligned Panels A-F): Geometry Atlas + Cosine Heatmap + Orthogonality
# ==============================================================================
def make_fig2(npz: Dict, cases: Dict) -> None:
    fig = plt.figure(figsize=(14.4, 12.2))
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.07, right=0.96, top=0.95, bottom=0.05,
                           hspace=0.38, wspace=0.28, height_ratios=[1.05, 1.0, 0.95])

    bbs_ord = ["saprot_650m", "saprot_35m", "protbert", "keap", "esm2_650m", "esm2_150m", "progen2_small"]
    bb_lbls = ["SaProt\n650M", "SaProt\n35M", "ProtBERT\n420M", "KeAP\n420M", "ESM-2\n650M", "ESM-2\n150M", "ProGen2\nsmall"]
    bb_short = ["SaProt 650M", "SaProt 35M", "ProtBERT", "KeAP", "ESM-2 650M", "ESM-2 150M", "ProGen2"]
    bcs = cases["backbone_cosine_summary"]

    # --- A: Cross-Paradigm Anisotropy & 58x Norm Span Split Violins ---
    axA = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(bbs_ord))
    raw_d = [npz[f"bb_{b}_rand_raw"] for b in bbs_ord]
    cen_d = [npz[f"bb_{b}_rand_cen"] for b in bbs_ord]
    vp1 = axA.violinplot(raw_d, positions=xs - 0.17, widths=0.34, showmeans=False, showmedians=True, showextrema=False)
    vp2 = axA.violinplot(cen_d, positions=xs + 0.17, widths=0.34, showmeans=False, showmedians=True, showextrema=False)
    for b in vp1["bodies"]:
        b.set_facecolor(C_CORAL); b.set_alpha(0.68); b.set_edgecolor(C_CORAL); b.set_linewidth(0.5)
    for b in vp2["bodies"]:
        b.set_facecolor(C_OURS_L); b.set_alpha(0.75); b.set_edgecolor(C_OURS); b.set_linewidth(0.5)
    vp1["cmedians"].set_color(C_DARK); vp1["cmedians"].set_linewidth(1.1)
    vp2["cmedians"].set_color(C_DARK); vp2["cmedians"].set_linewidth(1.1)
    for i, b in enumerate(bbs_ord):
        nm = bcs[b]["norm_mean"]
        axA.text(i, 1.04, f"‖h‖={nm:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_DARK)
    axA.axhline(0.0, color=C_GRAY, ls=":", lw=0.8)
    axA.set_xticks(xs); axA.set_xticklabels(bb_lbls, fontsize=7.0)
    axA.set_ylim(-0.42, 1.15)
    axA.set_ylabel("Random-Pair Cosine Similarity")
    axA.set_title("Cross-Paradigm Anisotropy & 58× Norm Span", pad=8)
    axA.plot([], [], color=C_CORAL, lw=5, alpha=0.68, label="Raw cosine (anisotropic cone)")
    axA.plot([], [], color=C_OURS_L, lw=5, alpha=0.75, label="Centered cosine (mean ≈ 0)")
    axA.legend(loc="lower left", fontsize=6.8)
    clean_ax(axA)

    # --- B: 7-Backbone x 4-Pair-Type Cosine Heatmap + Right Marginal Contrast Sidebar (HieraPTM Fig. 5D!) ---
    gsB = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, 1], width_ratios=[4.2, 0.9, 0.25], wspace=0.08)
    axB = fig.add_subplot(gsB[0])
    axB_bar = fig.add_subplot(gsB[1])
    axB_cb = fig.add_subplot(gsB[2])
    pair_cols = [("rand_cen_med", "Random"), ("ppi_cen_med", "BioGRID\nPPI"), ("copw_cen_med", "Reactome\nCo-PW"), ("paralog_cen_med", "Cluster30\nParalogs")]
    mat_b = np.array([[bcs[b][ck] for ck, _ in pair_cols] for b in bbs_ord])
    imB = axB.imshow(mat_b, cmap="RdYlBu_r", vmin=-0.05, vmax=0.95, aspect="auto")
    for i in range(len(bbs_ord)):
        for j in range(len(pair_cols)):
            v = mat_b[i, j]
            axB.text(j, i, f"{v:+.2f}" if j == 0 else f"{v:.2f}", ha="center", va="center",
                     fontsize=6.9, fontweight="bold" if v > 0.35 else "normal",
                     color="white" if (v > 0.78 or v < -0.02) else C_DARK)
    axB.set_xticks(np.arange(len(pair_cols))); axB.set_xticklabels([c[1] for c in pair_cols], fontsize=7.0)
    axB.set_yticks(np.arange(len(bbs_ord))); axB.set_yticklabels(bb_short, fontsize=7.2)
    axB.set_title("Biological Pair Centered Cosine Across 7 pLMs", pad=8)

    # Marginal right sidebar: Paralog - PPI gap (shows why paralogs dominate raw pLM geometry!)
    gap_p = mat_b[:, 3] - mat_b[:, 1]
    imGap = axB_bar.imshow(gap_p[:, None], cmap="Purples", vmin=0.3, vmax=0.85, aspect="auto")
    for i, gv in enumerate(gap_p):
        axB_bar.text(0, i, f"+{gv:.2f}", ha="center", va="center", fontsize=6.7, fontweight="bold", color="white" if gv > 0.6 else C_DARK)
    axB_bar.set_xticks([0]); axB_bar.set_xticklabels(["Paralog\n− PPI"], fontsize=6.7)
    axB_bar.set_yticks([])
    cb = fig.colorbar(imB, cax=axB_cb)
    cb.set_label("Centered Cosine", fontsize=7.0)

    # --- C: Representation Fidelity — Raw Cosine Trap vs Centered Self-Cosine ---
    axC = fig.add_subplot(gs[1, 0])
    xs_k = np.linspace(-0.25, 1.02, 350)
    self_specs = [
        ("M5_GraphResidualV2", "cen", "ProtGraft (Centered, med=%.3f)", C_OURS, "-", 2.1),
        ("M5_NoOrth", "cen", "No-Orth Ablation (Centered, med=%.3f)", C_SAGE, "--", 1.5),
        ("A1_LayerNorm", "raw", "LayerNorm (Raw cos, med=%.3f)", C_AMBER, ":", 1.6),
        ("A1_LayerNorm", "cen", "LayerNorm (Centered, med=%.3f)", C_AMBER, "-", 1.8),
        ("M4_Concat", "cen", "Naive Concat (Centered, med=%.3f)", C_CORAL, "-", 1.8),
    ]
    for mk, kind, fmt, col, ls, lw in self_specs:
        arr = npz[f"m_{mk}_self_{kind}"]
        med = float(np.median(arr))
        if np.std(arr) < 1e-4:
            axC.axvline(med, color=col, ls=ls, lw=lw, label=fmt % med)
        else:
            kde = gaussian_kde(arr[::2], bw_method=0.18)
            ys = kde(xs_k); ys = ys / max(ys.max(), 1e-6)
            axC.plot(xs_k, ys, color=col, ls=ls, lw=lw, label=fmt % med)
            axC.fill_between(xs_k, 0, ys, color=col, alpha=0.11)
    axC.set_xlabel("Self-Cosine Similarity vs. Frozen ESM-2 (N = 20,659)")
    axC.set_ylabel("Normalized Density")
    axC.set_xlim(-0.22, 1.04); axC.set_ylim(0, 1.48)
    axC.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axC.set_title("Representation Fidelity: Raw Cosine Trap vs. Centered Geometry", pad=8)
    axC.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, fontsize=6.1,
               columnspacing=0.85, handlelength=1.55, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CBD5E1")
    clean_ax(axC)

    # --- D: Algebraic Orthogonal Partitioning Across PCs 1-64 ---
    axD = fig.add_subplot(gs[1, 1])
    pcs = np.arange(1, 65)
    for mk, ml, col, ls, lw in [
        ("M5_GraphResidualV2", "ProtGraft (Exact Orth PC 1–32)", C_OURS, "-", 2.1),
        ("M5_NoOrth", "No-Orth Ablation (Soft)", C_SAGE, "--", 1.5),
        ("A1_LayerNorm", "LayerNorm Only", C_AMBER, "-.", 1.5),
        ("M4_Concat", "Naive Concat", C_CORAL, "-", 1.6),
    ]:
        axD.plot(pcs, np.abs(npz[f"m_{mk}_pc64_corr"]), color=col, ls=ls, lw=lw, label=ml)
    axD.axvline(32.5, color=C_DARK, ls="--", lw=1.0, alpha=0.8)
    axD.axvspan(1, 32.5, color="#EBF3FC", alpha=0.48, zorder=0)
    axD.text(16.5, 0.72, "Protected Top-32 PCs\n(CKA = 1.000 Exact)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_OURS,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_OURS_L, alpha=0.90, lw=0.6))
    axD.text(48.5, 0.56, "Relational Subspace\n(PCs 33–640)", ha="center", va="center", fontsize=7.0, color="#4A5568",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E0", alpha=0.85, lw=0.6))
    axD2 = axD.twinx()
    e_m5 = npz["m_M5_GraphResidualV2_pc64_delta_energy"] * 100.0
    axD2.bar(pcs, e_m5, width=0.7, color=C_LAV, alpha=0.35)
    axD2.set_ylabel("Residual Δ Energy / PC (%)", color=C_LAV, fontsize=7.8)
    axD2.tick_params(axis="y", colors=C_LAV)
    axD2.spines["top"].set_visible(False)
    axD2.set_ylim(0, max(float(e_m5.max()) * 2.4, 2.0))
    axD.set_xlabel("Principal Component Index (Frozen ESM-2 Basis)")
    axD.set_ylabel("|Pearson r| with Frozen PC Projection")
    axD.set_xlim(0.5, 64.5); axD.set_ylim(0.0, 1.07)
    axD.set_title("Algebraic Orthogonal Partitioning Across PCs 1–64", pad=8)
    axD.legend(loc="center left", bbox_to_anchor=(0.01, 0.44), fontsize=6.7)
    clean_ax(axD)

    # --- E (NEW!): Biological Pair Separation Under Adaptation (ESM-2 150M) ---
    axE = fig.add_subplot(gs[2, 0])
    pair_types = [("rand", "Random\nPairs"), ("ppi", "BioGRID\nPPI"), ("bp", "BioPlex\nAP-MS"), ("copw", "Reactome\nCo-PW"), ("paralog", "Cluster30\nParalogs")]
    methods_e = [("B0_Frozen", "Frozen ESM-2", C_GRAY), ("A1_LayerNorm", "LayerNorm", C_AMBER), ("M4_Concat", "Naive Concat", C_CORAL), ("M5_GraphResidualV2", "ProtGraft", C_OURS)]
    xp = np.arange(len(pair_types)); w = 0.19
    for mi, (mk, ml, mc) in enumerate(methods_e):
        meds, q25, q75 = [], [], []
        for pk, _ in pair_types:
            arr = npz[f"m_{mk}_{pk}_cen"]
            meds.append(float(np.median(arr))); q25.append(float(np.percentile(arr, 25))); q75.append(float(np.percentile(arr, 75)))
        offs = xp + (mi - 1.5) * w
        axE.bar(offs, meds, width=w * 0.9, color=mc, alpha=0.88, edgecolor="white", lw=0.4, label=ml)
        axE.errorbar(offs, meds, yerr=[np.array(meds) - np.array(q25), np.array(q75) - np.array(meds)],
                     fmt="none", ecolor=C_DARK, elinewidth=0.65, capsize=1.5, alpha=0.72)
    axE.axhline(0.0, color=C_GRAY, ls=":", lw=0.8)
    axE.set_xticks(xp); axE.set_xticklabels([p[1] for p in pair_types], fontsize=7.2)
    axE.set_ylabel("Pairwise Centered Cosine (Med ± IQR)")
    axE.set_ylim(-0.28, 1.05)
    axE.set_title("Selective Relational Remodeling Without Collapsing Paralogs", pad=8)
    axE.legend(loc="upper left", ncol=2, fontsize=6.7)
    clean_ax(axE)

    # --- F (NEW! HieraPTM Fig. 5A Arrow-Trajectory Style): 7-pLM Geometry Preservation (No-Orth -> Exact Orth) ---
    axF = fig.add_subplot(gs[2, 1])
    bb_cols = [C_SAGE, C_TEAL, C_AMBER, C_CORAL, "#1E4E79", C_OURS, C_LAV]
    for bi, (bk, bl, bc) in enumerate(zip(bbs_ord, bb_short, bb_cols)):
        d = load_backbone_merged(bk)
        r_no = d["M5_NoOrth"]; r_gr = d["M5_GraphResidualV2"]
        x0 = ms([r["geom_base"]["cka_top32_pcs"] for r in r_no])[0]
        y0 = ms([r["go_mf_obs"]["macro_auprc"] for r in r_no])[0]
        x1 = ms([r["geom_base"]["cka_top32_pcs"] for r in r_gr])[0]
        y1 = ms([r["go_mf_obs"]["macro_auprc"] for r in r_gr])[0]
        axF.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="-|>", color=bc, lw=1.6, alpha=0.85), zorder=4)
        axF.scatter([x0], [y0], s=42, facecolor="white", edgecolor=bc, lw=1.3, zorder=5)
        axF.scatter([x1], [y1], s=58, facecolor=bc, edgecolor=C_DARK, lw=0.6, zorder=6)
        lbl_off = {
            "ESM-2 650M": (0.000, +0.0045, "center"),
            "SaProt 35M": (0.000, +0.0048, "center"),
            "ProtBERT":   (-0.004, -0.0012, "right"),
            "KeAP":       (-0.004, -0.0058, "right"),
        }
        dx_f, dy_f, ha_f = lbl_off.get(bl, (-0.005, 0.0, "right"))
        axF.text(x0 + dx_f, y0 + dy_f, bl, ha=ha_f, va="center", fontsize=6.7, fontweight="bold", color=bc)
    axF.axvline(1.0, color=C_OURS, ls="--", lw=0.9, alpha=0.6)
    axF.scatter([], [], s=42, facecolor="white", edgecolor=C_DARK, lw=1.2, label="Soft No-Orth Ablation")
    axF.scatter([], [], s=55, facecolor=C_OURS, edgecolor=C_DARK, lw=0.6, label="Exact Orthogonal ProtGraft")
    axF.set_xlim(0.845, 1.015); axF.set_ylim(0.185, 0.255)
    axF.set_xlabel("Subspace Fidelity (Top-32 PC Linear CKA)")
    axF.set_ylabel("GO-MF Macro-AUPRC (<30% Split)")
    axF.set_title("Exact Projection Locks CKA = 1.000 Across All 7 Backbones", pad=8)
    axF.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axF, grid_axis="both")

    fig.align_ylabels([axA, axC, axE])
    fig.align_ylabels([axB, axD, axF])
    stamp_aligned_letters(fig, [("A", axA, 0, 0), ("B", axB, 0, 1), ("C", axC, 1, 0), ("D", axD, 1, 1), ("E", axE, 2, 0), ("F", axF, 2, 1)], col_pad=0.048, row_pad=0.015)
    save_fig(fig, "fig2_cosine_geometry_atlas")


# ==============================================================================
# FIGURE 3 (5 Aligned Panels A-E): Axis 1 — 7-Backbone Generalization & KeAP
# ==============================================================================
def make_fig3(cv_bp: Dict) -> None:
    fig = plt.figure(figsize=(14.6, 12.6))
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.11, right=0.96, top=0.95, bottom=0.05,
                           hspace=0.42, wspace=0.28, height_ratios=[1.12, 0.92, 0.96])

    bbs = ["esm2_150m", "esm2_650m", "progen2_small", "saprot_35m", "saprot_650m", "protbert", "keap"]
    bb_names = ["ESM-2 150M (MLM)", "ESM-2 650M (MLM)", "ProGen2-small (AR)", "SaProt 35M (3D)", "SaProt 650M (3D)", "ProtBERT (No KG)", "KeAP (KG-Pretrain)"]
    bb_short = ["ESM-2 150M", "ESM-2 650M", "ProGen2", "SaProt 35M", "SaProt 650M", "ProtBERT", "KeAP"]
    loaded = {b: load_backbone_merged(b) for b in bbs}

    # --- A: 7x6 Relative Gain Heatmap + Marginal Mean-Gain Sidebar (HieraPTM Fig. 5D!) ---
    gsA = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, 0], width_ratios=[5.8, 0.9, 0.25], wspace=0.07)
    axA = fig.add_subplot(gsA[0])
    axA_m = fig.add_subplot(gsA[1])
    axA_cb = fig.add_subplot(gsA[2])
    task_specs = [
        ("GO-MF\n(obs)", lambda r: r["go_mf_obs"]["macro_auprc"]),
        ("GO-MF\n(cold)", lambda r: r["go_mf_cold"]["macro_auprc"]),
        ("BioGRID\nPPI", lambda r: r["ppi"]["biogrid_both_seen"]["mrr"]),
        ("HuRI\n(Y2H)", lambda r: r["ppi"]["huri_novel"]["mrr"]),
        ("OpenTargets\n(0-Dis)", lambda r: r["ot_cluster30_obs"]["macro_auprc"]),
        ("Reactome\n(Subtree)", lambda r: r["reactome_19_obs"]["macro_auprc"]),
    ]
    mat_pct = np.zeros((len(bbs), len(task_specs)))
    mat_abs = np.zeros((len(bbs), len(task_specs)))
    mat_txt = []
    for i, b in enumerate(bbs):
        row_t = []
        for j, (_, fn) in enumerate(task_specs):
            b0_m, _ = ms([fn(r) for r in loaded[b]["B0_Frozen"]])
            m5_m, _ = ms([fn(r) for r in loaded[b]["M5_GraphResidualV2"]])
            pct = (m5_m - b0_m) / max(b0_m, 1e-6) * 100.0
            mat_pct[i, j] = pct; mat_abs[i, j] = m5_m
            row_t.append(f"{pct:+.0f}%\n({m5_m:.3f})")
        mat_txt.append(row_t)
    im = axA.imshow(mat_pct, cmap="RdBu_r", vmin=-15, vmax=45, aspect="auto")
    for i in range(len(bbs)):
        for j in range(len(task_specs)):
            val = mat_pct[i, j]
            tc = "white" if val > 28 or val < -10 else C_DARK
            axA.text(j, i, mat_txt[i][j], ha="center", va="center", fontsize=6.4, fontweight="bold" if val >= 10 else "normal", color=tc)
    axA.set_xticks(np.arange(len(task_specs))); axA.set_xticklabels([t[0] for t in task_specs], fontsize=6.9)
    axA.set_yticks(np.arange(len(bbs))); axA.set_yticklabels([f"{nm} [1.00]" for nm in bb_names], fontsize=7.0)
    axA.set_title("Universal Relative Gain (ProtGraft vs. Frozen) Across 7 pLMs", pad=8)
    mean_gain = mat_pct[:, [0, 2, 4, 5]].mean(axis=1)
    axA_m.imshow(mean_gain[:, None], cmap="YlGnBu", vmin=10, vmax=38, aspect="auto")
    for i, mg in enumerate(mean_gain):
        axA_m.text(0, i, f"+{mg:.0f}%", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white" if mg > 24 else C_DARK)
    axA_m.set_xticks([0]); axA_m.set_xticklabels(["Mean\nΔ%"], fontsize=6.8); axA_m.set_yticks([])
    cb = fig.colorbar(im, cax=axA_cb); cb.set_label("Gain (%)", fontsize=7.0)

    # --- B: ProtBERT vs KeAP + Post-Hoc ProtGraft ---
    axB = fig.add_subplot(gs[0, 1])
    comp_tasks = [
        ("GO-MF", lambda r: r["go_mf_obs"]["macro_auprc"]),
        ("PPI\nboth", lambda r: r["ppi"]["biogrid_both_seen"]["mrr"]),
        ("HuRI", lambda r: r["ppi"]["huri_novel"]["mrr"]),
        ("OT\n(0-Dis)", lambda r: r["ot_cluster30_obs"]["macro_auprc"]),
        ("Reactome", lambda r: r["reactome_19_obs"]["macro_auprc"]),
    ]
    x_c = np.arange(len(comp_tasks)); w = 0.19
    series_b = [
        ("ProtBERT (No KG)", loaded["protbert"]["B0_Frozen"], C_GRAY),
        ("KeAP (KG-Pretrain)", loaded["keap"]["B0_Frozen"], C_AMBER),
        ("ProtBERT + ProtGraft", loaded["protbert"]["M5_GraphResidualV2"], C_OURS),
        ("KeAP + ProtGraft", loaded["keap"]["M5_GraphResidualV2"], C_SAGE),
    ]
    base_vals = [ms([fn(r) for r in loaded["protbert"]["B0_Frozen"]])[0] for _, fn in comp_tasks]
    for si, (sl, sruns, scol) in enumerate(series_b):
        rel_m = [ms([fn(r) for r in sruns])[0] / base_vals[ti] for ti, (_, fn) in enumerate(comp_tasks)]
        rel_s = [ms([fn(r) for r in sruns])[1] / base_vals[ti] for ti, (_, fn) in enumerate(comp_tasks)]
        offs = x_c + (si - 1.5) * w
        axB.bar(offs, rel_m, width=w * 0.88, color=scol, alpha=0.90, edgecolor="white", lw=0.4, label=sl)
        axB.errorbar(offs, rel_m, yerr=rel_s, fmt="none", ecolor=C_DARK, elinewidth=0.7, capsize=1.5)
    axB.axhline(1.0, color=C_DARK, ls="--", lw=0.8, alpha=0.6)
    axB.set_xticks(x_c); axB.set_xticklabels([t[0] for t in comp_tasks], fontsize=7.5)
    axB.set_ylabel("Score Relative to Frozen ProtBERT (1.0×)")
    axB.set_ylim(0.76, 1.48)
    axB.set_title("KG-Enhanced Pretraining (KeAP) vs. Post-Hoc ProtGraft", pad=8)
    axB.legend(loc="upper left", ncol=2, fontsize=6.7, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axB)

    # --- C (Row 2 Full Width): 4-Paradigm Radar Row (HieraPTM Fig. 3 style!) ---
    radar_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1, :], wspace=0.48)
    radar_bbs = [
        ("esm2_150m", "ESM-2 150M (Sequence MLM)"),
        ("progen2_small", "ProGen2-small (AR Decoder)"),
        ("saprot_650m", "SaProt 650M (3D Structure)"),
        ("keap", "KeAP 420M (KG-Pretrained)"),
    ]
    radar_axes = [
        ("GO\nobs", lambda r: r["go_mf_obs"]["macro_auprc"], 0.26),
        ("GO\ncold", lambda r: r["go_mf_cold"]["macro_auprc"], 0.24),
        ("PPI\nboth", lambda r: r["ppi"]["biogrid_both_seen"]["mrr"], 0.14),
        ("HuRI", lambda r: r["ppi"]["huri_novel"]["mrr"], 0.075),
        ("OT\n0-Dis", lambda r: r["ot_cluster30_obs"]["macro_auprc"], 0.105),
        ("Reactome", lambda r: r["reactome_19_obs"]["macro_auprc"], 0.65),
        ("CKA32", lambda r: r["geom_base"]["cka_top32_pcs"], 1.0),
    ]
    angles = np.linspace(0, 2 * np.pi, len(radar_axes), endpoint=False).tolist()
    angles += angles[:1]
    axR0 = None
    for ri, (bb, title) in enumerate(radar_bbs):
        axR = fig.add_subplot(radar_gs[0, ri], polar=True)
        if ri == 0:
            axR0 = axR
        axR.set_theta_offset(np.pi / 2); axR.set_theta_direction(-1)
        axR.set_xticks(angles[:-1]); axR.set_xticklabels([a[0] for a in radar_axes], fontsize=6.7)
        axR.set_yticks([0.25, 0.5, 0.75, 1.0]); axR.set_yticklabels(["", "0.5", "", "1.0"], fontsize=5.9, color=C_GRAY)
        axR.set_ylim(0, 1.05); axR.spines["polar"].set_color("#CBD5E0"); axR.grid(color="#CBD5E0", lw=0.5, ls="--")
        for mk, ml, col, ls, lw, alp in [
            ("B0_Frozen", "Frozen", C_GRAY, "--", 1.2, 0.08),
            ("M4_Concat", "Naive Concat", C_CORAL, ":", 1.3, 0.08),
            ("M5_NoOrth", "No-Orth Ablation", C_SAGE, "-.", 1.2, 0.08),
            ("M5_GraphResidualV2", "ProtGraft", C_OURS, "-", 2.0, 0.18),
        ]:
            vals = [min(ms([fn(r) for r in loaded[bb][mk]])[0] / mx, 1.0) for _, fn, mx in radar_axes]
            vals += vals[:1]
            axR.plot(angles, vals, color=col, ls=ls, lw=lw, label=ml)
            axR.fill(angles, vals, color=col, alpha=alp)
        axR.set_title(title, fontsize=8.0, fontweight="bold", pad=12)
        if ri == 3:
            axR.legend(loc="upper center", bbox_to_anchor=(-1.25, -0.17), ncol=4, fontsize=7.5, frameon=False)

    # --- D (NEW!): Cold-Start vs. Observed Paired Lift Dumbbell Across All 7 Backbones ---
    axD = fig.add_subplot(gs[2, 0])
    yd = np.arange(len(bbs))[::-1]
    for yi, b in zip(yd, bbs):
        v0 = ms([r["go_mf_obs"]["macro_auprc"] for r in loaded[b]["B0_Frozen"]])[0]
        vc = ms([r["go_mf_cold"]["macro_auprc"] for r in loaded[b]["M5_GraphResidualV2"]])[0]
        vo = ms([r["go_mf_obs"]["macro_auprc"] for r in loaded[b]["M5_GraphResidualV2"]])[0]
        axD.plot([v0, vo], [yi, yi], color=C_OURS_L, lw=2.2, zorder=2)
        axD.scatter([v0], [yi], s=42, c=C_GRAY, edgecolor=C_DARK, lw=0.5, zorder=4, label="Frozen pLM" if yi == yd[0] else None)
        axD.scatter([vc], [yi], s=48, c=C_TEAL, marker="D", edgecolor=C_DARK, lw=0.5, zorder=5, label="ProtGraft (Cold 0-ch)" if yi == yd[0] else None)
        axD.scatter([vo], [yi], s=74, c=C_OURS, marker="*", edgecolor=C_DARK, lw=0.45, zorder=6, label="ProtGraft (Observed KG)" if yi == yd[0] else None)
        axD.text(vo + 0.004, yi, f"+{100*(vo-v0)/v0:.0f}%", va="center", ha="left", fontsize=6.9, fontweight="bold", color=C_OURS)
    axD.set_yticks(yd); axD.set_yticklabels(bb_short, fontsize=7.4)
    axD.set_xlim(0.135, 0.275)
    axD.set_xlabel("GO-MF Macro-AUPRC (<30% Homology Split)")
    axD.set_title("Monotonic Cold-Safe → Observed Lift Across All 7 pLMs", pad=8)
    axD.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axD, grid_axis="x")

    # --- E (NEW! HieraPTM Fig. 6D Bubble Dot-Matrix): Backbone x Task (Size=Norm Score, Color=Gain%) ---
    gsE = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 1], width_ratios=[12, 0.5], wspace=0.06)
    axE = fig.add_subplot(gsE[0])
    axE_cb = fig.add_subplot(gsE[1])
    norm_abs = mat_abs / np.maximum(mat_abs.max(axis=0, keepdims=True), 1e-6)
    sc = None
    for i in range(len(bbs)):
        for j in range(len(task_specs)):
            sc = axE.scatter([j], [len(bbs) - 1 - i], s=45 + 210 * (norm_abs[i, j] ** 2),
                             c=[mat_pct[i, j]], cmap="RdBu_r", vmin=-10, vmax=42, edgecolor=C_DARK, lw=0.55, zorder=5)
    axE.set_xticks(np.arange(len(task_specs))); axE.set_xticklabels([t[0] for t in task_specs], fontsize=6.9)
    axE.set_yticks(np.arange(len(bbs))); axE.set_yticklabels(bb_short[::-1], fontsize=7.2)
    axE.set_xlim(-0.55, len(task_specs) - 0.45); axE.set_ylim(-0.6, len(bbs) - 0.4)
    axE.set_title("Multi-Task Landscape (Bubble Area = Relative Score, Color = Gain%)", pad=8)
    clean_ax(axE, grid_axis="both")
    cbE = fig.colorbar(sc, cax=axE_cb); cbE.set_label("Gain (%)", fontsize=7.0)

    fig.align_ylabels([axA, axD])
    stamp_aligned_letters(fig, [("A", axA, 0, 0), ("B", axB, 0, 1), ("C", axR0, 1, 0), ("D", axD, 2, 0), ("E", axE, 2, 1)], col_pad={0: 0.095, 1: 0.048}, row_pad=0.015)
    save_fig(fig, "fig3_axis1_7backbone_generalization")


# ==============================================================================
# FIGURE 4 (6 Aligned Panels A-F): Axis 2 — Fine-Tuning, GNN, Compute & Hot-Swap Matrix
# ==============================================================================
def make_fig4(ds_npz: Dict) -> None:
    esm = load_backbone_merged("esm2_150m")
    wi = load_wi_best()
    gnn = load_json("gnn_baselines_esm2_150m_v1.json")["methods"]

    fig = plt.figure(figsize=(14.6, 12.6))
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.08, right=0.96, top=0.95, bottom=0.05,
                           hspace=0.40, wspace=0.28, height_ratios=[1.02, 1.0, 1.0])

    # --- A: Pareto Frontier with Shaded Optimal Region ---
    axA = fig.add_subplot(gs[0, 0])
    b0_go = ms([r["go_mf_obs"]["macro_auprc"] for r in esm["B0_Frozen"]])[0]
    b0_ppi = ms([r["ppi"]["biogrid_both_seen"]["mrr"] for r in esm["B0_Frozen"]])[0]
    b0_hu = ms([r["ppi"]["huri_novel"]["mrr"] for r in esm["B0_Frozen"]])[0]
    pareto_pts = []
    def add_pt(name, cka, go_v, ppi_v, hu_v, t_sec, col, mk):
        gain = ((go_v / b0_go) + (ppi_v / b0_ppi) + (hu_v / b0_hu)) / 3.0
        pareto_pts.append((name, cka, gain, t_sec, col, mk))
    add_pt("Frozen ESM-2", 1.000, b0_go, b0_ppi, b0_hu, 1.0, C_GRAY, "s")
    add_pt("LayerNorm", ms([r["geom_base"]["cka_top32_pcs"] for r in esm["A1_LayerNorm"]])[0], ms([r["go_mf_obs"]["macro_auprc"] for r in esm["A1_LayerNorm"]])[0], ms([r["ppi"]["biogrid_both_seen"]["mrr"] for r in esm["A1_LayerNorm"]])[0], ms([r["ppi"]["huri_novel"]["mrr"] for r in esm["A1_LayerNorm"]])[0], 1.0, C_AMBER, "D")
    add_pt("Naive Concat", ms([r["geom_base"]["cka_top32_pcs"] for r in esm["M4_Concat"]])[0], ms([r["go_mf_obs"]["macro_auprc"] for r in esm["M4_Concat"]])[0], ms([r["ppi"]["biogrid_both_seen"]["mrr"] for r in esm["M4_Concat"]])[0], ms([r["ppi"]["huri_novel"]["mrr"] for r in esm["M4_Concat"]])[0], 18.0, C_CORAL, "^")
    for k, nm_fmt, col, mk in [
        ("M1_KG_FullFT", "KG-FullFT\n(149M, %.0fm)", "#B84A39", "X"),
        ("M2_KG_LoRA", "KG-LoRA\n(5.6M, %.0fm)", C_PINK, "P"),
        ("M3_GraphPrefix", "GraphPrefix\n(0.96M, %.0fm)", C_LAV, "v"),
    ]:
        r = wi[k]; ts = ms([x["compute"]["train_time_sec"] for x in r])[0]
        add_pt(nm_fmt % (ts / 60), ms([x["geom"]["cka_top32_pcs"] for x in r])[0], ms([x["go_mf_obs"]["macro_auprc"] for x in r])[0], ms([x["ppi_2022"]["biogrid_both_seen_b"]["mrr"] for x in r])[0], ms([x["ppi_2022"]["huri_novel"]["mrr"] for x in r])[0], ts, col, mk)
    for gk, gl, gc in [("G1_HGT", "HGT (GNN)", C_TEAL), ("G2_RGAT", "RGAT (GNN)", C_SAGE)]:
        r = gnn[gk]
        add_pt(gl, ms([x["geom_base"]["cka_top32_pcs"] for x in r])[0], ms([x["go_mf_obs"]["macro_auprc"] for x in r])[0], ms([x["ppi"]["biogrid_both_seen"]["mrr"] for x in r])[0], ms([x["ppi"]["huri_novel"]["mrr"] for x in r])[0], ms([x["compute"]["train_time_sec"] for x in r])[0], gc, "o")
    r5 = esm["M5_GraphResidualV2"]
    add_pt("ProtGraft\n(1.0M, 23s)", ms([x["geom_base"]["cka_top32_pcs"] for x in r5])[0], ms([x["go_mf_obs"]["macro_auprc"] for x in r5])[0], ms([x["ppi"]["biogrid_both_seen"]["mrr"] for x in r5])[0], ms([x["ppi"]["huri_novel"]["mrr"] for x in r5])[0], 23.0, C_OURS, "*")

    axA.axvspan(0.95, 1.07, ymin=0.29, ymax=1.0, color="#EBF4FC", alpha=0.55, zorder=0)
    axA.text(1.005, 1.215, "Pareto Optimal", ha="center", va="top", fontsize=6.6, fontweight="bold", color=C_OURS)
    for nm, cka, gn, ts, col, mk in pareto_pts:
        sz = 260 if mk == "*" else max(65, 55 * np.log10(max(ts, 2.0)))
        axA.scatter(cka, gn, s=sz, c=col, marker=mk, edgecolor=C_DARK, lw=0.7, alpha=0.92, zorder=5)
        dx, dy, ha = 0.018, 0.006, "left"
        if "Frozen" in nm: dx, dy, ha = 0.010, -0.032, "right"
        elif "LayerNorm" in nm: dx, dy, ha = -0.025, -0.020, "right"
        elif "ProtGraft" in nm: dx, dy, ha = -0.025, 0.026, "right"
        elif "GraphPrefix" in nm: dx, dy, ha = -0.026, 0.032, "right"
        elif "LoRA" in nm: dx, dy, ha = -0.022, 0.024, "right"
        elif "FullFT" in nm: dx, dy, ha = 0.022, -0.016, "left"
        elif "HGT" in nm: dx, dy, ha = 0.022, -0.006, "left"
        elif "RGAT" in nm: dx, dy, ha = 0.022, 0.008, "left"
        axA.text(cka + dx, gn + dy, nm, fontsize=6.8, fontweight="bold" if "ProtGraft" in nm else "normal", color=C_DARK, ha=ha, va="center")
    axA.axhline(1.0, color=C_GRAY, ls=":", lw=0.8); axA.axvline(0.95, color=C_OURS, ls="--", lw=0.8, alpha=0.5)
    axA.set_xlim(0.12, 1.07); axA.set_ylim(0.90, 1.24)
    axA.set_xlabel("Subspace Fidelity (Top-32 PC Linear CKA)")
    axA.set_ylabel("Composite Multi-Task Score (vs. Frozen = 1.0×)")
    axA.set_title("Pareto Frontier: Geometry Fidelity vs. Utility & Compute", pad=8)
    clean_ax(axA, grid_axis="both")

    # --- B: 2026 Zero-Retrain Hot-Swap Trajectory (both_seen + 1-unseen callout) ---
    axB = fig.add_subplot(gs[0, 1])
    hs_methods = [("B0_Frozen", "Frozen", C_GRAY), ("M1_KG_FullFT", "FullFT", "#B84A39"),
                  ("M2_KG_LoRA", "LoRA", C_PINK), ("M3_GraphPrefix", "GraphPrefix", C_LAV), ("M5_GraphResidualV2", "ProtGraft", C_OURS)]
    x_hs = np.arange(len(hs_methods)); w = 0.34
    b22 = [ms([r["ppi_2022"]["biogrid_both_seen_b"]["mrr"] for r in wi[k]])[0] for k, _, _ in hs_methods]
    b26 = [ms([r["ppi_hotswap_2026"]["biogrid_both_seen_b"]["mrr"] for r in wi[k]])[0] for k, _, _ in hs_methods]
    axB.bar(x_hs - w / 2, b22, width=w, color=C_LGRAY, edgecolor=C_GRAY, lw=0.8, label="2022 Locked KG")
    axB.bar(x_hs + w / 2, b26, width=w, color=[c for _, _, c in hs_methods], alpha=0.90, edgecolor=C_DARK, lw=0.6, label="After 2026 Hot-Swap (0 grad)")
    for i, (v22, v26, (k, _, _)) in enumerate(zip(b22, b26, hs_methods)):
        hs_t = ms([r["compute"]["hotswap_time_sec"] for r in wi[k]])[0]
        tag = f"Δ={v26-v22:+.3f}\n({hs_t:.2f}s)" if k == "M5_GraphResidualV2" else (f"Δ={v26-v22:+.3f}\n({hs_t:.0f}s)" if k == "M3_GraphPrefix" else "Frozen\n(N/A)")
        axB.text(i + w / 2, v26 + 0.0035, tag, ha="center", va="bottom", fontsize=6.5, fontweight="bold" if k == "M5_GraphResidualV2" else "normal", color=C_OURS if k == "M5_GraphResidualV2" else C_DARK)
    axB.set_xticks(x_hs); axB.set_xticklabels([lbl for _, lbl, _ in hs_methods], fontsize=7.6)
    axB.set_ylabel("Held-Out 2026 BioGRID PPI MRR@500")
    axB.set_ylim(0.08, 0.165)
    axB.set_title("Zero-Retrain 2026 KG Hot-Swap Latency & Gain", pad=8)
    axB.legend(loc="upper left", fontsize=6.9)
    clean_ax(axB)

    # --- C: Catastrophic Forgetting vs. Training Compute Cost (NO 4090!) ---
    axC = fig.add_subplot(gs[1, 0])
    m_list = [("M1_KG_FullFT", "FullFT", "#B84A39"), ("M2_KG_LoRA", "LoRA", C_PINK), ("M3_GraphPrefix", "GraphPrefix", C_LAV), ("M5_GraphResidualV2", "ProtGraft", C_OURS)]
    y_pos = np.arange(len(m_list))
    b0_go_w = ms([r["go_mf_obs"]["macro_auprc"] for r in wi["B0_Frozen"]])[0]
    d_go = [(ms([r["go_mf_obs"]["macro_auprc"] for r in wi[k]])[0] - b0_go_w) * 100.0 for k, _, _ in m_list]
    t_sec = [ms([r["compute"]["train_time_sec"] for r in wi[k]])[0] for k, _, _ in m_list]
    vram = [ms([r["compute"]["peak_vram_gb"] for r in wi[k]])[0] for k, _, _ in m_list]
    axC.axvspan(0, 6.8, color="#EBF6F0", alpha=0.45, zorder=0)
    axC.axvspan(-5.2, 0, color="#FDF0EE", alpha=0.45, zorder=0)
    axC.barh(y_pos, d_go, height=0.52, color=[c for _, _, c in m_list], alpha=0.90, edgecolor=C_DARK, lw=0.6, zorder=3)
    axC.axvline(0.0, color=C_DARK, lw=0.9, zorder=4)
    for i, (dg, ts, vr) in enumerate(zip(d_go, t_sec, vram)):
        ha = "left" if dg >= 0 else "right"; pad = 0.16 if dg >= 0 else -0.16
        axC.text(dg + pad, i, f"{dg:+.1f}%  |  {ts:.0f}s, {vr:.1f}GB", va="center", ha=ha, fontsize=7.0, fontweight="bold" if i == 3 else "normal", color=C_DARK)
    axC.set_yticks(y_pos); axC.set_yticklabels([lbl for _, lbl, _ in m_list], fontsize=7.8)
    axC.set_xlabel("Δ GO-MF Macro-AUPRC vs. Frozen ESM-2 (×100, Do-No-Harm)")
    axC.set_xlim(-5.2, 6.8)
    axC.set_title("Catastrophic Forgetting vs. Training Compute Cost", pad=8)
    clean_ax(axC, grid_axis="x")

    # --- D: Heterogeneous GNN Baselines (HGT / RGAT) vs. ProtGraft ---
    axD = fig.add_subplot(gs[1, 1])
    gnn_tasks = [
        ("GO-MF\n(obs)", lambda r: r["go_mf_obs"]["macro_auprc"]),
        ("PPI\nboth", lambda r: r["ppi"]["biogrid_both_seen"]["mrr"]),
        ("OT\n(0-Dis)", lambda r: r["ot_cluster30_obs"]["macro_auprc"]),
        ("Reactome\n(Subtree)", lambda r: r["reactome_19_obs"]["macro_auprc"]),
        ("CKA32", lambda r: r["geom_base"]["cka_top32_pcs"]),
    ]
    comp_g = [("Frozen ESM-2", esm["B0_Frozen"], C_GRAY), ("HGT", gnn["G1_HGT"], C_TEAL),
              ("RGAT", gnn["G2_RGAT"], C_SAGE), ("Naive Concat", esm["M4_Concat"], C_CORAL), ("ProtGraft", esm["M5_GraphResidualV2"], C_OURS)]
    x_g = np.arange(len(gnn_tasks)); wg = 0.78 / len(comp_g)
    for gi, (gl, gruns, gc) in enumerate(comp_g):
        means = [ms([fn(r) for r in gruns])[0] for _, fn in gnn_tasks]
        stds = [ms([fn(r) for r in gruns])[1] for _, fn in gnn_tasks]
        offs = x_g + (gi - (len(comp_g) - 1) / 2.0) * wg
        axD.bar(offs, means, width=wg * 0.9, color=gc, alpha=0.90, edgecolor="white", lw=0.4, label=gl)
        axD.errorbar(offs, means, yerr=stds, fmt="none", ecolor=C_DARK, elinewidth=0.6, capsize=1.2)
    axD.set_xticks(x_g); axD.set_xticklabels([t[0] for t in gnn_tasks], fontsize=7.4)
    axD.set_ylabel("Task Score / CKA32"); axD.set_ylim(0, 1.12)
    axD.set_title("Heterogeneous GNN Baselines (HGT / RGAT) vs. ProtGraft", pad=8)
    axD.legend(loc="upper left", ncol=3, fontsize=6.6)
    clean_ax(axD)

    # --- E (NEW!): Multi-Dimensional Resource Cost Heatmap (Log-Normalized Efficiency Tiles) ---
    axE = fig.add_subplot(gs[2, 0])
    res_rows = [
        ("ProtGraft", 23.0, 0.03, 0.49, 1.00),
        ("GraphPrefix",   1040.0, 217.0, 5.66, 0.96),
        ("KG-LoRA",       1235.0, np.nan, 5.73, 5.55),
        ("KG-FullFT",     1064.0, np.nan, 6.69, 148.8),
        ("HGT (GNN)",     4.7, 0.12, 1.35, 1.38),
        ("RGAT (GNN)",    3.9, 0.10, 1.42, 0.86),
    ]
    mat_r = np.zeros((len(res_rows), 4))
    txt_r = []
    for i, (rn, tt, hst, vr, pm) in enumerate(res_rows):
        vals = [np.log10(tt + 1), np.log10(hst + 1) if not np.isnan(hst) else 3.5, vr, np.log10(pm + 1)]
        mat_r[i] = vals
        txt_r.append([f"{tt:.0f} s" if tt >= 10 else f"{tt:.1f} s", f"{hst:.2f} s" if not np.isnan(hst) else "Retrain", f"{vr:.2f} GB", f"{pm:.2f}M"])
    # Column-wise normalize 0..1 (lower=better -> green/light, higher=worse -> amber/red)
    norm_r = np.zeros_like(mat_r)
    for j in range(4):
        lo, hi = mat_r[:, j].min(), mat_r[:, j].max()
        norm_r[:, j] = (mat_r[:, j] - lo) / max(hi - lo, 1e-6)
    axE.imshow(norm_r, cmap="YlOrRd", vmin=-0.1, vmax=1.15, aspect="auto")
    for i in range(len(res_rows)):
        for j in range(4):
            axE.text(j, i, txt_r[i][j], ha="center", va="center", fontsize=7.0,
                     fontweight="bold" if i == 0 else "normal", color="white" if norm_r[i, j] > 0.72 else C_DARK)
    axE.set_xticks([0, 1, 2, 3]); axE.set_xticklabels(["Train Time", "2026 Hot-Swap", "Peak VRAM", "Trainable Params"], fontsize=7.3)
    axE.set_yticks(np.arange(len(res_rows))); axE.set_yticklabels([r[0] for r in res_rows], fontsize=7.4)
    axE.set_title("Compute, Memory & Hot-Swap Resource Footprint (Lower = Better)", pad=8)

    # --- F (NEW! HieraPTM Fig. 6E Style!): 5x5 2026 Hot-Swap PPI Rank-Transition Matrix ---
    gsF = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 1], width_ratios=[12, 0.5], wspace=0.06)
    axF = fig.add_subplot(gsF[0])
    axF_cb = fig.add_subplot(gsF[1])
    rk22, rk26 = ds_npz["hs_r22"], ds_npz["hs_r26"]
    edges_rk = [0, 5, 20, 50, 150, 600]
    bin_lbls = ["Top-5", "6–20", "21–50", "51–150", ">150"]
    tmat = np.zeros((5, 5), dtype=float)
    b_old = np.clip(np.digitize(rk22, edges_rk) - 1, 0, 4)
    b_new = np.clip(np.digitize(rk26, edges_rk) - 1, 0, 4)
    for o, n in zip(b_old, b_new):
        tmat[n, o] += 1.0
    col_sums = np.maximum(tmat.sum(axis=0, keepdims=True), 1.0)
    tmat_pct = 100.0 * tmat / col_sums
    imF = axF.imshow(tmat_pct, cmap="Blues", vmin=0, vmax=80, aspect="auto")
    for i in range(5):
        for j in range(5):
            v = tmat_pct[i, j]
            axF.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=6.9,
                     fontweight="bold" if (i < j and v >= 10) or i == j else "normal",
                     color="white" if v > 46 else C_DARK)
    # Highlight upper-right improvement triangle subtly
    axF.plot([-0.5, 4.5], [-0.5, 4.5], color=C_CORAL, ls="--", lw=1.0, alpha=0.75)
    axF.set_xticks(np.arange(5)); axF.set_xticklabels(bin_lbls, fontsize=7.1)
    axF.set_yticks(np.arange(5)); axF.set_yticklabels(bin_lbls, fontsize=7.1)
    axF.set_xlabel("Rank Before 2026 Hot-Swap (2022 KG)")
    axF.set_ylabel("Rank After 0.03 s Hot-Swap")
    axF.set_title("0.03 s Hot-Swap Rank-Transition Matrix (Column %)", pad=8)
    cbF = fig.colorbar(imF, cax=axF_cb); cbF.set_label("Transition (%)", fontsize=7.0)

    fig.align_ylabels([axA, axC, axE])
    fig.align_ylabels([axB, axD, axF])
    stamp_aligned_letters(fig, [("A", axA, 0, 0), ("B", axB, 0, 1), ("C", axC, 1, 0), ("D", axD, 1, 1), ("E", axE, 2, 0), ("F", axF, 2, 1)], col_pad=0.056, row_pad=0.015)
    save_fig(fig, "fig4_axis2_finetuning_gnn_hotswap")


# ==============================================================================
# FIGURE 5 (6 Aligned Panels A-F): Axis 3 — ClinVar, BioPlex, 4-Backbone LORO & Clinical Sankey!
# ==============================================================================
def make_fig5(cv_bp: Dict, ds_npz: Dict) -> None:
    fig = plt.figure(figsize=(15.0, 12.8))
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.10, right=0.96, top=0.95, bottom=0.05,
                           hspace=0.40, wspace=0.38, height_ratios=[1.02, 1.0, 1.02])

    bbs = ["esm2_150m", "esm2_650m", "progen2_small", "saprot_650m", "protbert", "keap"]
    bb_lbl = ["ESM-2 150M", "ESM-2 650M", "ProGen2-small", "SaProt 650M (3D)", "ProtBERT (No KG)", "KeAP (KG-Pretrain)"]

    # --- A: ClinVar 2+ Star Temporal 2022->2026 Forest Plot ---
    axA = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(bbs))[::-1]
    for i, (b, lbl) in enumerate(zip(bbs, bb_lbl)):
        rec = cv_bp["backbones"][b]
        bs = rec["bootstrap_M5_vs_B0"]["clinvar_temporal_26"]
        d_au, lo, hi, pv = bs["delta_auroc"], bs["ci95_lo"], bs["ci95_hi"], bs["p_value"]
        b0_au = ms([r["clinvar"]["temporal_all_obs"]["auroc"] for r in rec["B0_Frozen"]])[0]
        m5_au = ms([r["clinvar"]["temporal_all_obs"]["auroc"] for r in rec["M5_GraphResidualV2"]])[0]
        col = C_OURS if pv <= 0.01 else C_GRAY
        y = y_pos[i]
        axA.errorbar(d_au, y, xerr=[[d_au - lo], [hi - d_au]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6.5)
        star = "***" if pv <= 0.001 else ("**" if pv <= 0.01 else "n.s.")
        axA.text(hi + 0.0025, y, f"{b0_au:.3f}→{m5_au:.3f} ({star})", va="center", ha="left", fontsize=7.0, fontweight="bold" if pv <= 0.01 else "normal", color=C_DARK)
    axA.axvline(0.0, color=C_CORAL, ls="--", lw=1.0, alpha=0.8)
    axA.set_yticks(y_pos); axA.set_yticklabels(bb_lbl, fontsize=7.4)
    axA.set_xlabel("Δ AUROC (ProtGraft − Frozen, Protein-Clustered 95% CI)")
    axA.set_xlim(-0.012, 0.090)
    axA.set_title("ClinVar 2+ Star Temporal 2022–2026 (Zero Disease Edges)", pad=8)
    clean_ax(axA, grid_axis="x")

    # --- B: External Unbiased AP-MS (BioPlex 3.0 293T & HCT116) ---
    axB = fig.add_subplot(gs[0, 1])
    x_b = np.arange(len(bbs)); w = 0.20
    bp_specs = [
        ("BioPlex 293T (Frozen)", "B0_Frozen", "bioplex_293t_novel", C_LGRAY, C_GRAY),
        ("BioPlex 293T (ProtGraft)", "M5_GraphResidualV2", "bioplex_293t_novel", C_OURS_L, C_OURS),
        ("BioPlex HCT116 (Frozen)", "B0_Frozen", "bioplex_hct116_novel", "#F3E5DF", C_CORAL),
        ("BioPlex HCT116 (ProtGraft)", "M5_GraphResidualV2", "bioplex_hct116_novel", C_CORAL, "#A8432E"),
    ]
    for si, (sl, mkey, qkey, fc, ec) in enumerate(bp_specs):
        means = [ms([r["external_ppi"][qkey]["mrr"] for r in cv_bp["backbones"][b][mkey]])[0] for b in bbs]
        stds = [ms([r["external_ppi"][qkey]["mrr"] for r in cv_bp["backbones"][b][mkey]])[1] for b in bbs]
        offs = x_b + (si - 1.5) * w
        axB.bar(offs, means, width=w * 0.88, color=fc, edgecolor=ec, lw=0.7, label=sl)
        axB.errorbar(offs, means, yerr=stds, fmt="none", ecolor=C_DARK, elinewidth=0.6, capsize=1.2)
    axB.set_xticks(x_b); axB.set_xticklabels([s.replace(" ", "\n", 1) for s in bb_lbl], fontsize=6.9)
    axB.set_ylabel("Zero-Retrain Transfer MRR@500"); axB.set_ylim(0.035, 0.098)
    axB.set_title("External Unbiased AP-MS Complexes (BioPlex 3.0, +8% to +49%)", pad=8)
    axB.legend(loc="upper left", ncol=2, fontsize=6.5)
    clean_ax(axB)

    # --- C (UPGRADED!): 4-Backbone LORO Indirect-Leakage Audit Heatmap + ESM-2 Bar Profile ---
    gsC = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[12, 0.5], wspace=0.06)
    axC = fig.add_subplot(gsC[0]); axC_cb = fig.add_subplot(gsC[1])
    loro_bbs = [("esm2_150m", "ESM-2 150M"), ("saprot_650m", "SaProt 650M"), ("protbert", "ProtBERT"), ("keap", "KeAP")]
    loro_cols = ["Frozen\nBaseline", "PPI Only\n(No R/P/D)", "No\nReactome", "No\nDisease", "Full 4-Ch\nProtGraft"]
    mat_l = np.zeros((4, 5)); mat_l_pct = np.zeros((4, 5))
    for i, (bk, _) in enumerate(loro_bbs):
        d = load_backbone_merged(bk); b0 = d["B0_Frozen"]; m5 = d["M5_GraphResidualV2"]
        vals = [
            ms([r["ppi"]["biogrid_both_seen"]["mrr"] for r in b0])[0],
            ms([r["ppi_loro"]["ppi_only"]["biogrid_both_seen"]["mrr"] for r in m5])[0],
            ms([r["ppi_loro"]["no_reactome"]["biogrid_both_seen"]["mrr"] for r in m5])[0],
            ms([r["ppi_loro"]["no_disease"]["biogrid_both_seen"]["mrr"] for r in m5])[0],
            ms([r["ppi"]["biogrid_both_seen"]["mrr"] for r in m5])[0],
        ]
        mat_l[i] = vals
        mat_l_pct[i] = 100.0 * (np.array(vals) - vals[0]) / max(vals[0], 1e-6)
    imC = axC.imshow(mat_l_pct, cmap="YlGnBu", vmin=-2, vmax=28, aspect="auto")
    for i in range(4):
        for j in range(5):
            axC.text(j, i, f"{mat_l[i,j]:.3f}\n({mat_l_pct[i,j]:+.0f}%)" if j > 0 else f"{mat_l[i,j]:.3f}\n(base)",
                     ha="center", va="center", fontsize=6.6, fontweight="bold" if j == 4 else "normal",
                     color="white" if mat_l_pct[i, j] > 16 else C_DARK)
    axC.set_xticks(np.arange(5)); axC.set_xticklabels(loro_cols, fontsize=6.9)
    axC.set_yticks(np.arange(4)); axC.set_yticklabels([x[1] for x in loro_bbs], fontsize=7.3)
    axC.set_title("Leave-One-Relation-Out (LORO) Indirect-Leakage Audit Across 4 pLMs", pad=8)
    cbC = fig.colorbar(imC, cax=axC_cb); cbC.set_label("Δ vs Frozen (%)", fontsize=7.0)

    # --- D: Sequence -> 3D Structure -> Cellular Context Complementarity ---
    axD = fig.add_subplot(gs[1, 1])
    order_d = ["esm2_150m", "protbert", "progen2_small", "esm2_650m", "keap", "saprot_650m"]
    lbl_d = ["ESM-2\n150M", "ProtBERT\n420M", "ProGen2\nsmall", "ESM-2\n650M", "KeAP\n420M", "SaProt\n650M (3D)"]
    xd = np.arange(len(order_d))
    b0_d = [ms([r["clinvar"]["temporal_all_obs"]["auroc"] for r in cv_bp["backbones"][b]["B0_Frozen"]])[0] for b in order_d]
    m5_d = [ms([r["clinvar"]["temporal_all_obs"]["auroc"] for r in cv_bp["backbones"][b]["M5_GraphResidualV2"]])[0] for b in order_d]
    axD.fill_between(xd, b0_d, m5_d, color=C_OURS_L, alpha=0.22, zorder=1)
    axD.plot(xd, b0_d, "o--", color=C_GRAY, lw=1.5, ms=6.5, label="Frozen pLM")
    axD.plot(xd, m5_d, "o-", color=C_OURS, lw=2.1, ms=7.2, label="+ ProtGraft (Zero-Dis KG)")
    for i in range(len(order_d)):
        axD.annotate("", xy=(xd[i], m5_d[i] - 0.002), xytext=(xd[i], b0_d[i] + 0.002),
                     arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.25))
        axD.text(xd[i], m5_d[i] + 0.004, f"{m5_d[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_OURS)
    axD.set_xticks(xd); axD.set_xticklabels(lbl_d, fontsize=7.2)
    axD.set_ylabel("ClinVar 2026 Temporal AUROC"); axD.set_ylim(0.755, 0.842)
    axD.set_title("Complementarity: Sequence → 3D Structure → Cellular Context", pad=8)
    axD.legend(loc="lower right", fontsize=7.1)
    clean_ax(axD)

    # --- E (NEW! HieraPTM Fig. 5H Alluvial/Sankey!): ClinVar 2026 Decision-State Transitions ---
    axE = fig.add_subplot(gs[2, 0])
    yd, p0, p5 = ds_npz["cv_y"], ds_npz["cv_e0"], ds_npz["cv_eg"]
    # Evaluate clinical decisions at balanced threshold 0.5 on 22,173 temporal 2026 variants
    c0 = (p0 >= 0.5) == (yd == 1)
    c5 = (p5 >= 0.5) == (yd == 1)
    m0 = np.where(yd == 1, p0, 1.0 - p0)
    m5 = np.where(yd == 1, p5, 1.0 - p5)
    n_wr = int((~c0 & c5).sum())
    n_wi = int((~c0 & ~c5 & (m5 > m0)).sum())
    n_ww = int((~c0 & ~c5 & (m5 <= m0)).sum())
    n_cs = int((c0 & c5 & (m5 >= m0)).sum())
    n_cw = int((c0 & c5 & (m5 < m0)).sum())
    n_ch = int((c0 & ~c5).sum())
    draw_sankey_flow(axE, n_wr, n_wi, n_ww, n_cs, n_cw, n_ch,
                     title=f"ClinVar 2026 Decision-State Transitions (n = {len(yd):,}, 0 Disease Edges)",
                     left_lbl="Before\n(Frozen ESM-2)", right_lbl="After\n(ProtGraft)")

    # --- F (NEW! HieraPTM Fig. 5K Style): BioPlex 3.0 Relative Gains Across Both Cell Lines vs HuRI ---
    axF = fig.add_subplot(gs[2, 1])
    y_f = np.arange(len(bbs))[::-1]; h_f = 0.25
    g_293 = [100 * (ms([r["external_ppi"]["bioplex_293t_novel"]["mrr"] for r in cv_bp["backbones"][b]["M5_GraphResidualV2"]])[0] /
                    ms([r["external_ppi"]["bioplex_293t_novel"]["mrr"] for r in cv_bp["backbones"][b]["B0_Frozen"]])[0] - 1) for b in bbs]
    g_hct = [100 * (ms([r["external_ppi"]["bioplex_hct116_novel"]["mrr"] for r in cv_bp["backbones"][b]["M5_GraphResidualV2"]])[0] /
                    ms([r["external_ppi"]["bioplex_hct116_novel"]["mrr"] for r in cv_bp["backbones"][b]["B0_Frozen"]])[0] - 1) for b in bbs]
    g_hu  = [100 * (ms([r["external_ppi"]["huri_novel"]["mrr"] for r in cv_bp["backbones"][b]["M5_GraphResidualV2"]])[0] /
                    ms([r["external_ppi"]["huri_novel"]["mrr"] for r in cv_bp["backbones"][b]["B0_Frozen"]])[0] - 1) for b in bbs]
    axF.barh(y_f + h_f, g_hct, height=h_f, color=C_CORAL, edgecolor=C_DARK, lw=0.45, alpha=0.90, label="BioPlex 3.0 HCT116 (AP-MS)")
    axF.barh(y_f, g_293, height=h_f, color=C_OURS, edgecolor=C_DARK, lw=0.45, alpha=0.90, label="BioPlex 3.0 293T (AP-MS)")
    axF.barh(y_f - h_f, g_hu, height=h_f, color=C_LAV, edgecolor=C_DARK, lw=0.45, alpha=0.88, label="HuRI (Y2H Binary)")
    axF.axvline(0.0, color=C_DARK, lw=0.85)
    for yi, vh in zip(y_f, g_hct):
        axF.text(vh + 1.0, yi + h_f, f"+{vh:.0f}%", va="center", ha="left", fontsize=6.5, fontweight="bold", color=C_CORAL)
    axF.set_yticks(y_f); axF.set_yticklabels(bb_lbl, fontsize=7.2)
    axF.set_xlim(-18, 58)
    axF.set_xlabel("Relative MRR@500 Transfer Gain vs. Frozen Backbone (%)")
    axF.set_title("Assay-Specific External Transfer: Co-Complex (AP-MS) vs. Binary (Y2H)", pad=8)
    axF.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axF, grid_axis="x")

    fig.align_ylabels([axA, axC, axE])
    fig.align_ylabels([axB, axD, axF])
    stamp_aligned_letters(fig, [("A", axA, 0, 0), ("B", axB, 0, 1), ("C", axC, 1, 0), ("D", axD, 1, 1), ("E", axE, 2, 0), ("F", axF, 2, 1)], col_pad={0: 0.082, 1: 0.055}, row_pad=0.015)
    save_fig(fig, "fig5_axis3_clinvar_bioplex_loro")


# ==============================================================================
# FIGURE 6 (HieraPTM Fig. 4 + Fig. 5 Dense Masterpiece!): 4x6 Zoomed UMAP + Quintile + Dual-Track Gate + Cases
# ==============================================================================
def make_fig6(npz: Dict, cases: Dict) -> None:
    fig = plt.figure(figsize=(14.8, 12.0))
    gs = gridspec.GridSpec(3, 6, figure=fig, left=0.075, right=0.975, top=0.955, bottom=0.048,
                           hspace=0.35, wspace=0.40, height_ratios=[1.52, 0.98, 0.92])

    # --- ROW 1 (A): HieraPTM Fig. 4 Style Dense Zoomed 4x6 Stage x Pathway UMAP Evolution Matrix ---
    gsA = gridspec.GridSpecFromSubplotSpec(4, 6, subplot_spec=gs[0, :], hspace=0.07, wspace=0.05)
    labels = npz["umap_labels"]
    pw_short = [
        "Neutrophil Degran.",
        "Olfactory Signaling",
        "Gene Transcription",
        "MHC-I Antigen Proc.",
        "Gα(s) Signaling",
        "GPCR Downstream",
    ]
    pw_cols = [C_OURS, C_CORAL, C_SAGE, C_LAV, C_AMBER, C_TEAL]
    stages = [
        ("B0_Frozen",          "Frozen ESM-2\n(CKA = 1.00)"),
        ("A1_LayerNorm",       "LayerNorm Only\n(CKA = 0.90)"),
        ("M4_Concat",          "Naive Concat\n(CKA = 0.22)"),
        ("M5_GraphResidualV2", "ProtGraft\n(CKA = 1.00)"),
    ]
    axA_anchor = None
    ss_base = {}
    for si, (sk, srow) in enumerate(stages):
        emb = npz[f"umap_{sk}"]
        ss_all = silhouette_samples(emb, labels)
        # Tight p1..p99 zoom so UMAP manifold fills ~85% of every cell (zero empty moat!)
        xlo, xhi = np.percentile(emb[:, 0], [0.8, 99.2])
        ylo, yhi = np.percentile(emb[:, 1], [0.8, 99.2])
        xpad = 0.07 * (xhi - xlo + 1e-6)
        ypad = 0.09 * (yhi - ylo + 1e-6)
        for ci in range(6):
            axU = fig.add_subplot(gsA[si, ci])
            if si == 0 and ci == 0:
                axA_anchor = axU
            axU.set_facecolor("#EFF6FF" if si == 3 else "#F8FAFC")
            m_fg = labels == ci
            m_bg = ~m_fg
            pcol = pw_cols[ci]
            axU.scatter(emb[m_bg, 0], emb[m_bg, 1], s=3.6, c="#CBD5E1", alpha=0.48, edgecolors="none", rasterized=True, zorder=1)
            axU.scatter(emb[m_fg, 0], emb[m_fg, 1], s=18.0, c=pcol, alpha=0.14, edgecolors="none", rasterized=True, zorder=2)
            axU.scatter(emb[m_fg, 0], emb[m_fg, 1], s=8.2 if si == 3 else 6.8, c=pcol, alpha=0.90 if si == 3 else 0.78,
                        edgecolors="white" if si == 3 else "none", linewidths=0.2, rasterized=True, zorder=3)
            ss_c = float(ss_all[m_fg].mean())
            if si == 0:
                ss_base[ci] = ss_c
            if si == 3:
                dss = ss_c - ss_base[ci]
                badge_txt = f"SS={ss_c:+.2f} ({dss:+.2f})"
            else:
                badge_txt = f"SS={ss_c:+.2f}"
            axU.text(0.97, 0.04, badge_txt, transform=axU.transAxes, ha="right", va="bottom",
                     fontsize=5.9, fontweight="bold" if si == 3 else "normal",
                     color=pcol if si == 3 else C_DARK,
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=pcol if si == 3 else "#CBD5E1", lw=0.55, alpha=0.90), zorder=5)
            axU.set_xlim(xlo - xpad, xhi + xpad)
            axU.set_ylim(ylo - ypad, yhi + ypad)
            axU.set_xticks([]); axU.set_yticks([])
            for sp in axU.spines.values():
                sp.set_color(C_OURS if si == 3 else "#CBD5E1")
                sp.set_linewidth(1.15 if si == 3 else 0.65)
            if si == 0:
                axU.set_title(pw_short[ci], fontsize=7.3, fontweight="bold", pad=5, color="white",
                              bbox=dict(boxstyle="round,pad=0.22", fc=pcol, ec="none"))
            if ci == 0:
                axU.set_ylabel(srow, fontsize=6.9, fontweight="bold" if si == 3 else "normal",
                               color=C_OURS if si == 3 else C_DARK, labelpad=4)

    # --- ROW 2 (B, C, D — 3 dense strictly aligned panels!) ---
    # B: Reactome Quintile Rescue vs Harm (with positive/negative shaded zones!)
    axB = fig.add_subplot(gs[1, 0:2])
    qs = cases["reactome_quintiles"]
    xq = np.arange(len(qs))
    resc = [q["rescued_pct"] for q in qs]
    harm = [-q["harmed_pct"] for q in qs]
    net = [q["rescued_pct"] - q["harmed_pct"] for q in qs]
    axB.axhspan(0, max(resc) + 9.0, color="#F0F7FF", alpha=0.55, zorder=0)
    axB.axhspan(min(harm) - 5.2, 0, color="#FEF2F2", alpha=0.55, zorder=0)
    axB.bar(xq, resc, width=0.56, color=C_OURS_L, edgecolor=C_OURS, lw=0.8, label="Rescued (%)", zorder=3)
    axB.bar(xq, harm, width=0.56, color=C_CORAL_L, edgecolor=C_CORAL, lw=0.8, label="Harmed (%)", zorder=3)
    axB.plot(xq, net, "o-", color=C_DARK, lw=1.7, ms=5.2, markerfacecolor="white", markeredgewidth=1.4, label="Net rescue", zorder=5)
    axB.axhline(0.0, color=C_DARK, lw=0.9, zorder=4)
    for i, (r, h, n) in enumerate(zip(resc, harm, net)):
        axB.text(i, max(r, n) + 1.1, f"+{r:.1f}%", ha="center", va="bottom", fontsize=6.6, color=C_OURS, fontweight="bold")
        axB.text(i, h - 1.1, f"{h:.1f}%", ha="center", va="top", fontsize=6.2, color=C_CORAL)
    axB.set_xticks(xq)
    axB.set_xticklabels([f"{q['quintile']}\n({int(q['deg_range'][0])}–{int(q['deg_range'][1])})" for q in qs], fontsize=6.7)
    axB.set_ylabel("Positive Transition Rate (%)")
    axB.set_ylim(min(harm) - 5.2, max(resc) + 9.0)
    axB.set_title("Rescue Outweighs Harm Across KG Quintiles", pad=8)
    axB.legend(loc="upper left", ncol=3, fontsize=6.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axB)

    # C: Dual-Track Confidence Gate Calibration + Human Proteome Coverage (ZERO empty void!)
    gsC = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 2:4], height_ratios=[1.65, 0.95], hspace=0.14)
    axC = fig.add_subplot(gsC[0])
    axC_cov = fig.add_subplot(gsC[1], sharex=axC)
    gate_m5 = npz["m5_gate_per_prot"]
    n_ch = npz["kg_n_channels"].astype(int)
    g_groups = [gate_m5[n_ch == k] for k in range(5)]
    g_cols = [C_GRAY, "#A9C4DC", "#7AA4C7", "#5386B2", C_OURS]
    xg = np.arange(5)
    axC.axhspan(0.0, 0.35, color="#FEF2F2", alpha=0.55, zorder=0)
    axC.axhspan(0.85, 1.12, color="#EFF6FF", alpha=0.55, zorder=0)
    axC.text(4.42, 0.16, "Cold-Safe\nMuted Zone", ha="right", va="center", fontsize=6.0, style="italic", color="#9E2A20", alpha=0.85)
    rng_g = np.random.default_rng(42)
    meds_g = []
    for i, grp in enumerate(g_groups):
        pick_j = grp[rng_g.choice(len(grp), min(90, len(grp)), replace=False)]
        jit_j = rng_g.uniform(-0.18, 0.18, size=len(pick_j))
        axC.scatter(i + jit_j, pick_j, s=4.5, c=g_cols[i], alpha=0.35, edgecolors="none", rasterized=True, zorder=2)
        meds_g.append(float(np.median(grp)))
    vp = axC.violinplot(g_groups, positions=xg, widths=0.64, showmeans=False, showmedians=True, showextrema=False)
    for bi, b in enumerate(vp["bodies"]):
        b.set_facecolor(g_cols[bi]); b.set_alpha(0.76); b.set_edgecolor(C_DARK); b.set_linewidth(0.6)
    vp["cmedians"].set_color(C_DARK); vp["cmedians"].set_linewidth(1.3)
    axC.plot(xg, meds_g, color=C_CORAL, ls="--", lw=1.2, alpha=0.85, zorder=4)
    for i, mv in enumerate(meds_g):
        if i == 0:
            axC.text(i + 0.30, mv + 0.02, f"{mv:.2f}", ha="left", va="center", fontsize=6.8, fontweight="bold", color=C_DARK)
        else:
            axC.text(i, min(mv + 0.045, 1.045), f"{mv:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_DARK)
    rho = cases["gate_calibration"]["spearman_logdeg_gate"]
    rho_ch = cases["gate_calibration"]["spearman_nch_gate"]
    axC.text(0.97, 0.44, f"ρ(deg, g) = {rho:.3f}\nρ(#ch, g) = {rho_ch:.3f}", transform=axC.transAxes, ha="right", va="center",
             fontsize=6.5, fontweight="bold", color=C_OURS,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_OURS_L, lw=0.7, alpha=0.94))
    axC.set_ylabel("Gate $g$", fontsize=7.8); axC.set_ylim(-0.04, 1.15)
    axC.set_xlim(-0.52, 4.52)
    plt.setp(axC.get_xticklabels(), visible=False)
    axC.set_title("Confidence Gate Calibration & Proteome Depth", pad=8)
    clean_ax(axC)

    # Bottom aligned track: Human Proteome Share (%) & Count per Channel Tier
    counts_ch = [int((n_ch == k).sum()) for k in range(5)]
    pcts_ch = [100.0 * c / max(len(n_ch), 1) for c in counts_ch]
    axC_cov.bar(xg, pcts_ch, width=0.60, color=g_cols, edgecolor=C_DARK, lw=0.6, alpha=0.90, zorder=3)
    for xi, pc, cnt in zip(xg, pcts_ch, counts_ch):
        axC_cov.text(xi, pc + 1.4, f"{pc:.0f}%\n({cnt:,})", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_DARK, linespacing=0.95)
    axC_cov.set_xticks(xg); axC_cov.set_xticklabels(["0 Ch\n(Cold)", "1 Ch", "2 Ch", "3 Ch", "4 Ch\n(Full)"], fontsize=6.9)
    axC_cov.set_ylabel("Proteome (%)", fontsize=7.4)
    axC_cov.set_ylim(0, max(pcts_ch) * 1.42)
    clean_ax(axC_cov, grid_axis="y")

    # D (HieraPTM Fig. 5K Style): 100% Stacked Channel Attention Composition by Degree Quintile
    axD = fig.add_subplot(gs[1, 4:6])
    relw = npz["m5_relw_per_prot"]  # [20659, 4]
    deg = npz["kg_tot_deg"]
    d_bins = [("Cold (0)", deg == 0), ("Low (1–5)", (deg >= 1) & (deg <= 5)),
              ("Med (6–20)", (deg >= 6) & (deg <= 20)), ("High (21–60)", (deg >= 21) & (deg <= 60)), ("Hub (>60)", deg > 60)]
    yd_s = np.arange(len(d_bins))[::-1]
    ch_names = ["BioGRID PPI", "Reactome", "dbPTM", "Disease"]
    ch_cols = [C_OURS, C_SAGE, C_LAV, C_CORAL]
    lefts = np.zeros(len(d_bins))
    for cj in range(4):
        vals = [100.0 * float(relw[msk, cj].mean()) if msk.any() else 25.0 for _, msk in d_bins]
        axD.barh(yd_s, vals, left=lefts, height=0.64, color=ch_cols[cj], alpha=0.90, edgecolor="white", lw=0.6, label=ch_names[cj])
        for yi, lv, vv in zip(yd_s, lefts, vals):
            if vv >= 9.5:
                axD.text(lv + vv / 2, yi, f"{vv:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
        lefts += np.array(vals)
    axD.set_yticks(yd_s)
    axD.set_yticklabels([f"{lbl}\n(n={int(msk.sum()):,})" for lbl, msk in d_bins], fontsize=6.5, linespacing=0.95)
    axD.set_xlim(0, 100); axD.set_xlabel("Learned Relation Attention Share (%)")
    axD.set_title("Channel Attention Shifts with KG Connectivity", pad=26)
    axD.legend(loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=4, fontsize=5.9, frameon=False, handlelength=1.0, columnspacing=0.6)
    clean_ax(axD, grid_axis=None)

    # --- ROW 3 (E & F): Dense Framed Biological Case Studies (Zebra Stripes + Filled Delta Bars + Tight Axes!) ---
    axE = fig.add_subplot(gs[2, 0:3])
    pcases = cases["paralog_divergence_cases"][:8]
    yp = np.arange(len(pcases))[::-1]
    for i, pc in enumerate(pcases):
        y = yp[i]; c0, c5 = pc["b0_centered_cos"], pc["m5_centered_cos"]
        if i % 2 == 0:
            axE.axhspan(y - 0.48, y + 0.48, color="#F8FAFC", zorder=0)
        # Filled separation ribbon bar connecting Frozen -> ProtGraft!
        axE.barh(y, c0 - c5, left=c5, height=0.40, color="#DCEAF7", edgecolor=C_OURS_L, lw=0.7, zorder=2)
        axE.scatter(c0, y, color=C_CORAL, s=50, edgecolor=C_DARK, lw=0.5, zorder=5, label="Frozen ESM-2 (confused)" if i == 0 else None)
        axE.scatter(c5, y, color=C_OURS, s=58, edgecolor=C_DARK, lw=0.5, zorder=6, label="ProtGraft (separated)" if i == 0 else None)
        axE.text(0.5 * (c0 + c5), y, f"Δ={c5-c0:+.2f}", ha="center", va="center", fontsize=6.3, color=C_OURS, fontweight="bold", zorder=7)
    axE.set_yticks(yp)
    axE.set_yticklabels([f"{p['gene_a']} vs {p['gene_b']} ({p['n_pathways_a']}/{p['n_pathways_b']} pw)" for p in pcases], fontsize=6.8)
    axE.set_xlabel("Centered Cosine Similarity (Functionally Divergent Paralogs)")
    axE.set_xlim(min(p["m5_centered_cos"] for p in pcases) - 0.08, 0.995)
    axE.set_ylim(-0.55, len(pcases) - 0.45)
    axE.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axE.set_title("Case A: Disentangling Functionally Divergent Human Paralogs", pad=8)
    clean_ax(axE, grid_axis="x")

    axF = fig.add_subplot(gs[2, 3:6])
    ncases = cases["novel_ppi_complex_cases"][:8]
    yn = np.arange(len(ncases))[::-1]
    axF.axvspan(0, 10, color="#ECFDF5", alpha=0.85, zorder=0)
    axF.axvline(10, color=C_SAGE, ls=":", lw=0.9, alpha=0.8, zorder=1)
    for i, nc in enumerate(ncases):
        y = yn[i]; r0, r5 = nc["rank_b0_of_501"], nc["rank_m5_of_501"]
        if i % 2 == 0:
            axF.axhspan(y - 0.48, y + 0.48, color="#F8FAFC", zorder=0)
        axF.barh(y, r0 - r5, left=r5, height=0.40, color="#D8EFE5", edgecolor=C_SAGE, lw=0.7, zorder=2)
        axF.scatter(r0, y, color=C_GRAY, s=48, edgecolor=C_DARK, lw=0.5, zorder=5, label="Frozen ESM-2 Rank" if i == 0 else None)
        axF.scatter(r5, y, color=C_OURS, s=68, marker="*", edgecolor=C_DARK, lw=0.45, zorder=6, label="ProtGraft (Top-10 Zone)" if i == 0 else None)
        assays = "+".join([k for k, f in [("BP293", nc["in_bioplex_293t"]), ("BPHCT", nc["in_bioplex_hct116"]), ("HuRI", nc["in_huri"])] if f])
        axF.text(r0 + 5, y, f"#{r0}→#{r5} [{assays}]", va="center", ha="left", fontsize=6.5, fontweight="bold", color=C_DARK, zorder=7)
    axF.set_yticks(yn); axF.set_yticklabels([f"{n['gene_a']}–{n['gene_b']}" for n in ncases], fontsize=7.0)
    axF.set_xlabel("Candidate Rank Out of 501 Proteins (Lower = Better; Green = Top-10)")
    axF.set_xlim(-6, max(n["rank_b0_of_501"] for n in ncases) + 88)
    axF.set_ylim(-0.55, len(ncases) - 0.45)
    axF.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axF.set_title("Case B: Novel Physical PPIs Validated in BioPlex 3.0 & HuRI", pad=8)
    clean_ax(axF, grid_axis="x")

    stamp_aligned_letters(fig, [("A", axA_anchor, 0, 0), ("B", axB, 1, 0), ("C", axC, 1, 1), ("D", axD, 1, 2), ("E", axE, 2, 0), ("F", axF, 2, 3)],
                          col_pad={0: 0.062, 1: 0.044, 2: 0.048, 3: 0.064}, row_pad=0.014)
    save_fig(fig, "fig6_mechanistic_umap_cases", pdf_dpi=200)


def main() -> None:
    t0 = time.time()
    npz = dict(np.load(RES / "plot_data_rich.npz"))
    ds_npz = dict(np.load(RES / "downstream_cache.npz"))
    cases = load_json("case_studies.json")
    cv_bp = load_json("clinvar_bioplex_v1.json")

    make_fig2(npz, cases)
    make_fig3(cv_bp)
    make_fig4(ds_npz)
    make_fig5(cv_bp, ds_npz)
    make_fig6(npz, cases)
    print(f"All 5 upgraded HieraPTM-grade figures (Fig 2-6) generated in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
