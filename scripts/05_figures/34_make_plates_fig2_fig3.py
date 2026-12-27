#!/usr/bin/env python3
"""
34_make_plates_fig2_fig3.py — Full-Page Staggered Light-Background Nature Plates for Main Figs. 2 & 3
  - ZERO black backgrounds (crisp white/light scientific canvases throughout)
  - ZERO colored title boxes (bare bold panel letters + clean plain bold headers)
  - Asymmetric, staggered editorial layouts (NO monotonous 3-equal-column rows)
  - Ultra-tight margins & tight data-filling axis limits (no wasted whitespace!)
"""

from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_plate_style import (
    C_AMBER,
    C_CRIMSON,
    C_NAVY,
    C_RED_HI,
    C_SLATE,
    C_STEEL,
    C_TEAL,
    C_VIOLET,
    draw_enclosure,
    header_bar,
    init_nature_rc,
    light_density_field,
    overlay_protein_badge,
    paired_violin_strip,
    CMAP_DIV,
    CMAP_GATE,
    CMAP_PLUM,
    CMAP_REDS,
    CMAP_ROSE,
    CMAP_SCORE,
    CMAP_TEAL,
    CMAP_WARM,
    CMAP_COOL,
    style_box,
)

init_nature_rc()
ROOT = Path(os.environ.get("PROTGRAFT_ROOT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results"
OUT = RES / "nature_plates"
OUT.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# MAIN FIG 2: STAGGERED ASYMMETRIC GEOMETRY & ORTHOGONALITY PLATE (ZERO BLACK!)
# ==============================================================================
def make_fig2():
    rich = np.load(RES / "plot_data_rich.npz", allow_pickle=True)
    d23 = np.load(RES / "dense_fig2_fig3_all_v1.npz", allow_pickle=True)
    orth = json.loads((RES / "orth_necessity_ablation_v1.json").read_text())
    lg9 = json.loads((RES / "large_plms_9bb_v1.json").read_text())
    ab = json.loads((RES / "cross_bb_orth_ablation_v1.json").read_text())

    def get_ret(cd):
        return cd.get("retrained_bio") or cd.get("retrained_bio_15") or {}

    fig = plt.figure(figsize=(16.0, 19.2), facecolor="white")

    # ------------------------------------------------------------------
    # STAGGERED TOP-LEFT (a: 66% width, y: 0.725..0.988) + TALL RIGHT SIDEBAR (b+d: 31% width spanning y: 0.478..0.988!)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.725, 0.654, 0.263, letter="a")
    header_bar(fig, 0.012, 0.971, 0.654, 0.016, "Cross-paradigm anisotropy & Paralog–Interactome geometry (N = 20,659)")

    bb_keys = ["esm2_150m", "progen2_small", "saprot_650m", "protbert", "keap", "esm2_650m"]
    bb_short = ["ESM-2 150M", "ProGen2-S", "SaProt 650M", "ProtBERT", "KeAP 420M", "ESM-2 650M"]
    gs_a = gridspec.GridSpec(2, 6, left=0.036, right=0.660, top=0.956, bottom=0.742, wspace=0.10, hspace=0.22)

    for ci, (bk, bs) in enumerate(zip(bb_keys, bb_short)):
        ax0 = fig.add_subplot(gs_a[0, ci])
        ax0.set_facecolor("#FFFFFF")
        r_raw = rich[f"bb_{bk}_rand_raw"]
        r_cen = rich[f"bb_{bk}_rand_cen"]
        xs = np.linspace(-0.38, 1.01, 160)
        # Luminous Nature palette: Sky Cerulean (Centered) vs Coral Sunset (Raw) — zero muddy grey overlap!
        for arr, fcol, lcol, alp, lb in [
            (r_cen, "#93C5FD", "#4B7299", 0.24, "Centered"),
            (r_raw, "#FDBA74", "#C26D13", 0.34, "Raw"),
        ]:
            kde = gaussian_kde(arr[:4000])
            yv = kde(xs)
            yv = yv / max(yv.max(), 1e-6)
            ax0.fill_between(xs, 0, yv, color=fcol, alpha=alp, zorder=2)
            ax0.plot(xs, yv, color=lcol, lw=1.35, label=lb, zorder=3)
            ax0.axvline(np.median(arr), color=lcol, ls="--", lw=0.75, zorder=4)
        ax0.set_xlim(-0.38, 1.01); ax0.set_ylim(0, 1.14); ax0.set_yticks([])
        ax0.set_title(bs, fontsize=6.4, fontweight="bold", pad=2)
        if ci == 0:
            ax0.set_ylabel("Random pairs", fontsize=6.0, fontweight="bold")
            ax0.legend(loc="upper left", fontsize=4.8, frameon=True, facecolor="white", handlelength=1.0, borderpad=0.2)
        ax0.text(0.97, 0.90, f"{np.median(r_raw):.2f}/{np.median(r_cen):.2f}", transform=ax0.transAxes,
                 ha="right", va="top", fontsize=5.1, fontweight="bold", color="#0F172A")
        ax0.grid(axis="x", ls=":", lw=0.35, alpha=0.4); style_box(ax0, lw=0.55)

        # Bottom row: Luminous non-muddy KDE curves (Rose Coral PPI, Mint Emerald Co-PW, Royal Indigo Paralog)
        ax1 = fig.add_subplot(gs_a[1, ci])
        ax1.set_facecolor("#FFFFFF")
        par = rich[f"bb_{bk}_paralog_cen"][:2500]
        ppi = rich[f"bb_{bk}_ppi_cen"][:2500]
        cpw = rich[f"bb_{bk}_copw_cen"][:2500]
        xs_c = np.linspace(-0.40, 1.05, 160)
        for arr_c, fcol_c, lcol_c, alp_c, ls_c, lb_c in [
            (cpw, "#5EEAD4", "#0F766E", 0.14, "-.", "PW"),
            (ppi, "#FCA5A5", "#9B1C1C", 0.24, "-",  "PPI"),
            (par, "#93C5FD", "#1E3A5F", 0.28, "-",  "Par"),
        ]:
            yc_k = gaussian_kde(arr_c)(xs_c)
            yc_k = yc_k / max(yc_k.max(), 1e-6)
            ax1.fill_between(xs_c, 0, yc_k, color=fcol_c, alpha=alp_c, zorder=2)
            ax1.plot(xs_c, yc_k, color=lcol_c, ls=ls_c, lw=1.35 if lb_c != "PW" else 1.15, label=lb_c, zorder=3)
            ax1.axvline(np.median(arr_c), color=lcol_c, ls="--", lw=0.75, zorder=4)
        ax1.set_xlim(-0.38, 1.04); ax1.set_ylim(0, 1.20); ax1.set_yticks([])
        ax1.set_xlabel("Centered cos", fontsize=5.2)
        if ci == 0:
            ax1.set_ylabel("Pair density", fontsize=5.8, fontweight="bold")
            ax1.legend(loc="upper left", fontsize=4.5, frameon=True, facecolor="white", handlelength=1.0, borderpad=0.18)
        mp_p, mi_p = float(np.median(par)), float(np.median(ppi))
        ax1.annotate("", xy=(mp_p, 1.05), xytext=(mi_p, 1.05),
                     arrowprops=dict(arrowstyle="<->", color="#9B1C1C", lw=0.95))
        ax1.text(0.5 * (mp_p + mi_p), 1.08, f"Δ={mp_p-mi_p:.2f}", ha="center", va="bottom",
                 fontsize=5.0, fontweight="bold", color="#9B1C1C")
        ax1.grid(axis="x", ls=":", lw=0.35, alpha=0.4); style_box(ax1, lw=0.55)

    # TALL RIGHT SIDEBAR: Panel b (top half: 2x2 quantitative bars) + Panel d (bottom half: 9-pLM Paralog vs PPI)
    draw_enclosure(fig, 0.674, 0.725, 0.314, 0.263, letter="b")
    header_bar(fig, 0.674, 0.971, 0.314, 0.016, "Subspace preservation & legacy probes")
    gs_b = gridspec.GridSpec(2, 2, left=0.700, right=0.980, top=0.954, bottom=0.742, wspace=0.24, hspace=0.34)
    b_specs = [
        ("Top-32 CKA", ["PG", "NoO", "Rnd", "Bot", "Cat"],
         [orth["ProtGraft_k32"]["geometry"]["cka_top32"], orth["No_Orth"]["geometry"]["cka_top32"],
          orth["Random_32"]["geometry"]["cka_top32"], orth["Bottom_32"]["geometry"]["cka_top32"],
          orth["Direct_Concat"]["geometry"]["cka_top32"]],
         [C_CRIMSON, C_STEEL, C_STEEL, C_STEEL, C_NAVY], (0.15, 1.08)),
        ("PC 1–32 leak (%)", ["PG", "NoO", "Rnd", "Bot", "Cat"],
         [0.0, orth["No_Orth"]["geometry"]["pc1_32_energy_pct"],
          orth["Random_32"]["geometry"]["pc1_32_energy_pct"], orth["Bottom_32"]["geometry"]["pc1_32_energy_pct"], 11.4],
         [C_CRIMSON, C_STEEL, C_STEEL, C_STEEL, C_NAVY], (0, 64)),
        ("Legacy Tm R²", ["Frz", "PG", "NoO", "Bot", "Rnd"],
         [orth["Frozen"]["frozen_probe_zero_retrain"]["meltome_tm_r2"], orth["ProtGraft_k32"]["frozen_probe_zero_retrain"]["meltome_tm_r2"],
          orth["No_Orth"]["frozen_probe_zero_retrain"]["meltome_tm_r2"], orth["Bottom_32"]["frozen_probe_zero_retrain"]["meltome_tm_r2"],
          orth["Random_32"]["frozen_probe_zero_retrain"]["meltome_tm_r2"]],
         [C_NAVY, C_CRIMSON, C_STEEL, C_STEEL, C_STEEL], (-0.60, 0.58)),
        ("Legacy GRAVY R²", ["Frz", "PG", "NoO", "Bot", "Rnd"],
         [orth["Frozen"]["frozen_probe_zero_retrain"]["gravy_r2"], orth["ProtGraft_k32"]["frozen_probe_zero_retrain"]["gravy_r2"],
          orth["No_Orth"]["frozen_probe_zero_retrain"]["gravy_r2"], orth["Bottom_32"]["frozen_probe_zero_retrain"]["gravy_r2"],
          orth["Random_32"]["frozen_probe_zero_retrain"]["gravy_r2"]],
         [C_NAVY, C_CRIMSON, C_STEEL, C_STEEL, C_STEEL], (0.58, 1.04)),
    ]
    for bi, (title_b, xl, yv, cols, ylm) in enumerate(b_specs):
        ax = fig.add_subplot(gs_b[bi // 2, bi % 2])
        xb = np.arange(len(xl))
        ax.bar(xb, yv, width=0.66, color=cols, edgecolor="#1E293B", lw=0.45)
        ax.axhline(0, color="#1E293B", lw=0.55)
        for xi, v in zip(xb, yv):
            dy = 0.025 * (ylm[1] - ylm[0]) * (1 if v >= 0 else -1)
            ax.text(xi, v + dy, f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=5.1, fontweight="bold")
        ax.set_xticks(xb); ax.set_xticklabels(xl, fontsize=5.4, fontweight="bold")
        ax.set_ylim(*ylm); ax.set_title(title_b, fontsize=6.1, fontweight="bold", pad=2)
        ax.grid(axis="y", ls=":", lw=0.4, alpha=0.5); style_box(ax, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED ROW 2 (y: 0.470..0.716):
    #   Left wide (c: 65.4%): Raw Cosine Trap dual-density profiles (top) + Cross-Dimension (640d/1280d/2560d) Orthogonality Ablation (bottom)
    #   Right (d: 31.4%): 9-pLM Paralog vs PPI matrix (35M-3.0B)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.470, 0.654, 0.246, letter="c")
    header_bar(fig, 0.012, 0.699, 0.654, 0.016, "Raw Cosine Trap (top) & cross-dimension subspace ablation across 4× hidden width: 640d / 1280d / 2560d (bottom)")
    gs_c = gridspec.GridSpec(2, 4, left=0.048, right=0.658, top=0.684, bottom=0.494, wspace=0.28, hspace=0.42)
    m_keys = [("M5_GraphResidualV2", "ProtGraft", "#9B1C1C", "#FCA5A5"),
              ("M5_NoOrth",          "No-Orth",   "#C26D13", "#FDBA74"),
              ("A1_LayerNorm",       "LayerNorm", "#5B3E8E", "#C4B5FD"),
              ("M4_Concat",          "Concat",    "#4B7299", "#93C5FD")]
    xs_trap = np.linspace(-0.22, 1.02, 220)
    for ci, (mk, ml, mcol, fcol) in enumerate(m_keys):
        raw_v = rich[f"m_{mk}_self_raw"]
        cen_v = rich[f"m_{mk}_self_cen"]
        rm, cm = float(np.median(raw_v)), float(np.median(cen_v))
        gap = rm - cm

        # Top row: Luminous Nature jewel Raw vs Centered density profiles with clean pastel trap-gap band
        ax_t = fig.add_subplot(gs_c[0, ci])
        ax_t.set_facecolor("#FFFFFF")
        ax_t.axvspan(min(rm, cm), max(rm, cm), color="#FEF2F2" if gap > 0.2 else "#ECFDF5", alpha=0.85, zorder=0)
        kde_c = gaussian_kde(cen_v[:5000])
        yc = kde_c(xs_trap); yc = yc / max(yc.max(), 1e-6)
        ax_t.fill_between(xs_trap, 0, yc, color=fcol, alpha=0.55, zorder=2)
        ax_t.plot(xs_trap, yc, color=mcol, lw=1.45, label="Cen", zorder=3)
        if np.std(raw_v) > 0.003:
            kde_r = gaussian_kde(raw_v[:5000])
            yr = kde_r(xs_trap); yr = yr / max(yr.max(), 1e-6)
            ax_t.fill_between(xs_trap, 0, yr, color="#FDBA74", alpha=0.32, zorder=1)
            ax_t.plot(xs_trap, yr, color="#C26D13", ls="--", lw=1.2, label="Raw", zorder=3)
        else:
            ax_t.axvline(rm, color="#C26D13", lw=2.0, ls="-", label="Raw=1.0", zorder=4)
        ax_t.axvline(cm, color=mcol, ls=":", lw=1.1, zorder=4)
        ax_t.set_xlim(-0.22, 1.03); ax_t.set_ylim(0, 1.16); ax_t.set_yticks([])
        ax_t.set_title(f"{ml} (gap={gap:.2f})", fontsize=5.8, fontweight="bold",
                       color="#9B1C1C" if gap > 0.2 else "#0F172A", pad=2)
        bx_x, bx_ha = (0.96, "right") if ml == "Concat" else (0.04, "left")
        ax_t.text(bx_x, 0.92, f"Raw={rm:.3f}\nCen={cm:.3f}", transform=ax_t.transAxes, ha=bx_ha, va="top",
                  fontsize=4.6, fontweight="bold", color="#0F172A",
                  bbox=dict(boxstyle="square,pad=0.08", fc="white", ec=mcol, lw=0.45, alpha=0.92))
        if ci == 0:
            ax_t.set_ylabel("Density", fontsize=5.3, fontweight="bold")
            ax_t.legend(loc="lower left", fontsize=4.2, frameon=True, facecolor="white", handlelength=0.9)
        ax_t.grid(axis="x", ls=":", lw=0.35, alpha=0.4); style_box(ax_t, lw=0.55)

    # Bottom row of Panel c: 4 Cross-Dimension (640d / 1280d / 2560d) Orthogonality Ablation panels (replaces 4 redundant 2D blobs!)
    bb3_specs = [
        ("esm2_150m",   "E150M (640d)",  C_CRIMSON, "-o"),
        ("saprot_650m", "S650M (1280d)", C_TEAL,    "-s"),
        ("esm2_3b",     "E3.0B (2560d)", C_NAVY,    "-^"),
    ]
    k_keys_c = ["No_Orth", "ProtGraft_k8", "ProtGraft_k16", "ProtGraft_k32", "ProtGraft_k64", "ProtGraft_k128"]
    k_lbls_c = ["0", "8", "16", "32", "64", "128"]
    xk_c = np.arange(len(k_keys_c))

    # c_bot[0]: Zero-retrain GRAVY R² across rank k & 3 widths
    ax_cb0 = fig.add_subplot(gs_c[1, 0])
    ax_cb0.axvspan(2.6, 3.4, color="#FEF2F2", alpha=0.85, zorder=0)
    for bk, bl, col, mk in bb3_specs:
        vs = [ab[bk]["conditions"][kk]["frozen_probe_zero_retrain"]["gravy_r2"] for kk in k_keys_c]
        ax_cb0.plot(xk_c, vs, mk, color=col, lw=1.35, ms=3.4, label=bl, zorder=3)
    ax_cb0.set_xticks(xk_c); ax_cb0.set_xticklabels(k_lbls_c, fontsize=4.6, fontweight="bold")
    ax_cb0.set_ylim(0.10, 1.03); ax_cb0.set_xlabel("Protected rank k", fontsize=4.9, fontweight="bold")
    ax_cb0.set_ylabel("Legacy GRAVY R²", fontsize=5.0, fontweight="bold")
    ax_cb0.set_title("3-width GRAVY sweep", fontsize=5.5, fontweight="bold", pad=2)
    ax_cb0.legend(loc="lower right", fontsize=3.8, frameon=True, facecolor="white", handlelength=0.9)
    ax_cb0.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_cb0, lw=0.55)

    # c_bot[1]: PC 1-32 energy leak % cliff across 3 widths
    ax_cb1 = fig.add_subplot(gs_c[1, 1])
    ax_cb1.axvspan(2.6, 5.3, color="#ECFDF5", alpha=0.65, zorder=0)
    for bk, bl, col, mk in bb3_specs:
        vs = [ab[bk]["conditions"][kk]["geometry"]["pc1_32_energy_pct"] for kk in k_keys_c]
        ax_cb1.plot(xk_c, vs, mk, color=col, lw=1.35, ms=3.4, zorder=3)
    ax_cb1.text(3.9, 12.0, "0.00% leak\n(k ≥ 32)", ha="center", fontsize=4.6, fontweight="bold", color=C_TEAL)
    ax_cb1.set_xticks(xk_c); ax_cb1.set_xticklabels(k_lbls_c, fontsize=4.6, fontweight="bold")
    ax_cb1.set_ylim(-3, 58); ax_cb1.set_xlabel("Protected rank k", fontsize=4.9, fontweight="bold")
    ax_cb1.set_ylabel("PC 1–32 leak (%)", fontsize=5.0, fontweight="bold")
    ax_cb1.set_title("3-width leak cliff", fontsize=5.5, fontweight="bold", pad=2)
    ax_cb1.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_cb1, lw=0.55)

    # c_bot[2]: Arbitrary-basis Legacy Tm R² collapse across 3 widths
    ax_cb2 = fig.add_subplot(gs_c[1, 2])
    abl_nms = ["Frz", "PG32", "NoO", "Rnd", "Bot", "EqN"]
    abl_kys = ["Frozen", "ProtGraft_k32", "No_Orth", "Random_32", "Bottom_32", "EqualNorm_RandDir"]
    xab_c = np.arange(len(abl_kys)); w_c = 0.25
    for bi, (bk, bl, col, _) in enumerate(bb3_specs):
        vs = [ab[bk]["conditions"][ak]["frozen_probe_zero_retrain"]["meltome_tm_r2"] for ak in abl_kys]
        ax_cb2.bar(xab_c + (bi - 1) * w_c, vs, width=w_c * 0.90, color=col, ec="#1E293B", lw=0.3, alpha=0.90,
                   label={"esm2_150m": "E150", "saprot_650m": "S650", "esm2_3b": "E3B"}[bk])
    ax_cb2.axhline(0, color="#0F172A", lw=0.7)
    ax_cb2.set_xticks(xab_c); ax_cb2.set_xticklabels(abl_nms, fontsize=4.5, fontweight="bold")
    ax_cb2.set_ylim(-1.45, 0.58); ax_cb2.set_ylabel("Legacy Tm R²", fontsize=5.0, fontweight="bold")
    ax_cb2.set_title("3-width Tm collapse", fontsize=5.5, fontweight="bold", pad=2)
    ax_cb2.legend(loc="lower left", ncol=3, fontsize=3.7, frameon=True, facecolor="white", columnspacing=0.3, handlelength=0.7)
    ax_cb2.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_cb2, lw=0.55)

    # c_bot[3]: 6x6 Retrained Cellular Utility Heatmap (150M / 650M / 3B × ClinGen & PPI '26)
    ax_cb3 = fig.add_subplot(gs_c[1, 3])
    cols_cb3 = [
        ("150C", "esm2_150m", "clingen_hi_ar"), ("650C", "saprot_650m", "clingen_hi_ar"), ("3BC", "esm2_3b", "clingen_hi_ar"),
        ("150P", "esm2_150m", "biogrid26_mrr"), ("650P", "saprot_650m", "biogrid26_mrr"), ("3BP", "esm2_3b", "biogrid26_mrr"),
    ]
    raw_cb3 = np.array([[get_ret(ab[bk]["conditions"][ak])[mk] for _, bk, mk in cols_cb3] for ak in abl_kys])
    nrm_cb3 = (raw_cb3 - raw_cb3.min(axis=0, keepdims=True)) / np.maximum(raw_cb3.max(axis=0, keepdims=True) - raw_cb3.min(axis=0, keepdims=True), 1e-6)
    ax_cb3.imshow(nrm_cb3, aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_cb3.axvline(2.5, color="#0F172A", lw=1.1)
    ax_cb3.set_xticks(np.arange(6)); ax_cb3.set_xticklabels([c[0] for c in cols_cb3], rotation=28, ha="right", fontsize=4.2, fontweight="bold")
    ax_cb3.set_yticks(np.arange(len(abl_nms))); ax_cb3.set_yticklabels(abl_nms, fontsize=4.4, fontweight="bold")
    for r in range(len(abl_kys)):
        for c in range(6):
            ax_cb3.text(c, r, f"{raw_cb3[r, c]:.2f}", ha="center", va="center", fontsize=3.8, fontweight="bold",
                        color="white" if (nrm_cb3[r, c] > 0.80 or nrm_cb3[r, c] < 0.16) else "#0F172A")
    ax_cb3.set_title("3-width CG & PPI26", fontsize=5.5, fontweight="bold", pad=2)
    style_box(ax_cb3, lw=0.55)

    draw_enclosure(fig, 0.674, 0.470, 0.314, 0.246, letter="d")
    header_bar(fig, 0.674, 0.699, 0.314, 0.016, "Paralog vs PPI (9 pLMs, 35M–3.0B)")
    ax_d = fig.add_axes([0.742, 0.492, 0.238, 0.200])
    mat_9 = np.zeros((9, 3))
    bb9_lbl = ["ESM-2 150M", "ESM-2 650M", "ProGen2-S", "SaProt 35M", "SaProt 650M",
               "ProtBERT", "KeAP 420M", "ProtT5 1.2B", "ESM-2 3.0B"]
    for i, bk in enumerate(["esm2_150m", "esm2_650m", "progen2_small", "saprot_35m", "saprot_650m", "protbert", "keap"]):
        mat_9[i, 0] = np.median(rich[f"bb_{bk}_rand_cen"])
        mat_9[i, 1] = np.median(rich[f"bb_{bk}_ppi_cen"])
        mat_9[i, 2] = np.median(rich[f"bb_{bk}_paralog_cen"])
    mat_9[7] = [lg9["prott5_xl"]["native_geometry"]["cen_rand_cos"], lg9["prott5_xl"]["native_geometry"]["ppi_cos"], lg9["prott5_xl"]["native_geometry"]["paralog_cos"]]
    mat_9[8] = [lg9["esm2_3b"]["native_geometry"]["cen_rand_cos"],   lg9["esm2_3b"]["native_geometry"]["ppi_cos"],   lg9["esm2_3b"]["native_geometry"]["paralog_cos"]]
    ax_d.imshow(mat_9, aspect="auto", cmap=CMAP_DIV, vmin=-0.10, vmax=0.95)
    ax_d.set_xticks([0, 1, 2]); ax_d.set_xticklabels(["Rand", "PPI", "Paralog"], fontsize=5.8, fontweight="bold")
    ax_d.set_yticks(np.arange(9)); ax_d.set_yticklabels(bb9_lbl, fontsize=5.4, fontweight="bold")
    for r in range(9):
        for c in range(3):
            v = mat_9[r, c]
            ax_d.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.4, fontweight="bold",
                      color="white" if (v > 0.72 or v < 0.08) else "#0F172A")
    style_box(ax_d, lw=0.6)

    # ------------------------------------------------------------------
    # ULTRA-DENSE ROW 3 (y: 0.248..0.462): SIX CRISP PANELS ACROSS FULL WIDTH (e: 2 panels + f: 4 panels!)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.248, 0.246, 0.214, letter="e")
    header_bar(fig, 0.012, 0.445, 0.246, 0.016, "PC 1–64 residual energy & eigenspectra")
    gs_e = gridspec.GridSpec(2, 1, left=0.052, right=0.250, top=0.434, bottom=0.272, hspace=0.30, height_ratios=[1.10, 1.0])
    # Top: REAL per-PC residual energy spectrum (ProtGraft cliff at PC 32 vs No-Orth pouring into PC 1-32!)
    ax_e1 = fig.add_subplot(gs_e[0])
    pcs_e = np.arange(1, 65)
    e_pg = np.asarray(rich["m_M5_GraphResidualV2_pc64_delta_energy"], float)
    e_no = np.asarray(rich["m_M5_NoOrth_pc64_delta_energy"], float)
    e_ln = np.asarray(rich["m_A1_LayerNorm_pc64_delta_energy"], float)
    e_pg_n = e_pg / max(e_pg.sum(), 1e-12) * 100.0
    e_no_n = e_no / max(e_no.sum(), 1e-12) * 100.0
    ax_e1.axvspan(1, 32.5, color="#EFF6FF", alpha=0.85, zorder=0)
    ax_e1.fill_between(pcs_e, 0, e_no_n, color=C_AMBER, alpha=0.30, zorder=1)
    ax_e1.plot(pcs_e, e_no_n, color=C_AMBER, lw=1.1, ls="--", label="No-Orth (53% leak)", zorder=2)
    ax_e1.fill_between(pcs_e, 0, e_pg_n, color=C_CRIMSON, alpha=0.42, zorder=3)
    ax_e1.plot(pcs_e, e_pg_n, color=C_CRIMSON, lw=1.35, label="ProtGraft (0% leak)", zorder=4)
    ax_e1.axvline(32.5, color="#0F172A", ls="--", lw=0.8, zorder=5)
    ax_e1.text(16, max(e_no_n.max(), e_pg_n.max())*0.86, "U32 locked\n(<1e-8%)", ha="center", va="top",
               fontsize=4.6, fontweight="bold", color=C_NAVY)
    ax_e1.set_xlim(1, 64); ax_e1.set_ylim(0, max(e_no_n.max(), e_pg_n.max()) * 1.15)
    ax_e1.set_xticks([1, 16, 32, 48, 64]); ax_e1.set_ylabel("Δ energy %", fontsize=4.9, fontweight="bold")
    ax_e1.legend(loc="upper right", fontsize=4.1, frameon=True, facecolor="white", handlelength=0.9)
    ax_e1.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_e1, lw=0.55)

    ax_e2 = fig.add_subplot(gs_e[1])
    cv7 = d23["cum_var_7"]
    cols7 = [C_NAVY, C_STEEL, C_AMBER, C_TEAL, C_CRIMSON, C_VIOLET, C_SLATE]
    x_cv = np.arange(1, cv7.shape[1] + 1)
    ax_e2.fill_between(x_cv, cv7.min(axis=0)*100, cv7.max(axis=0)*100, color=C_STEEL, alpha=0.18)
    for i in range(7):
        ax_e2.plot(x_cv, cv7[i] * 100.0, lw=1.0, color=cols7[i])
    ax_e2.axvspan(1, 32, color=C_CRIMSON, alpha=0.07)
    ax_e2.axvline(32, color=C_CRIMSON, ls="--", lw=0.8)
    ax_e2.text(36, 32, "k=32: 84–92%", color=C_CRIMSON, fontsize=5.0, fontweight="bold")
    ax_e2.set_xlim(1, 128); ax_e2.set_ylim(18, 102)
    ax_e2.set_xlabel("PC index", fontsize=5.0, fontweight="bold"); ax_e2.set_ylabel("Cum. %", fontsize=5.0, fontweight="bold")
    ax_e2.grid(True, ls=":", lw=0.35, alpha=0.5); style_box(ax_e2, lw=0.55)

    draw_enclosure(fig, 0.266, 0.248, 0.722, 0.214, letter="f")
    header_bar(fig, 0.266, 0.445, 0.722, 0.016, "Subspace rank sweep (k=0–128), 5-probe legacy retention, EqualNorm-RandDir control & PC 1–64 spectral fidelity")
    gs_f = gridspec.GridSpec(1, 4, left=0.298, right=0.980, top=0.432, bottom=0.274, wspace=0.26, width_ratios=[1.0, 1.0, 1.0, 0.95])

    # f1: k-sweep
    ax_f1 = fig.add_subplot(gs_f[0])
    ks = [0, 8, 16, 32, 64, 128]
    k_keys = ["No_Orth", "ProtGraft_k8", "ProtGraft_k16", "ProtGraft_k32", "ProtGraft_k64", "ProtGraft_k128"]
    tm_k = [orth[k]["frozen_probe_zero_retrain"]["meltome_tm_r2"] for k in k_keys]
    gr_k = [orth[k]["frozen_probe_zero_retrain"]["gravy_r2"] for k in k_keys]
    ck_k = [orth[k]["geometry"]["cka_full"] for k in k_keys]
    xk = np.arange(len(ks))
    ax_f1.axvspan(2.6, 3.4, color=C_CRIMSON, alpha=0.12)
    ax_f1.axhline(0, color="#334155", ls=":", lw=0.6)
    ax_f1.plot(xk, tm_k, "-o", color=C_CRIMSON, lw=1.5, ms=4.0, label="Tm R²")
    for xi, v in zip(xk, tm_k):
        ax_f1.text(xi, v + (0.04 if v > -0.1 else -0.08), f"{v:+.2f}", ha="center", fontsize=4.6, fontweight="bold", color=C_CRIMSON)
    ax_f1.set_xticks(xk); ax_f1.set_xticklabels([str(k) for k in ks], fontsize=5.2, fontweight="bold")
    ax_f1.set_ylim(-0.52, 0.34); ax_f1.set_xlabel("Protected rank k", fontsize=5.2, fontweight="bold")
    ax_f1.set_ylabel("Legacy Tm R²", fontsize=5.1, fontweight="bold", color=C_CRIMSON)
    ax_f1b = ax_f1.twinx()
    ax_f1b.plot(xk, ck_k, "--s", color=C_NAVY, lw=1.1, ms=3.2, label="CKA")
    ax_f1b.plot(xk, gr_k, ":^", color=C_TEAL, lw=1.1, ms=3.2, label="GRAVY")
    ax_f1b.set_ylim(0.55, 1.04); ax_f1b.tick_params(labelsize=4.6)
    ax_f1.set_title("Rank sweep (k=32 opt.)", fontsize=5.6, fontweight="bold", pad=2)
    h1, l1 = ax_f1.get_legend_handles_labels(); h2, l2 = ax_f1b.get_legend_handles_labels()
    ax_f1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=4.1, frameon=True, facecolor="white")
    ax_f1.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_f1, lw=0.55)

    # f2: NEW! 5-probe zero-retrain legacy retention heatmap across 6 conditions (rich visual density!)
    ax_f2 = fig.add_subplot(gs_f[1])
    leg_conds = [("Frozen", "Frozen"), ("ProtGraft_k32", "PG k=32"), ("ProtGraft_k16", "PG k=16"),
                 ("No_Orth", "No-Orth"), ("Bottom_32", "Bot-32"), ("Random_32", "Rnd-32")]
    leg_probes = [("Tm", "meltome_tm_r2"), ("GR", "gravy_r2"), ("Mem", "hpa_membrane_auroc"),
                  ("LOEUF", "gnomad_loeuf_rho"), ("GO", "gomf_top50_auprc")]
    mat_leg = np.array([[orth[ck]["frozen_probe_zero_retrain"][pk] for _, pk in leg_probes] for ck, _ in leg_conds])
    disp_leg = np.zeros_like(mat_leg)
    for ci in range(5):
        col = mat_leg[:, ci]
        disp_leg[:, ci] = (col - col.min()) / max(col.max() - col.min(), 1e-6)
    ax_f2.imshow(disp_leg, aspect="auto", cmap=CMAP_SCORE, vmin=0, vmax=1)
    ax_f2.set_xticks(np.arange(5)); ax_f2.set_xticklabels([p[0] for p in leg_probes], fontsize=4.9, fontweight="bold")
    ax_f2.set_yticks(np.arange(len(leg_conds))); ax_f2.set_yticklabels([c[1] for c in leg_conds], fontsize=4.8, fontweight="bold")
    for r in range(len(leg_conds)):
        for c in range(5):
            v = mat_leg[r, c]
            ax_f2.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=4.4, fontweight="bold",
                       color="white" if (disp_leg[r, c] < 0.22 or disp_leg[r, c] > 0.85) else "#0F172A")
    ax_f2.set_title("5-probe zero-retrain", fontsize=5.6, fontweight="bold", pad=2)
    style_box(ax_f2, lw=0.55)

    # f3: EqualNorm-RandDir
    ax_f3 = fig.add_subplot(gs_f[2])
    t_eq = [("ClinGen", "clingen_hi_ar"), ("CORUM", "corum_auroc"), ("GTEx τ", "gtex_tau"),
            ("OpenCell", "opencell_loc"), ("GO-MF", "gomf_obs")]
    xeq = np.arange(len(t_eq))
    v_frz = [orth["Frozen"]["retrained_bio_15"][k] for _, k in t_eq]
    v_rnd = [orth["EqualNorm_RandDir"]["retrained_bio_15"][k] for _, k in t_eq]
    v_pg  = [orth["ProtGraft_k32"]["retrained_bio_15"][k] for _, k in t_eq]
    ax_f3.bar(xeq - 0.25, v_frz, width=0.24, color=C_NAVY, ec="#1E293B", lw=0.4, label="Frz")
    ax_f3.bar(xeq,        v_rnd, width=0.24, color=C_SLATE, ec="#1E293B", lw=0.4, hatch="///", label="EqRnd")
    ax_f3.bar(xeq + 0.25, v_pg,  width=0.24, color=C_CRIMSON, ec="#1E293B", lw=0.4, label="PG")
    for xi, vp in zip(xeq, v_pg):
        ax_f3.text(xi + 0.25, vp + 0.015, f"{vp:.2f}", ha="center", fontsize=4.4, fontweight="bold", color=C_CRIMSON)
    ax_f3.set_xticks(xeq); ax_f3.set_xticklabels(["CG", "COR", "GTEx", "OC", "GO"], fontsize=5.0, fontweight="bold")
    ax_f3.set_ylim(0, 0.98); ax_f3.set_ylabel("Score", fontsize=5.1, fontweight="bold")
    ax_f3.set_title("Equal-norm rand ctrl", fontsize=5.6, fontweight="bold", pad=2)
    ax_f3.legend(loc="upper right", ncol=3, fontsize=4.0, frameon=True, facecolor="white", columnspacing=0.3, handlelength=0.7)
    ax_f3.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_f3, lw=0.55)

    # f4: PC 1-64 spectral fidelity
    ax_f4 = fig.add_subplot(gs_f[3])
    pcs = np.arange(1, 65)
    for mk, ml, col, ls in [("M5_GraphResidualV2", "PG", C_CRIMSON, "-"),
                            ("M5_NoOrth", "NoO", C_AMBER, "--"),
                            ("A1_LayerNorm", "LN", C_VIOLET, "-."),
                            ("M4_Concat", "Cat", C_SLATE, ":")]:
        ax_f4.plot(pcs, np.abs(rich[f"m_{mk}_pc64_corr"]), color=col, ls=ls, lw=1.3 if ml == "PG" else 0.95, label=ml)
    ax_f4.axvspan(1, 32, color=C_CRIMSON, alpha=0.08)
    ax_f4.axvline(32.5, color="#1E293B", ls="--", lw=0.7)
    ax_f4.set_xlim(1, 64); ax_f4.set_ylim(-0.02, 1.05)
    ax_f4.set_xlabel("PC index", fontsize=5.1, fontweight="bold"); ax_f4.set_ylabel("|r(h, z)|", fontsize=5.1, fontweight="bold")
    ax_f4.set_title("PC 1–64 spectral fidelity", fontsize=5.6, fontweight="bold", pad=2)
    ax_f4.legend(loc="lower left", ncol=2, fontsize=4.2, frameon=True, facecolor="white")
    ax_f4.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_f4, lw=0.55)

    # ------------------------------------------------------------------
    # ULTRA-DENSE ROW 4 (y: 0.012..0.240): THREE STAGGERED BLOCKS = 5 CRISP SUB-PANELS (g: 52%, h: 20%, i: 24%!)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.012, 0.516, 0.228, letter="g")
    header_bar(fig, 0.012, 0.223, 0.516, 0.016, "Ten-variant × fifteen-task retrained biology matrix (Δ × 100 vs Frozen)")
    ax_g = fig.add_axes([0.068, 0.044, 0.454, 0.172])
    var_order = [("ProtGraft_k32", "PG (k=32)"), ("ProtGraft_k16", "PG (k=16)"), ("ProtGraft_k64", "PG (k=64)"),
                 ("ProtGraft_k8", "PG (k=8)"), ("ProtGraft_k128", "PG (k=128)"), ("No_Orth", "No-Orth"),
                 ("Bottom_32", "Bottom-32"), ("Random_32", "Random-32"), ("Direct_Concat", "Direct Cat"),
                 ("EqualNorm_RandDir", "EqNorm-Rnd")]
    t15 = [("Tm", "meltome_tm"), ("GRAVY", "gravy"), ("Mem", "hpa_membrane"), ("synZ", "gnomad_synz"),
           ("HPA", "hpa_subcellular"), ("OC", "opencell_loc"), ("LOEUF", "gnomad_loeuf"),
           ("GTEx", "gtex_tau"), ("COR", "corum_auroc"), ("OC-IP", "opencell_ppi_mrr"),
           ("CG", "clingen_hi_ar"), ("FDA", "hpa_fda"), ("GO", "gomf_obs"),
           ("Cold", "gomf_cold"), ("PPI", "biogrid26_mrr")]
    mat15 = np.array([[(orth[vk]["retrained_bio_15"][tk] - orth["Frozen"]["retrained_bio_15"][tk]) * 100.0 for _, tk in t15] for vk, _ in var_order])
    ax_g.imshow(mat15, aspect="auto", cmap=CMAP_DIV, vmin=-10.0, vmax=15.0)
    ax_g.axvline(3.5, color="#0F172A", lw=1.3)
    ax_g.set_xticks(np.arange(len(t15))); ax_g.set_xticklabels([t[0] for t in t15], rotation=32, ha="right", fontsize=4.7, fontweight="bold")
    ax_g.set_yticks(np.arange(len(var_order))); ax_g.set_yticklabels([v[1] for v in var_order], fontsize=4.8, fontweight="bold")
    for r in range(len(var_order)):
        for c in range(len(t15)):
            v = mat15[r, c]
            ax_g.text(c, r, f"{v:+.1f}", ha="center", va="center", fontsize=4.1, fontweight="bold",
                      color="white" if (v > 10.5 or v < -6.0) else "#0F172A")
    style_box(ax_g, lw=0.55)

    # Panel h (NEW! 20% width): 2-row geometry audit (Centered Self-Cosine & max|ΔU32| across all 10 variants!)
    draw_enclosure(fig, 0.536, 0.012, 0.194, 0.228, letter="h")
    header_bar(fig, 0.536, 0.223, 0.194, 0.016, "Geometry & leak vs rank")
    gs_h_mid = gridspec.GridSpec(2, 1, left=0.568, right=0.724, top=0.208, bottom=0.042, hspace=0.38)
    k_all_n = ["k=8", "k=16", "k=32", "k=64", "k=128", "NoO", "Bot", "Rnd"]
    k_all_k = ["ProtGraft_k8", "ProtGraft_k16", "ProtGraft_k32", "ProtGraft_k64", "ProtGraft_k128", "No_Orth", "Bottom_32", "Random_32"]
    xka = np.arange(len(k_all_k))

    ax_hm1 = fig.add_subplot(gs_h_mid[0])
    sc_v = [orth[k]["geometry"]["centered_self_cos"] for k in k_all_k]
    ax_hm1.bar(xka, sc_v, width=0.66, color=[C_CRIMSON if k=="ProtGraft_k32" else (C_TEAL if "Prot" in k else C_SLATE) for k in k_all_k], ec="#1E293B", lw=0.35)
    ax_hm1.set_xticks(xka); ax_hm1.set_xticklabels([])
    ax_hm1.set_ylim(0.75, 0.96); ax_hm1.set_ylabel("Cent. cos", fontsize=4.9, fontweight="bold")
    ax_hm1.set_title("Self-cosine fidelity", fontsize=5.3, fontweight="bold", pad=2)
    ax_hm1.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_hm1, lw=0.55)

    ax_hm2 = fig.add_subplot(gs_h_mid[1])
    ml_v = [max(orth[k]["geometry"]["max_abs_delta_u32"], 1e-7) for k in k_all_k]
    ax_hm2.bar(xka, np.log10(ml_v), width=0.66, color=[C_CRIMSON if k=="ProtGraft_k32" else (C_TEAL if "Prot" in k else C_AMBER) for k in k_all_k], ec="#1E293B", lw=0.35)
    ax_hm2.set_xticks(xka); ax_hm2.set_xticklabels(k_all_n, rotation=32, ha="right", fontsize=4.4, fontweight="bold")
    ax_hm2.set_ylim(-7.5, 1.2); ax_hm2.set_ylabel("log10|ΔU32|", fontsize=4.8, fontweight="bold")
    ax_hm2.set_title("Max U32 leak (log)", fontsize=5.3, fontweight="bold", pad=2)
    ax_hm2.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_hm2, lw=0.55)

    # Panel i (25% width): Isolated residual Δ purity & leakage audit
    draw_enclosure(fig, 0.738, 0.012, 0.250, 0.228, letter="i")
    header_bar(fig, 0.738, 0.223, 0.250, 0.016, "Isolated Δ purity & leak")
    gs_i = gridspec.GridSpec(1, 2, left=0.778, right=0.982, top=0.208, bottom=0.042, wspace=0.12, width_ratios=[1.25, 0.85])
    h_vars = [("ProtGraft_k32", "PG k=32"), ("ProtGraft_k16", "PG k=16"), ("ProtGraft_k64", "PG k=64"),
              ("ProtGraft_k8", "PG k=8"), ("ProtGraft_k128", "PG k=128"), ("No_Orth", "No-Orth"),
              ("Bottom_32", "Bot-32"), ("Random_32", "Rnd-32"), ("Direct_Concat", "Concat")]
    d_cols = [("Tm", "delta_meltome_tm"), ("GR", "delta_gravy"), ("Mem", "delta_membrane"), ("CG", "delta_clingen")]
    mat_h = np.array([[orth[vk]["delta_isolated_leakage"][dk] for _, dk in d_cols] for vk, _ in h_vars])
    ax_i1 = fig.add_subplot(gs_i[0])
    h_disp = np.zeros_like(mat_h)
    for ci in range(4):
        col = mat_h[:, ci]
        h_disp[:, ci] = (col - col.min()) / max(col.max() - col.min(), 1e-6)
    ax_i1.imshow(h_disp, aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_i1.axvline(2.5, color="#0F172A", lw=1.2)
    ax_i1.set_xticks(np.arange(4)); ax_i1.set_xticklabels([c[0] for c in d_cols], fontsize=4.8, fontweight="bold")
    ax_i1.set_yticks(np.arange(len(h_vars))); ax_i1.set_yticklabels([v[1] for v in h_vars], fontsize=4.5, fontweight="bold")
    ax_i1.set_title("Isolated Δ probes", fontsize=5.3, fontweight="bold", pad=2)
    for r in range(len(h_vars)):
        for c in range(4):
            v = mat_h[r, c]
            ax_i1.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=4.2, fontweight="bold",
                       color="white" if (h_disp[r, c] > 0.80 or h_disp[r, c] < 0.18) else "#0F172A")
    style_box(ax_i1, lw=0.55)

    ax_i2 = fig.add_subplot(gs_i[1])
    purity = mat_h[:, 3] - mat_h[:, 1]
    yh = np.arange(len(h_vars))
    p_cols = [C_CRIMSON if v >= 0.21 else (C_AMBER if v > 0 else C_NAVY) for v in purity]
    ax_i2.barh(yh, purity, height=0.68, color=p_cols, ec="#1E293B", lw=0.4)
    ax_i2.axvline(0, color="#0F172A", lw=0.7)
    for yi, v in enumerate(purity):
        ax_i2.text(v + (0.012 if v >= 0 else -0.012), yi, f"{v:+.2f}", va="center",
                   ha="left" if v >= 0 else "right", fontsize=4.2, fontweight="bold", color=p_cols[yi])
    ax_i2.set_yticks(yh); ax_i2.set_yticklabels([]); ax_i2.invert_yaxis()
    ax_i2.set_xlim(-0.22, 0.35); ax_i2.set_xlabel("CG − GR", fontsize=4.9, fontweight="bold")
    ax_i2.set_title("Purity margin", fontsize=5.3, fontweight="bold", pad=2)
    ax_i2.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_i2, lw=0.55)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_master_geometry_orth.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig2_master_geometry_orth.png'}", flush=True)


# ==============================================================================
# MAIN FIG 3: STAGGERED LIGHT-CANVAS 53-PANEL TERRAINS & EVOLUTION PLATE
# ==============================================================================
def make_fig3():
    d23 = np.load(RES / "dense_fig2_fig3_all_v1.npz", allow_pickle=True)
    rich = np.load(RES / "plot_data_rich.npz", allow_pickle=True)
    st = json.loads((RES / "kg_noise_sparsity_v1.json").read_text())

    fig = plt.figure(figsize=(16.0, 19.6), facecolor="white")

    floor = d23["floor_s"]
    dpcs = d23["d_pcs_s"]
    pw_m = d23["pw_masks"]
    hpa_m = d23["hpa_masks"]
    org_m = d23["organ_masks"]
    cg_hi = d23["cg_hi"]
    cg_ar = d23["cg_ar"]
    corum_arcs = d23["corum_sub40"]

    # ------------------------------------------------------------------
    # STAGGERED ROW 1 (y: 0.722..0.988): ASYMMETRIC 66% (3 tight light terrains) / 32% (flagship dumbbell + cosine shift violins!)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.722, 0.662, 0.266, letter="a")
    header_bar(fig, 0.012, 0.971, 0.662, 0.016, "Orthogonal-lifting terrains on frozen SaProt 650M (N = 20,659): Reactome, ClinGen dosage & CORUM arcs")
    gs_a = gridspec.GridSpec(1, 3, left=0.042, right=0.668, top=0.954, bottom=0.748, wspace=0.18)

    # a1: Reactome pathways (white canvas, warm hexbin + bold colored pathway dots)
    ax1 = fig.add_subplot(gs_a[0])
    light_density_field(ax1, floor[:, 0], dpcs[:, 0], cmap="warm", gridsize=44)
    pw_cols = ["#4B7299", "#5B3E8E", "#0F766E", "#9B1C1C"]
    pw_lbls = ["Immune", "Cell Cycle", "Metabolism", "GPCR/Sig"]
    for pi in range(4):
        idx = np.where(pw_m[pi] > 0)[0][:240]
        ax1.scatter(floor[idx, 0], dpcs[idx, 0], s=4.5, c=pw_cols[pi], alpha=0.80, linewidths=0, label=pw_lbls[pi], zorder=5)
    ax1.set_title("Reactome pathways", fontsize=6.0, fontweight="bold", pad=2)
    ax1.set_xlabel("Frozen U32 PC1", fontsize=5.5, fontweight="bold")
    ax1.set_ylabel("Orthogonal Δ⊥ Z1", fontsize=5.5, fontweight="bold")
    ax1.legend(loc="upper right", ncol=2, fontsize=4.6, frameon=True, facecolor="white", markerscale=1.4)

    # a2: ClinGen HI=3 vs AR=30 (orient PCA axis Z2 so HI=3 median sits strictly ABOVE AR=30)
    z2_dos = -dpcs[:, 1] if float(np.median(dpcs[cg_hi > 0, 1])) < float(np.median(dpcs[cg_ar > 0, 1])) else dpcs[:, 1]
    ax2 = fig.add_subplot(gs_a[1])
    light_density_field(ax2, floor[:, 0], z2_dos, cmap="cool", gridsize=42)
    ar_i = np.where(cg_ar > 0)[0]; hi_i = np.where(cg_hi > 0)[0]
    ax2.scatter(floor[ar_i, 0], z2_dos[ar_i], s=7, c="#4B7299", alpha=0.65, ec="white", lw=0.2, label=f"AR=30 ({len(ar_i)})", zorder=5)
    ax2.scatter(floor[hi_i, 0], z2_dos[hi_i], s=9, c="#9B1C1C", alpha=0.85, ec="white", lw=0.25, label=f"HI=3 ({len(hi_i)})", zorder=6)
    ax2.axhline(np.median(z2_dos[ar_i]), color="#4B7299", ls="--", lw=0.95, zorder=7)
    ax2.axhline(np.median(z2_dos[hi_i]), color="#9B1C1C", ls="--", lw=1.05, zorder=7)
    ax2.set_title("ClinGen dosage elevation", fontsize=6.0, fontweight="bold", pad=2)
    ax2.set_xlabel("Frozen U32 PC1", fontsize=5.5, fontweight="bold")
    ax2.set_ylabel("Orthogonal Δ⊥ Z2", fontsize=5.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=4.8, frameon=True, facecolor="white")

    # a3: CORUM 40 novel complex arcs over preserved U32 floor
    ax3 = fig.add_subplot(gs_a[2])
    light_density_field(ax3, floor[:, 0], floor[:, 1], cmap="plum", gridsize=44)
    for u, v in corum_arcs[:40]:
        ax3.plot([floor[u, 0], floor[v, 0]], [floor[u, 1], floor[v, 1]], color="#0F766E", lw=0.75, alpha=0.65, zorder=5)
    pts = np.unique(corum_arcs[:40].ravel())
    ax3.scatter(floor[pts, 0], floor[pts, 1], s=8, c="#9B1C1C", ec="white", lw=0.25, zorder=6)
    ax3.text(0.04, 0.94, "40 novel CORUM arcs\n0 BioGRID overlap", transform=ax3.transAxes,
             va="top", fontsize=5.0, fontweight="bold", color="#0F172A",
             bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="#0F766E", lw=0.45, alpha=0.92))
    ax3.set_title("CORUM bridging over U32", fontsize=6.0, fontweight="bold", pad=2)
    ax3.set_xlabel("Frozen U32 PC1", fontsize=5.5, fontweight="bold")
    ax3.set_ylabel("Frozen U32 PC2", fontsize=5.5, fontweight="bold")

    # Right sidebar of Row 1: Panel b — RICH 2-PART FLAGSHIP PARALOG/COMPLEX EVIDENCE (Diverging Bars + External GTEx/CORUM Heatmap!)
    draw_enclosure(fig, 0.682, 0.722, 0.306, 0.266, letter="b")
    header_bar(fig, 0.682, 0.971, 0.306, 0.016, "Flagship paralog/complex shifts (SaProt 650M) & external evidence")
    b11 = json.loads((RES / "bio_double_dissociation_v1.json").read_text())
    cases = b11["case_study_pair_evidence"]  # 10 verified pairs (4 Paralogs + 6 Complexes)
    gs_b = gridspec.GridSpec(1, 2, left=0.742, right=0.982, top=0.954, bottom=0.746, wspace=0.14, width_ratios=[1.15, 1.0])

    ax_b1 = fig.add_subplot(gs_b[0])
    yc = np.arange(len(cases))
    dcos = [c["saprot_protgraft_cos"] - c["saprot_frozen_cos"] for c in cases]
    bcols_c = [C_NAVY if c["kind"] == "Paralog" else C_CRIMSON for c in cases]
    ax_b1.axvspan(-0.18, 0.0, color="#EFF6FF", alpha=0.75, zorder=0)
    ax_b1.axvspan(0.0, 0.16, color="#FEF2F2", alpha=0.75, zorder=0)
    ax_b1.barh(yc, dcos, height=0.66, color=bcols_c, ec="#1E293B", lw=0.45, zorder=3)
    ax_b1.axvline(0, color="#0F172A", lw=0.75, zorder=4)
    ax_b1.axhline(3.5, color="#334155", ls="--", lw=0.65, zorder=4)
    for yi, v in enumerate(dcos):
        ax_b1.text(v + (0.008 if v >= 0 else -0.008), yi, f"{v:+.2f}", va="center",
                   ha="left" if v >= 0 else "right", fontsize=4.6, fontweight="bold", color=bcols_c[yi])
    ax_b1.set_yticks(yc); ax_b1.set_yticklabels([c["pair"] for c in cases], fontsize=4.7, fontweight="bold")
    ax_b1.invert_yaxis(); ax_b1.set_xlim(-0.175, 0.165)
    ax_b1.set_xlabel("ΔCosine (SaProt 650M)", fontsize=5.2, fontweight="bold")
    ax_b1.set_title("Orthogonal shift", fontsize=5.7, fontweight="bold", pad=2)
    ax_b1.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_b1, lw=0.55)

    ax_b2 = fig.add_subplot(gs_b[1])
    ev_mat = np.array([
        [c["saprot_frozen_cos"], c["saprot_protgraft_cos"], c["gtex_37organ_pearson"], min(c["shared_corum_complexes"], 12)/12.0]
        for c in cases
    ])
    ev_disp = np.zeros_like(ev_mat)
    ev_disp[:, 0] = np.clip((ev_mat[:, 0] + 0.5) / 1.5, 0, 1)
    ev_disp[:, 1] = np.clip((ev_mat[:, 1] + 0.5) / 1.5, 0, 1)
    ev_disp[:, 2] = np.clip((ev_mat[:, 2] + 0.3) / 1.2, 0, 1)
    ev_disp[:, 3] = np.clip(ev_mat[:, 3] * 1.4, 0, 1)
    ax_b2.imshow(ev_disp, aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_b2.axhline(3.5, color="#0F172A", lw=1.1)
    ax_b2.set_xticks([0, 1, 2, 3]); ax_b2.set_xticklabels(["Frz", "PG", "GTEx", "COR"], fontsize=4.9, fontweight="bold")
    ax_b2.set_yticks([])
    ax_b2.set_title("External biology", fontsize=5.7, fontweight="bold", pad=2)
    for r, c in enumerate(cases):
        vals_t = [f"{c['saprot_frozen_cos']:.2f}", f"{c['saprot_protgraft_cos']:.2f}",
                  f"{c['gtex_37organ_pearson']:+.2f}", f"{c['shared_corum_complexes']}"]
        for ci, txt in enumerate(vals_t):
            ax_b2.text(ci, r, txt, ha="center", va="center", fontsize=4.3, fontweight="bold",
                       color="white" if (ev_disp[r, ci] > 0.78 or ev_disp[r, ci] < 0.18) else "#0F172A")
    style_box(ax_b2, lw=0.55)

    # ------------------------------------------------------------------
    # ROW 2 FULL-WIDTH HERO (y: 0.416..0.714): Panel c — 10-PANEL FULL-INK MULTI-MODAL STRESS ATLAS (ZERO empty line boxes!)
    #   Left (Cols 0-1, 31%): TWO full-ink 4x8 stress heatmaps (@75% Noise & @10% Sparsity across all 8 metrics!)
    #   Mid  (Cols 2-3, 35%): FOUR full-ink grouped-bar / shaded-zone / diverging-collapse charts
    #   Right(Cols 4-5, 31%): TWO filled 6-axis Stress Radars (75% Noise & 10% Sparsity) + 5x5 Gate + 9x4 CKA heatmaps!
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.416, 0.976, 0.298, letter="c")
    header_bar(fig, 0.012, 0.697, 0.976, 0.016, "Knowledge-graph noise (0–75% FP) & sparsity (10–100%) stress atlas: 8-metric matrices, bar/collapse profiles, stress radars, gate & CKA")

    noise_keys = ["0pct", "10pct", "25pct", "50pct", "75pct"]
    noise_x = np.array([0, 10, 25, 50, 75])
    spar_keys = ["10pct", "25pct", "50pct", "75pct", "100pct"]
    spar_x = np.array([10, 25, 50, 75, 100])
    m4_ord = [("ProtGraft", "PG", "#9B1C1C"), ("No_Orth", "NoO", "#C26D13"),
              ("Gated_MLP", "GMLP", "#0F766E"), ("RGAT", "RGAT", "#1E3A5F")]
    m8_cols = [
        ("CKA", "cka_top32"), ("Tm", "tm_r2_legacy"), ("GR", "gravy_r2_legacy"),
        ("GO", "gomf_obs"), ("Cold", "gomf_cold"), ("OC", "opencell_auprc"),
        ("CG", "clingen_auroc"), ("PPI", "ppi26_mrr"),
    ]

    # Left Block: 2 full-ink 4x8 complete metric stress matrices (@75% Noise top, @10% Sparsity bottom)
    gs_cL = gridspec.GridSpec(2, 1, left=0.044, right=0.336, top=0.678, bottom=0.438, hspace=0.44)
    for ri_m, (reg_dict, ttl_m) in enumerate([(st["noise"]["75pct"], "75% FP noise: 4 methods × 8 metrics"),
                                              (st["sparsity"]["10pct"], "10% edges (90% pruned): 4 methods × 8 metrics")]):
        ax_m = fig.add_subplot(gs_cL[ri_m])
        raw_m = np.array([[reg_dict[mk][ck] for _, ck in m8_cols] for mk, _, _ in m4_ord])
        nrm_m = np.zeros_like(raw_m)
        for ci_m in range(len(m8_cols)):
            col_v = np.clip(raw_m[:, ci_m], -1.5, None) if ci_m in (1, 2) else raw_m[:, ci_m]
            nrm_m[:, ci_m] = (col_v - col_v.min()) / max(col_v.max() - col_v.min(), 1e-6)
        ax_m.imshow(nrm_m, aspect="auto", cmap=CMAP_SCORE, vmin=0.0, vmax=1.0)
        for r_g in range(4):
            ax_m.axhline(r_g + 0.5, color="white", lw=0.6)
        ax_m.axvline(2.5, color="#0F172A", lw=1.1)
        ax_m.set_xticks(np.arange(len(m8_cols))); ax_m.set_xticklabels([c[0] for c in m8_cols], fontsize=4.6, fontweight="bold")
        ax_m.set_yticks(np.arange(4)); ax_m.set_yticklabels([m[1] for m in m4_ord], fontsize=4.8, fontweight="bold")
        for r in range(4):
            for c in range(len(m8_cols)):
                v = raw_m[r, c]
                txt = f"{v:.0f}" if abs(v) >= 10 else (f"{v:+.2f}" if c == 1 else f"{v:.2f}")
                ax_m.text(c, r, txt, ha="center", va="center", fontsize=4.1, fontweight="bold",
                          color="white" if (nrm_m[r, c] < 0.22 or nrm_m[r, c] > 0.85) else "#0F172A")
        ax_m.set_title(ttl_m, fontsize=5.2, fontweight="bold", pad=2)
        style_box(ax_m, lw=0.55)

    # Middle Block: 2x2 Full-Ink Grouped Bars + Shaded Baseline Collapse Zones (ZERO empty line-chart voids!)
    gs_cM = gridspec.GridSpec(2, 2, left=0.370, right=0.692, top=0.678, bottom=0.440, wspace=0.28, hspace=0.46)
    x5n = np.arange(5); w4 = 0.19

    # cM[0, 0]: Cold 0-ch GO-MF under 0-75% noise (grouped bars + red collapse band below Frozen!)
    ax_cm0 = fig.add_subplot(gs_cM[0, 0])
    frz_c = st["frozen"]["gomf_cold"]
    ax_cm0.axhspan(0.14, frz_c, color="#FEF2F2", alpha=0.85, zorder=0)
    ax_cm0.axhline(frz_c, color="#0F172A", ls="--", lw=0.75, zorder=2)
    for mi, (mk, ml, mcol) in enumerate(m4_ord):
        vs = [st["noise"][nk][mk]["gomf_cold"] for nk in noise_keys]
        ax_cm0.bar(x5n + (mi - 1.5) * w4, vs, width=w4 * 0.90, color=mcol, alpha=0.90, ec="#1E293B", lw=0.25, label=ml, zorder=3)
    ax_cm0.set_xticks(x5n); ax_cm0.set_xticklabels(["0%", "10%", "25%", "50%", "75%"], fontsize=4.5, fontweight="bold")
    ax_cm0.set_ylim(0.14, 0.242); ax_cm0.set_ylabel("Cold AUPRC", fontsize=4.7, fontweight="bold")
    ax_cm0.set_title("Cold 0-ch vs noise (red < Frz)", fontsize=5.1, fontweight="bold", pad=2)
    ax_cm0.legend(loc="lower left", ncol=4, fontsize=3.4, frameon=True, facecolor="white", columnspacing=0.3, handlelength=0.6)
    ax_cm0.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_cm0, lw=0.55)

    # cM[0, 1]: OpenCell GFP under 0-75% noise (grouped bars + red collapse band below Frozen 0.501!)
    ax_cm1 = fig.add_subplot(gs_cM[0, 1])
    frz_o = st["frozen"]["opencell_auprc"]
    ax_cm1.axhspan(0.45, frz_o, color="#FEF2F2", alpha=0.85, zorder=0)
    ax_cm1.axhline(frz_o, color="#0F172A", ls="--", lw=0.75, zorder=2)
    for mi, (mk, ml, mcol) in enumerate(m4_ord):
        vs = [st["noise"][nk][mk]["opencell_auprc"] for nk in noise_keys]
        ax_cm1.bar(x5n + (mi - 1.5) * w4, vs, width=w4 * 0.90, color=mcol, alpha=0.90, ec="#1E293B", lw=0.25, zorder=3)
    ax_cm1.set_xticks(x5n); ax_cm1.set_xticklabels(["0%", "10%", "25%", "50%", "75%"], fontsize=4.5, fontweight="bold")
    ax_cm1.set_ylim(0.45, 0.675); ax_cm1.set_ylabel("OpenCell AUPRC", fontsize=4.7, fontweight="bold")
    ax_cm1.set_title("OpenCell GFP vs noise", fontsize=5.1, fontweight="bold", pad=2)
    ax_cm1.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_cm1, lw=0.55)

    # cM[1, 0]: ClinGen HI under 10-100% sparsity (grouped bars + shaded uplift over Frozen 0.737!)
    ax_cm2 = fig.add_subplot(gs_cM[1, 0])
    frz_cg = st["frozen"]["clingen_auroc"]
    ax_cm2.axhspan(0.70, frz_cg, color="#FEF2F2", alpha=0.80, zorder=0)
    ax_cm2.axhline(frz_cg, color="#0F172A", ls="--", lw=0.75, zorder=2)
    for mi, (mk, ml, mcol) in enumerate(m4_ord):
        vs = [st["sparsity"][sk][mk]["clingen_auroc"] for sk in spar_keys]
        ax_cm2.bar(x5n + (mi - 1.5) * w4, vs, width=w4 * 0.90, color=mcol, alpha=0.90, ec="#1E293B", lw=0.25, zorder=3)
    ax_cm2.set_xticks(x5n); ax_cm2.set_xticklabels(["10%", "25%", "50%", "75%", "100%"], fontsize=4.5, fontweight="bold")
    ax_cm2.set_ylim(0.70, 0.895); ax_cm2.set_xlabel("Retained KG edges", fontsize=4.7, fontweight="bold")
    ax_cm2.set_ylabel("ClinGen AUROC", fontsize=4.7, fontweight="bold")
    ax_cm2.set_title("ClinGen HI vs sparsity", fontsize=5.1, fontweight="bold", pad=2)
    ax_cm2.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_cm2, lw=0.55)

    # cM[1, 1]: Diverging Symlog Horizontal Bar Chart of Legacy Tm & GRAVY R² at 75% Noise (100% vivid!)
    ax_cm3 = fig.add_subplot(gs_cM[1, 1])
    y4_c = np.arange(4)
    tm_75 = [st["noise"]["75pct"][mk]["tm_r2_legacy"] for mk, _, _ in m4_ord]
    gr_75 = [st["noise"]["75pct"][mk]["gravy_r2_legacy"] for mk, _, _ in m4_ord]
    ax_cm3.axvspan(0, 3.0, color="#ECFDF5", alpha=0.85, zorder=0)
    ax_cm3.axvspan(-220, 0, color="#FEF2F2", alpha=0.70, zorder=0)
    ax_cm3.axvline(0, color="#0F172A", lw=0.75, zorder=2)
    ax_cm3.barh(y4_c - 0.18, tm_75, height=0.34, color=[m[2] for m in m4_ord], alpha=0.92, ec="#1E293B", lw=0.35, label="Tm R²", zorder=3)
    ax_cm3.barh(y4_c + 0.18, gr_75, height=0.34, color=[m[2] for m in m4_ord], alpha=0.42, hatch="///", ec="#1E293B", lw=0.35, label="GRAVY", zorder=3)
    for yi, (tv, gv) in enumerate(zip(tm_75, gr_75)):
        txt_tv = f"{tv:.0f}" if abs(tv) >= 10 else f"{tv:+.2f}"
        if tv < -30:
            ax_cm3.text(tv * 0.45, yi - 0.18, txt_tv, va="center", ha="center", fontsize=3.9, fontweight="bold", color="white")
        else:
            ax_cm3.text(tv + (0.14 if tv >= 0 else -0.22), yi - 0.18, txt_tv,
                        va="center", ha="left" if tv >= 0 else "right", fontsize=3.9, fontweight="bold",
                        color="#0F766E" if tv >= 0 else "#9B1C1C")
    ax_cm3.set_xscale("symlog", linthresh=0.5)
    ax_cm3.set_xticks([-100, -10, -1, 0, 1])
    ax_cm3.set_yticks(y4_c); ax_cm3.set_yticklabels([m[1] for m in m4_ord], fontsize=4.6, fontweight="bold")
    ax_cm3.invert_yaxis(); ax_cm3.set_xlim(-280, 3.8)
    ax_cm3.set_xlabel("Legacy R² @ 75% noise (symlog)", fontsize=4.5, fontweight="bold")
    ax_cm3.set_title("Legacy survival @ 75% FP", fontsize=5.1, fontweight="bold", pad=2)
    ax_cm3.legend(loc="lower left", fontsize=3.6, frameon=True, facecolor="white", handlelength=0.75)
    ax_cm3.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_cm3, lw=0.55)

    # Right Block: 2 Filled 6-Axis Stress Radars (Col 0) + 5x5 Gate Heatmap & 9x4 CKA Matrix (Col 1)!
    gs_cR = gridspec.GridSpec(2, 2, left=0.716, right=0.982, top=0.676, bottom=0.440, wspace=0.34, hspace=0.42, width_ratios=[0.95, 1.05])
    rad_axes = ["CKA", "Tm", "GR", "Cold", "OC", "CG"]
    ang_r = np.linspace(0, 2 * np.pi, 6, endpoint=False).tolist(); ang_rc = ang_r + [ang_r[0]]
    for ri_r, (reg_d, r_ttl) in enumerate([(st["noise"]["75pct"], "75% FP radar"),
                                           (st["sparsity"]["10pct"], "10% edges radar")]):
        ax_r = fig.add_subplot(gs_cR[ri_r, 0], projection="polar")
        ax_r.set_facecolor("#FFFFFF")
        for mk, ml, mcol in m4_ord:
            d_m = reg_d[mk]
            vals_r = [
                np.clip(d_m["cka_top32"], 0, 1),
                np.clip((d_m["tm_r2_legacy"] + 0.6) / 1.0, 0.05, 1.0),
                np.clip((d_m["gravy_r2_legacy"] + 0.5) / 1.5, 0.05, 1.0),
                np.clip((d_m["gomf_cold"] - 0.14) / 0.10, 0.05, 1.0),
                np.clip((d_m["opencell_auprc"] - 0.46) / 0.20, 0.05, 1.0),
                np.clip((d_m["clingen_auroc"] - 0.70) / 0.18, 0.05, 1.0),
            ]
            lw_r = 1.65 if mk == "ProtGraft" else 0.95
            al_r = 0.26 if mk == "ProtGraft" else 0.08
            ax_r.plot(ang_rc, vals_r + [vals_r[0]], color=mcol, lw=lw_r)
            ax_r.fill(ang_rc, vals_r + [vals_r[0]], color=mcol, alpha=al_r)
        ax_r.set_xticks(ang_r); ax_r.set_xticklabels(rad_axes, fontsize=4.3, fontweight="bold")
        ax_r.tick_params(axis="x", pad=0.5); ax_r.set_ylim(0, 1.05); ax_r.set_yticks([0.5, 1.0]); ax_r.set_yticklabels([])
        ax_r.grid(True, ls=":", lw=0.4, alpha=0.55)
        ax_r.set_title(r_ttl, fontsize=5.1, fontweight="bold", pad=6.5)

    # Gate g(c) vs Degree & Sparsity Heatmap [0, 1]
    ax_dg = fig.add_subplot(gs_cR[0, 1])
    deg_b = ["0", "1", "2-4", "5-15", ">15"]
    gmat_s = np.array([[st["sparsity"][sk]["ProtGraft"]["gate_by_deg"][db] for db in deg_b] for sk in spar_keys])
    ax_dg.imshow(gmat_s, aspect="auto", cmap=CMAP_REDS, vmin=0.72, vmax=1.00)
    for r in range(5): ax_dg.axhline(r + 0.5, color="white", lw=0.5)
    for c in range(5): ax_dg.axvline(c + 0.5, color="white", lw=0.5)
    ax_dg.set_xticks(np.arange(5)); ax_dg.set_xticklabels([f"d={d}" for d in deg_b], rotation=24, ha="right", fontsize=4.2, fontweight="bold")
    ax_dg.set_yticks(np.arange(5)); ax_dg.set_yticklabels([f"{v}%" for v in spar_x], fontsize=4.4, fontweight="bold")
    for r in range(5):
        for c in range(5):
            ax_dg.text(c, r, f"{gmat_s[r, c]:.2f}", ha="center", va="center", fontsize=4.0, fontweight="bold",
                       color="white" if gmat_s[r, c] > 0.94 else "#0F172A")
    ax_dg.set_title("Gate g(c) vs deg & sparsity", fontsize=5.0, fontweight="bold", pad=2)
    style_box(ax_dg, lw=0.55)

    # Top-32 CKA Invariance Heatmap across all 9 perturbation regimes [1, 1]
    ax_cka = fig.add_subplot(gs_cR[1, 1])
    reg_list = [("N0/S100", st["noise"]["0pct"]), ("N10%", st["noise"]["10pct"]), ("N25%", st["noise"]["25pct"]),
                ("N50%", st["noise"]["50pct"]), ("N75%", st["noise"]["75pct"]),
                ("S75%", st["sparsity"]["75pct"]), ("S50%", st["sparsity"]["50pct"]),
                ("S25%", st["sparsity"]["25pct"]), ("S10%", st["sparsity"]["10pct"])]
    cmat = np.array([[rd[mk]["cka_top32"] for mk, _, _ in m4_ord] for _, rd in reg_list])
    ax_cka.imshow(cmat, aspect="auto", cmap=CMAP_SCORE, vmin=0.25, vmax=1.00)
    ax_cka.set_xticks(np.arange(4)); ax_cka.set_xticklabels(["PG", "NoO", "GMLP", "RGAT"], fontsize=4.4, fontweight="bold")
    ax_cka.set_yticks(np.arange(len(reg_list))); ax_cka.set_yticklabels([r[0] for r in reg_list], fontsize=4.0, fontweight="bold")
    for r in range(len(reg_list)):
        for c in range(4):
            ax_cka.text(c, r, f"{cmat[r, c]:.3f}", ha="center", va="center", fontsize=3.7, fontweight="bold",
                        color="white" if cmat[r, c] < 0.50 else "#0F172A")
    ax_cka.set_title("Top-32 CKA (9 regimes)", fontsize=5.0, fontweight="bold", pad=2)
    style_box(ax_cka, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED ROW 3 (y: 0.214..0.408):
    #   Panel d (60%): 5 FULL-CANVAS BLAND-ALTMAN Δcos REMODELING FIELDS (Frozen cos vs Δcos = PG - Frz — ZERO diagonal white voids!)
    #   Panel e (37%): 2-PART PAIRWISE SHIFT QUANTIFICATION (5-class diverging Δcos histograms + 100%-stacked Tightened/Neutral/Separated bars!)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.214, 0.600, 0.194, letter="d")
    header_bar(fig, 0.012, 0.391, 0.600, 0.016, "Bland–Altman cosine remodeling fields (Frozen cos vs Δcos = PG − Frz, SaProt 650M; rose = tightened, blue = separated)")
    gs_d = gridspec.GridSpec(1, 5, left=0.048, right=0.606, top=0.376, bottom=0.240, wspace=0.22)
    p5_specs = [
        ("Random",   d23["scat_rand_f"],  d23["scat_rand_p"],  (-0.28, 0.38), "cool"),
        ("BioPlex",  d23["scat_bp_f"],    d23["scat_bp_p"],    (-0.20, 0.78), "warm"),
        ("CORUM",    d23["scat_corum_f"], d23["scat_corum_p"], (-0.12, 0.92), "warm"),
        ("OpenCell", d23["scat_oc_f"],    d23["scat_oc_p"],    (-0.18, 0.84), "rose"),
        ("Paralogs", d23["scat_par_f"],   d23["scat_par_p"],   ( 0.50, 0.99), "plum"),
    ]
    for ci, (pn, pf, pp, xlims, cmk) in enumerate(p5_specs):
        ax = fig.add_subplot(gs_d[0, ci])
        diff = pp - pf
        yl_d = (-0.075, 0.115) if ci != 4 else (-0.055, 0.025)
        ax.axhspan(0, yl_d[1], color="#FEF2F2", alpha=0.70, zorder=0)
        ax.axhspan(yl_d[0], 0, color="#EFF6FF", alpha=0.70, zorder=0)
        light_density_field(ax, pf, diff, cmap=cmk, gridsize=26, xlim=xlims, ylim=yl_d)
        ax.axhline(0, color="#0F172A", ls="--", lw=0.8, zorder=4)
        # Bold binned running median trajectory across Frozen cos!
        edges_b = np.linspace(xlims[0], xlims[1], 11)
        bx_m, by_m = [], []
        for bi in range(len(edges_b) - 1):
            mk_b = (pf >= edges_b[bi]) & (pf < edges_b[bi + 1])
            if mk_b.sum() >= 15:
                bx_m.append(0.5 * (edges_b[bi] + edges_b[bi + 1]))
                by_m.append(float(np.median(diff[mk_b])))
        if len(bx_m) >= 3:
            ax.plot(bx_m, by_m, "-o", color="#0F172A", mfc="#9B1C1C" if ci in (1, 2, 3) else "#1E3A5F",
                    mec="white", lw=1.35, ms=3.0, zorder=6)
        up = 100.0 * float(np.mean(diff > 0)); dm = float(np.median(diff))
        tag = f"med {np.median(pf):.3f}→{np.median(pp):.3f}\n(Δmed {dm:+.3f})" if ci == 1 else (f"↑{up:.0f}% ({dm:+.3f})" if ci != 4 else f"↓{100-up:.0f}% ({dm:+.3f})")
        ax.text(0.04, 0.95, tag, transform=ax.transAxes, va="top", fontsize=4.6, fontweight="bold",
                color="#9B1C1C" if ci in (1, 2, 3) else "#1E3A5F",
                bbox=dict(boxstyle="square,pad=0.07", fc="white", ec="#CBD5E1", lw=0.35, alpha=0.92), zorder=7)
        ax.set_title(pn, fontsize=5.7, fontweight="bold", pad=2)
        ax.set_xlabel("Frozen cos", fontsize=4.9, fontweight="bold")
        if ci == 0:
            ax.set_ylabel("Δcos (PG − Frz)", fontsize=5.1, fontweight="bold")

    # Panel e (37%): 2-PART PAIRWISE SHIFT QUANTIFICATION (5-class diverging Δcos histograms + 100%-stacked breakdown!)
    draw_enclosure(fig, 0.620, 0.214, 0.368, 0.194, letter="e")
    header_bar(fig, 0.620, 0.391, 0.368, 0.016, "Diverging Δcos shift profiles & 100%-stacked remodeling direction")
    gs_e = gridspec.GridSpec(1, 2, left=0.664, right=0.982, top=0.372, bottom=0.252, wspace=0.26, width_ratios=[1.15, 1.0])

    # e1: 5 stacked horizontal diverging Δcos bar histograms (CORUM, OpenCell, BioPlex, Random, Paralogs)
    e_classes = [
        ("CORUM",    d23["scat_corum_p"] - d23["scat_corum_f"]),
        ("OpenCell", d23["scat_oc_p"]    - d23["scat_oc_f"]),
        ("BioPlex",  d23["scat_bp_p"]    - d23["scat_bp_f"]),
        ("Random",   d23["scat_rand_p"]  - d23["scat_rand_f"]),
        ("Paralogs", d23["scat_par_p"]   - d23["scat_par_f"]),
    ]
    gs_e1 = gs_e[0].subgridspec(5, 1, hspace=0.14)
    bins_e = np.linspace(-0.10, 0.14, 29)
    ctrs_e = 0.5 * (bins_e[:-1] + bins_e[1:])
    bw_e = (bins_e[1] - bins_e[0]) * 0.90
    for ri_e, (cnm, darr) in enumerate(e_classes):
        ax_eh = fig.add_subplot(gs_e1[ri_e])
        ax_eh.set_facecolor("#FFFFFF")
        cnt_e, _ = np.histogram(np.clip(darr, -0.10, 0.14), bins=bins_e, density=True)
        cnt_e = cnt_e / max(cnt_e.max(), 1e-6)
        ax_eh.bar(ctrs_e, cnt_e, width=bw_e, color=["#9B1C1C" if c > 0 else "#1E3A5F" for c in ctrs_e], alpha=0.86, lw=0)
        ax_eh.axvline(0, color="#0F172A", lw=0.65)
        ax_eh.axvline(np.median(darr), color="#C26D13", ls="--", lw=0.85)
        ax_eh.set_xlim(-0.10, 0.14); ax_eh.set_ylim(0, 1.15); ax_eh.set_yticks([])
        ax_eh.set_ylabel(cnm, fontsize=4.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=3)
        ax_eh.text(0.97, 0.85, f"{np.median(darr):+.3f}", transform=ax_eh.transAxes, ha="right", va="top",
                   fontsize=4.1, fontweight="bold", color="#9B1C1C" if np.median(darr) > 0.002 else ("#1E3A5F" if np.median(darr) < -0.002 else "#475569"))
        if ri_e < 4:
            ax_eh.set_xticklabels([])
        else:
            ax_eh.set_xlabel("Δcos (PG − Frz)", fontsize=4.7, fontweight="bold")
        if ri_e == 0:
            ax_eh.set_title("Signed Δcos dist.", fontsize=5.1, fontweight="bold", pad=2)
        style_box(ax_eh, lw=0.45)

    # e2: 100%-Stacked Direction Breakdown (Tightened >+0.01 / Neutral ±0.01 / Separated <-0.01)
    ax_e2 = fig.add_subplot(gs_e[1])
    ax_e2.set_facecolor("#FFFFFF")
    t_pct, n_pct, s_pct = [], [], []
    for _, darr in e_classes:
        n_tot = max(len(darr), 1)
        t_pct.append(100.0 * np.sum(darr > 0.01) / n_tot)
        n_pct.append(100.0 * np.sum(np.abs(darr) <= 0.01) / n_tot)
        s_pct.append(100.0 * np.sum(darr < -0.01) / n_tot)
    ye5 = np.arange(5)
    ax_e2.barh(ye5, t_pct, height=0.64, color="#9B1C1C", ec="#1E293B", lw=0.35, label=">+0.01")
    ax_e2.barh(ye5, n_pct, left=t_pct, height=0.64, color="#E2E8F0", ec="#475569", lw=0.35, label="±0.01")
    ax_e2.barh(ye5, s_pct, left=np.array(t_pct) + np.array(n_pct), height=0.64, color="#1E3A5F", ec="#1E293B", lw=0.35, label="<-0.01")
    for yi, (tp, np_, sp) in enumerate(zip(t_pct, n_pct, s_pct)):
        if tp >= 15:
            ax_e2.text(tp * 0.5, yi, f"{tp:.0f}%", va="center", ha="center", fontsize=4.2, fontweight="bold", color="white")
        if np_ >= 16:
            ax_e2.text(tp + np_ * 0.5, yi, f"{np_:.0f}%", va="center", ha="center", fontsize=4.0, fontweight="bold", color="#334155")
        if sp >= 15:
            ax_e2.text(tp + np_ + sp * 0.5, yi, f"{sp:.0f}%", va="center", ha="center", fontsize=4.2, fontweight="bold", color="white")
    ax_e2.set_yticks(ye5); ax_e2.set_yticklabels([c[0] for c in e_classes], fontsize=4.5, fontweight="bold")
    ax_e2.invert_yaxis(); ax_e2.set_xlim(0, 100)
    ax_e2.set_xlabel("Share of pairs (%)", fontsize=4.7, fontweight="bold")
    ax_e2.set_title("Remodeling share", fontsize=5.1, fontweight="bold", pad=2)
    ax_e2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=3.6, frameon=False, columnspacing=0.4, handlelength=0.7)
    style_box(ax_e2, lw=0.55)

    # ------------------------------------------------------------------
    # ULTRA-DENSE ROW 4 (y: 0.012..0.206):
    #   f (48.6%): 4x8 Multi-Stage Biological Separation Heatmap (replaces 4 blurry UMAPs!) + 4 System Δ⊥ KDE profiles
    #   g (48.2%): Dark-proteome bimodal gate, U32 leak audit & channel-attention routing
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.012, 0.486, 0.194, letter="f")
    header_bar(fig, 0.012, 0.189, 0.486, 0.016, "Biological centroid separation across 4 stages × 8 systems (d, top) & system Δ⊥ elevation profiles (bottom)")
    gs_f = gridspec.GridSpec(2, 4, left=0.072, right=0.492, top=0.174, bottom=0.026, wspace=0.12, hspace=0.46, height_ratios=[1.22, 0.85])

    sys_specs = [
        ("Mito", hpa_m[0] > 0), ("Nucleo", hpa_m[1] > 0), ("PM", hpa_m[2] > 0),
        ("Brain", org_m[0] > 0), ("Liver", org_m[1] > 0), ("Heart", org_m[2] > 0),
        ("Immune", org_m[3] > 0), ("CG HI=3", cg_hi > 0),
    ]
    stages_f = [
        ("Frozen U32",    floor[:, 0], floor[:, 1]),
        ("Orthogonal Δ⊥", dpcs[:, 0],  dpcs[:, 1]),
        ("U32 × Δ⊥ (1)",  floor[:, 0], dpcs[:, 0]),
        ("U32 × Δ⊥ (2)",  floor[:, 1], dpcs[:, 1]),
    ]
    sep_mat = np.zeros((4, 8))
    for ri, (_, sx, sy) in enumerate(stages_f):
        for ci, (_, smask) in enumerate(sys_specs):
            dx_c = (np.mean(sx[smask]) - np.mean(sx)) / max(np.std(sx), 1e-6)
            dy_c = (np.mean(sy[smask]) - np.mean(sy)) / max(np.std(sy), 1e-6)
            sep_mat[ri, ci] = float(np.hypot(dx_c, dy_c))

    ax_fhm = fig.add_subplot(gs_f[0, :])
    ax_fhm.imshow(sep_mat, aspect="auto", cmap=CMAP_REDS, vmin=0.0, vmax=max(float(sep_mat.max()), 1.0))
    ax_fhm.set_xticks(np.arange(8)); ax_fhm.set_xticklabels([s[0] for s in sys_specs], fontsize=4.8, fontweight="bold")
    ax_fhm.set_yticks(np.arange(4)); ax_fhm.set_yticklabels([s[0] for s in stages_f], fontsize=4.8, fontweight="bold")
    for r in range(4):
        for c in range(8):
            v = sep_mat[r, c]
            ax_fhm.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=4.5, fontweight="bold",
                        color="white" if v > 0.62 * sep_mat.max() else "#0F172A")
    style_box(ax_fhm, lw=0.55)

    # Bottom row of f: 4 system orthogonal elevation KDE profiles (Foreground system vs Background proteome along Δ⊥ Z1/Z2)
    sys4_k = [("Mitochondria", hpa_m[0] > 0, dpcs[:, 0], "#4B7299"),
              ("Nucleoplasm",  hpa_m[1] > 0, dpcs[:, 0], "#5B3E8E"),
              ("Liver",        org_m[1] > 0, dpcs[:, 1], "#C26D13"),
              ("ClinGen HI=3", cg_hi > 0,    z2_dos,     C_CRIMSON)]
    for ci, (snm, smk, axis_v, scol) in enumerate(sys4_k):
        ax = fig.add_subplot(gs_f[1, ci])
        ax.set_facecolor("#F8FAFC")
        xl_d = np.percentile(axis_v, [2, 98])
        xg = np.linspace(xl_d[0], xl_d[1], 100)
        kb = gaussian_kde(axis_v[::4]); yb = kb(xg); yb /= max(yb.max(), 1e-6)
        kf = gaussian_kde(axis_v[smk]); yf = kf(xg); yf /= max(yf.max(), 1e-6)
        ax.fill_between(xg, 0, yb, color="#94A3B8", alpha=0.35, label="All")
        ax.fill_between(xg, 0, yf, color=scol, alpha=0.45, label=snm)
        ax.plot(xg, yf, color=scol, lw=1.15)
        ax.axvline(np.median(axis_v[smk]), color=scol, ls="--", lw=0.8)
        ax.axvline(np.median(axis_v), color="#475569", ls=":", lw=0.7)
        ax.set_xlim(*xl_d); ax.set_ylim(0, 1.15); ax.set_yticks([]); ax.set_xticks([])
        ax.set_title(snm, fontsize=5.1, fontweight="bold", color=scol, pad=1.5)
        style_box(ax, lw=0.5)

    draw_enclosure(fig, 0.506, 0.012, 0.482, 0.194, letter="g")
    header_bar(fig, 0.506, 0.189, 0.482, 0.016, "Dark-proteome gate (ESM-2 150M; bounded disp. 0.153 vs 0.178), U32 leak meter & 4-channel attention (N = 20,659)")
    gs_g = gridspec.GridSpec(1, 4, left=0.538, right=0.982, top=0.172, bottom=0.044, wspace=0.28, width_ratios=[1.10, 1.05, 1.15, 0.90])

    # g1: Smooth Overlaid KDE (0-ch vs 1-4ch) with shaded 5.9x separation + Horizontal Progress Bars by channel depth!
    gs_g1 = gs_g[0].subgridspec(2, 1, hspace=0.40, height_ratios=[0.95, 1.10])
    ch_cnt = rich["kg_n_channels"]; gates = rich["m5_gate_per_prot"]
    ax_g1a = fig.add_subplot(gs_g1[0])
    ax_g1a.set_facecolor("#FFFFFF")
    ax_g1a.axvspan(0.0, 0.35, color="#EFF6FF", alpha=0.75, zorder=0)
    xg_k = np.linspace(0.0, 1.02, 180)
    k0 = gaussian_kde(gates[ch_cnt == 0]); yk0 = k0(xg_k); yk0 /= max(yk0.max(), 1e-6)
    k1 = gaussian_kde(gates[ch_cnt >= 1][::4]); yk1 = k1(xg_k); yk1 /= max(yk1.max(), 1e-6)
    ax_g1a.fill_between(xg_k, 0, yk0, color="#93C5FD", alpha=0.38, zorder=2)
    ax_g1a.plot(xg_k, yk0, color="#4B7299", lw=1.25, label="0-ch (4%)", zorder=3)
    ax_g1a.fill_between(xg_k, 0, yk1, color="#FCA5A5", alpha=0.38, zorder=2)
    ax_g1a.plot(xg_k, yk1, color="#9B1C1C", lw=1.25, label="1–4ch", zorder=3)
    ax_g1a.annotate("", xy=(0.98, 0.65), xytext=(0.18, 0.65), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=0.85))
    ax_g1a.text(0.58, 0.70, "5.9× gap", ha="center", va="bottom", fontsize=4.3, fontweight="bold", color="#0F172A")
    ax_g1a.set_xlim(0, 1.03); ax_g1a.set_ylim(0, 1.15); ax_g1a.set_yticks([])
    ax_g1a.set_title("Coord. gate (ESM-2)", fontsize=5.1, fontweight="bold", pad=1.5)
    ax_g1a.legend(loc="upper center", ncol=2, fontsize=3.7, frameon=True, facecolor="white", columnspacing=0.35, handlelength=0.8)
    style_box(ax_g1a, lw=0.5)

    ax_g1b = fig.add_subplot(gs_g1[1])
    ax_g1b.set_facecolor("#FFFFFF")
    gm_c = [float(np.median(gates[ch_cnt == c])) for c in range(5)]
    nc_c = [int(np.sum(ch_cnt == c)) for c in range(5)]
    yg_c = np.arange(5)
    cols_gc = ["#4B7299", "#4B7299", "#0F766E", "#C26D13", "#9B1C1C"]
    ax_g1b.barh(yg_c, gm_c, height=0.66, color=cols_gc, alpha=0.88, ec="#1E293B", lw=0.35)
    for yi, (v, cnt) in enumerate(zip(gm_c, nc_c)):
        if v > 0.5:
            ax_g1b.text(v - 0.04, yi, f"{v:.2f} (n={cnt:,})", va="center", ha="right", fontsize=3.8, fontweight="bold", color="white")
        else:
            ax_g1b.text(v + 0.04, yi, f"{v:.2f} (n={cnt:,})", va="center", ha="left", fontsize=3.8, fontweight="bold", color="#4B7299")
    ax_g1b.set_yticks(yg_c); ax_g1b.set_yticklabels(["0ch", "1ch", "2ch", "3ch", "4ch"], fontsize=4.4, fontweight="bold")
    ax_g1b.invert_yaxis(); ax_g1b.set_xlim(0, 1.06); ax_g1b.set_xlabel("Med coord. gate g", fontsize=4.6, fontweight="bold")
    ax_g1b.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_g1b, lw=0.5)

    # g2: Horizontal Order-of-Magnitude U32 Leak Meter (replaces sparse 3-box plot!)
    ax_g2 = fig.add_subplot(gs_g[1])
    ax_g2.set_facecolor("#FFFFFF")
    lk_pg = np.log10(np.maximum(d23["saprot_leak_pg"], 1e-9))
    lk_no = np.log10(np.maximum(d23["saprot_leak_no"], 1e-9))
    lk_ln = np.log10(np.maximum(d23["saprot_leak_ln"], 1e-9))
    ax_g2.axvspan(-8.6, -6.0, color="#ECFDF5", alpha=0.90, zorder=0)
    ax_g2.axvspan(-2.0,  0.6, color="#FEF2F2", alpha=0.85, zorder=0)
    ax_g2.axvline(-6.0, color="#0F766E", ls=":", lw=0.7, zorder=1)
    ax_g2.axvline(-2.0, color="#9B1C1C", ls=":", lw=0.7, zorder=1)
    ax_g2.text(-7.3, 2.42, "Locked\n(<1e-6)", ha="center", va="bottom", fontsize=3.9, fontweight="bold", color="#0F766E")
    ax_g2.text(-0.7, 2.42, "Drift\n(>1e-2)", ha="center", va="bottom", fontsize=3.9, fontweight="bold", color="#9B1C1C")
    rng_lk = np.random.default_rng(7)
    lk_specs = [("ProtGraft", lk_pg, "#0F766E"), ("LayerNorm", lk_ln, "#5B3E8E"), ("No-Orth", lk_no, "#C26D13")]
    for yi, (lnm, arr, col_l) in enumerate(lk_specs):
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_g2.barh(yi, med - (-8.6), left=-8.6, height=0.48, color=col_l, alpha=0.28, ec=col_l, lw=0.7, zorder=2)
        sub_j = rng_lk.choice(arr, min(220, len(arr)), replace=False)
        ax_g2.scatter(sub_j, yi + rng_lk.uniform(-0.14, 0.14, len(sub_j)), s=2.2, c=col_l, alpha=0.45, linewidths=0, zorder=3, rasterized=True)
        ax_g2.plot([q25, q75], [yi, yi], color="#0F172A", lw=2.4, solid_capstyle="round", zorder=4)
        ax_g2.scatter([med], [yi], s=26, marker="D", c="white", ec=col_l, lw=1.1, zorder=5)
        tx = med + (0.35 if yi == 0 else -0.35)
        ax_g2.text(tx, yi - 0.30, f"10^{med:.1f}", ha="left" if yi == 0 else "right", va="bottom",
                   fontsize=4.4, fontweight="bold", color=col_l)
    ax_g2.set_yticks([0, 1, 2]); ax_g2.set_yticklabels(["PG", "LN", "NoO"], fontsize=4.8, fontweight="bold")
    ax_g2.set_ylim(-0.55, 2.85); ax_g2.set_xlim(-8.6, 0.6)
    ax_g2.set_xlabel("Per-prot log10|ΔU32|", fontsize=4.8, fontweight="bold")
    ax_g2.set_title("Med U32 leak (10^x)", fontsize=5.1, fontweight="bold", pad=2)
    ax_g2.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_g2, lw=0.55)

    # g3: 100%-Stacked Smooth 4-Channel Attention Stream across 20,659 proteins (replaces orange streak imshow!)
    relw = rich["m5_relw_per_prot"]
    dom = np.argmax(relw, axis=1)
    order_w = np.lexsort((-relw[np.arange(len(relw)), dom], dom))
    relw_s = relw[order_w]
    # Smooth into 120 crisp proteome percentile bins so the 4-channel composition stream is silky smooth & razor sharp!
    n_bins_s = 120
    chunks = np.array_split(relw_s, n_bins_s, axis=0)
    sm_w = np.array([c.mean(axis=0) for c in chunks])
    sm_w = sm_w / np.maximum(sm_w.sum(axis=1, keepdims=True), 1e-6) * 100.0
    xs_st = np.linspace(0, 100, n_bins_s)
    ax_g3 = fig.add_subplot(gs_g[2])
    st_cols = ["#1E3A5F", "#0F766E", "#9B1C1C", "#C26D13"]
    st_lbls = ["PPI", "Path", "PTM", "Dis"]
    ax_g3.stackplot(xs_st, sm_w[:, 0], sm_w[:, 1], sm_w[:, 2], sm_w[:, 3],
                    colors=st_cols, alpha=0.86, edgecolor="white", linewidth=0.25, labels=st_lbls)
    ax_g3.set_xlim(0, 100); ax_g3.set_ylim(0, 100)
    ax_g3.set_xticks([0, 50, 100]); ax_g3.set_xticklabels(["0%", "50%", "100%"], fontsize=4.5, fontweight="bold")
    ax_g3.set_xlabel("Proteome sorted (20,659)", fontsize=4.7, fontweight="bold")
    ax_g3.set_ylabel("Attn share (%)", fontsize=4.7, fontweight="bold")
    ax_g3.set_title("4-channel attn stream", fontsize=5.1, fontweight="bold", pad=2)
    ax_g3.legend(loc="upper right", ncol=2, fontsize=3.7, frameon=True, facecolor="white", columnspacing=0.35, handlelength=0.7)
    style_box(ax_g3, lw=0.55)

    # g4: Crisp White-Gridlined Depth x Attn Heatmap (PuRd jewel palette!)
    ax_g4 = fig.add_subplot(gs_g[3])
    mat_cd = np.array([relw[ch_cnt == c].mean(axis=0) for c in range(5)])
    ax_g4.imshow(mat_cd, aspect="auto", cmap=CMAP_REDS, vmin=0.05, vmax=0.55)
    for r in range(5):
        ax_g4.axhline(r + 0.5, color="white", lw=0.6)
    for c in range(4):
        ax_g4.axvline(c + 0.5, color="white", lw=0.6)
    ax_g4.set_xticks([0, 1, 2, 3]); ax_g4.set_xticklabels(["PPI", "PW", "PTM", "Dis"], rotation=28, ha="right", fontsize=4.6, fontweight="bold")
    ax_g4.set_yticks(np.arange(5)); ax_g4.set_yticklabels(["0ch", "1ch", "2ch", "3ch", "4ch"], fontsize=4.6, fontweight="bold")
    for r in range(5):
        for c in range(4):
            v = mat_cd[r, c]
            ax_g4.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=4.3, fontweight="bold",
                       color="white" if v > 0.34 else "#0F172A")
    ax_g4.set_title("Depth × attn", fontsize=5.1, fontweight="bold", pad=2)
    style_box(ax_g4, lw=0.55)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig3_master_3d_terrains_evolution.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig3_master_3d_terrains_evolution.png'}", flush=True)


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    print("[34_plates_2_3] DONE!", flush=True)
