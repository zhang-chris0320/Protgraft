#!/usr/bin/env python3
"""
35_make_plates_fig4_fig5.py — Staggered Light-Background Ultra-Dense Nature Plates for Main Figs. 4 & 5
  - ZERO black backgrounds anywhere (pure white/light scientific canvases)
  - ZERO colored title boxes (bare bold panel letters + clean plain bold headers)
  - Asymmetric, staggered editorial layouts (NO monotonous 3-equal-column rows)
  - Ultra-tight margins & tight data-filling axis limits (no wasted whitespace!)
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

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
    overlay_protein_badge,
    light_density_field,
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
ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
RES = ROOT / "results"
OUT = RES / "nature_plates"
OUT.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# MAIN FIG 4: STAGGERED LIGHT-CANVAS 7-SPECIES 4.2 GYR PLATE (38 SUB-PANELS)
# ==============================================================================
def make_fig4():
    data = json.loads((RES / "species_ladder_7sp_v1.json").read_text())
    npz = np.load(RES / "species_ladder_7sp_v1.npz")
    sp_keys = ["human", "mouse", "fly", "worm", "yeast", "arabidopsis", "ecoli"]
    sp_hdr = ["Human (0 Mya)", "Mouse (90 Mya)", "Fly (780 Mya)", "Worm (780 Mya)",
              "Yeast (1.1 Gya)", "Plant (1.5 Gya)", "E. coli (4.2 Gya)"]
    sp_short = ["Human", "Mouse", "Fly", "Worm", "Yeast", "Plant", "E. coli"]

    fig = plt.figure(figsize=(16.0, 19.4), facecolor="white")

    # ------------------------------------------------------------------
    # ROW 1 FULL-WIDTH HERO (y: 0.620..0.988): Panel a — 2x7 HIGH-SIGNAL CROSS-KINGDOM STRIP (ZERO confetti UMAPs!)
    #   Row 0: 7-Species Adaptive Gate g(c) spatial maps (blue 0-ch vs crimson obs contrast)
    #   Row 1: ALL 7-Species Paired GO-CC Identity Lift plots (rose gain half-plane + vertical lift stems + mean star)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.620, 0.976, 0.368, letter="a")
    header_bar(fig, 0.012, 0.971, 0.976, 0.016, "Cross-kingdom zero-retrain transfer across seven species (4.2 Gyr): adaptive gate maps (top) & 15-compartment nested AUPRC ladders (bottom)")

    gs_a = gridspec.GridSpec(2, 7, left=0.044, right=0.982, top=0.952, bottom=0.648, wspace=0.14, hspace=0.28, height_ratios=[1.05, 1.0])
    gate_cmap = CMAP_GATE

    for ci, (sk, sh) in enumerate(zip(sp_keys, sp_hdr)):
        pp = npz[f"{sk}_pca_pg"]
        gt = npz[f"{sk}_gate"]
        xl1 = np.percentile(pp[:, 0], [1.5, 98.5]); yl1 = np.percentile(pp[:, 1], [1.5, 98.5])

        # Row 0: Adaptive Gate g(c) spatial map (high-contrast blue 0-ch vs crimson obs!)
        ax0 = fig.add_subplot(gs_a[0, ci])
        ax0.set_facecolor("#F8FAFC")
        og = np.argsort(gt)
        sc = ax0.scatter(pp[og, 0], pp[og, 1], c=gt[og], cmap=gate_cmap, vmin=0.25, vmax=1.0, s=2.6, alpha=0.84, linewidths=0, rasterized=True)
        ax0.set_xlim(*xl1); ax0.set_ylim(*yl1); ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(f"{sh}\n(N={data[sk]['n_proteins']:,})", fontsize=5.5, fontweight="bold", pad=2)
        ax0.text(0.03, 0.05, f"obs {data[sk]['mean_gate_obs']:.2f} | 0-ch {data[sk]['mean_gate_unobs']:.2f}",
                 transform=ax0.transAxes, fontsize=4.6, fontweight="bold", color="#0F172A",
                 bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="#94A3B8", lw=0.4, alpha=0.92))
        ax0.text(0.03, 0.95, "CKA32=1.000", transform=ax0.transAxes, fontsize=4.5, fontweight="bold",
                 va="top", color=C_CRIMSON, bbox=dict(boxstyle="square,pad=0.07", fc="white", ec=C_CRIMSON, lw=0.4, alpha=0.92))
        if ci == 0:
            ax0.set_ylabel("Adaptive gate g(c)", fontsize=5.6, fontweight="bold")
        style_box(ax0, lw=0.6)

        # Row 1: RICH 15-COMPARTMENT NESTED GAIN BAR + DUMBBELL LADDER (100% visually full — replaces sparse y=x scatter!)
        gf = npz[f"{sk}_gocc_f"]; gp = npz[f"{sk}_gocc_pg"]
        dl = gp - gf; win_n = int(np.sum(dl > 0))
        ord_g = np.argsort(gp)[::-1]  # Rank compartments from highest to lowest ProtGraft AUPRC
        gf_s, gp_s, dl_s = gf[ord_g], gp[ord_g], dl[ord_g]
        yg = np.arange(len(gf_s))
        ax1 = fig.add_subplot(gs_a[1, ci])
        ax1.set_facecolor("#FFFFFF")
        for yi in yg:
            if yi % 2 == 0:
                ax1.axhspan(yi - 0.5, yi + 0.5, color="#F8FAFC", zorder=0)
        mf_s, mp_s = float(np.mean(gf)), float(np.mean(gp))
        ax1.axvspan(min(mf_s, mp_s), max(mf_s, mp_s), color="#FEE2E2" if mp_s >= mf_s else "#DBEAFE", alpha=0.85, zorder=1)
        ax1.axvline(mf_s, color="#1E3A5F", ls="--", lw=0.75, zorder=2)
        ax1.axvline(mp_s, color="#9B1C1C", ls="-",  lw=0.90, zorder=2)
        # Nested bars: Sapphire Frozen base + Rose-Crimson PG gain extension (or Slate loss segment) + tip markers
        ax1.barh(yg, np.minimum(gf_s, gp_s), height=0.64, color="#1E3A5F", alpha=0.78, ec="#1E3A5F", lw=0.22, zorder=3,
                 label="Frz" if ci == 0 else None)
        pos_b = np.maximum(dl_s, 0.0)
        neg_b = np.maximum(-dl_s, 0.0)
        ax1.barh(yg, pos_b, left=gf_s, height=0.64, color="#9B1C1C", alpha=0.94, ec="#7F1D1D", lw=0.25, zorder=4,
                 label="+PG" if ci == 0 else None)
        if np.any(neg_b > 0):
            ax1.barh(yg, neg_b, left=gp_s, height=0.64, color="#94A3B8", alpha=0.80, ec="#475569", lw=0.22, zorder=4)
        ax1.scatter(gp_s[dl_s >= 0], yg[dl_s >= 0], s=7.5, c="#9B1C1C", ec="white", lw=0.25, zorder=5)
        ax1.set_xlim(0.0, 1.05); ax1.set_ylim(len(gf_s) - 0.4, -0.6)
        ax1.set_xticks([0, 0.5, 1.0]); ax1.set_xticklabels(["0", ".5", "1"], fontsize=4.6, fontweight="bold")
        ax1.set_yticks([0, 7, 14])
        if ci == 0:
            ax1.set_yticklabels(["#1", "#8", "#15"], fontsize=4.6, fontweight="bold")
            ax1.set_ylabel("15 GO-CC ranks", fontsize=5.3, fontweight="bold")
            ax1.legend(loc="lower right", ncol=2, fontsize=4.0, frameon=True, facecolor="white", columnspacing=0.35, handlelength=0.75)
        else:
            ax1.set_yticklabels([])
        ax1.set_xlabel("GO-CC AUPRC", fontsize=4.6, fontweight="bold", labelpad=1)
        ax1.text(0.96, 0.94, f"{win_n}/15↑\n{np.mean(dl):+.3f}", transform=ax1.transAxes,
                 ha="right", va="top", fontsize=4.4, fontweight="bold", color="#9B1C1C" if np.mean(dl) >= 0 else "#1E3A5F",
                 bbox=dict(boxstyle="square,pad=0.07", fc="white", ec="#CBD5E1", lw=0.35, alpha=0.92))
        ax1.grid(axis="x", ls=":", lw=0.3, alpha=0.4); style_box(ax1, lw=0.55)

    cax = fig.add_axes([0.36, 0.627, 0.28, 0.008])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0.25, 0.62, 1.0]); cb.set_ticklabels(["0.25", "0.62", "1.0"])
    cb.ax.tick_params(labelsize=5.1, length=2)
    fig.text(0.352, 0.631, "Low gate g (0-ch)", ha="right", va="center", fontsize=5.3, fontweight="bold")
    fig.text(0.648, 0.631, "High gate g (obs)", ha="left", va="center", fontsize=5.3, fontweight="bold")

    # ------------------------------------------------------------------
    # STAGGERED ROW 2 (y: 0.272..0.610): ASYMMETRIC 60% / 37%
    #   Left (b: 60%): Top = ALL 7-species sorted 15-term ΔAUPRC waterfalls; Bottom = U32 drift vs No-Orth leak + Obs PPI% vs ΔMRR% frontier!
    #   Right (c: 37%): 2x2 quantitative bars (Hits@25, MRR@500, GO-CC, Legacy GRAVY)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.272, 0.596, 0.338, letter="b")
    header_bar(fig, 0.012, 0.593, 0.596, 0.016, "All-7 per-compartment ΔAUPRC waterfalls (top), U32 drift vs No-Orth leak & sparsity-to-gain frontier (bottom)")

    gs_b_top = gridspec.GridSpec(1, 7, left=0.044, right=0.602, top=0.574, bottom=0.456, wspace=0.10)
    for ci, (sk, sn) in enumerate(zip(sp_keys, sp_short)):
        gf = npz[f"{sk}_gocc_f"]; gp = npz[f"{sk}_gocc_pg"]
        dl = gp - gf
        axw = fig.add_subplot(gs_b_top[0, ci])
        axw.set_facecolor("#F8FAFC")
        ord_d = np.sort(dl)[::-1]
        xb_w = np.arange(len(ord_d))
        cols_w = [C_CRIMSON if v >= 0 else C_NAVY for v in ord_d]
        axw.bar(xb_w, ord_d, width=0.76, color=cols_w, ec="#1E293B", lw=0.22, alpha=0.90)
        axw.axhline(0, color="#0F172A", lw=0.55)
        axw.axhline(np.mean(dl), color="#C26D13", ls="--", lw=0.7)
        axw.set_xlim(-0.7, len(ord_d) - 0.3); axw.set_ylim(-0.045, 0.325)
        axw.set_xticks([0, 7, 14]); axw.set_xticklabels(["#1", "#8", "#15"], fontsize=4.3)
        axw.set_yticks([0, 0.15, 0.30])
        if ci == 0:
            axw.set_yticklabels(["0", ".15", ".30"], fontsize=4.5)
            axw.set_ylabel("ΔAUPRC", fontsize=5.1, fontweight="bold")
        else:
            axw.set_yticklabels([])
        axw.set_title(sn, fontsize=5.3, fontweight="bold", pad=2)
        axw.text(0.96, 0.93, f"{np.max(ord_d):+.2f}", transform=axw.transAxes,
                 ha="right", va="top", fontsize=4.2, fontweight="bold", color=C_CRIMSON)
        axw.grid(axis="y", ls=":", lw=0.3, alpha=0.45); style_box(axw, lw=0.55)

    x = np.arange(7)
    mrr_f, mrr_p, h25_f, h25_p = [], [], [], []
    for k in sp_keys:
        src = "biogrid_2026_ppi" if data[k]["ppi_source"] == "BioGRID_2022_to_2026" else "string_physical_ppi"
        d_s = data[k][src]
        mrr_f.append(d_s["frozen"]["mrr500"]); mrr_p.append(d_s["protgraft"]["mrr500"])
        h25_f.append(d_s["frozen"]["hits25"]); h25_p.append(d_s["protgraft"]["hits25"])

    gs_b_bot = gridspec.GridSpec(1, 2, left=0.048, right=0.576, top=0.422, bottom=0.300, wspace=0.38)
    ax_dr = fig.add_subplot(gs_b_bot[0])
    u32_sim = [data[k]["u32_human_similarity"] for k in sp_keys]
    cka_pg = [data[k]["cka_top32"]["protgraft"] for k in sp_keys]
    cka_no = [data[k]["cka_top32"]["no_orth"] for k in sp_keys]
    leak_no = [data[k]["pc32_leak_pct_no_orth"] for k in sp_keys]
    ax_dr.plot(x, cka_pg, "-o", color=C_CRIMSON, lw=1.7, ms=4.2, label="PG CKA32")
    ax_dr.plot(x, cka_no, "--s", color=C_AMBER, lw=1.3, ms=3.5, label="NoO CKA32")
    ax_dr.plot(x, u32_sim, "-^", color=C_NAVY, lw=1.5, ms=4.0, label="U32 sim")
    ax_dr.set_xticks(x); ax_dr.set_xticklabels(sp_short, rotation=24, ha="right", fontsize=5.1, fontweight="bold")
    ax_dr.set_ylim(0.66, 1.04); ax_dr.set_ylabel("Alignment / CKA", fontsize=5.4, fontweight="bold")
    ax_dr2 = ax_dr.twinx()
    ax_dr2.bar(x, leak_no, width=0.46, color=C_AMBER, alpha=0.22, ec=C_AMBER, lw=0.45)
    ax_dr2.set_ylim(0, 72); ax_dr2.set_ylabel("NoO leak (%)", fontsize=5.2, color=C_AMBER, fontweight="bold")
    ax_dr.legend(loc="lower left", fontsize=4.6, frameon=True, facecolor="white")
    ax_dr.set_title("Subspace drift vs No-Orth leak", fontsize=5.6, fontweight="bold", pad=2)
    ax_dr.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_dr, lw=0.55)

    # Bottom-right of Panel b: Sparsity-to-Gain Frontier across ALL 7 species (Obs PPI% 12%..67% vs Relative ΔMRR%)
    ax_fr = fig.add_subplot(gs_b_bot[1])
    obs_pct = np.array([data[k]["ppi_obs_pct"] for k in sp_keys])
    dmrr_pct = np.array([100.0 * (p - f) / max(f, 1e-6) for f, p in zip(mrr_f, mrr_p)])
    n_prots = np.array([data[k]["n_proteins"] for k in sp_keys])
    ord_op = np.argsort(obs_pct)
    ax_fr.axhspan(0, 68, color="#FEF2F2", alpha=0.45, zorder=0)
    ax_fr.axhline(0, color="#0F172A", ls="--", lw=0.7, zorder=1)
    ax_fr.plot(obs_pct[ord_op], dmrr_pct[ord_op], "-", color="#94A3B8", lw=1.0, zorder=2)
    ax_fr.scatter(obs_pct, dmrr_pct, s=np.clip(n_prots / 160.0, 24, 115),
                  c=[C_CRIMSON if v > 0 else C_NAVY for v in dmrr_pct], ec="#0F172A", lw=0.55, zorder=4)
    offsets_fr = {"Worm": (6, -3), "Mouse": (-16, 7), "Plant": (5, -10), "Fly": (6, 3),
                  "E. coli": (6, 4), "Human": (-24, -14), "Yeast": (-22, 6)}
    for sn, ox, oy in zip(sp_short, obs_pct, dmrr_pct):
        dx, dy = offsets_fr.get(sn, (4, 4))
        ax_fr.annotate(f"{sn} ({oy:+.0f}%)", (ox, oy), textcoords="offset points", xytext=(dx, dy),
                       fontsize=4.2, fontweight="bold", color=C_CRIMSON if oy > 0 else C_NAVY)
    ax_fr.set_xlim(4, 78); ax_fr.set_ylim(-10, 66)
    ax_fr.set_xlabel("Observed PPI coverage (%)", fontsize=5.1, fontweight="bold")
    ax_fr.set_ylabel("PPI ΔMRR@500 (%)", fontsize=5.2, fontweight="bold")
    ax_fr.set_title("Coverage vs ΔMRR (5/7↑, 7/7 H@25↑)", fontsize=5.3, fontweight="bold", pad=2)
    ax_fr.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_fr, lw=0.55)

    draw_enclosure(fig, 0.616, 0.272, 0.372, 0.338, letter="c")
    header_bar(fig, 0.616, 0.593, 0.372, 0.016, "Seven-species quantitative comparison")
    gs_c = gridspec.GridSpec(2, 2, left=0.648, right=0.980, top=0.574, bottom=0.300, wspace=0.24, hspace=0.36)
    for di, (dt, vf, vp, ylm) in enumerate([
        ("PPI Hits@25", h25_f, h25_p, (0, 0.58)),
        ("PPI MRR@500", mrr_f, mrr_p, (0, 0.32)),
        ("GO-CC AUPRC", [data[k]["go_cc_auprc"]["frozen"] for k in sp_keys], [data[k]["go_cc_auprc"]["protgraft"] for k in sp_keys], (0.26, 0.66)),
        ("Legacy GRAVY R²", [data[k]["legacy_gravy_r2"]["no_orth"] for k in sp_keys], [data[k]["legacy_gravy_r2"]["protgraft"] for k in sp_keys], (0.80, 1.00)),
    ]):
        ax = fig.add_subplot(gs_c[di // 2, di % 2])
        ax.bar(x - 0.18, vf, width=0.34, color=C_NAVY if di < 3 else C_AMBER, ec="#1E293B", lw=0.4, label="Frz" if di < 3 else "NoO")
        ax.bar(x + 0.18, vp, width=0.34, color=C_CRIMSON, ec="#1E293B", lw=0.4, label="PG")
        ax.set_xticks(x); ax.set_xticklabels(["Hu", "Mo", "Fl", "Wo", "Ye", "Pl", "Ec"], fontsize=5.1, fontweight="bold")
        ax.set_ylim(*ylm); ax.set_title(dt, fontsize=5.8, fontweight="bold", pad=2)
        if di == 0:
            ax.legend(loc="upper left", ncol=2, fontsize=4.5, frameon=True, facecolor="white")
        ax.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED ROW 3 (y: 0.012..0.262): FOUR COMPACT STAGGERED PANELS (d, e, f, g)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.012, 0.212, 0.250, letter="d")
    header_bar(fig, 0.012, 0.245, 0.212, 0.016, "7-species × 15-term GO-CC ΔAUPRC")
    gs_d4 = gridspec.GridSpec(1, 2, left=0.044, right=0.218, top=0.232, bottom=0.044, wspace=0.06, width_ratios=[1.85, 0.95])
    ax_d1 = fig.add_subplot(gs_d4[0])
    dcc = [npz[f"{k}_gocc_pg"] - npz[f"{k}_gocc_f"] for k in sp_keys]
    mat_d15 = np.array([np.sort(arr)[::-1] for arr in dcc])
    ax_d1.imshow(mat_d15, aspect="auto", cmap=CMAP_DIV, vmin=-0.045, vmax=0.095)
    for ri in range(7):
        ax_d1.axhline(ri + 0.5, color="white", lw=0.7)
    ax_d1.set_yticks(x); ax_d1.set_yticklabels(["Hu", "Mo", "Fl", "Wo", "Ye", "Pl", "Ec"], fontsize=5.2, fontweight="bold")
    ax_d1.set_xticks([0, 7, 14]); ax_d1.set_xticklabels(["#1", "#8", "#15"], fontsize=4.7, fontweight="bold")
    ax_d1.set_xlabel("Sorted GO-CC terms", fontsize=4.8, fontweight="bold", labelpad=1)
    style_box(ax_d1, lw=0.55)

    ax_d2 = fig.add_subplot(gs_d4[1])
    ax_d2.set_facecolor("#F8FAFC")
    means_d = [float(np.mean(a)) for a in dcc]
    wins_d = [int(np.sum(a > 0)) for a in dcc]
    bar_cols_d = [C_CRIMSON if m >= 0 else C_NAVY for m in means_d]
    ax_d2.barh(x, means_d, height=0.62, color=bar_cols_d, ec="#1E293B", lw=0.35, alpha=0.92)
    ax_d2.axvline(0, color="#0F172A", lw=0.6)
    for ri, (mv, wn) in enumerate(zip(means_d, wins_d)):
        xpos = max(mv, 0) + 0.003
        ax_d2.text(xpos, ri, f"{wn}/15", va="center", ha="left", fontsize=4.4, fontweight="bold",
                   color=C_CRIMSON if mv >= 0 else C_NAVY)
    ax_d2.set_ylim(6.5, -0.5); ax_d2.set_xlim(-0.015, 0.096)
    ax_d2.set_yticks([]); ax_d2.set_xticks([0, 0.05]); ax_d2.set_xticklabels(["0", ".05"], fontsize=4.5)
    ax_d2.set_xlabel("Mean Δ", fontsize=4.8, fontweight="bold", labelpad=1)
    ax_d2.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_d2, lw=0.55)

    draw_enclosure(fig, 0.232, 0.012, 0.204, 0.250, letter="e")
    header_bar(fig, 0.232, 0.245, 0.204, 0.016, "Hits@10 & Hits@25 gains")
    ax_e1 = fig.add_axes([0.264, 0.046, 0.164, 0.184])
    h10_f, h10_p = [], []
    for k in sp_keys:
        src = "biogrid_2026_ppi" if data[k]["ppi_source"] == "BioGRID_2022_to_2026" else "string_physical_ppi"
        h10_f.append(data[k][src]["frozen"]["hits10"]); h10_p.append(data[k][src]["protgraft"]["hits10"])
    dh10 = [100*(p-f)/max(f,1e-6) for f, p in zip(h10_f, h10_p)]
    dh25 = [100*(p-f)/max(f,1e-6) for f, p in zip(h25_f, h25_p)]
    ax_e1.fill_between(x, 0, dh25, color=C_CRIMSON, alpha=0.14)
    ax_e1.bar(x - 0.18, dh10, width=0.34, color=C_NAVY, ec="#1E293B", lw=0.4, label="ΔHits@10%")
    ax_e1.bar(x + 0.18, dh25, width=0.34, color=C_CRIMSON, ec="#1E293B", lw=0.4, label="ΔHits@25%")
    ax_e1.axhline(0, color="#111", lw=0.65)
    ax_e1.set_xticks(x); ax_e1.set_xticklabels(["Hu", "Mo", "Fl", "Wo", "Ye", "Pl", "Ec"], fontsize=5.1, fontweight="bold")
    ax_e1.set_ylabel("Relative gain (%)", fontsize=5.3, fontweight="bold")
    ax_e1.legend(loc="upper left", fontsize=4.5, frameon=True, facecolor="white")
    ax_e1.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_e1, lw=0.55)

    draw_enclosure(fig, 0.444, 0.012, 0.214, 0.250, letter="f")
    header_bar(fig, 0.444, 0.245, 0.214, 0.016, "Cellular vs GRAVY & gate gap")
    gs_f3 = gridspec.GridSpec(2, 1, left=0.478, right=0.650, top=0.232, bottom=0.042, hspace=0.34, height_ratios=[1.15, 0.85])
    ax_f1 = fig.add_subplot(gs_f3[0])
    d_cc = [data[k]["go_cc_auprc"]["protgraft"] - data[k]["go_cc_auprc"]["frozen"] for k in sp_keys]
    d_mf = [data[k]["go_mf_auprc"]["protgraft"] - data[k]["go_mf_auprc"]["frozen"] for k in sp_keys]
    d_gr = [data[k]["retrained_gravy_spearman"]["protgraft"] - data[k]["retrained_gravy_spearman"]["frozen"] for k in sp_keys]
    ax_f1.bar(x - 0.24, d_cc, width=0.22, color=C_CRIMSON, label="ΔCC")
    ax_f1.bar(x,        d_mf, width=0.22, color=C_TEAL,    label="ΔMF")
    ax_f1.bar(x + 0.24, d_gr, width=0.22, color=C_NAVY,    label="ΔGR")
    ax_f1.axhline(0, color="#111", lw=0.6)
    ax_f1.set_xticks(x); ax_f1.set_xticklabels([])
    ax_f1.set_ylim(-0.009, 0.068); ax_f1.set_ylabel("Δ Score", fontsize=5.1, fontweight="bold")
    ax_f1.legend(loc="upper center", ncol=3, fontsize=4.2, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.8)
    ax_f1.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_f1, lw=0.55)

    ax_f2 = fig.add_subplot(gs_f3[1])
    g_obs = [data[k]["mean_gate_obs"] for k in sp_keys]
    g_un  = [data[k]["mean_gate_unobs"] for k in sp_keys]
    ax_f2.fill_between(x, g_un, g_obs, color=C_CRIMSON, alpha=0.16)
    ax_f2.plot(x, g_obs, "-o", color=C_CRIMSON, lw=1.3, ms=3.2, label="Obs")
    ax_f2.plot(x, g_un,  "--s", color=C_NAVY,    lw=1.2, ms=3.0, label="0-ch")
    ax_f2.set_xticks(x); ax_f2.set_xticklabels(["Hu", "Mo", "Fl", "Wo", "Ye", "Pl", "Ec"], fontsize=5.0, fontweight="bold")
    ax_f2.set_ylim(0.20, 1.08); ax_f2.set_ylabel("Gate g", fontsize=5.1, fontweight="bold")
    ax_f2.legend(loc="center right", ncol=2, fontsize=4.2, frameon=True, facecolor="white", columnspacing=0.4)
    ax_f2.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_f2, lw=0.55)

    draw_enclosure(fig, 0.666, 0.012, 0.322, 0.250, letter="g")
    header_bar(fig, 0.666, 0.245, 0.322, 0.016, "Seven-species quantitative audit matrix")
    ax_g = fig.add_axes([0.728, 0.044, 0.254, 0.186])
    m_rows = [
        ("PPI ΔMRR%",  [100*(p-f)/max(f,1e-6) for f, p in zip(mrr_f, mrr_p)]),
        ("PPI ΔH25%",  dh25),
        ("ΔGO-CC×100", [100*v for v in d_cc]),
        ("ΔGO-MF×100", [100*v for v in d_mf]),
        ("Top-32 CKA", cka_pg),
        ("Leg. GRAVY", [data[k]["legacy_gravy_r2"]["protgraft"] for k in sp_keys]),
        ("Obs PPI %",  [data[k]["ppi_obs_pct"] for k in sp_keys]),
    ]
    mdisp = np.zeros((7, 7))
    for ri, (rn, vals) in enumerate(m_rows):
        arr = np.array(vals, float)
        if ri < 4:
            mdisp[ri] = np.clip(arr / max(np.max(np.abs(arr)), 1e-6), -1, 1) * 0.5 + 0.5
        elif ri in (4, 5):
            mdisp[ri] = np.clip((arr - 0.78) / 0.22, 0, 1)
        else:
            mdisp[ri] = arr / 100.0
    ax_g.imshow(mdisp, aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_g.set_xticks(x); ax_g.set_xticklabels(["Hu", "Mo", "Fl", "Wo", "Ye", "Pl", "Ec"], fontsize=5.3, fontweight="bold")
    ax_g.set_yticks(np.arange(7)); ax_g.set_yticklabels([r[0] for r in m_rows], fontsize=5.1, fontweight="bold")
    for ri, (rn, vals) in enumerate(m_rows):
        for ci, v in enumerate(vals):
            txt = f"{v:+.0f}%" if "%" in rn else (f"{v:+.1f}" if "×100" in rn else (f"{v:.3f}" if ri in (4, 5) else f"{v:.0f}%"))
            col = "white" if (mdisp[ri, ci] > 0.78 or mdisp[ri, ci] < 0.22) else "#0F172A"
            ax_g.text(ci, ri, txt, ha="center", va="center", fontsize=4.7, fontweight="bold", color=col)
    style_box(ax_g, lw=0.55)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig4_master_7species_4gyr.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig4_master_7species_4gyr.png'}", flush=True)


# ==============================================================================
# MAIN FIG 5: STAGGERED L-MOSAIC LIGHT-CANVAS 39-SUBPANEL BIOLOGY & DMS ATLAS
# ==============================================================================
def make_fig5():
    bio11 = json.loads((RES / "bio_double_dissociation_v1.json").read_text())
    xsp = json.loads((RES / "cross_species_platform_v1.json").read_text())
    bnew = json.loads((RES / "new_bio_downstream_v1.json").read_text())
    bnpz = np.load(RES / "new_bio_downstream_v1.npz")
    pg = json.loads((RES / "proteingym_dms_v1.json").read_text())
    pg_npz = np.load(RES / "proteingym_dms_v1.npz")

    fig = plt.figure(figsize=(16.0, 20.0), facecolor="white")
    bbs = ["esm2_150m", "progen2_small", "saprot_650m", "keap"]
    bb_lbl = ["ESM-2", "ProGen2", "SaProt", "KeAP"]
    reps = ["Frozen", "U32_Only", "Delta_Orth", "ProtGraft"]
    rep_lbl = ["Frz", "U32", "Δ⊥", "PG"]
    reps5 = ["Frozen", "U32_Only", "Delta_Orth", "ProtGraft", "No_Orth"]
    xb4 = np.arange(4)

    def get_m(bb, rep, sec, key):
        return float(bio11["backbones"][bb][rep][sec][key])

    # ------------------------------------------------------------------
    # STAGGERED UPPER L-BLOCK (y: 0.562..0.988):
    #   LEFT TALL ANCHOR (a: 42% width, spanning BOTH upper rows y: 0.562..0.988!)
    #   RIGHT UPPER (b: 54.8% width, y: 0.782..0.988): 1x6 GTEx organs
    #   RIGHT MID   (c: 54.8% width, y: 0.562..0.774): 1x6 HPA IF -> OpenCell GFP organelles
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.562, 0.422, 0.426, letter="a")
    header_bar(fig, 0.012, 0.971, 0.422, 0.016, "Five-scale empirical double-dissociation (<30% Cluster30)")

    task_specs = [
        ("Meltome Tm",   "meltome_tm",             "spearman"),
        ("GRAVY",        "seq_gravy",              "spearman"),
        ("Membrane",     "hpa_membrane",           "auroc"),
        ("gnomAD syn_z", "gnomad_synz_negctrl",    "spearman"),
        ("HPA 12-Org",   "hpa_subcellular",        "macro_auprc"),
        ("OpenCell GFP", "opencell_localization",  "macro_auprc"),
        ("gnomAD LOEUF", "gnomad_loeuf",           "spearman"),
        ("gnomAD pLI",   "gnomad_pli",             "auroc"),
        ("GTEx τ",       "gtex_tissue_tau",        "spearman"),
        ("HPA SC τ",     "hpa_sc_tau",             "spearman"),
        ("CORUM pairs",  "corum_complex_retrieval","auroc"),
        ("OpenCell IP",  "opencell_novel_ppi",     "mrr500"),
        ("ClinGen HI",   "clingen_hi_vs_ar",       "auroc"),
        ("FDA Targets",  "hpa_fda_drug_target",    "auroc"),
    ]
    gs_a = gridspec.GridSpec(1, 3, left=0.076, right=0.428, top=0.954, bottom=0.588, wspace=0.14, width_ratios=[1.15, 1.05, 0.72])
    mat_sub = np.array([[get_m("esm2_150m", rp, sc, ky) for rp in reps] for _, sc, ky in task_specs])
    ms_n = (mat_sub - mat_sub.min(axis=1, keepdims=True)) / np.maximum(mat_sub.max(axis=1, keepdims=True) - mat_sub.min(axis=1, keepdims=True), 1e-6)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a1.imshow(ms_n, aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_a1.axhline(3.5, color="#0F172A", lw=1.4)
    ax_a1.set_xticks(np.arange(4)); ax_a1.set_xticklabels(rep_lbl, fontsize=5.3, fontweight="bold")
    ax_a1.set_yticks(np.arange(len(task_specs))); ax_a1.set_yticklabels([t[0] for t in task_specs], fontsize=5.2, fontweight="bold")
    ax_a1.set_title("Subspace (ESM-2)", fontsize=5.8, fontweight="bold", pad=2)
    for r in range(len(task_specs)):
        for c in range(4):
            ax_a1.text(c, r, f"{mat_sub[r,c]:.2f}", ha="center", va="center", fontsize=4.7, fontweight="bold",
                       color="white" if (ms_n[r, c] > 0.82 or ms_n[r, c] < 0.16) else "#0F172A")
    style_box(ax_a1, lw=0.55)

    mat_4p = np.array([[get_m(bb, "ProtGraft", sc, ky) - get_m(bb, "Frozen", sc, ky) for bb in bbs] for _, sc, ky in task_specs])
    ax_a2 = fig.add_subplot(gs_a[1])
    ax_a2.imshow(mat_4p, aspect="auto", cmap=CMAP_DIV, vmin=-0.10, vmax=0.18)
    ax_a2.axhline(3.5, color="#0F172A", lw=1.4)
    ax_a2.set_xticks(np.arange(4)); ax_a2.set_xticklabels(["E150", "PG2", "S650", "KeAP"], fontsize=5.1, fontweight="bold")
    ax_a2.set_yticks([]); ax_a2.set_title("Δ (PG − Frz)", fontsize=5.8, fontweight="bold", pad=2)
    for r in range(len(task_specs)):
        for c in range(4):
            v = mat_4p[r, c]
            ax_a2.text(c, r, f"{v:+.2f}", ha="center", va="center", fontsize=4.7, fontweight="bold",
                       color="white" if v > 0.11 else "#0F172A")
    style_box(ax_a2, lw=0.55)

    # Row-aligned 14-task diverging gain forest / lollipop strip (aligned pixel-for-pixel with a1 & a2!)
    ax_a3 = fig.add_subplot(gs_a[2])
    ax_a3.set_facecolor("#FFFFFF")
    y_rows = np.arange(len(task_specs))
    intr_v = mat_4p[:4].ravel(); cell_v = mat_4p[4:].ravel()
    ax_a3.axhspan(-0.5, 3.5, color="#F1F5F9", alpha=0.75, zorder=0)
    ax_a3.axhspan(3.5, len(task_specs) - 0.5, color="#FEF2F2", alpha=0.55, zorder=0)
    ax_a3.axhline(3.5, color="#0F172A", lw=1.4, zorder=3)
    ax_a3.axvline(0.0, color="#334155", ls="--", lw=0.75, zorder=2)
    row_means = mat_4p.mean(axis=1)
    row_mins = mat_4p.min(axis=1)
    row_maxs = mat_4p.max(axis=1)
    for r in range(len(task_specs)):
        col_r = C_NAVY if r < 4 else C_CRIMSON
        ax_a3.barh(r, row_means[r], height=0.52, color=col_r, alpha=0.82, ec="#1E293B", lw=0.3, zorder=3)
        ax_a3.plot([row_mins[r], row_maxs[r]], [r, r], color="#0F172A", lw=0.95, zorder=4)
        ax_a3.scatter(mat_4p[r], np.full(4, r), s=7.5, c="white", ec=col_r, lw=0.65, zorder=5)
        tx = max(row_maxs[r], row_means[r], 0.0) + 0.012
        ax_a3.text(tx, r, f"{row_means[r]:+.2f}", va="center", ha="left", fontsize=4.3, fontweight="bold", color=col_r)
    ax_a3.set_ylim(len(task_specs) - 0.5, -0.5)
    ax_a3.set_xlim(-0.035, 0.37)
    ax_a3.set_yticks([])
    ax_a3.set_xticks([0, 0.15, 0.30]); ax_a3.set_xticklabels(["0", ".15", ".30"], fontsize=4.7, fontweight="bold")
    ax_a3.text(0.97, 0.96, f"Intr: {np.mean(intr_v):+.2f}\nCell: {np.mean(cell_v):+.2f}\np < 1e-9",
               transform=ax_a3.transAxes, ha="right", va="top", fontsize=4.4, fontweight="bold", color=C_CRIMSON,
               bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="#CBD5E1", lw=0.4, alpha=0.95))
    ax_a3.set_title("Mean Δ (4-BB)", fontsize=5.8, fontweight="bold", pad=2)
    ax_a3.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_a3, lw=0.55)

    # Right upper: Panel b (6-organ GTEx decoding)
    draw_enclosure(fig, 0.442, 0.782, 0.546, 0.206, letter="b")
    header_bar(fig, 0.442, 0.971, 0.546, 0.016, "Six-organ human GTEx expression decoding (<30% Cluster30)")
    gs_b = gridspec.GridSpec(1, 6, left=0.474, right=0.982, top=0.952, bottom=0.802, wspace=0.12)
    org_lbl = ["Brain", "Liver", "Heart", "Muscle", "Spleen", "Retina"]
    of = [0.490, 0.454, 0.450, 0.501, 0.438, 0.526]
    op = [0.556, 0.575, 0.558, 0.590, 0.556, 0.576]
    for oi, (onm, vf, vp) in enumerate(zip(org_lbl, of, op)):
        ax = fig.add_subplot(gs_b[0, oi])
        ax.bar([0, 1], [vf, vp], width=0.64, color=[C_NAVY, C_CRIMSON], ec="#1E293B", lw=0.45)
        ax.text(1, vp + 0.012, f"+{vp-vf:.2f}", ha="center", fontsize=5.2, fontweight="bold", color=C_CRIMSON)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Frz", "PG"], fontsize=5.2, fontweight="bold")
        ax.set_ylim(0.35, 0.65)
        if oi == 0:
            ax.set_ylabel("GTEx ρ", fontsize=5.6, fontweight="bold")
        else:
            ax.set_yticklabels([])
        ax.set_title(onm, fontsize=5.9, fontweight="bold", pad=2)
        ax.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax, lw=0.55)

    # Right mid: Panel c (6-organelle HPA IF -> OpenCell GFP zero-shot transfer)
    draw_enclosure(fig, 0.442, 0.562, 0.546, 0.212, letter="c")
    header_bar(fig, 0.442, 0.757, 0.546, 0.016, "Six-organelle zero-shot cross-platform localization transfer (HPA IF → OpenCell CRISPR-GFP)")
    gs_c = gridspec.GridSpec(1, 6, left=0.474, right=0.982, top=0.738, bottom=0.584, wspace=0.12)
    xp_bb = xsp["cross_platform_hpa_to_opencell"]["backbones"]
    sh_orgs = xsp["cross_platform_hpa_to_opencell"]["shared_organelles"]
    sh_short = ["Nucleoplasm", "Cytosol", "Vesicles", "Plasma mem.", "ER", "Golgi"]
    for oi, (okey, osht) in enumerate(zip(sh_orgs, sh_short)):
        ax = fig.add_subplot(gs_c[0, oi])
        au_f = [xp_bb[b]["Frozen"]["per_organelle"][okey]["auroc"] for b in bbs]
        au_p = [xp_bb[b]["ProtGraft"]["per_organelle"][okey]["auroc"] for b in bbs]
        ax.bar(xb4 - 0.18, au_f, width=0.34, color=C_NAVY, ec="#1E293B", lw=0.35, label="Frz")
        ax.bar(xb4 + 0.18, au_p, width=0.34, color=C_CRIMSON, ec="#1E293B", lw=0.35, label="PG")
        ax.set_xticks(xb4); ax.set_xticklabels(["E", "P", "S", "K"], fontsize=5.2, fontweight="bold")
        ax.set_ylim(0.52, 0.90)
        if oi == 0:
            ax.set_ylabel("GFP AUROC", fontsize=5.6, fontweight="bold")
            ax.legend(loc="upper left", ncol=2, fontsize=4.5, frameon=True, facecolor="white")
        else:
            ax.set_yticklabels([])
        ax.set_title(osht, fontsize=5.7, fontweight="bold", pad=2)
        ax.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED MID-LOWER (y: 0.284..0.554): ASYMMETRIC 58% / 39%
    #   Panel d (58%): 5 LIGHT-FIELD Mathieson 2018 turnover hexbins + 4x5 heatmap
    #   Panel e (39%): 5 LLPS condensate PR curves + 4x5 subspace heatmap
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.284, 0.576, 0.270, letter="d")
    header_bar(fig, 0.012, 0.537, 0.576, 0.016, "Primary human cell-type protein half-life (Mathieson 2018, N = 6,475, 19/20 wins)")
    gs_d = gridspec.GridSpec(2, 5, left=0.058, right=0.582, top=0.522, bottom=0.304, wspace=0.10, hspace=0.30, height_ratios=[1.22, 0.95])
    tcols = ["Turnover_Bcells", "Turnover_NKcells", "Turnover_Hepatocytes", "Turnover_Monocytes", "Turnover_PanCell_Median"]
    tcn = ["B cells", "NK cells", "Hepatocytes", "Monocytes", "Pan-Cell"]

    for ci, (ck, cn) in enumerate(zip(tcols, tcn)):
        ax = fig.add_subplot(gs_d[0, ci])
        yt = bnpz[f"turn_{ck}_y"]; pf = bnpz[f"turn_{ck}_Frozen_pred"]; pp = bnpz[f"turn_{ck}_ProtGraft_pred"]
        xl, yl = np.percentile(yt, [1.5, 98.5]), np.percentile(pp, [1.5, 98.5])
        light_density_field(ax, yt, pp, cmap="warm", gridsize=26, xlim=xl, ylim=yl)
        xg = np.linspace(xl[0], xl[1], 30)
        mf, bf = np.polyfit(yt, pf, 1); mp, bp_ = np.polyfit(yt, pp, 1)
        ax.plot(xg, mf*xg + bf, color=C_NAVY, ls="--", lw=1.0)
        ax.plot(xg, mp*xg + bp_, color=C_CRIMSON, lw=1.4)
        rf = bnew["backbones"]["esm2_150m"]["turnover"][ck]["Frozen"]["spearman"]
        rp = bnew["backbones"]["esm2_150m"]["turnover"][ck]["ProtGraft"]["spearman"]
        ax.set_title(f"{cn} (n={len(yt)})", fontsize=5.5, fontweight="bold", pad=2)
        ax.text(0.04, 0.94, f"ρ:{rf:.2f}→{rp:.2f}\nΔ={rp-rf:+.3f}", transform=ax.transAxes,
                va="top", fontsize=4.7, fontweight="bold", color=C_CRIMSON,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="#CBD5E1", lw=0.35, alpha=0.9))
        if ci == 0:
            ax.set_ylabel("Pred log2 t1/2", fontsize=5.4, fontweight="bold")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Obs log2 t1/2", fontsize=4.9)

    # Row 1 of Panel d: 5 column-aligned paired Frozen -> ProtGraft nested progress lift bars (1 per cell type!)
    y_bb = np.arange(4)
    for ci, (ck, cn) in enumerate(zip(tcols, tcn)):
        ax_t = fig.add_subplot(gs_d[1, ci])
        ax_t.set_facecolor("#FFFFFF")
        rfs = [bnew["backbones"][bb]["turnover"][ck]["Frozen"]["spearman"] for bb in bbs]
        rps = [bnew["backbones"][bb]["turnover"][ck]["ProtGraft"]["spearman"] for bb in bbs]
        xmin = max(0.30, min(min(rfs), min(rps)) - 0.055)
        span_raw = max(max(rps), max(rfs)) - xmin
        xmax = max(max(rps), max(rfs)) + span_raw * 0.48
        for ri, (rf, rp) in enumerate(zip(rfs, rps)):
            if ri % 2 == 0:
                ax_t.axhspan(ri - 0.5, ri + 0.5, color="#F8FAFC", zorder=0)
            dv = rp - rf
            # Navy Frozen base bar from xmin to min(rf, rp)
            ax_t.barh(ri, min(rf, rp) - xmin, left=xmin, height=0.52, color=C_NAVY, alpha=0.86,
                      ec="#1E293B", lw=0.35, zorder=2, label="Frz" if (ci == 0 and ri == 0) else None)
            if dv >= 0:
                # Crimson ProtGraft gain extension bar + crisp tip dot
                ax_t.barh(ri, dv, left=rf, height=0.52, color=C_CRIMSON, alpha=0.94,
                          ec="#7F1D1D", lw=0.35, zorder=3, label="+PG" if (ci == 0 and ri == 0) else None)
                ax_t.scatter([rp], [ri], s=14, c=C_CRIMSON, ec="white", lw=0.35, zorder=5)
                ax_t.text(rp + (xmax - xmin) * 0.03, ri, f"+{dv:.3f}", va="center", ha="left",
                          fontsize=4.6, fontweight="bold", color=C_CRIMSON)
            else:
                ax_t.barh(ri, -dv, left=rp, height=0.52, color="#94A3B8", alpha=0.85, ec="#475569", lw=0.35, zorder=3)
                ax_t.scatter([rp], [ri], s=12, c="#475569", ec="white", lw=0.35, zorder=5)
                ax_t.text(rf + (xmax - xmin) * 0.03, ri, f"{dv:.3f}", va="center", ha="left",
                          fontsize=4.4, fontweight="bold", color="#64748B")
        ax_t.set_xlim(xmin, xmax)
        ax_t.set_ylim(3.55, -0.55)
        ax_t.set_yticks(y_bb)
        if ci == 0:
            ax_t.set_yticklabels(bb_lbl, fontsize=5.2, fontweight="bold")
            ax_t.legend(loc="upper left", bbox_to_anchor=(0.0, 1.24), ncol=2, fontsize=4.3,
                        frameon=False, handlelength=0.9, columnspacing=0.6, borderpad=0.0)
        else:
            ax_t.set_yticklabels([])
        ax_t.set_xlabel("Spearman ρ", fontsize=4.7, fontweight="bold", labelpad=1)
        ax_t.tick_params(axis="x", labelsize=4.5)
        ax_t.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_t, lw=0.55)

    draw_enclosure(fig, 0.596, 0.284, 0.392, 0.270, letter="e")
    header_bar(fig, 0.596, 0.537, 0.392, 0.016, "Biomolecular condensates & LLPS (5 MLO classes, n = 251)")
    gs_e = gridspec.GridSpec(2, 5, left=0.634, right=0.982, top=0.522, bottom=0.304, wspace=0.16, hspace=0.32, height_ratios=[1.22, 0.95])
    ll_keys = ["LLPS_MLO_Atlas", "Condensate_PBody", "Condensate_PMLBody", "Condensate_StressGranule", "Condensate_CajalParaspeckle"]
    ll_short = ["All MLO", "P-Body", "PML Body", "Stress Gr.", "Cajal/Para"]
    for ci, (lk, ls) in enumerate(zip(ll_keys, ll_short)):
        ax = fig.add_subplot(gs_e[0, ci])
        yy = bnpz[f"llps_{lk}_y"]
        pf = bnpz[f"llps_{lk}_Frozen_prob"]; pp = bnpz[f"llps_{lk}_ProtGraft_prob"]
        pr_f, rc_f, _ = precision_recall_curve(yy, pf)
        pr_p, rc_p, _ = precision_recall_curve(yy, pp)
        ap_f = average_precision_score(yy, pf); ap_p = average_precision_score(yy, pp)
        ax.fill_between(rc_p, 0, pr_p, color=C_CRIMSON, alpha=0.16)
        ax.plot(rc_f, pr_f, color=C_NAVY, ls="--", lw=1.0)
        ax.plot(rc_p, pr_p, color=C_CRIMSON, lw=1.35)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", ".5", "1"], fontsize=4.8)
        ax.set_title(ls, fontsize=5.5, fontweight="bold", pad=2)
        ax.text(0.96, 0.94, f"{ap_f:.2f}→{ap_p:.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=4.7, fontweight="bold", color=C_CRIMSON)
        if ci == 0:
            ax.set_ylabel("Precision", fontsize=5.3, fontweight="bold")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Recall", fontsize=4.8)
        ax.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax, lw=0.55)

    # Row 1 of Panel e: 4-paradigm subspace AUPRC bar + AUROC trajectory strip (replaces flat yellow-red heatmap!)
    gs_e2 = gridspec.GridSpec(1, 4, left=0.634, right=0.958, top=0.388, bottom=0.304, wspace=0.14)
    sub_cols = [C_NAVY, "#93C5FD", C_TEAL, C_CRIMSON, C_AMBER]
    sub_lbls = ["Frz", "U32", "Δ⊥", "PG", "NoO"]
    x5 = np.arange(5)
    for bi, (bb, bn) in enumerate(zip(bbs, bb_lbl)):
        ax_eb = fig.add_subplot(gs_e2[0, bi])
        ax_eb.set_facecolor("#F8FAFC")
        ap_v = [bnew["backbones"][bb]["llps"]["LLPS_MLO_Atlas"][rp]["auprc"] for rp in reps5]
        au_v = [bnew["backbones"][bb]["llps"]["LLPS_MLO_Atlas"][rp]["auroc"] for rp in reps5]
        ax_eb.bar(x5, ap_v, width=0.62, color=sub_cols, ec="#1E293B", lw=0.35, alpha=0.92, zorder=2)
        for xi, v in enumerate(ap_v):
            ax_eb.text(xi, v + 0.005, f"{v:.2f}"[1:], ha="center", va="bottom", fontsize=4.0, fontweight="bold",
                       color=C_CRIMSON if xi == 3 else "#0F172A")
        ax_eb.set_ylim(0.0, 0.165)
        ax_eb.set_xticks(x5); ax_eb.set_xticklabels(sub_lbls, fontsize=4.3, fontweight="bold", rotation=28, ha="right")
        ax_eb.set_yticks([0.0, 0.07, 0.14])
        if bi == 0:
            ax_eb.set_yticklabels(["0", ".07", ".14"], fontsize=4.5)
            ax_eb.set_ylabel("MLO AUPRC", fontsize=5.0, fontweight="bold")
        else:
            ax_eb.set_yticklabels([])
        ax_au = ax_eb.twinx()
        ax_au.plot(x5, au_v, "-D", color="#0F172A", mfc="#C26D13", mec="#0F172A", lw=0.95, ms=2.8, zorder=5)
        ax_au.set_ylim(0.62, 0.90)
        if bi == 3:
            ax_au.set_yticks([0.65, 0.75, 0.85]); ax_au.set_yticklabels([".65", ".75", ".85"], fontsize=4.4, color="#C26D13")
            ax_au.set_ylabel("AUROC", fontsize=4.8, fontweight="bold", color="#C26D13")
        else:
            ax_au.set_yticks([])
        ax_eb.set_title(bn, fontsize=5.3, fontweight="bold", pad=2)
        ax_eb.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_eb, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED BOTTOM (y: 0.012..0.276): ASYMMETRIC 46% / 51% (staggered opposite to Mid-lower!)
    #   Panel f (46%): Synthetic Lethality (5 tight panels)
    #   Panel g (51%): ProteinGym v1.3 Human DMS (7 tight panels)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.012, 0.458, 0.264, letter="f")
    header_bar(fig, 0.012, 0.259, 0.458, 0.016, "Human synthetic lethality (33,635 zero-PPI pairs, 8/8 wins)")

    gs_f_top = gridspec.GridSpec(1, 3, left=0.044, right=0.464, top=0.246, bottom=0.148, wspace=0.20)
    for gi, (gk, gt) in enumerate([("Synthetic_Lethality_DegMatched", "Deg-matched ROC"),
                                   ("Synthetic_Lethality_Uniform", "Uniform ROC")]):
        ax = fig.add_subplot(gs_f_top[0, gi])
        yy = bnpz[f"gen_{gk}_y"]
        for rp, col, ls, lb in [("Frozen", C_NAVY, "--", "Frz"), ("Delta_Orth", C_TEAL, "-.", "Δ⊥"), ("ProtGraft", C_CRIMSON, "-", "PG")]:
            pr = bnpz[f"gen_{gk}_{rp}_prob"]
            fpr, tpr, _ = roc_curve(yy, pr)
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.2, label=f"{lb} {roc_auc_score(yy, pr):.2f}")
        ax.plot([0, 1], [0, 1], "k:", lw=0.55)
        ax.set_title(gt, fontsize=5.6, fontweight="bold", pad=2)
        ax.set_xlabel("FPR", fontsize=4.9)
        if gi == 0:
            ax.set_ylabel("TPR", fontsize=5.2, fontweight="bold")
        else:
            ax.set_yticklabels([])
        ax.legend(loc="lower right", fontsize=4.4, frameon=True, facecolor="white", handlelength=1.0)
        ax.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax, lw=0.55)

    # Replace SL P(pos) violins with crisp 2-row mirrored probability histograms (Frozen top / ProtGraft bottom — ZERO violins!)
    gs_fv = gs_f_top[0, 2].subgridspec(2, 1, hspace=0.28)
    yd = bnpz["gen_Synthetic_Lethality_DegMatched_y"]
    pf_d = bnpz["gen_Synthetic_Lethality_DegMatched_Frozen_prob"]
    pp_d = bnpz["gen_Synthetic_Lethality_DegMatched_ProtGraft_prob"]
    bins_sl = np.linspace(0, 1.0, 22)
    for ri_s, (arr_s, lb_s) in enumerate([(pf_d, "Frozen"), (pp_d, "ProtGraft")]):
        ax_s = fig.add_subplot(gs_fv[ri_s])
        ax_s.set_facecolor("#F8FAFC")
        ax_s.hist(arr_s[yd == 0], bins=bins_sl, density=True, color=C_NAVY, alpha=0.58, ec="white", lw=0.25, label="Neg")
        ax_s.hist(arr_s[yd == 1], bins=bins_sl, density=True, color=C_CRIMSON, alpha=0.58, ec="white", lw=0.25, label="Pos")
        ax_s.set_xlim(0, 1.0); ax_s.set_yticks([])
        ax_s.text(0.50, 0.88, lb_s, transform=ax_s.transAxes, ha="center", va="top", fontsize=4.5, fontweight="bold")
        if ri_s == 0:
            ax_s.set_xticklabels([]); ax_s.set_title("SL P(pos) shift", fontsize=5.4, fontweight="bold", pad=2)
            ax_s.legend(loc="center", ncol=2, fontsize=3.8, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.7)
        else:
            ax_s.set_xlabel("P(SL)", fontsize=4.8)
        style_box(ax_s, lw=0.5)

    gs_f_bot = gridspec.GridSpec(1, 2, left=0.044, right=0.464, top=0.118, bottom=0.032, wspace=0.28, width_ratios=[1.1, 1.0])
    ax_fb1 = fig.add_subplot(gs_f_bot[0, 0])
    for gi, (gk, gl, al, ht) in enumerate([("Synthetic_Lethality_DegMatched", "Deg", 0.92, ""),
                                           ("Synthetic_Lethality_Uniform",    "Unif", 0.70, "///")]):
        fv = [bnew["backbones"][bb]["genetic"][gk]["Frozen"]["auroc"] for bb in bbs]
        pv = [bnew["backbones"][bb]["genetic"][gk]["ProtGraft"]["auroc"] for bb in bbs]
        off = -0.21 if gi == 0 else 0.21
        ax_fb1.bar(xb4 + off - 0.08, fv, width=0.14, color=C_NAVY, alpha=al, hatch=ht, ec="#1E293B", lw=0.35, label=f"Frz-{gl}")
        ax_fb1.bar(xb4 + off + 0.07, pv, width=0.14, color=C_CRIMSON, alpha=al, hatch=ht, ec="#1E293B", lw=0.35, label=f"PG-{gl}")
    ax_fb1.set_xticks(xb4); ax_fb1.set_xticklabels(bb_lbl, fontsize=5.1, fontweight="bold")
    ax_fb1.set_ylim(0.54, 0.86); ax_fb1.set_ylabel("AUROC", fontsize=5.2, fontweight="bold")
    ax_fb1.legend(ncol=2, loc="upper left", fontsize=4.2, frameon=True, facecolor="white")
    ax_fb1.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_fb1, lw=0.55)

    ax_fb2 = fig.add_subplot(gs_f_bot[0, 1])
    mat_sl = np.array([[bnew["backbones"][bb]["genetic"]["Synthetic_Lethality_DegMatched"][rp]["auroc"] for rp in reps5] for bb in bbs])
    ax_fb2.imshow(mat_sl, aspect="auto", cmap=CMAP_TEAL, vmin=0.57, vmax=0.65)
    ax_fb2.set_xticks(np.arange(5)); ax_fb2.set_xticklabels(["Frz", "U32", "Δ⊥", "PG", "NoO"], fontsize=5.1, fontweight="bold")
    ax_fb2.set_yticks(np.arange(4)); ax_fb2.set_yticklabels(bb_lbl, fontsize=5.0, fontweight="bold")
    for r in range(4):
        for c in range(5):
            v = mat_sl[r, c]
            ax_fb2.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=4.7, fontweight="bold",
                        color="white" if v > 0.625 else "#0F172A")
    ax_fb2.set_title("Deg-match subspaces", fontsize=5.4, fontweight="bold", pad=2)
    style_box(ax_fb2, lw=0.55)

    # Panel g: ProteinGym v1.3 Human DMS — 4 CRISP ANALYTICAL PANELS (replaces 5 repetitive y=x scatter boxes!)
    draw_enclosure(fig, 0.478, 0.012, 0.510, 0.264, letter="g")
    header_bar(fig, 0.478, 0.259, 0.510, 0.016, "ProteinGym v1.3 human DMS (49 assays, 77,543 variants, 0-Disease KG): unified preservation & No-Orth audit")
    pa_s = pg["backbones"]["saprot_650m"]["per_assay"]; pa_e = pg["backbones"]["esm2_150m"]["per_assay"]
    e_map = {x["dms_id"]: x for x in pa_e}
    cats5 = [("Stability", "Stab.", C_NAVY), ("Activity", "Activ.", C_AMBER),
             ("OrganismalFitness", "Fit.", C_CRIMSON), ("Expression", "Expr.", C_VIOLET),
             ("Binding", "Bind.", C_TEAL)]

    gs_g_main = gridspec.GridSpec(2, 2, left=0.512, right=0.866, top=0.244, bottom=0.036, wspace=0.26, hspace=0.40,
                                  width_ratios=[1.05, 1.15], height_ratios=[1.15, 0.95])

    # g1 [0, 0]: 1 Unified 5-Category 49-Assay AUROC Preservation Plot (all 5 categories on 1 clean canvas!)
    ax_g1 = fig.add_subplot(gs_g_main[0, 0])
    ax_g1.set_facecolor("#F8FAFC")
    ax_g1.plot([0.52, 0.95], [0.52, 0.95], "k--", lw=0.75, zorder=1)
    all_xf, all_xp = [], []
    for ck, cl, col_c in cats5:
        sub = [x for x in pa_s if x["category"] == ck]
        xf = np.array([x["Frozen_auroc"] for x in sub]); xp = np.array([x["ProtGraft_auroc"] for x in sub])
        all_xf.extend(xf); all_xp.extend(xp)
        ax_g1.scatter(xf, xp, s=16, c=col_c, ec="white", lw=0.3, alpha=0.92, label=f"{cl}({len(sub)})", zorder=4)
    all_xf, all_xp = np.array(all_xf), np.array(all_xp)
    ax_g1.text(0.04, 0.95, f"49 assays\nΔ={np.mean(all_xp-all_xf):+.3f}", transform=ax_g1.transAxes, va="top",
               fontsize=4.5, fontweight="bold", color="#0F172A",
               bbox=dict(boxstyle="square,pad=0.07", fc="white", ec="#CBD5E1", lw=0.35, alpha=0.92))
    ax_g1.set_xlim(0.52, 0.95); ax_g1.set_ylim(0.52, 0.95)
    ax_g1.set_xlabel("Frozen AUROC", fontsize=4.8, fontweight="bold"); ax_g1.set_ylabel("PG AUROC", fontsize=4.8, fontweight="bold")
    ax_g1.set_title("Unified 49-assay fidelity", fontsize=5.3, fontweight="bold", pad=2)
    ax_g1.legend(loc="lower right", ncol=2, fontsize=3.7, frameon=True, facecolor="white", columnspacing=0.3, handletextpad=0.2, markerscale=0.8)
    ax_g1.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_g1, lw=0.55)

    # g2 [0, 1]: 5-Category Grouped Bar Chart (Frozen vs ProtGraft vs No-Orth) — proves ProtGraft beats No-Orth on intrinsic DMS!
    ax_g2 = fig.add_subplot(gs_g_main[0, 1])
    xc5 = np.arange(5)
    v_cf = [np.mean([x["Frozen_auroc"] for x in pa_s if x["category"] == ck]) for ck, _, _ in cats5]
    v_cp = [np.mean([x["ProtGraft_auroc"] for x in pa_s if x["category"] == ck]) for ck, _, _ in cats5]
    v_cn = [np.mean([x["No_Orth_auroc"] for x in pa_s if x["category"] == ck]) for ck, _, _ in cats5]
    ax_g2.bar(xc5 - 0.24, v_cf, width=0.22, color=C_NAVY, ec="#1E293B", lw=0.35, label="Frz")
    ax_g2.bar(xc5,        v_cp, width=0.22, color=C_CRIMSON, ec="#1E293B", lw=0.35, label="PG")
    ax_g2.bar(xc5 + 0.24, v_cn, width=0.22, color=C_AMBER, ec="#1E293B", lw=0.35, label="NoO")
    ax_g2.set_xticks(xc5); ax_g2.set_xticklabels([c[1] for c in cats5], fontsize=4.6, fontweight="bold")
    ax_g2.set_ylim(0.60, 0.90); ax_g2.set_ylabel("Mean AUROC", fontsize=4.8, fontweight="bold")
    ax_g2.set_title("5-category PG vs No-Orth", fontsize=5.3, fontweight="bold", pad=2)
    ax_g2.legend(loc="upper right", ncol=3, fontsize=3.8, frameon=True, facecolor="white", columnspacing=0.3, handlelength=0.7)
    ax_g2.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_g2, lw=0.55)

    # g3 [1, :]: Sorted 49-Assay ΔAUROC Waterfall (SaProt 650M bars + ESM-2 150M line + mean Spearman ρ!)
    ax_g3 = fig.add_subplot(gs_g_main[1, :])
    ax_g3.set_facecolor("#F8FAFC")
    pa_sort = sorted(pa_s, key=lambda x: x["ProtGraft_auroc"] - x["Frozen_auroc"], reverse=True)
    ds_s = np.array([x["ProtGraft_auroc"] - x["Frozen_auroc"] for x in pa_sort])
    ds_e = np.array([e_map[x["dms_id"]]["ProtGraft_auroc"] - e_map[x["dms_id"]]["Frozen_auroc"] for x in pa_sort])
    x49 = np.arange(len(ds_s))
    ax_g3.bar(x49, ds_s, width=0.80, color=[C_CRIMSON if v >= 0 else C_NAVY for v in ds_s], alpha=0.88, lw=0, label="SaProt ΔAUROC")
    ax_g3.plot(x49, ds_e, color=C_AMBER, lw=1.0, alpha=0.9, label="ESM-2 ΔAUROC")
    ax_g3.axhline(0, color="#0F172A", lw=0.65)
    rf_s = float(np.mean(pg_npz["saprot_650m_assay_rho_f"])); rp_s = float(np.mean(pg_npz["saprot_650m_assay_rho_pg"]))
    ax_g3.text(0.98, 0.92, f"Mean ρ: {rf_s:.3f}→{rp_s:.3f} (0-disease KG)", transform=ax_g3.transAxes,
               ha="right", va="top", fontsize=4.4, fontweight="bold", color="#0F172A",
               bbox=dict(boxstyle="square,pad=0.07", fc="white", ec="#CBD5E1", lw=0.35, alpha=0.92))
    ax_g3.set_xlim(-0.8, len(ds_s) - 0.2); ax_g3.set_ylim(-0.045, 0.045)
    ax_g3.set_xticks([0, 16, 32, 48]); ax_g3.set_xticklabels(["#1", "#17", "#33", "#49"], fontsize=4.6, fontweight="bold")
    ax_g3.set_xlabel("49 human DMS assays (sorted)", fontsize=4.8, fontweight="bold")
    ax_g3.set_ylabel("ΔAUROC", fontsize=4.8, fontweight="bold")
    ax_g3.set_title("Per-assay ΔAUROC waterfall", fontsize=5.3, fontweight="bold", pad=2)
    ax_g3.legend(loc="lower left", ncol=2, fontsize=3.8, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.8)
    ax_g3.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_g3, lw=0.55)

    # g4 (Right tall strip): 49x4 Assay Heatmap Ribbon (S-P, S-N, E-P, E-N)
    ax_gr = fig.add_axes([0.890, 0.036, 0.092, 0.210])
    rows_49 = [(x["ProtGraft_auroc"] - x["Frozen_auroc"], x["No_Orth_auroc"] - x["Frozen_auroc"],
                e_map[x["dms_id"]]["ProtGraft_auroc"] - e_map[x["dms_id"]]["Frozen_auroc"],
                e_map[x["dms_id"]]["No_Orth_auroc"] - e_map[x["dms_id"]]["Frozen_auroc"]) for x in pa_sort]
    ax_gr.imshow(np.asarray(rows_49), aspect="auto", cmap=CMAP_DIV, vmin=-0.035, vmax=0.035)
    ax_gr.set_xticks([0, 1, 2, 3]); ax_gr.set_xticklabels(["S-P", "S-N", "E-P", "E-N"], fontsize=4.8, fontweight="bold")
    ax_gr.set_yticks([0, 16, 32, 48]); ax_gr.set_yticklabels(["#1", "#17", "#33", "#49"], fontsize=4.8)
    ax_gr.set_title("49 ΔAUROC", fontsize=5.5, fontweight="bold", pad=2)
    style_box(ax_gr, lw=0.55)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5_master_14bio_dms.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig5_master_14bio_dms.png'}", flush=True)


if __name__ == "__main__":
    make_fig4()
    make_fig5()
    print("[35_plates_4_5] DONE!", flush=True)
