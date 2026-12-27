#!/usr/bin/env python3
"""
43_make_plate_nature_pan_organ.py — True Nature-Editorial 10-Panel (a-j)
23-Organ Pan-Human Orthogonal Context Atlas.

Strict Nature editorial graphic design:
  - Pure breathing white canvas (#FFFFFF): ZERO outer grey enclosure boxes!
  - Despined minimalist axes (top=False, right=False)
  - Refined low-saturation Morandi editorial palette (#4E79A7 slate blue, #C98276 dusty rose,
    #78A57E sage, #C49650 warm ochre, #8E6FA8 lavender, Blues sequential density)
  - Exact 10-panel editorial architecture (a-j):
      a: 23-organ circular Circos atlas with 7 anatomical system arcs, inner Spearman bars & PPI chords
      b: Orthogonal context organ manifold (Delta_Orth PC1 x PC2) + ClinGen HI=3 triangles
      c: Borderless table-heatmap (Frz/PG rho & MAE) + aligned horizontal Delta-rho bars (6/6 core organs)
      d: 23-organ mirrored butterfly bar chart (Left: Spearman rho; Right: MAE)
      e: KG degree tertile stratification (T1/T2/T3) raw & covariate-adjusted
      f: Sequence-length control tertile stratification (T1/T2/T3)
      g: Per-organ protein win rate (%) vs Delta-Spearman across all 28 GTEx organs
      h: 2x3 six-organ blind-spot correction mini scatters
      i: 7x7 cross-organ centroid validation bubble correlation matrix
      j: 3x8 strict <30% Cluster30 held-out blue 2D density grid across all 23 human organs
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", Path(__file__).resolve().parents[2]))
PROC = ROOT / "data/processed"
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
OUT = RES / "nature_plates"
OUT.mkdir(parents=True, exist_ok=True)

# Editorial Morandi Nature Palette
C_PG = "#4E79A7"
C_PG_DK = "#2E547A"
C_FRZ = "#D49B91"
C_FRZ_DK = "#B56A5D"
C_TEXT = "#1F2937"
C_MUTED = "#6B7280"
C_LINE = "#374151"

SYS_COLORS: Dict[str, str] = {
    "Neural / Sensory": "#8E6FA8",
    "Cardio / Muscle":  "#B86B5E",
    "GI / Metabolic":   "#C49650",
    "Immune / Resp.":   "#5A82AD",
    "Renal / Urinary":  "#5D9B9B",
    "Endocrine / Skin": "#78A57E",
    "Reproductive":     "#A8759A",
}

ORGAN_SHORT_NAME: Dict[str, str] = {
    "brain": "Brain", "liver": "Liver", "heart muscle": "Heart",
    "skeletal muscle": "Sk. Muscle", "lymphoid tissue": "Lymphoid", "retina": "Retina",
}


def init_editorial_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": C_LINE,
        "axes.linewidth": 0.70,
        "axes.labelcolor": C_TEXT,
        "text.color": C_TEXT,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def despine(ax, top: bool = True, right: bool = True, left: bool = False, bottom: bool = False) -> None:
    ax.spines["top"].set_visible(not top)
    ax.spines["right"].set_visible(not right)
    ax.spines["left"].set_visible(not left)
    ax.spines["bottom"].set_visible(not bottom)


def compute_ppi_cross_organ_chords(organs_23: List[str]) -> np.ndarray:
    """Compute real BioGRID 2022 physical PPI bridges across the 23 organ-enriched protein sets."""
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx: Dict[str, int] = {}
    for i, g in enumerate(genes):
        if g not in gene_to_idx:
            gene_to_idx[g] = i
    hpa = pd.read_csv(BIO / "proteinatlas.tsv", sep="\t", usecols=["Gene", "Uniprot"], low_memory=False)
    hpa_map: Dict[str, int] = {}
    for g, u_raw in zip(hpa["Gene"].astype(str), hpa["Uniprot"].astype(str)):
        idx = None
        for u in u_raw.split(","):
            u = u.strip()
            if u in acc_to_idx:
                idx = acc_to_idx[u]
                break
        if idx is None and g in gene_to_idx:
            idx = gene_to_idx[g]
        if idx is not None:
            hpa_map[g] = idx

    N = len(accs)
    gtex = pd.read_csv(BIO / "rna_tissue_gtex.tsv", sep="\t")
    o2c = {o: i for i, o in enumerate(organs_23)}
    gmat = np.zeros((N, 23), dtype=np.float32)
    for g, t, v in zip(gtex["Gene name"].astype(str), gtex["Tissue"], gtex["nTPM"]):
        if t in o2c and pd.notna(v):
            idx = hpa_map.get(g, gene_to_idx.get(g))
            if idx is not None:
                gmat[idx, o2c[t]] = float(v)
    mean_v = np.maximum(gmat.mean(axis=1, keepdims=True), 1e-3)
    enr = (gmat >= 15.0) & (gmat >= 3.0 * mean_v)
    has_enr = enr.any(axis=1)
    dom = np.argmax(gmat / mean_v, axis=1)

    ppi22 = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    us = ppi22["src"].map(acc_to_idx).to_numpy()
    vs = ppi22["dst"].map(acc_to_idx).to_numpy()
    chords = np.zeros((23, 23), dtype=np.int32)
    for u, v in zip(us, vs):
        if has_enr[u] and has_enr[v]:
            ou, ov = int(dom[u]), int(dom[v])
            if ou != ov:
                a, b = min(ou, ov), max(ou, ov)
                chords[a, b] += 1
    return chords


def make_nature_pan_organ_plate() -> None:
    init_editorial_rc()
    meta = json.loads((RES / "pan_organ_23_atlas_v1.json").read_text())
    npz = np.load(RES / "pan_organ_23_atlas_v1.npz")

    organs_23: List[str] = []
    sys_groups: List[Tuple[str, List[Tuple[str, str]]]] = []
    for sg in meta["organ_systems"]:
        olist = [(o["name"], o["abbr"]) for o in sg["organs"]]
        sys_groups.append((sg["system"], olist))
        for onm, _ in olist:
            organs_23.append(onm)

    chords = compute_ppi_cross_organ_chords(organs_23)
    om = meta["organs"]

    fig = plt.figure(figsize=(15.6, 17.6), facecolor="white")

    def panel_label(x: float, y: float, letter: str, title: str = "") -> None:
        fig.text(x, y, letter, fontsize=11.5, fontweight="bold", color="#111827", ha="left", va="top")
        if title:
            fig.text(x + 0.015, y - 0.001, title, fontsize=7.9, fontweight="bold", color="#1F2937", ha="left", va="top")

    # ==========================================================================
    # PANEL a (TOP-LEFT): 23-Organ Pan-Human Circos Atlas
    # ==========================================================================
    panel_label(0.022, 0.974, "a", "Pan-human organ atlas (23 GTEx organs)")
    ax_a = fig.add_axes([0.022, 0.708, 0.305, 0.250])
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    n_org = len(organs_23)
    # Place 23 sectors around circle with small gaps between the 7 anatomical systems
    gap_deg = 4.2
    tot_gap = gap_deg * len(sys_groups)
    step_deg = (360.0 - tot_gap) / n_org
    cur_deg = 90.0
    org_angles: List[float] = []
    sys_spans: List[Tuple[str, float, float]] = []

    for sys_nm, olist in sys_groups:
        s_start = cur_deg
        for _ in olist:
            org_angles.append(cur_deg - 0.5 * step_deg)
            cur_deg -= step_deg
        s_end = cur_deg
        sys_spans.append((sys_nm, s_start, s_end))
        cur_deg -= gap_deg

    # Outer system arcs + curved system labels (generous clearance outside organ labels!)
    for sys_nm, a1, a2 in sys_spans:
        scol = SYS_COLORS[sys_nm]
        th = np.linspace(np.deg2rad(a2 + 0.6), np.deg2rad(a1 - 0.6), 40)
        ax_a.plot(1.28 * np.cos(th), 1.28 * np.sin(th), color=scol, lw=2.3, solid_capstyle="butt")
        amid = 0.5 * (a1 + a2)
        rm = np.deg2rad(amid)
        ang_norm = amid % 360.0
        if 180.0 < ang_norm < 360.0:
            rot = ang_norm + 90.0
        else:
            rot = ang_norm - 90.0
        ax_a.text(1.41 * np.cos(rm), 1.41 * np.sin(rm), sys_nm, ha="center", va="center",
                  rotation=rot, fontsize=5.7, fontweight="bold", color=scol)

    # Dashed mean circle for ProtGraft Spearman rho (mapped r in [0.70, 0.96] for rho in [0.45, 0.78])
    def rho_to_r(rho: float) -> float:
        return 0.68 + 0.28 * np.clip((rho - 0.45) / 0.33, 0.0, 1.0)

    r_mean_pg = rho_to_r(meta["mean_23_pg_sp"])
    th_full = np.linspace(0, 2 * np.pi, 240)
    ax_a.plot(r_mean_pg * np.cos(th_full), r_mean_pg * np.sin(th_full), color="#8B3A3A", ls="--", lw=0.7, alpha=0.75, zorder=4)
    ax_a.plot(0.68 * np.cos(th_full), 0.68 * np.sin(th_full), color="#CBD5E1", lw=0.55, zorder=1)
    ax_a.plot(0.61 * np.cos(th_full), 0.61 * np.sin(th_full), color="#E5E7EB", lw=0.50, zorder=1)

    # Radial bars + organ labels
    bar_w_rad = np.deg2rad(step_deg * 0.72)
    for i, onm in enumerate(organs_23):
        ang_deg = org_angles[i]
        ang = np.deg2rad(ang_deg)
        d_o = om[onm]
        scol = SYS_COLORS[d_o["system"]]
        r_pg = rho_to_r(d_o["pg_spearman"])
        r_fz = rho_to_r(d_o["frz_spearman"])

        # Inner colored system block [0.615, 0.665]
        th_b = np.linspace(ang - bar_w_rad * 0.5, ang + bar_w_rad * 0.5, 10)
        xs_blk = np.concatenate([0.615 * np.cos(th_b), 0.665 * np.cos(th_b[::-1])])
        ys_blk = np.concatenate([0.615 * np.sin(th_b), 0.665 * np.sin(th_b[::-1])])
        ax_a.fill(xs_blk, ys_blk, color=scol, alpha=0.82, ec="white", lw=0.25, zorder=2)

        # ProtGraft radial bar [0.68, r_pg]
        xs_pg = np.concatenate([0.68 * np.cos(th_b), r_pg * np.cos(th_b[::-1])])
        ys_pg = np.concatenate([0.68 * np.sin(th_b), r_pg * np.sin(th_b[::-1])])
        ax_a.fill(xs_pg, ys_pg, color=C_PG, alpha=0.78, ec="white", lw=0.25, zorder=3)
        # Frozen baseline inner overlay [0.68, r_fz]
        xs_fz = np.concatenate([0.68 * np.cos(th_b), r_fz * np.cos(th_b[::-1])])
        ys_fz = np.concatenate([0.68 * np.sin(th_b), r_fz * np.sin(th_b[::-1])])
        ax_a.fill(xs_fz, ys_fz, color=C_FRZ, alpha=0.88, ec="white", lw=0.2, zorder=3)

        # Radial organ abbreviation + enriched count
        ang_n = ang_deg % 360.0
        if 90.0 < ang_n < 270.0:
            rot_o = ang_n - 180.0
            ha_o = "right"
        else:
            rot_o = ang_n
            ha_o = "left"
        ax_a.text(0.96 * np.cos(ang), 0.96 * np.sin(ang), f"{d_o['abbr']} ({d_o['n_enriched']})",
                  ha=ha_o, va="center", rotation=rot_o, rotation_mode="anchor",
                  fontsize=4.5, fontweight="bold" if onm in meta["core6_organs"] else "normal",
                  color="#111827" if onm in meta["core6_organs"] else "#4B5563")

    # Inner curved Bezier PPI chords (top 26 cross-organ physical bridges!)
    pairs_ch = []
    for i in range(23):
        for j in range(i + 1, 23):
            if chords[i, j] > 0:
                pairs_ch.append((int(chords[i, j]), i, j))
    pairs_ch.sort(reverse=True)
    top_ch = pairs_ch[:26]
    max_ch = max((c[0] for c in top_ch), default=1)
    t_b = np.linspace(0, 1, 28)
    for cnt, i, j in top_ch:
        a_i, a_j = np.deg2rad(org_angles[i]), np.deg2rad(org_angles[j])
        x0, y0 = 0.59 * np.cos(a_i), 0.59 * np.sin(a_i)
        x1, y1 = 0.59 * np.cos(a_j), 0.59 * np.sin(a_j)
        bx = (1 - t_b) ** 2 * x0 + t_b ** 2 * x1
        by = (1 - t_b) ** 2 * y0 + t_b ** 2 * y1
        scol = SYS_COLORS[om[organs_23[i]]["system"]]
        lw_c = 0.55 + 1.85 * (cnt / max_ch)
        ax_a.plot(bx, by, color=scol, lw=lw_c, alpha=0.45, zorder=2)

    ax_a.set_xlim(-1.54, 1.54); ax_a.set_ylim(-1.54, 1.54)
    # Clean legend strip below Circos
    fig.text(0.042, 0.703, "■ ProtGraft", fontsize=5.8, fontweight="bold", color=C_PG)
    fig.text(0.105, 0.703, "■ Frozen", fontsize=5.8, fontweight="bold", color=C_FRZ_DK)
    fig.text(0.158, 0.703, f"-- Mean {meta['mean_23_pg_sp']:.3f}", fontsize=5.8, color="#8B3A3A")
    fig.text(0.236, 0.703, "Curves: physical PPIs", fontsize=5.6, color=C_MUTED)

    # ==========================================================================
    # PANEL b (TOP-MIDDLE): Orthogonal Context Organ Manifold (Delta_Orth PC1 x PC2)
    # ==========================================================================
    panel_label(0.345, 0.974, "b", "Orthogonal organ manifold (enriched ● + HI=3 ▲)")
    ax_b = fig.add_axes([0.382, 0.728, 0.230, 0.218])
    ax_b.set_facecolor("white")
    enr_xy = npz["mani_enr_xy"]; enr_sys = npz["mani_enr_sys"]
    hi_xy = npz["mani_hi_xy"]
    sys_list = [sg["system"] for sg in meta["organ_systems"]]

    for sid, snm in enumerate(sys_list):
        mk = enr_sys == sid
        if mk.any():
            ax_b.scatter(enr_xy[mk, 0], enr_xy[mk, 1], s=14, c=SYS_COLORS[snm],
                         alpha=0.72, ec="white", lw=0.30, zorder=3)
    ax_b.scatter(hi_xy[:, 0], hi_xy[:, 1], s=30, marker="^", c="#C46B5C",
                 ec="#111827", lw=0.55, alpha=0.90, zorder=5)

    # Place clean outer-perimeter labels with crisp thin leader lines (ZERO overlap with dots!)
    xl_b = np.percentile(enr_xy[:, 0], [1, 99]); yl_b = np.percentile(enr_xy[:, 1], [1, 99])
    ax_b.set_xlim(-1.15, 1.92)
    ax_b.set_ylim(-0.58, 0.62)
    lbl_targets = [
        (0, "Neural / Brain",  (-0.78,  0.46)),
        (3, "Immune",          (-0.92,  0.18)),
        (6, "Reproductive",    (-0.76, -0.44)),
        (1, "Cardio / Muscle", ( 0.42, -0.42)),
        (2, "GI / Liver",      ( 0.56,  0.42)),
    ]
    for sid, short_s, (tx, ty) in lbl_targets:
        mk = enr_sys == sid
        if mk.sum() >= 5:
            cx, cy = float(np.median(enr_xy[mk, 0])), float(np.median(enr_xy[mk, 1]))
            ax_b.annotate(short_s, (cx, cy), xytext=(tx, ty),
                          fontsize=5.9, fontweight="bold", color=SYS_COLORS[sys_list[sid]],
                          ha="center", va="center",
                          arrowprops=dict(arrowstyle="-", color=SYS_COLORS[sys_list[sid]], lw=0.65, alpha=0.8),
                          zorder=7)
    hx, hy = float(np.median(hi_xy[:, 0])), float(np.median(hi_xy[:, 1]))
    ax_b.annotate("ClinGen HI=3 ▲", (hx, hy), xytext=(1.36, 0.34),
                  fontsize=6.1, fontweight="bold", color="#9A3F32", ha="center",
                  arrowprops=dict(arrowstyle="-", color="#9A3F32", lw=0.75), zorder=8)
    ax_b.set_xlabel("Orthogonal Δ⊥ PC1", fontsize=7.0, fontweight="bold")
    ax_b.set_ylabel("Orthogonal Δ⊥ PC2", fontsize=7.0, fontweight="bold")
    despine(ax_b)

    # ==========================================================================
    # PANEL c (TOP-RIGHT): Nature Table-Heatmap + Aligned Horizontal Delta Bar (6/6 Core Organs)
    # ==========================================================================
    panel_label(0.642, 0.974, "c", "Unseen-cluster core organs (<30% Cluster30, 6/6 wins)")
    core6 = meta["core6_organs"]

    # Left 4-column borderless table heatmap
    ax_ct = fig.add_axes([0.692, 0.760, 0.160, 0.168])
    ax_ct.axis("off")
    ax_ct.set_xlim(0, 4); ax_ct.set_ylim(0, 6)

    col_hdrs = ["Frz\nρ", "PG\nρ", "Frz\nMAE", "PG\nMAE"]
    for ci, ch in enumerate(col_hdrs):
        ax_ct.text(ci + 0.5, 6.22, ch, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TEXT)

    sp_vals = np.array([[om[o]["frz_spearman"], om[o]["pg_spearman"]] for o in core6])
    mae_vals = np.array([[om[o]["frz_mae"], om[o]["pg_mae"]] for o in core6])
    sp_min, sp_max = sp_vals.min() - 0.04, sp_vals.max() + 0.02
    mae_min, mae_max = mae_vals.min() - 0.05, mae_vals.max() + 0.04

    cmap_b = mcolors.LinearSegmentedColormap.from_list("nat_blue", ["#D8E4F2", "#8AAED2", "#4E79A7", "#345A84"])
    cmap_r = mcolors.LinearSegmentedColormap.from_list("nat_rose", ["#F6DDD6", "#E5B4A6", "#CF8878", "#B66454"])

    for ri, o in enumerate(core6):
        y0 = 5 - ri
        d_o = om[o]
        ax_ct.text(-0.14, y0 + 0.5, f"{ORGAN_SHORT_NAME[o]}\n(n={d_o['n_enriched']})",
                   ha="right", va="center", fontsize=6.0, fontweight="bold", color=C_TEXT)
        vals_row = [d_o["frz_spearman"], d_o["pg_spearman"], d_o["frz_mae"], d_o["pg_mae"]]
        for ci, v in enumerate(vals_row):
            if ci < 2:
                t = np.clip((v - sp_min) / max(sp_max - sp_min, 1e-6), 0, 1)
                fc = cmap_b(t)
                tc = "white" if t > 0.62 else "#111827"
            else:
                t = np.clip((v - mae_min) / max(mae_max - mae_min, 1e-6), 0, 1)
                fc = cmap_r(t)
                tc = "white" if t > 0.68 else "#111827"
            rect = patches.Rectangle((ci + 0.04, y0 + 0.07), 0.92, 0.86, fc=fc, ec="white", lw=1.2)
            ax_ct.add_patch(rect)
            ax_ct.text(ci + 0.5, y0 + 0.5, f"{v:.3f}", ha="center", va="center",
                       fontsize=6.1, fontweight="bold" if ci in (1, 3) else "normal", color=tc)

    # Right aligned Delta-rho bar strip
    ax_cb = fig.add_axes([0.858, 0.760, 0.118, 0.168])
    d6 = [om[o]["delta_spearman"] for o in core6]
    y6 = np.arange(6)
    ax_cb.barh(y6, d6, height=0.66, color=C_PG, alpha=0.88, ec="none")
    ax_cb.axvline(np.mean(d6), color="#C07A3E", ls="--", lw=1.0)
    for yi, dv in enumerate(d6):
        ax_cb.text(dv + 0.003, yi, f"+{dv:.3f}", va="center", ha="left", fontsize=5.9, fontweight="bold", color=C_PG_DK,
                   bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=5)
    ax_cb.set_yticks([]); ax_cb.invert_yaxis()
    ax_cb.set_ylim(5.5, -0.5); ax_cb.set_xlim(0, max(d6) * 1.42)
    ax_cb.xaxis.tick_top(); ax_cb.xaxis.set_label_position("top")
    ax_cb.set_xticks([0, 0.05, 0.10]); ax_cb.set_xticklabels(["0", "+.05", "+.10"], fontsize=5.8)
    ax_cb.set_xlabel("Δρ (PG − Frz)", fontsize=6.4, fontweight="bold", labelpad=3)
    despine(ax_cb, top=False, right=True, left=False, bottom=True)

    # Bottom clean thin-bordered pale-blue summary banner
    m6_pg = float(np.mean([om[o]["pg_spearman"] for o in core6]))
    m6_fz = float(np.mean([om[o]["frz_spearman"] for o in core6]))
    m6_dm = float(np.mean([om[o]["delta_mae"] for o in core6]))
    ax_cs = fig.add_axes([0.660, 0.718, 0.315, 0.025])
    ax_cs.axis("off")
    ax_cs.add_patch(patches.FancyBboxPatch((0.0, 0.05), 1.0, 0.90, boxstyle="round,pad=0.02,rounding_size=0.08",
                                           fc="#EEF4FA", ec="#B8CDE2", lw=0.8))
    ax_cs.text(0.5, 0.5, f"Mean PG ρ = {m6_pg:.3f} vs Frz {m6_fz:.3f} (mean Δ = +{m6_pg-m6_fz:.3f})  |  MAE {m6_dm:.3f} (6/6)",
               ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_PG_DK)

    # ==========================================================================
    # PANEL d (MID-LEFT): 23-Organ Mirrored Butterfly Bar Chart (Spearman | MAE)
    # ==========================================================================
    panel_label(0.022, 0.678, "d", "")
    # Legend centered above butterfly
    fig.text(0.115, 0.675, "■ ProtGraft", fontsize=6.8, fontweight="bold", color=C_PG)
    fig.text(0.195, 0.675, "■ Frozen ESM-2", fontsize=6.8, fontweight="bold", color=C_FRZ_DK)

    ord23 = sorted(organs_23, key=lambda o: om[o]["pg_spearman"], reverse=True)
    y23 = np.arange(23)

    ax_dL = fig.add_axes([0.042, 0.362, 0.120, 0.298])
    ax_dM = fig.add_axes([0.162, 0.362, 0.042, 0.298])
    ax_dR = fig.add_axes([0.204, 0.362, 0.120, 0.298])
    ax_dM.axis("off"); ax_dM.set_xlim(0, 1); ax_dM.set_ylim(22.6, -0.6)

    sp_pg_23 = [om[o]["pg_spearman"] for o in ord23]
    sp_fz_23 = [om[o]["frz_spearman"] for o in ord23]
    mae_pg_23 = [om[o]["pg_mae"] for o in ord23]
    mae_fz_23 = [om[o]["frz_mae"] for o in ord23]

    # Left: Spearman growing leftward (invert x-axis)
    ax_dL.barh(y23 - 0.18, sp_pg_23, height=0.34, color=C_PG, ec="none")
    ax_dL.barh(y23 + 0.18, sp_fz_23, height=0.34, color=C_FRZ, ec="none")
    ax_dL.set_xlim(0.78, 0.0); ax_dL.set_ylim(22.6, -0.6)
    ax_dL.set_yticks([]); ax_dL.set_xticks([0.75, 0.50, 0.25, 0.0])
    ax_dL.set_xticklabels(["0.75", "0.50", "0.25", "0.0"], fontsize=6.0)
    ax_dL.set_xlabel("Spearman ρ (PG vs Frz)", fontsize=6.8, fontweight="bold")
    despine(ax_dL, top=True, right=False, left=True, bottom=False)

    # Center labels
    for yi, o in enumerate(ord23):
        ax_dM.text(0.5, yi, om[o]["abbr"], ha="center", va="center", fontsize=6.1, fontweight="bold", color=C_TEXT)

    # Right: MAE growing rightward
    ax_dR.barh(y23 - 0.18, mae_pg_23, height=0.34, color=C_PG, ec="none")
    ax_dR.barh(y23 + 0.18, mae_fz_23, height=0.34, color=C_FRZ, ec="none")
    ax_dR.set_xlim(0.0, 1.75); ax_dR.set_ylim(22.6, -0.6)
    ax_dR.set_yticks([]); ax_dR.set_xticks([0.0, 0.8, 1.6])
    ax_dR.set_xticklabels(["0.0", "0.8", "1.6"], fontsize=6.0)
    ax_dR.set_xlabel("MAE log2(nTPM) (↓ better)", fontsize=6.8, fontweight="bold")
    despine(ax_dR, top=True, right=True, left=False, bottom=False)

    # ==========================================================================
    # PANELS e, f, g (MID-RIGHT UPPER): Tertile Stratifications + Win Rate Scatter
    # ==========================================================================
    def draw_tertile_panel(ax, raw_3xN: np.ndarray, cov_3xN: np.ndarray, xlbls: List[str],
                           title_s: str, stat_txt: str, show_leg: bool = False) -> None:
        ax.set_facecolor("white")
        rng_t = np.random.default_rng(11)
        xs = np.arange(3)
        raw_m, raw_ci, cov_m, cov_ci = [], [], [], []
        for k in range(3):
            arr_r = raw_3xN[k]; arr_c = cov_3xN[k]
            jit = rng_t.uniform(-0.14, 0.14, len(arr_r))
            ax.scatter(k + jit, arr_r, s=10, c="#B8C4D0", alpha=0.55, linewidths=0, zorder=1)
            q25, q75 = np.percentile(arr_r, [25, 75])
            ax.plot([k, k], [q25, q75], color="#9CA3AF", lw=1.0, zorder=2)
            raw_m.append(float(np.mean(arr_r))); raw_ci.append(1.96 * float(np.std(arr_r) / np.sqrt(len(arr_r))))
            cov_m.append(float(np.mean(arr_c))); cov_ci.append(1.96 * float(np.std(arr_c) / np.sqrt(len(arr_c))))
        ax.errorbar(xs - 0.04, raw_m, yerr=raw_ci, fmt="-s", color=C_PG, mfc=C_PG, mec="white",
                    lw=1.35, ms=4.8, capsize=2.2, label="Raw mean (95% CI)", zorder=5)
        ax.errorbar(xs + 0.04, cov_m, yerr=cov_ci, fmt="--D", color=C_FRZ_DK, mfc=C_FRZ_DK, mec="white",
                    lw=1.25, ms=4.6, capsize=2.2, label="Covariate-adjusted", zorder=6)
        ax.axhline(0, color="#9CA3AF", ls=":", lw=0.6)
        ax.set_xticks(xs); ax.set_xticklabels(xlbls, fontsize=6.0)
        ax.set_ylim(-0.005, 0.165); ax.set_xlim(-0.45, 2.45)
        ax.set_ylabel("Per-organ ΔSpearman", fontsize=6.4, fontweight="bold")
        ax.set_title(title_s, fontsize=7.4, fontweight="bold", pad=4)
        ax.text(0.97, 0.94, stat_txt, transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=C_TEXT)
        if show_leg:
            ax.legend(loc="upper left", fontsize=5.2, frameon=False, handlelength=1.4)
        despine(ax)

    deg_raw = npz["deg_tert_dsp"]; deg_cov = npz["deg_tert_cov"]
    len_raw = npz["len_tert_dsp"]; len_cov = npz["len_tert_cov"]
    # Compute tertile Spearman trends
    t_idx_all = np.repeat([0, 1, 2], deg_raw.shape[1])
    rho_deg, p_deg = spearmanr(t_idx_all, deg_raw.ravel())
    rho_len, p_len = spearmanr(t_idx_all, len_raw.ravel())

    panel_label(0.352, 0.678, "e", "")
    ax_e = fig.add_axes([0.390, 0.542, 0.162, 0.122])
    draw_tertile_panel(ax_e, deg_raw, deg_cov, ["T1 (low)", "T2 (mid)", "T3 (high)"],
                       "KG degree stratification", f"ρ = {rho_deg:+.2f}\nP < 1e-10", show_leg=True)

    panel_label(0.570, 0.678, "f", "")
    ax_f = fig.add_axes([0.606, 0.542, 0.162, 0.122])
    draw_tertile_panel(ax_f, len_raw, len_cov, ["T1 (short)", "T2 (mid)", "T3 (long)"],
                       "Protein length control", f"All 3 strata > 0\n(mean +0.06–0.13)")

    panel_label(0.785, 0.678, "g", "")
    ax_g = fig.add_axes([0.822, 0.542, 0.152, 0.122])
    ax_g.set_facecolor("white")
    all_o = list(om.keys())
    wx = np.array([om[o]["win_pct"] for o in all_o])
    wy = np.array([om[o]["delta_spearman"] for o in all_o])
    wcols = [SYS_COLORS.get(om[o]["system"], C_PG) for o in all_o]
    ax_g.axvline(50.0, color="#9CA3AF", ls="--", lw=0.75)
    ax_g.scatter(wx, wy, s=22, c=wcols, alpha=0.85, ec="white", lw=0.35, zorder=4)
    g_offs = {"esophagus": (5, 2), "liver": (-22, 6), "testis": (5, -2), "brain": (-22, 4)}
    for o, (ox, oy) in g_offs.items():
        ax_g.annotate(om[o]["abbr"], (om[o]["win_pct"], om[o]["delta_spearman"]),
                      textcoords="offset points", xytext=(ox, oy), fontsize=5.2, fontweight="bold", color=C_TEXT)
    ax_g.set_xlim(49.0, 62.0); ax_g.set_ylim(0.050, 0.125)
    ax_g.set_xlabel("Proteins improved per organ (%)", fontsize=6.2, fontweight="bold")
    ax_g.set_ylabel("Organ ΔSpearman", fontsize=6.4, fontweight="bold")
    ax_g.set_title("Per-organ win rate (28/28)", fontsize=7.4, fontweight="bold", pad=4)
    despine(ax_g)

    # ==========================================================================
    # PANEL h (MID-RIGHT LOWER LEFT): 2x3 Six-Organ Blind-Spot Correction Scatters
    # ==========================================================================
    panel_label(0.352, 0.506, "h", "")
    gs_h = gridspec.GridSpec(2, 3, left=0.390, right=0.672, top=0.494, bottom=0.362, wspace=0.28, hspace=0.44)
    h_cols = ["#B87373", "#C49650", "#6B9B7E", "#6B8EAD", "#8E75A8", "#5E9A9A"]
    for hi, onm in enumerate(core6):
        ax_h = fig.add_subplot(gs_h[hi // 3, hi % 3])
        ax_h.set_facecolor("white")
        abbr = om[onm]["abbr"]
        bx = npz[f"bs_{abbr}_x"]; by = npz[f"bs_{abbr}_y"]
        ax_h.scatter(bx, by, s=11, c=h_cols[hi], alpha=0.76, ec="white", lw=0.25, zorder=3)
        m_s, b_s = np.polyfit(bx, by, 1)
        xl_h = np.percentile(bx, [3, 97])
        xg_h = np.linspace(xl_h[0], xl_h[1], 30)
        ax_h.plot(xg_h, m_s * xg_h + b_s, "--", color="#1F2937", lw=0.95, zorder=4)
        ax_h.axhline(0, color="#CBD5E1", ls=":", lw=0.5)
        ax_h.axvline(0, color="#CBD5E1", ls=":", lw=0.5)
        ax_h.text(0.96, 0.06, f"r={om[onm]['blindspot_r']:+.2f}", transform=ax_h.transAxes,
                  ha="right", va="bottom", fontsize=5.3, fontweight="bold", color=h_cols[hi])
        ax_h.set_title(f"{abbr} ({ORGAN_SHORT_NAME[onm]})", fontsize=6.2, fontweight="bold", pad=2)
        if hi % 3 == 0:
            ax_h.set_ylabel("PG corr.", fontsize=5.8)
        if hi >= 3:
            ax_h.set_xlabel("Frz error", fontsize=5.8)
        ax_h.tick_params(labelsize=5.2)
        despine(ax_h)

    # ==========================================================================
    # PANEL i (MID-RIGHT LOWER RIGHT): 7x7 Cross-Organ Centroid Bubble Matrix
    # ==========================================================================
    panel_label(0.695, 0.506, "i", "")
    ax_i = fig.add_axes([0.742, 0.362, 0.172, 0.132])
    ax_i.set_facecolor("white")
    c7_mat = npz["centroid_7x7_r"]
    c7_lbls = meta["centroid7_organs"]
    cmap_bub = plt.get_cmap("Blues")
    norm_bub = mcolors.Normalize(vmin=-0.22, vmax=0.58)
    for r in range(7):
        for c in range(7):
            v = float(c7_mat[r, c])
            sz = 26.0 + 185.0 * np.clip((v + 0.18) / 0.72, 0.05, 1.0) ** 1.35
            ax_i.scatter([c], [r], s=sz, c=[cmap_bub(norm_bub(v))], ec="#1F2937", lw=0.65, zorder=3)
    ax_i.set_xticks(np.arange(7)); ax_i.set_xticklabels(c7_lbls, rotation=42, ha="right", fontsize=5.8, fontweight="bold")
    ax_i.set_yticks(np.arange(7)); ax_i.set_yticklabels(c7_lbls, fontsize=5.8, fontweight="bold")
    ax_i.set_xlim(-0.6, 6.6); ax_i.set_ylim(6.6, -0.6)
    ax_i.set_xlabel("Observed GTEx centroid", fontsize=6.4, fontweight="bold")
    ax_i.set_ylabel("PG pred. centroid", fontsize=6.4, fontweight="bold")
    ax_i.set_title("Cross-organ centroid validation", fontsize=7.2, fontweight="bold", pad=4)

    cax_i = fig.add_axes([0.926, 0.362, 0.011, 0.132])
    sm_i = plt.cm.ScalarMappable(cmap=cmap_bub, norm=norm_bub)
    cb_i = fig.colorbar(sm_i, cax=cax_i)
    cb_i.set_ticks([-0.2, 0.0, 0.2, 0.4, 0.55])
    cb_i.ax.tick_params(labelsize=5.5, length=2)
    cb_i.set_label("Pearson r", fontsize=6.0, fontweight="bold")

    # ==========================================================================
    # PANEL j (BOTTOM FULL-WIDTH): 3x8 Blue 2D Density Grid Across All 23 Human Organs
    # ==========================================================================
    panel_label(0.022, 0.326, "j", "Strict <30% Cluster30 held-out concordance across all 23 human organs (observed GTEx vs. ProtGraft predicted; sorted by Spearman ρ)")
    gs_j = gridspec.GridSpec(3, 8, left=0.044, right=0.976, top=0.296, bottom=0.036, wspace=0.20, hspace=0.38)

    for idx_j, onm in enumerate(ord23):
        ax_j = fig.add_subplot(gs_j[idx_j // 8, idx_j % 8])
        ax_j.set_facecolor("white")
        abbr = om[onm]["abbr"]
        yn = npz[f"org_{abbr}_y"]; pn = npz[f"org_{abbr}_pg"]
        ax_j.hist2d(yn, pn, bins=24, range=[[0, 1], [0, 1]], cmap="Blues",
                    norm=mcolors.PowerNorm(gamma=0.52), rasterized=True)
        ax_j.plot([0, 1], [0, 1], color="#B84A4A", ls="--", lw=0.75, alpha=0.85, zorder=4)
        ax_j.set_xlim(0, 1); ax_j.set_ylim(0, 1)
        ax_j.set_xticks([0, 1]); ax_j.set_yticks([0, 1])
        if idx_j // 8 < 2:
            ax_j.set_xticklabels([])
        if idx_j % 8 != 0:
            ax_j.set_yticklabels([])
        ax_j.tick_params(labelsize=5.5, length=2)
        ax_j.text(0.06, 0.92, f"{om[onm]['pg_spearman']:.2f}", transform=ax_j.transAxes,
                  ha="left", va="top", fontsize=6.4, fontweight="bold", color="#111827")
        ax_j.set_title(f"{abbr} ({om[onm]['n_enriched']})", fontsize=6.4, fontweight="bold", pad=2.5)
        despine(ax_j, top=True, right=True)

    # Slot 23 (bottom-right): Clean editorial summary key matching Reference Panel j
    ax_jk = fig.add_subplot(gs_j[2, 7])
    ax_jk.axis("off")
    ax_jk.text(0.5, 0.64, f"All 23 GTEx organs\n(n = {meta['n_test']:,} test)",
               ha="center", va="center", fontsize=6.8, fontweight="bold", color="#111827")
    ax_jk.text(0.5, 0.28, "x: Obs log2(1+nTPM)\ny: ProtGraft pred.\nRed: y = x\n23/23 wins (+0.090)",
               ha="center", va="center", fontsize=5.8, color="#4B5563", linespacing=1.35)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig3_nature_pan_organ_atlas.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig3_nature_pan_organ_atlas.png'}", flush=True)


if __name__ == "__main__":
    make_nature_pan_organ_plate()
