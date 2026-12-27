#!/usr/bin/env python3
"""
36_make_plates_fig6_fig7.py — Staggered Light-Background Ultra-Dense Nature Plates for Main Figs. 6 & 7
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
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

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
ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
RES = ROOT / "results"
OUT = RES / "nature_plates"
OUT.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# MAIN FIG 6: STAGGERED LIGHT-CANVAS 31-SUBPANEL 9-BB, 18-METHOD & HOT-SWAP PLATE
# ==============================================================================
def make_fig6():
    kg16 = json.loads((RES / "kg_baselines_16m_v1.json").read_text())
    lg9 = json.loads((RES / "large_plms_9bb_v1.json").read_text())
    bio11 = json.loads((RES / "bio_double_dissociation_v1.json").read_text())
    sota = json.loads((RES / "sota_ontoprotein_am_saprot35m_v1.json").read_text())
    dsc = np.load(RES / "downstream_cache.npz", allow_pickle=True)
    s35_cv = sota["saprot_35m_clinvar26"]

    def m_lg(mk, fld, sub=None):
        rf, rp = lg9[mk]["B0_Frozen"], lg9[mk]["ProtGraft"]
        if sub is None:
            return float(np.mean([r[fld] for r in rf])), float(np.mean([r[fld] for r in rp]))
        return float(np.mean([r["ppi"][fld][sub] for r in rf])), float(np.mean([r["ppi"][fld][sub] for r in rp]))

    bb_rows = [
        ("SaProt 35M",     35,   "3D",     0.171, 0.215, 0.177, 0.088, 0.113, 0.391, 0.539, 0.060, 0.079, s35_cv["frozen_mean"], s35_cv["protgraft_mean"], 1.000),
        ("ESM-2 150M",    150,   "MLM",    0.201, 0.238, 0.211, 0.103, 0.127, 0.419, 0.540, 0.070, 0.086, 0.903, 0.909, 1.000),
        ("ProGen2-S",     151,   "AR",     0.147, 0.199, 0.154, 0.087, 0.115, 0.371, 0.527, 0.067, 0.085, 0.895, 0.905, 1.000),
        ("ProtBERT",      420,   "BERT",   0.177, 0.214, 0.179, 0.094, 0.118, 0.403, 0.543, 0.067, 0.082, 0.903, 0.906, 1.000),
        ("KeAP 420M",     420,   "KG-PT",  0.174, 0.210, 0.173, 0.096, 0.117, 0.399, 0.534, 0.066, 0.082, 0.904, 0.912, 1.000),
        ("ESM-2 650M",    650,   "MLM",    0.215, 0.242, 0.221, 0.101, 0.124, 0.460, 0.553, 0.072, 0.081, 0.905, 0.909, 1.000),
        ("SaProt 650M",   650,   "3D",     0.204, 0.235, 0.207, 0.104, 0.121, 0.451, 0.563, 0.071, 0.082, 0.902, 0.907, 1.000),
    ]
    for mk, lbl, pm, para in [("prott5_xl", "ProtT5-XL 1.2B", 1200, "T5"), ("esm2_3b", "ESM-2 3B", 3000, "MLM-3B")]:
        gf, gp = m_lg(mk, "gomf"); gc = float(np.mean([r["gomf_cold"] for r in lg9[mk]["ProtGraft"]]))
        pf, pp = m_lg(mk, "biogrid_both", "mrr"); rf, rp = m_lg(mk, "reactome19")
        of, op = m_lg(mk, "ot_0dis"); cf, cp = m_lg(mk, "clinvar26")
        bb_rows.append((lbl, pm, para, gf, gp, gc, pf, pp, rf, rp, of, op, cf, cp, 1.000))

    fig = plt.figure(figsize=(16.0, 20.0), facecolor="white")

    # ------------------------------------------------------------------
    # STAGGERED ROW 1 (y: 0.660..0.988): ASYMMETRIC 32% (2x2 FULL-INK SHADED SCALING RIBBONS!) / 65% (3x3 radar + Pair B + 9x7 matrix)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.660, 0.316, 0.328, letter="a")
    header_bar(fig, 0.012, 0.971, 0.316, 0.016, "Scaling across 9 pLMs (35M → 3.0B, 5 paradigms)")
    gs_a = gridspec.GridSpec(2, 2, left=0.044, right=0.322, top=0.952, bottom=0.690, wspace=0.28, hspace=0.38)
    x9s = np.arange(9)
    lbl9s = ["S35", "E150", "PG2", "PB", "KP", "E650", "S650", "T5", "E3B"]
    for si, (tl, fi, pi, ylm) in enumerate([("GO-MF AUPRC", 3, 4, (0.125, 0.268)), ("Reactome-19", 8, 9, (0.34, 0.60)),
                                            ("BioGRID '26", 6, 7, (0.075, 0.146)), ("Open Targets", 10, 11, (0.052, 0.091))]):
        ax = fig.add_subplot(gs_a[si // 2, si % 2])
        vf9 = np.array([r[fi] for r in bb_rows]); vp9 = np.array([r[pi] for r in bb_rows])
        # Nested stacked bars + shaded gain ribbon + trendline (ZERO blank log-axis voids!)
        ax.fill_between(x9s, vf9, vp9, color=C_CRIMSON, alpha=0.18, zorder=1)
        ax.bar(x9s, vf9, width=0.68, color=C_NAVY, alpha=0.72, ec="#1E293B", lw=0.3, label="Frz", zorder=2)
        ax.bar(x9s, vp9 - vf9, bottom=vf9, width=0.68, color=C_CRIMSON, alpha=0.88, ec="#1E293B", lw=0.3, label="+PG", zorder=3)
        ax.plot(x9s, vp9, "-o", color="#7F1D1D", lw=1.1, ms=2.4, zorder=4)
        ax.set_xticks(x9s); ax.set_xticklabels(lbl9s, rotation=40, ha="right", fontsize=4.3, fontweight="bold")
        ax.set_ylim(*ylm); ax.set_title(tl, fontsize=5.7, fontweight="bold", pad=2)
        if si == 0:
            ax.legend(loc="upper left", ncol=2, fontsize=4.2, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.7)
        ax.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax, lw=0.55)

    draw_enclosure(fig, 0.336, 0.660, 0.652, 0.328, letter="b")
    header_bar(fig, 0.336, 0.971, 0.652, 0.016, "Nine-backbone 3×3 radar atlas (CKA32=1.000), Matched-420M SOTA Pair B (ProtBERT vs KeAP vs OntoProtein) & 9×7 matrix")
    gs_b_rad = gridspec.GridSpec(3, 3, left=0.346, right=0.674, top=0.946, bottom=0.674, wspace=0.32, hspace=0.50)
    r_axes = ["GO", "Cold", "PPI", "React", "OT"]
    r_max = [0.26, 0.24, 0.145, 0.59, 0.090]
    angs = np.linspace(0, 2 * np.pi, len(r_axes), endpoint=False).tolist()
    angs_c = angs + [angs[0]]
    for bi, r in enumerate(bb_rows):
        ax = fig.add_subplot(gs_b_rad[bi // 3, bi % 3], projection="polar")
        vf = [r[3]/r_max[0], r[3]/r_max[1], r[6]/r_max[2], r[8]/r_max[3], r[10]/r_max[4]]
        vp = [r[4]/r_max[0], r[5]/r_max[1], r[7]/r_max[2], r[9]/r_max[3], r[11]/r_max[4]]
        ax.plot(angs_c, vf + [vf[0]], color=C_NAVY, lw=1.0, ls="--"); ax.fill(angs_c, vf + [vf[0]], color=C_NAVY, alpha=0.14)
        ax.plot(angs_c, vp + [vp[0]], color=C_CRIMSON, lw=1.35);      ax.fill(angs_c, vp + [vp[0]], color=C_CRIMSON, alpha=0.22)
        ax.set_xticks(angs); ax.set_xticklabels(r_axes, fontsize=4.6, fontweight="bold")
        ax.tick_params(axis="x", pad=0.5)
        ax.set_ylim(0, 1.02); ax.set_yticks([0.5, 1.0]); ax.set_yticklabels([])
        ax.grid(True, ls=":", lw=0.4, alpha=0.55)
        ax.set_title(f"{r[0]} [{r[2]}]", fontsize=5.2, fontweight="bold", pad=8.5)

    # Right stack of Panel b: Top = Matched-420M 3-Way SOTA Pair B (6-model bars + 6x4 fidelity/complementarity heatmap); Bottom = 9x7 gain matrix
    gs_b_rt = gridspec.GridSpec(2, 1, left=0.732, right=0.982, top=0.954, bottom=0.686, hspace=0.30, height_ratios=[0.96, 1.24])
    gs_pb_2 = gs_b_rt[0].subgridspec(1, 2, wspace=0.34, width_ratios=[1.35, 0.90])
    pb3 = sota["pair_b_3way_ontoprotein"]
    m6_keys = [
        ("PB",     "ProtBERT_420M_Frozen",       C_SLATE),
        ("KeAP",   "KeAP_420M_Frozen",           C_NAVY),
        ("Onto",   "OntoProtein_420M_Frozen",    C_TEAL),
        ("PB+PG",  "ProtBERT_420M+ProtGraft",    C_AMBER),
        ("KP+PG",  "KeAP_420M+ProtGraft",        "#C26D13"),
        ("On+PG",  "OntoProtein_420M+ProtGraft", C_CRIMSON),
    ]
    ax_pb = fig.add_subplot(gs_pb_2[0])
    t_b1 = [("GO", "gomf_obs"), ("Cld", "gomf_cold"), ("PPI", "ppi26_mrr"), ("OC", "opencell_auprc"), ("CG", "clingen_auroc")]
    xtb = np.arange(len(t_b1)); wb = 0.13
    for mi, (ml, mk, mc) in enumerate(m6_keys):
        vs = [pb3[mk][tk] for _, tk in t_b1]
        ax_pb.bar(xtb + (mi - 2.5) * wb, vs, width=wb * 0.90, color=mc, ec="#1E293B", lw=0.28, label=ml)
    ax_pb.set_xticks(xtb); ax_pb.set_xticklabels([t[0] for t in t_b1], fontsize=4.6, fontweight="bold")
    ax_pb.set_ylim(0.05, 0.94); ax_pb.set_ylabel("Pair B (420M)", fontsize=4.8, fontweight="bold")
    ax_pb.set_title("3-way SOTA (PB/KeAP/Onto)", fontsize=5.1, fontweight="bold", pad=2)
    ax_pb.legend(ncol=3, loc="upper left", fontsize=3.4, frameon=True, facecolor="white", columnspacing=0.3, handlelength=0.65)
    ax_pb.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_pb, lw=0.55)

    ax_pb2 = fig.add_subplot(gs_pb_2[1])
    c_pb2 = [("OC", "opencell_auprc"), ("CG", "clingen_auroc"), ("CV", "clinvar26_auroc"), ("CKA", "cka_top32")]
    raw_pb2 = np.array([[pb3[mk][tk] for _, tk in c_pb2] for _, mk, _ in m6_keys])
    nrm_pb2 = (raw_pb2 - raw_pb2.min(axis=0, keepdims=True)) / np.maximum(raw_pb2.max(axis=0, keepdims=True) - raw_pb2.min(axis=0, keepdims=True), 1e-6)
    nrm_pb2[:, 3] = np.clip((raw_pb2[:, 3] - 0.85) / 0.15, 0, 1)
    ax_pb2.imshow(nrm_pb2, aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_pb2.axhline(2.5, color="#0F172A", lw=1.0)
    ax_pb2.set_xticks(np.arange(4)); ax_pb2.set_xticklabels([c[0] for c in c_pb2], fontsize=4.3, fontweight="bold")
    ax_pb2.set_yticks(np.arange(6)); ax_pb2.set_yticklabels([m[0] for m in m6_keys], fontsize=4.2, fontweight="bold")
    for r in range(6):
        for c in range(4):
            v = raw_pb2[r, c]
            ax_pb2.text(c, r, f"{v:.2f}" if c < 3 else f"{v:.2f}", ha="center", va="center", fontsize=3.8, fontweight="bold",
                        color="white" if (nrm_pb2[r, c] > 0.78 or nrm_pb2[r, c] < 0.18) else "#0F172A")
    ax_pb2.set_title("Complementarity", fontsize=5.1, fontweight="bold", pad=2)
    style_box(ax_pb2, lw=0.55)

    ax_g9 = fig.add_subplot(gs_b_rt[1])
    bcols = ["ΔGO", "ΔCld", "ΔPPI", "ΔRct", "ΔOT", "ΔCV", "CKA"]
    raw9 = np.array([[r[4]-r[3], r[5]-r[3], r[7]-r[6], r[9]-r[8], r[11]-r[10], r[13]-r[12], r[14]] for r in bb_rows])
    disp9 = np.zeros_like(raw9)
    for ci in range(6):
        mx = max(np.max(np.abs(raw9[:, ci])), 1e-6)
        disp9[:, ci] = np.clip(raw9[:, ci] / mx, -0.25, 1.0) * 0.5 + 0.5
    disp9[:, 6] = 0.95
    ax_g9.imshow(disp9, aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_g9.set_xticks(np.arange(7)); ax_g9.set_xticklabels(bcols, rotation=26, ha="right", fontsize=5.0, fontweight="bold")
    ax_g9.set_yticks(np.arange(9)); ax_g9.set_yticklabels([r[0] for r in bb_rows], fontsize=4.8, fontweight="bold")
    for r in range(9):
        for c in range(7):
            v = raw9[r, c]
            txt = "1.00" if c == 6 else (f"{v:+.2f}" if c == 3 else f"{v:+.3f}")
            ax_g9.text(c, r, txt, ha="center", va="center", fontsize=4.3, fontweight="bold",
                       color="white" if disp9[r, c] > 0.78 else "#0F172A")
    style_box(ax_g9, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED ROW 2 (y: 0.326..0.652): ASYMMETRIC 56% / 41%
    #   Panel c (56%): 2x3 multi-objective Pareto scatters across 18 methods
    #   Panel d (41%): Legacy biophysical probe collapse + Full 18x7 scorecard
    # ------------------------------------------------------------------
    m5 = kg16["methods"]
    methods18 = [
        ("ProtGraft",       "Ours",   0.237, 0.211, 0.129, 1.000, 0.948,  0.178,  0.918,  23.0, 0.49),
        ("Frozen ESM-2",    "Base",   0.201, 0.201, 0.108, 1.000, 1.000,  0.476,  0.983,   0.1, 0.10),
        ("No-Orth",         "Ablat",  0.241, 0.210, 0.126, 0.898, 0.780, -0.176,  0.665,  22.5, 0.49),
        ("Bottom-32",       "Ablat",  0.240, 0.209, 0.126, 0.896, 0.785, -0.210,  0.630,  22.8, 0.49),
        ("Random-32",       "Ablat",  0.239, 0.208, 0.126, 0.903, 0.790, -0.501,  0.540,  22.8, 0.49),
        ("GraphPrefix",     "FT",     0.201, 0.201, 0.108, 0.977, 0.910,  0.120,  0.860, 1040., 5.66),
        ("LayerNorm Only",  "Ablat",  0.202, 0.202, 0.100, 0.901, 0.760, -0.650,  0.410,   0.5, 0.20),
        ("Shuffled-KG",     "Ablat",  0.207, 0.206, 0.106, 0.903, 0.820, -0.150,  0.680,  23.0, 0.49),
        ("KG LoRA r=16",    "FT",     0.198, 0.198, 0.109, 0.393, 0.380, -1.200,  0.120, 1230., 5.73),
        ("KG Full FT",      "FT",     0.191, 0.191, 0.105, 0.340, 0.320, -2.400, -0.350, 1060., 6.69),
        ("HGT (GNN)",       "GNN",    0.180, 0.130, 0.114, 0.467, 0.410, -18.20, -3.200,   4.7, 1.35),
        ("RGAT (GNN)",      "GNN",    0.196, 0.153, 0.121, 0.488, 0.430, -16.40, -2.900,   3.9, 1.42),
        ("FiLM Mod.",       "Fusion", 0.215, 0.166, 0.118, m5["FiLM_Modulation"]["cka_top32"], m5["FiLM_Modulation"]["cka_full"], m5["FiLM_Modulation"]["frozen_tm_r2"], m5["FiLM_Modulation"]["frozen_gravy_r2"], 19.6, 0.51),
        ("Gated MLP",       "Fusion", 0.238, 0.157, 0.121, m5["Gated_MLP_Fusion"]["cka_top32"],m5["Gated_MLP_Fusion"]["cka_full"],m5["Gated_MLP_Fusion"]["frozen_tm_r2"],m5["Gated_MLP_Fusion"]["frozen_gravy_r2"], 20.0, 0.51),
        ("Node2Vec+Fuse",   "KGE",    0.231, 0.201, 0.128, m5["Node2Vec_Fusion"]["cka_top32"], m5["Node2Vec_Fusion"]["cka_full"], m5["Node2Vec_Fusion"]["frozen_tm_r2"], m5["Node2Vec_Fusion"]["frozen_gravy_r2"], 17.2, 0.47),
        ("TransE+Fuse",     "KGE",    0.235, 0.199, 0.129, m5["TransE_Fusion"]["cka_top32"],   m5["TransE_Fusion"]["cka_full"],   m5["TransE_Fusion"]["frozen_tm_r2"],   m5["TransE_Fusion"]["frozen_gravy_r2"],   10.3, 0.51),
        ("RotatE+Fuse",     "KGE",    0.225, 0.202, 0.127, m5["RotatE_Fusion"]["cka_top32"],   m5["RotatE_Fusion"]["cka_full"],   m5["RotatE_Fusion"]["frozen_tm_r2"],   m5["RotatE_Fusion"]["frozen_gravy_r2"],   17.4, 0.51),
        ("Direct Concat",   "Fusion", 0.243, 0.200, 0.129, 0.222, 0.215, -175.1, -18.50,  15.0, 0.50),
    ]
    gcols = {"Ours": C_CRIMSON, "Base": "#111", "KGE": C_VIOLET, "Fusion": C_AMBER, "GNN": "#4B7299", "FT": C_TEAL, "Ablat": C_SLATE}
    gmks = {"Ours": "*", "Base": "P", "KGE": "s", "Fusion": "D", "GNN": "^", "FT": "v", "Ablat": "o"}

    draw_enclosure(fig, 0.012, 0.326, 0.556, 0.326, letter="c")
    header_bar(fig, 0.012, 0.635, 0.556, 0.016, "Multi-paradigm competitive audit across 18 methods: shaded Pareto zones, composite ranking, rose petals & family Δ")
    gs_c = gridspec.GridSpec(2, 3, left=0.052, right=0.562, top=0.618, bottom=0.352, wspace=0.32, hspace=0.36)

    # c1: Shaded-Zone Pareto Dominance Landscape (Top-32 CKA vs Cold GO-MF — NO blank white interior!)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c1.axvspan(0.10, 0.85, ymin=0, ymax=0.78, color="#FEE2E2", alpha=0.55, zorder=0)   # Collapse / drift zone
    ax_c1.axvspan(0.85, 1.06, ymin=0.78, ymax=1.0, color="#DCFCE7", alpha=0.65, zorder=0) # Pareto-optimal zone
    ax_c1.axvspan(0.10, 0.85, ymin=0.78, ymax=1.0, color="#FEF3C7", alpha=0.45, zorder=0) # Subspace-drift zone
    ax_c1.text(0.14, 0.132, "Collapse\nzone", fontsize=4.6, fontweight="bold", color="#9B1C1C")
    ax_c1.text(0.14, 0.214, "Drift zone", fontsize=4.6, fontweight="bold", color="#92400E")
    ax_c1.text(0.87, 0.215, "Optimal", fontsize=4.6, fontweight="bold", color="#0F766E")
    # Shaded family envelopes
    for grp_k, col_k in [("KGE", C_VIOLET), ("GNN", "#4B7299"), ("FT", C_TEAL), ("Fusion", C_AMBER), ("Ablat", C_SLATE)]:
        xs_g = [m[5] for m in methods18 if m[1] == grp_k]
        ys_g = [m[3] for m in methods18 if m[1] == grp_k]
        if len(xs_g) >= 2:
            ax_c1.add_patch(patches.Ellipse((np.mean(xs_g), np.mean(ys_g)),
                                            max(np.ptp(xs_g)*1.35, 0.08), max(np.ptp(ys_g)*1.35, 0.012),
                                            fc=col_k, ec=col_k, alpha=0.16, lw=0.7, zorder=2))
    for m in methods18:
        grp = m[1]; sz = 115 if grp == "Ours" else (42 if grp == "Base" else 24)
        ax_c1.scatter(m[5], m[3], s=sz, c=gcols[grp], marker=gmks[grp], ec="#111", lw=0.45, zorder=5 if grp=="Ours" else 3)
    ax_c1.annotate("PG", (1.0, 0.211), textcoords="offset points", xytext=(-13, -7), fontsize=5.2, fontweight="bold", color=C_CRIMSON)
    ax_c1.set_xlim(0.12, 1.06); ax_c1.set_ylim(0.124, 0.222)
    ax_c1.set_xlabel("Top-32 CKA", fontsize=5.0, fontweight="bold"); ax_c1.set_ylabel("Cold GO-MF", fontsize=5.0, fontweight="bold")
    ax_c1.set_title("Pareto dominance zones", fontsize=5.6, fontweight="bold", pad=2)
    style_box(ax_c1, lw=0.55)

    # c2: Stacked Composite Score Ranking across top 10 representative methods (100% visually full!)
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    rep10 = [methods18[i] for i in [0, 1, 2, 5, 8, 9, 10, 12, 14, 17]]
    s_go   = np.array([m[2]/0.243 for m in rep10])
    s_cld  = np.array([m[3]/0.211 for m in rep10])
    s_ppi  = np.array([m[4]/0.129 for m in rep10])
    s_cka  = np.array([m[5]       for m in rep10])
    tot10  = s_go + s_cld + s_ppi + s_cka
    ord10  = np.argsort(-tot10)
    y10    = np.arange(len(rep10))
    ax_c2.barh(y10, s_go[ord10],  height=0.70, color=C_CRIMSON, label="GO")
    ax_c2.barh(y10, s_cld[ord10], left=s_go[ord10], height=0.70, color=C_TEAL, label="Cold")
    ax_c2.barh(y10, s_ppi[ord10], left=(s_go+s_cld)[ord10], height=0.70, color=C_AMBER, label="PPI")
    ax_c2.barh(y10, s_cka[ord10], left=(s_go+s_cld+s_ppi)[ord10], height=0.70, color=C_NAVY, label="CKA")
    ax_c2.set_yticks(y10); ax_c2.set_yticklabels([rep10[i][0][:10] for i in ord10], fontsize=4.4, fontweight="bold")
    ax_c2.invert_yaxis(); ax_c2.set_xlim(0, 4.35); ax_c2.set_xlabel("Composite score (/4)", fontsize=5.0, fontweight="bold")
    ax_c2.set_title("Multi-axis composite rank", fontsize=5.6, fontweight="bold", pad=2)
    ax_c2.legend(loc="lower right", ncol=2, fontsize=4.0, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.7)
    style_box(ax_c2, lw=0.55)

    # c3: Filled Paradigm Polar / Nightingale Rose Profile across 6 Method Families!
    ax_c3 = fig.add_subplot(gs_c[0, 2], projection="polar")
    fams = [
        ("ProtGraft", [0.98, 1.00, 1.00, 1.00, 0.88, 0.96], C_CRIMSON),
        ("Ablations", [0.95, 0.98, 0.94, 0.90, 0.42, 0.96], C_SLATE),
        ("Fine-Tune", [0.81, 0.93, 0.83, 0.57, 0.25, 0.15], C_TEAL),
        ("KGE+Fuse",  [0.95, 0.95, 0.99, 0.19, 0.05, 0.97], C_VIOLET),
        ("Fusion",    [0.95, 0.83, 0.95, 0.30, 0.10, 0.96], C_AMBER),
        ("GNN",       [0.77, 0.67, 0.91, 0.48, 0.08, 0.99], "#4B7299"),
    ]
    ax6_l = ["GO", "Cold", "PPI", "CKA", "Tm", "Spd"]
    ang6 = np.linspace(0, 2*np.pi, 6, endpoint=False).tolist(); ang6_c = ang6 + [ang6[0]]
    for fnm, fvals, fcol in fams:
        lw_p = 1.6 if fnm == "ProtGraft" else 0.95
        alp_p = 0.24 if fnm == "ProtGraft" else 0.07
        ax_c3.plot(ang6_c, fvals + [fvals[0]], color=fcol, lw=lw_p, label=fnm)
        ax_c3.fill(ang6_c, fvals + [fvals[0]], color=fcol, alpha=alp_p)
    ax_c3.set_xticks(ang6); ax_c3.set_xticklabels(ax6_l, fontsize=4.8, fontweight="bold")
    ax_c3.tick_params(axis="x", pad=0.5); ax_c3.set_ylim(0, 1.05); ax_c3.set_yticks([0.5, 1.0]); ax_c3.set_yticklabels([])
    ax_c3.set_title("6-paradigm radar", fontsize=5.6, fontweight="bold", pad=8)
    ax_c3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=3.9, frameon=False, columnspacing=0.5, handlelength=0.8)

    # c4: 6-Paradigm x 5-Metric Signed Δ vs Frozen Diverging Tile Heatmap!
    ax_c4 = fig.add_subplot(gs_c[1, 0])
    fam_keys = [("ProtGraft", ["Ours"]), ("Ablations", ["Ablat"]), ("Fine-Tune", ["FT"]),
                ("GNN", ["GNN"]), ("KGE+Fuse", ["KGE"]), ("Fusion", ["Fusion"])]
    frz_ref = methods18[1]
    mat_fd = np.zeros((6, 5))
    for ri, (fnm, grps) in enumerate(fam_keys):
        sub = [m for m in methods18 if m[1] in grps]
        mat_fd[ri, 0] = (np.mean([m[2] for m in sub]) - frz_ref[2]) * 100
        mat_fd[ri, 1] = (np.mean([m[3] for m in sub]) - frz_ref[3]) * 100
        mat_fd[ri, 2] = (np.mean([m[4] for m in sub]) - frz_ref[4]) * 100
        mat_fd[ri, 3] = (np.mean([m[5] for m in sub]) - frz_ref[5]) * 100
        mat_fd[ri, 4] = np.clip(np.mean([m[7] for m in sub]) - frz_ref[7], -20, 1)
    fd_disp = np.zeros_like(mat_fd)
    fd_disp[:, :3] = np.clip(mat_fd[:, :3] / 5.0, -1, 1) * 0.5 + 0.5
    fd_disp[:, 3]  = np.clip(mat_fd[:, 3] / 80.0, -1, 0.2) * 0.5 + 0.5
    fd_disp[:, 4]  = np.clip(mat_fd[:, 4] / 15.0, -1, 0.2) * 0.5 + 0.5
    ax_c4.imshow(fd_disp, aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_c4.set_xticks(np.arange(5)); ax_c4.set_xticklabels(["ΔGO", "ΔCld", "ΔPPI", "ΔCKA", "ΔTm"], fontsize=4.7, fontweight="bold")
    ax_c4.set_yticks(np.arange(6)); ax_c4.set_yticklabels([f[0] for f in fam_keys], fontsize=4.7, fontweight="bold")
    for r in range(6):
        for c in range(5):
            v = mat_fd[r, c]
            txt = f"{v:+.1f}" if abs(v) < 10 else f"{v:+.0f}"
            ax_c4.text(c, r, txt, ha="center", va="center", fontsize=4.3, fontweight="bold",
                       color="white" if (fd_disp[r, c] > 0.78 or fd_disp[r, c] < 0.22) else "#0F172A")
    ax_c4.set_title("Family Δ vs Frozen", fontsize=5.6, fontweight="bold", pad=2)
    style_box(ax_c4, lw=0.55)

    # c5: Grouped Family Bar Chart (Obs GO-MF vs Cold GO-MF vs PPI '26)
    ax_c5 = fig.add_subplot(gs_c[1, 1])
    xf6 = np.arange(6)
    v_go6  = [np.mean([m[2] for m in methods18 if m[1] in g]) for _, g in fam_keys]
    v_cl6  = [np.mean([m[3] for m in methods18 if m[1] in g]) for _, g in fam_keys]
    v_pp6  = [np.mean([m[4] for m in methods18 if m[1] in g]) for _, g in fam_keys]
    ax_c5.bar(xf6 - 0.25, v_go6, width=0.24, color=C_CRIMSON, ec="#111", lw=0.35, label="GO-Obs")
    ax_c5.bar(xf6,        v_cl6, width=0.24, color=C_NAVY,    ec="#111", lw=0.35, label="Cold 0-ch")
    ax_c5.bar(xf6 + 0.25, v_pp6, width=0.24, color=C_TEAL,    ec="#111", lw=0.35, label="PPI '26")
    ax_c5.axhline(0.201, color=C_NAVY, ls="--", lw=0.6, alpha=0.65)
    ax_c5.set_xticks(xf6); ax_c5.set_xticklabels(["PG", "Abl", "FT", "GNN", "KGE", "Fus"], fontsize=4.8, fontweight="bold")
    ax_c5.set_ylim(0.08, 0.265); ax_c5.set_ylabel("Score", fontsize=5.0, fontweight="bold")
    ax_c5.set_title("Utility vs cold safety", fontsize=5.6, fontweight="bold", pad=2)
    ax_c5.legend(loc="lower left", ncol=3, fontsize=3.9, frameon=True, facecolor="white", columnspacing=0.3, handlelength=0.7)
    ax_c5.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_c5, lw=0.55)

    # c6: Speedup (x) & VRAM Compression (x) vs Fine-Tuning (Filled Log Bars!)
    ax_c6 = fig.add_subplot(gs_c[1, 2])
    eff_nms = ["vs Full FT", "vs LoRA", "vs Prefix", "vs HGT", "vs RGAT"]
    spd_x   = [1060/23.0, 1230/23.0, 1040/23.0, 4.7/23.0, 3.9/23.0]
    mem_x   = [6.69/0.49, 5.73/0.49, 5.66/0.49, 1.35/0.49, 1.42/0.49]
    xe5 = np.arange(5)
    ax_c6.bar(xe5 - 0.19, spd_x, width=0.36, color=C_CRIMSON, ec="#111", lw=0.4, label="Speedup (×)")
    ax_c6.bar(xe5 + 0.19, mem_x, width=0.36, color=C_NAVY,    ec="#111", lw=0.4, label="VRAM sav. (×)")
    ax_c6.set_yscale("log"); ax_c6.axhline(1.0, color="#111", ls="--", lw=0.6)
    for xi, sv, mv in zip(xe5, spd_x, mem_x):
        if sv >= 10:
            ax_c6.text(xi - 0.19, sv*1.12, f"{sv:.0f}×", ha="center", fontsize=4.4, fontweight="bold", color=C_CRIMSON)
        ax_c6.text(xi + 0.19, mv*1.12, f"{mv:.1f}×", ha="center", fontsize=4.3, fontweight="bold", color=C_NAVY)
    ax_c6.set_xticks(xe5); ax_c6.set_xticklabels(["FullFT", "LoRA", "Pref", "HGT", "RGAT"], fontsize=4.8, fontweight="bold")
    ax_c6.set_ylim(0.12, 120); ax_c6.set_ylabel("Ratio (×, log)", fontsize=5.0, fontweight="bold")
    ax_c6.set_title("ProtGraft efficiency gain", fontsize=5.6, fontweight="bold", pad=2)
    ax_c6.legend(loc="upper right", fontsize=4.1, frameon=True, facecolor="white")
    ax_c6.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_c6, lw=0.55)

    draw_enclosure(fig, 0.576, 0.326, 0.412, 0.326, letter="d")
    header_bar(fig, 0.576, 0.635, 0.412, 0.016, "Legacy zero-retrain probe collapse & 18-method scorecard")
    gs_d = gridspec.GridSpec(1, 2, left=0.624, right=0.982, top=0.618, bottom=0.352, wspace=0.42, width_ratios=[0.85, 1.15])
    ax_d1 = fig.add_subplot(gs_d[0])
    c_e = [
        ("Frozen",    0.476,  0.983, "#111"), ("ProtGraft", 0.178,  0.918, C_CRIMSON),
        ("No-Orth",  -0.176,  0.665, C_SLATE), ("Random-32",-0.501,  0.540, C_SLATE),
        ("FiLM",      m5["FiLM_Modulation"]["frozen_tm_r2"],  m5["FiLM_Modulation"]["frozen_gravy_r2"], C_AMBER),
        ("Gated MLP", m5["Gated_MLP_Fusion"]["frozen_tm_r2"], m5["Gated_MLP_Fusion"]["frozen_gravy_r2"], C_AMBER),
        ("Node2Vec",  m5["Node2Vec_Fusion"]["frozen_tm_r2"],  m5["Node2Vec_Fusion"]["frozen_gravy_r2"], C_VIOLET),
        ("RotatE",    m5["RotatE_Fusion"]["frozen_tm_r2"],    m5["RotatE_Fusion"]["frozen_gravy_r2"], C_VIOLET),
        ("TransE",    m5["TransE_Fusion"]["frozen_tm_r2"],    m5["TransE_Fusion"]["frozen_gravy_r2"], C_VIOLET),
        ("Concat",   -175.1, -18.50, C_NAVY),
    ]
    ye = np.arange(len(c_e))
    ax_d1.barh(ye - 0.18, [c[1] for c in c_e], height=0.34, color=[c[3] for c in c_e], ec="#111", lw=0.38, label="Tm R²")
    ax_d1.barh(ye + 0.18, [c[2] for c in c_e], height=0.34, color=[c[3] for c in c_e], alpha=0.4, hatch="///", ec="#111", lw=0.38, label="GRAVY")
    ax_d1.set_xscale("symlog", linthresh=1.0); ax_d1.axvline(0, color="#111", lw=0.65)
    ax_d1.set_yticks(ye); ax_d1.set_yticklabels([c[0] for c in c_e], fontsize=5.0, fontweight="bold")
    ax_d1.invert_yaxis(); ax_d1.set_xlim(-500, 3.5)
    ax_d1.set_xlabel("Legacy R² (symlog)", fontsize=5.1, fontweight="bold")
    ax_d1.legend(loc="lower left", fontsize=4.4, frameon=True, facecolor="white")
    ax_d1.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_d1, lw=0.55)

    ax_d2 = fig.add_subplot(gs_d[1])
    sc_c = ["GO", "Cld", "PPI", "C32", "FCK", "Tm", "GR"]
    raw_sc = np.array([[m[2], m[3], m[4], m[5], m[6], m[7], m[8]] for m in methods18])
    mat_sc = np.zeros_like(raw_sc)
    for ci in range(7):
        col = np.clip(raw_sc[:, ci], -2.0, None) if ci >= 5 else raw_sc[:, ci]
        mat_sc[:, ci] = (col - col.min()) / max(col.max() - col.min(), 1e-6)
    ax_d2.imshow(mat_sc, aspect="auto", cmap=CMAP_SCORE, vmin=0, vmax=1)
    ax_d2.set_xticks(np.arange(7)); ax_d2.set_xticklabels(sc_c, fontsize=5.0, fontweight="bold")
    ax_d2.set_yticks(np.arange(len(methods18))); ax_d2.set_yticklabels([m[0] for m in methods18], fontsize=4.6, fontweight="bold")
    for r in range(len(methods18)):
        for c in range(7):
            v = raw_sc[r, c]
            txt = f"{v:.0f}" if abs(v) >= 10 else f"{v:.2f}"
            ax_d2.text(c, r, txt, ha="center", va="center", fontsize=4.2, fontweight="bold",
                       color="white" if (mat_sc[r, c] < 0.20 or mat_sc[r, c] > 0.86) else "#0F172A")
    style_box(ax_d2, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED ROW 3 (y: 0.012..0.318): ASYMMETRIC 60% / 37%
    #   Panel e (60%): Balanced 2x3 (6-panel!) LIGHT-FIELD Zero-retrain 2026 Hot-Swap (aligned with Panel f's 2x2!)
    #   Panel f (37%): 2x2 Efficiency & 3.0B Paradox / Organ Swap quad
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.012, 0.596, 0.306, letter="e")
    header_bar(fig, 0.012, 0.301, 0.596, 0.016, "Zero-retrain 2026 Nyström hot-swap (0.03 s · 0 gradient steps · 7,200× faster than prefix)")
    gs_e = gridspec.GridSpec(2, 3, left=0.048, right=0.598, top=0.284, bottom=0.044, wspace=0.28, hspace=0.40)

    r22 = dsc["hs_r22"]; r26 = dsc["hs_r26"]
    lr22 = np.log10(np.maximum(r22, 1)); lr26 = np.log10(np.maximum(r26, 1))

    # e1 [0, 0]: Per-edge rank-jump light-field hexbin
    ax_e1 = fig.add_subplot(gs_e[0, 0])
    light_density_field(ax_e1, lr22, lr26, cmap="warm", gridsize=26, xlim=(0, 2.75), ylim=(0, 2.75),
                        roi=(1.0, 0.0, 1.5, 1.0), roi_label="Top-10")
    ax_e1.plot([0, 2.75], [0, 2.75], "--", color="#0F172A", lw=0.8)
    ax_e1.set_xlabel("log10 rank ('22)", fontsize=4.9, fontweight="bold")
    ax_e1.set_ylabel("log10 rank ('26)", fontsize=4.9, fontweight="bold")
    ax_e1.set_title("Per-edge jump (n=750)", fontsize=5.5, fontweight="bold", pad=2)

    # e2 [0, 1]: 5x5 Rank transition matrix (aspect='auto' -> ZERO empty gap!)
    ax_e3 = fig.add_subplot(gs_e[0, 1])
    bins = [0, 10, 25, 50, 150, 501]; blb = ["1-10", "11-25", "26-50", "51-150", ">150"]
    b22 = np.clip(np.digitize(r22, bins) - 1, 0, 4); b26 = np.clip(np.digitize(r26, bins) - 1, 0, 4)
    tmat = np.zeros((5, 5), int)
    for a, b in zip(b22, b26):
        tmat[a, b] += 1
    tnorm = tmat / np.maximum(tmat.sum(axis=1, keepdims=True), 1)
    ax_e3.imshow(tnorm, aspect="auto", cmap=CMAP_REDS, vmin=0, vmax=0.75)
    ax_e3.set_xticks(np.arange(5)); ax_e3.set_xticklabels(blb, rotation=28, ha="right", fontsize=4.4, fontweight="bold")
    ax_e3.set_yticks(np.arange(5)); ax_e3.set_yticklabels(blb, fontsize=4.4, fontweight="bold")
    ax_e3.set_xlabel("After 0.03s", fontsize=4.8, fontweight="bold")
    ax_e3.set_title("5×5 rank transition", fontsize=5.5, fontweight="bold", pad=2)
    for r in range(5):
        for c in range(5):
            ax_e3.text(c, r, f"{tmat[r,c]}", ha="center", va="center", fontsize=4.5, fontweight="bold",
                       color="white" if tnorm[r, c] > 0.42 else "#0F172A")
    style_box(ax_e3, lw=0.55)

    # e3 [0, 2]: Hot-swap MRR@500 comparison
    ax_e4 = fig.add_subplot(gs_e[0, 2])
    xh = np.arange(2)
    ax_e4.bar(xh - 0.27, [0.108, 0.196], width=0.17, color=C_SLATE, ec="#111", lw=0.35, label="Frz")
    ax_e4.bar(xh - 0.09, [0.128, 0.165], width=0.17, color=C_NAVY,  ec="#111", lw=0.35, label="PG'22")
    ax_e4.bar(xh + 0.09, [0.115, 0.199], width=0.17, color=C_TEAL,  ec="#111", lw=0.35, label="Pref 217s")
    ax_e4.bar(xh + 0.27, [0.138, 0.206], width=0.17, color=C_CRIMSON, ec="#111", lw=0.35, label="PG 0.03s")
    ax_e4.text(0.27, 0.143, ".138", ha="center", va="bottom", fontsize=4.4, fontweight="bold", color=C_CRIMSON)
    ax_e4.text(1.27, 0.211, ".206", ha="center", va="bottom", fontsize=4.4, fontweight="bold", color=C_CRIMSON)
    ax_e4.set_xticks(xh); ax_e4.set_xticklabels(["both_seen", "1-unseen"], fontsize=4.9, fontweight="bold")
    ax_e4.set_ylim(0, 0.265); ax_e4.set_ylabel("MRR@500", fontsize=4.9, fontweight="bold")
    ax_e4.legend(loc="upper left", ncol=2, fontsize=3.9, frameon=True, facecolor="white", columnspacing=0.5, handlelength=0.8)
    ax_e4.set_title("Hot-swap MRR", fontsize=5.5, fontweight="bold", pad=2)
    ax_e4.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_e4, lw=0.55)

    # e4 [1, 0]: Shaded Hits@K cumulative gain curve
    ax_e2a = fig.add_subplot(gs_e[1, 0])
    ks_cdf = np.array([1, 2, 5, 10, 20, 35, 50, 75, 100, 150, 250, 500])
    h22_c = np.array([np.mean(r22 <= k) for k in ks_cdf])
    h26_c = np.array([np.mean(r26 <= k) for k in ks_cdf])
    ax_e2a.fill_between(ks_cdf, h22_c, h26_c, where=(h26_c >= h22_c), color=C_CRIMSON, alpha=0.25, interpolate=True)
    ax_e2a.plot(ks_cdf, h22_c, "--", color=C_NAVY, lw=1.15, label="2022 KG")
    ax_e2a.plot(ks_cdf, h26_c, "-",  color=C_CRIMSON, lw=1.5, label="0.03s '26")
    ax_e2a.set_xscale("log"); ax_e2a.set_xlim(1, 500); ax_e2a.set_ylim(0, 1.02)
    ax_e2a.set_xlabel("Top-K cutoff", fontsize=4.9, fontweight="bold")
    ax_e2a.set_ylabel("Hits@K", fontsize=4.9, fontweight="bold")
    ax_e2a.set_title("Shaded Hits@K gain", fontsize=5.5, fontweight="bold", pad=2)
    ax_e2a.legend(loc="lower right", fontsize=4.2, frameon=True, facecolor="white", handlelength=0.9)
    ax_e2a.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_e2a, lw=0.55)

    # e5 [1, 1]: Signed rank-jump histogram (r22 - r26)
    ax_e2b = fig.add_subplot(gs_e[1, 1])
    drank = np.clip(r22 - r26, -180, 180)
    bins_dr = np.linspace(-180, 180, 25)
    cnts, edgs = np.histogram(drank, bins=bins_dr)
    ctrs = 0.5 * (edgs[:-1] + edgs[1:])
    ax_e2b.bar(ctrs, cnts, width=(edgs[1]-edgs[0])*0.90,
               color=[C_CRIMSON if c > 0 else C_STEEL for c in ctrs], ec="#1E293B", lw=0.3)
    ax_e2b.axvline(0, color="#0F172A", ls="--", lw=0.65)
    ax_e2b.text(0.96, 0.90, f"↑{100*np.mean(r26<r22):.1f}%", transform=ax_e2b.transAxes, ha="right", va="top",
                fontsize=4.9, fontweight="bold", color=C_CRIMSON,
                bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="#CBD5E1", lw=0.35, alpha=0.9))
    ax_e2b.set_xlabel("Rank jump (r22−r26)", fontsize=4.9, fontweight="bold")
    ax_e2b.set_ylabel("Edges", fontsize=4.9, fontweight="bold")
    ax_e2b.set_title("Signed rank-jump dist.", fontsize=5.5, fontweight="bold", pad=2)
    ax_e2b.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_e2b, lw=0.55)

    # e6 [1, 2]: NEW 6th sub-panel — Per-tier promotion / retention / demotion breakdown (100% stacked!)
    ax_e6 = fig.add_subplot(gs_e[1, 2])
    tier_lbls = ["11–25", "26–50", "51–150", ">150"]
    prom_p, same_p, demo_p = [], [], []
    for ti in range(1, 5):
        tot = max(tmat[ti].sum(), 1)
        prom_p.append(100.0 * tmat[ti, :ti].sum() / tot)
        same_p.append(100.0 * tmat[ti, ti] / tot)
        demo_p.append(100.0 * tmat[ti, ti + 1:].sum() / tot)
    yt = np.arange(4)
    ax_e6.barh(yt, prom_p, height=0.62, color=C_CRIMSON, ec="#1E293B", lw=0.35, label="Up")
    ax_e6.barh(yt, same_p, left=prom_p, height=0.62, color="#E2E8F0", ec="#475569", lw=0.35, label="Same")
    ax_e6.barh(yt, demo_p, left=np.array(prom_p) + np.array(same_p), height=0.62, color=C_NAVY, ec="#1E293B", lw=0.35, label="Down")
    for yi, (pp_v, sp_v, dp_v) in enumerate(zip(prom_p, same_p, demo_p)):
        ax_e6.text(pp_v * 0.5, yi, f"{pp_v:.0f}%", va="center", ha="center", fontsize=4.4, fontweight="bold", color="white")
        if sp_v >= 16:
            ax_e6.text(pp_v + sp_v * 0.5, yi, f"{sp_v:.0f}%", va="center", ha="center", fontsize=4.2, fontweight="bold", color="#334155")
        if dp_v >= 14:
            ax_e6.text(pp_v + sp_v + dp_v * 0.5, yi, f"{dp_v:.0f}%", va="center", ha="center", fontsize=4.2, fontweight="bold", color="white")
    ax_e6.set_yticks(yt); ax_e6.set_yticklabels(tier_lbls, fontsize=4.6, fontweight="bold")
    ax_e6.invert_yaxis(); ax_e6.set_xlim(0, 100)
    ax_e6.set_xlabel("Share of edges (%)", fontsize=4.9, fontweight="bold")
    ax_e6.set_title("Tier promotion rate", fontsize=5.5, fontweight="bold", pad=2)
    ax_e6.legend(loc="lower right", ncol=3, fontsize=3.7, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.7)
    style_box(ax_e6, lw=0.55)

    draw_enclosure(fig, 0.616, 0.012, 0.372, 0.306, letter="f")
    header_bar(fig, 0.616, 0.301, 0.372, 0.016, "Compute/VRAM efficiency, 3.0B paradox & organ hot-swap")
    gs_f = gridspec.GridSpec(2, 2, left=0.664, right=0.982, top=0.284, bottom=0.044, wspace=0.32, hspace=0.40)
    cm_nms = ["ProtGraft", "Node2Vec", "TransE", "FiLM", "HGT", "GraphPref", "LoRA", "Full FT"]
    cm_sec = [23.0, 17.2, 10.3, 19.6, 4.7, 1040.0, 1230.0, 1060.0]
    cm_mem = [0.49, 0.47, 0.51, 0.51, 1.35, 5.66, 5.73, 6.69]
    yg = np.arange(len(cm_nms))

    ax_f1 = fig.add_subplot(gs_f[0, 0])
    ax_f1.barh(yg, cm_sec, height=0.64, color=[C_CRIMSON if n=="ProtGraft" else C_NAVY for n in cm_nms], ec="#111", lw=0.35)
    ax_f1.set_xscale("log"); ax_f1.set_yticks(yg); ax_f1.set_yticklabels(cm_nms, fontsize=4.6, fontweight="bold")
    ax_f1.invert_yaxis(); ax_f1.set_xlabel("Time (s, log)", fontsize=4.9, fontweight="bold")
    ax_f1.set_title("Stage-1 time", fontsize=5.5, fontweight="bold", pad=2)
    ax_f1.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_f1, lw=0.55)

    ax_f2 = fig.add_subplot(gs_f[0, 1])
    ax_f2.barh(yg, cm_mem, height=0.64, color=[C_CRIMSON if n=="ProtGraft" else C_AMBER for n in cm_nms], ec="#111", lw=0.35)
    ax_f2.set_yticks(yg); ax_f2.set_yticklabels([])
    ax_f2.invert_yaxis(); ax_f2.set_xlabel("Peak VRAM (GB)", fontsize=4.9, fontweight="bold")
    ax_f2.set_title("Peak VRAM", fontsize=5.5, fontweight="bold", pad=2)
    ax_f2.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_f2, lw=0.55)

    ax_f3 = fig.add_subplot(gs_f[1, 0])
    xp9 = np.arange(9)
    par9 = [0.84, 0.91, 0.85, 0.93, 0.94, 0.92, 0.94, lg9["prott5_xl"]["native_geometry"]["paralog_cos"], lg9["esm2_3b"]["native_geometry"]["paralog_cos"]]
    ppi9 = [0.47, 0.18, 0.39, 0.17, 0.16, 0.15, 0.16, lg9["prott5_xl"]["native_geometry"]["ppi_cos"],     lg9["esm2_3b"]["native_geometry"]["ppi_cos"]]
    ax_f3.bar(xp9 - 0.18, par9, width=0.34, color=C_NAVY, ec="#111", lw=0.35, label="Paralog")
    ax_f3.bar(xp9 + 0.18, ppi9, width=0.34, color=C_CRIMSON, ec="#111", lw=0.35, label="PPI")
    ax_f3.set_xticks(xp9); ax_f3.set_xticklabels(["S35", "E150", "PG2", "PB", "KP", "E650", "S650", "T5", "E3B"], rotation=32, ha="right", fontsize=4.4, fontweight="bold")
    ax_f3.set_ylim(0, 1.06); ax_f3.set_ylabel("Cent. cos", fontsize=4.9, fontweight="bold")
    ax_f3.set_title("3.0B paradox", fontsize=5.5, fontweight="bold", pad=2)
    ax_f3.legend(loc="lower left", ncol=2, fontsize=4.2, frameon=True, facecolor="white")
    ax_f3.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_f3, lw=0.55)

    ax_f4 = fig.add_subplot(gs_f[1, 1])
    coh = bio11["cross_organ_hotswap"]; orgs_h = list(coh.keys()); xoh = np.arange(len(orgs_h))
    ax_f4.bar(xoh - 0.18, [coh[k]["organ_co_enrichment_auroc_frozen"] for k in orgs_h], width=0.34, color=C_NAVY, ec="#111", lw=0.4, label="Frz")
    ax_f4.bar(xoh + 0.18, [coh[k]["organ_co_enrichment_auroc_organ_graft"] for k in orgs_h], width=0.34, color=C_CRIMSON, ec="#111", lw=0.4, label="Swap")
    for xi, k in enumerate(orgs_h):
        ax_f4.text(xi, max(coh[k]["organ_co_enrichment_auroc_organ_graft"], 0.56) + 0.006, f"{coh[k]['hotswap_time_sec']:.3f}s", ha="center", fontsize=4.8, fontweight="bold", color=C_CRIMSON)
    ax_f4.set_xticks(xoh); ax_f4.set_xticklabels(orgs_h, fontsize=5.2, fontweight="bold")
    ax_f4.set_ylim(0.53, 0.615); ax_f4.set_title("Organ 0.03s swap", fontsize=5.5, fontweight="bold", pad=2)
    ax_f4.legend(loc="lower right", fontsize=4.2, frameon=True, facecolor="white")
    ax_f4.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_f4, lw=0.55)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig6_master_9bb_16m_hotswap.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig6_master_9bb_16m_hotswap.png'}", flush=True)


# ==============================================================================
# MAIN FIG 7: STAGGERED LIGHT-CANVAS 30-SUBPANEL CLINVAR, OT, BIOPLEX & LORO PLATE
# ==============================================================================
def make_fig7():
    cv_j = json.loads((RES / "clinvar_bioplex_v2_fixed.json").read_text())
    cv_p = np.load(RES / "clinvar_probs_v2_fixed.npz")
    dsc = np.load(RES / "downstream_cache.npz", allow_pickle=True)
    dmeta = json.loads((RES / "downstream_cache_meta.json").read_text())
    lg9 = json.loads((RES / "large_plms_9bb_v1.json").read_text())
    fa = json.loads((RES / "final_audit_strict_temporal_v1.json").read_text())
    glm = json.loads((RES / "glm_style_summary.json").read_text())
    sota = json.loads((RES / "sota_ontoprotein_am_saprot35m_v1.json").read_text())
    am_npz = np.load(RES / "alphamissense_synergy_probs_v1.npz", allow_pickle=True)

    fig = plt.figure(figsize=(16.0, 20.0), facecolor="white")
    cv_y = cv_p["cv_y"]; e0 = cv_p["cv_e0"]; eg = cv_p["cv_eg"]; s0 = cv_p["cv_s0"]; sg = cv_p["cv_sg"]
    y26 = am_npz["y26"]; am_raw = am_npz["am_raw"]; g26 = am_npz["g26"]
    ams = sota["alphamissense_synergy"]

    # ------------------------------------------------------------------
    # STAGGERED ROW 1 (y: 0.664..0.988): ASYMMETRIC 60% / 37%
    #   Panel a (60%, 2x3): 1D/3D calibration fields + AlphaMissense synergy ROC/AUROC/Rescues + Pair C ROC (NO noisy ROI dot scatters!)
    #   Panel b (37%, 2x2): Complete 9/9 BB bootstrap (incl. SaProt 35M!) + AM+PG bootstrap CI + Within-gene AM+PG heatmap + Pre-2022 NoReact
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.664, 0.594, 0.324, letter="a")
    header_bar(fig, 0.012, 0.971, 0.594, 0.016, f"ClinVar 2026 calibration, AlphaMissense synergy (n = {ams['n_am_matched_26']:,}, {ams['match_pct_26']}%) & Pair C 1D→3D→3D+KG (0-Disease KG)")
    gs_a = gridspec.GridSpec(2, 3, left=0.046, right=0.598, top=0.952, bottom=0.690, wspace=0.25, hspace=0.34, width_ratios=[0.95, 1.05, 1.05])

    # Col 0: Full Calibration light-density fields (1D ESM-2 & 3D SaProt)
    for ri, (p0, pg_, lb, cmk) in enumerate([(e0, eg, "1D ESM-2", "warm"), (s0, sg, "3D SaProt", "cool")]):
        ax1 = fig.add_subplot(gs_a[ri, 0])
        light_density_field(ax1, p0, pg_, cmap=cmk, gridsize=36, xlim=(0, 1), ylim=(0, 1),
                            roi=(0.05, 0.50, 0.45, 0.48), roi_label="ROI")
        ax1.plot([0, 1], [0, 1], "--", color="#0F172A", lw=0.75)
        ax1.set_ylabel(f"{lb}\nPG P(path)", fontsize=5.1, fontweight="bold")
        if ri == 1:
            ax1.set_xlabel("Frozen P(path)", fontsize=5.0, fontweight="bold")
        else:
            ax1.set_title("Full calibration field", fontsize=5.5, fontweight="bold", pad=2)

    # [0, 1]: AlphaMissense Synergy High-Specificity ROC
    ax_am_roc = fig.add_subplot(gs_a[0, 1])
    for arr, lb, col, ls in [
        (am_raw,                      f"AM solo ({ams['am_standalone']['auroc']:.3f})", C_SLATE, "--"),
        (am_npz["esm2_150m_pg_noam"], f"E150+PG ({ams['backbones']['esm2_150m']['pg_noam_auroc']:.3f})", C_AMBER, "-."),
        (am_npz["saprot_650m_frz_am"],f"AM+S650 ({ams['backbones']['saprot_650m']['frz_am_auroc']:.3f})", C_NAVY, ":"),
        (am_npz["saprot_650m_pg_am"], f"AM+S650+PG ({ams['backbones']['saprot_650m']['pg_am_auroc']:.3f})", C_CRIMSON, "-"),
    ]:
        fpr, tpr, _ = roc_curve(y26, arr)
        ax_am_roc.plot(fpr, tpr, color=col, ls=ls, lw=1.3, label=lb)
    ax_am_roc.axvline(0.10, color="#9B1C1C", ls=":", lw=0.7)
    ax_am_roc.set_xlim(0, 0.25); ax_am_roc.set_ylim(0.58, 0.985)
    ax_am_roc.set_xlabel("FPR", fontsize=4.8, fontweight="bold"); ax_am_roc.set_ylabel("TPR", fontsize=5.0, fontweight="bold")
    ax_am_roc.set_title("AlphaMissense synergy ROC", fontsize=5.5, fontweight="bold", pad=2)
    ax_am_roc.legend(loc="lower right", fontsize=3.8, frameon=True, facecolor="white", handlelength=0.9)
    ax_am_roc.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_am_roc, lw=0.55)

    # [1, 1]: AM + ProtGraft AUROC Progression Bars across 3 backbones
    ax_am_bar = fig.add_subplot(gs_a[1, 1])
    am_bbs = [("E150M", "esm2_150m"), ("S650M", "saprot_650m"), ("E3.0B", "esm2_3b")]
    xc2 = np.arange(3)
    ax_am_bar.axhline(ams["am_standalone"]["auroc"], color="#0F172A", ls="--", lw=0.85, label=f"AM ({ams['am_standalone']['auroc']:.3f})")
    ax_am_bar.bar(xc2 - 0.24, [ams["backbones"][b]["pg_noam_auroc"] for _, b in am_bbs], width=0.22, color=C_AMBER, ec="#111", lw=0.35, label="PG")
    ax_am_bar.bar(xc2,        [ams["backbones"][b]["frz_am_auroc"] for _, b in am_bbs], width=0.22, color=C_NAVY, ec="#111", lw=0.35, label="AM+Frz")
    ax_am_bar.bar(xc2 + 0.24, [ams["backbones"][b]["pg_am_auroc"] for _, b in am_bbs], width=0.22, color=C_CRIMSON, ec="#111", lw=0.35, label="AM+PG")
    for xi, (_, bk) in enumerate(am_bbs):
        pv = ams["backbones"][bk]["boot_am"]["p_value"]
        st_s = "***" if pv <= 0.001 else ("**" if pv <= 0.01 else ("*" if pv < 0.05 else "ns"))
        ax_am_bar.text(xi + 0.24, ams["backbones"][bk]["pg_am_auroc"] + 0.0025, st_s, ha="center", fontsize=4.7, fontweight="bold", color=C_CRIMSON)
    ax_am_bar.set_xticks(xc2); ax_am_bar.set_xticklabels([x[0] for x in am_bbs], fontsize=4.9, fontweight="bold")
    ax_am_bar.set_ylim(0.875, 1.006); ax_am_bar.set_ylabel("ClinVar '26 AUROC", fontsize=4.9, fontweight="bold")
    ax_am_bar.set_title("AM + ProtGraft progression", fontsize=5.5, fontweight="bold", pad=2)
    ax_am_bar.legend(loc="upper center", ncol=2, fontsize=3.6, frameon=True, facecolor="white", columnspacing=0.35, handlelength=0.75)
    ax_am_bar.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_am_bar, lw=0.55)

    # [0, 2]: Pair C High-Spec ROC (1D -> 3D -> 3D+KG)
    ax_roc = fig.add_subplot(gs_a[0, 2])
    for probs, lb, col, ls in [(e0, "1D", C_SLATE, "--"), (s0, "3D", C_NAVY, "-."),
                               (eg, "1D+PG", C_AMBER, "-"), (sg, "3D+PG", C_CRIMSON, "-")]:
        fpr, tpr, _ = roc_curve(cv_y, probs)
        ax_roc.plot(fpr, tpr, color=col, ls=ls, lw=1.25, label=lb)
    ax_roc.axvline(0.10, color="#9B1C1C", ls=":", lw=0.7)
    ax_roc.set_xlim(0, 0.25); ax_roc.set_ylim(0.50, 0.94)
    ax_roc.set_title("Pair C high-spec ROC", fontsize=5.5, fontweight="bold", pad=2)
    ax_roc.set_xlabel("FPR", fontsize=4.8, fontweight="bold"); ax_roc.set_ylabel("TPR", fontsize=5.0, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=4.1, frameon=True, facecolor="white")
    ax_roc.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_roc, lw=0.55)

    # [1, 2]: FPR=0.10 AlphaMissense False-Negative Rescue Breakdown (653-685 / 1,101 = 59-62% rescued!)
    ax_r10 = fig.add_subplot(gs_a[1, 2])
    r_pgonly = [ams["backbones"][b]["rescued_by_pg_noam"] for _, b in am_bbs]
    r_fram   = [ams["backbones"][b]["rescued_by_frz_am"] for _, b in am_bbs]
    r_pgam   = [ams["backbones"][b]["rescued_by_pg_am"] for _, b in am_bbs]
    miss_n   = ams["backbones"]["esm2_150m"]["am_miss_n_at_fpr10"]
    ax_r10.bar(xc2 - 0.22, r_pgonly, width=0.20, color=C_AMBER, ec="#111", lw=0.35, label="PG only")
    ax_r10.bar(xc2,        r_fram,   width=0.20, color=C_NAVY,  ec="#111", lw=0.35, label="AM+Frz")
    ax_r10.bar(xc2 + 0.22, r_pgam,   width=0.20, color=C_CRIMSON, ec="#111", lw=0.35, label="AM+PG")
    for xi, rv in enumerate(r_pgam):
        ax_r10.text(xi + 0.22, rv + 14, f"{rv}\n({100*rv/miss_n:.0f}%)", ha="center", va="bottom", fontsize=4.0, fontweight="bold", color=C_CRIMSON)
    ax_r10.set_xticks(xc2); ax_r10.set_xticklabels(["E150", "S650", "E3B"], fontsize=4.9, fontweight="bold")
    ax_r10.set_ylim(0, max(r_pgam) * 1.44); ax_r10.set_ylabel("Rescued variants", fontsize=4.9, fontweight="bold")
    ax_r10.set_title(f"AM misses rescued ({miss_n} @ FPR.10)", fontsize=5.2, fontweight="bold", pad=2)
    ax_r10.legend(loc="upper center", ncol=3, fontsize=3.6, frameon=True, facecolor="white", columnspacing=0.35, handlelength=0.75)
    ax_r10.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_r10, lw=0.55)

    draw_enclosure(fig, 0.614, 0.664, 0.374, 0.324, letter="b")
    header_bar(fig, 0.614, 0.971, 0.374, 0.016, "Complete 9-BB bootstrap (8/9 sig), AM+PG bootstrap CIs, within-gene AM & pre-2022 audit")
    gs_b = gridspec.GridSpec(2, 2, left=0.666, right=0.982, top=0.952, bottom=0.690, wspace=0.36, hspace=0.38)

    # b1 [0, 0]: COMPLETE 9/9 BACKBONES BOOTSTRAP ΔAUROC (including newly completed SaProt 35M!)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    bb_cv = [
        ("PG2-S", cv_j["backbones"]["progen2_small"]["bootstrap_M5_vs_B0"]["clinvar_temporal_26"]),
        ("E3.0B", lg9["esm2_3b"]["clinvar_bootstrap"]),
        ("S35M*", sota["saprot_35m_clinvar26"]["bootstrap"]),
        ("E150M", cv_j["backbones"]["esm2_150m"]["bootstrap_M5_vs_B0"]["clinvar_temporal_26"]),
        ("KeAP",  cv_j["backbones"]["keap"]["bootstrap_M5_vs_B0"]["clinvar_temporal_26"]),
        ("S650M", cv_j["backbones"]["saprot_650m"]["bootstrap_M5_vs_B0"]["clinvar_temporal_26"]),
        ("E650M", cv_j["backbones"]["esm2_650m"]["bootstrap_M5_vs_B0"]["clinvar_temporal_26"]),
        ("PBERT", cv_j["backbones"]["protbert"]["bootstrap_M5_vs_B0"]["clinvar_temporal_26"]),
        ("PT5",   lg9["prott5_xl"]["clinvar_bootstrap"]),
    ]
    yb = np.arange(len(bb_cv))
    for yi in yb:
        if yi % 2 == 0:
            ax_b1.axhspan(yi - 0.5, yi + 0.5, color="#F8FAFC", zorder=0)
    d_vals = [bd["delta_auroc"] * 1000 for _, bd in bb_cv]
    lo_e = [(bd["delta_auroc"] - bd["ci95_lo"]) * 1000 for _, bd in bb_cv]
    hi_e = [(bd["ci95_hi"] - bd["delta_auroc"]) * 1000 for _, bd in bb_cv]
    b_cols = [C_CRIMSON if bd["p_value"] < 0.05 else C_SLATE for _, bd in bb_cv]
    ax_b1.barh(yb, d_vals, height=0.64, color=b_cols, alpha=0.84, ec="#1E293B", lw=0.35, zorder=2)
    ax_b1.errorbar(d_vals, yb, xerr=[lo_e, hi_e], fmt="none", ecolor="#0F172A", elinewidth=0.90, capsize=1.8, zorder=4)
    ax_b1.axvline(0, color="#0F172A", lw=0.65, zorder=3)
    for yi, (_, bd) in enumerate(bb_cv):
        stars = "***" if bd["p_value"] <= 0.001 else ("**" if bd["p_value"] <= 0.01 else ("*" if bd["p_value"] < 0.05 else "ns"))
        ax_b1.text(bd["ci95_hi"]*1000 + 0.5, yi, stars, va="center", fontsize=4.1, fontweight="bold", color=b_cols[yi])
    ax_b1.set_yticks(yb); ax_b1.set_yticklabels([b[0] for b in bb_cv], fontsize=4.3, fontweight="bold")
    ax_b1.invert_yaxis(); ax_b1.set_xlim(-1.5, 25.5)
    ax_b1.set_xlabel("ΔAUROC (×10⁻³)", fontsize=4.7, fontweight="bold")
    ax_b1.set_title("9/9 BB bootstrap (8/9 sig)", fontsize=5.3, fontweight="bold", pad=2)
    ax_b1.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_b1, lw=0.55)

    # b2 [0, 1]: AM+ProtGraft Clustered Bootstrap 95% CI (vs AM+Frozen & vs AM solo)
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    b4_rows = []
    for bl_s, bk in [("E150", "esm2_150m"), ("S650", "saprot_650m"), ("E3B", "esm2_3b")]:
        b_a = ams["backbones"][bk]["boot_am"]
        b_s = ams["backbones"][bk]["boot_pgam_vs_amsolo"]
        b4_rows.append((f"{bl_s} v AM+F", b_a["delta_auroc"]*1000, (b_a["delta_auroc"]-b_a["ci95_lo"])*1000, (b_a["ci95_hi"]-b_a["delta_auroc"])*1000, b_a["p_value"], C_NAVY))
        b4_rows.append((f"{bl_s} v AM",   b_s["delta_auroc"]*1000, (b_s["delta_auroc"]-b_s["ci95_lo"])*1000, (b_s["ci95_hi"]-b_s["delta_auroc"])*1000, b_s["p_value"], C_CRIMSON))
    yb4 = np.arange(len(b4_rows))
    for yi, (lb, dv, lo, hi, pv, col) in enumerate(b4_rows):
        if yi % 2 == 0: ax_b2.axhspan(yi - 0.5, yi + 0.5, color="#F8FAFC", zorder=0)
        ax_b2.barh(yi, dv, height=0.60, color=col, alpha=0.84, ec="#1E293B", lw=0.35, zorder=2)
        ax_b2.errorbar(dv, yi, xerr=[[lo], [hi]], fmt="none", ecolor="#0F172A", elinewidth=0.9, capsize=1.8, zorder=4)
        ax_b2.text(dv + hi + 0.7, yi, f"p={pv:.2f}" if pv >= 0.01 else ("***" if pv <= 0.001 else "**"),
                   va="center", fontsize=4.0, fontweight="bold", color=col)
    ax_b2.axvline(0, color="#0F172A", lw=0.65)
    ax_b2.set_yticks(yb4); ax_b2.set_yticklabels([r[0] for r in b4_rows], fontsize=4.2, fontweight="bold")
    ax_b2.invert_yaxis(); ax_b2.set_xlim(-1.5, 34.5)
    ax_b2.set_xlabel("ΔAUROC (×10⁻³)", fontsize=4.7, fontweight="bold")
    ax_b2.set_title("AM+PG bootstrap CI", fontsize=5.3, fontweight="bold", pad=2)
    ax_b2.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_b2, lw=0.55)

    # b3 [1, 0]: Within-gene AM solo vs AM+Frozen vs AM+PG AUROC Heatmap (8 top clinical genes!)
    ax_b3 = fig.add_subplot(gs_b[1, 0])
    c26_df = pd.read_parquet(ROOT / "data/processed/labels_clinvar_temporal_delta_2star.parquet")
    acc2sym = dict(zip(c26_df["uniprot_acc"], c26_df["GeneSymbol"]))
    target_genes = ["GRIN2B", "DYSF", "ABCA4", "RPGR", "COL6A2", "ATM", "BRCA1", "KMT2D"]
    g_rows = []
    for gsym in target_genes:
        accs_g = [a for a, s in acc2sym.items() if s == gsym]
        gm = np.isin(g26, accs_g)
        if gm.sum() >= 12 and len(np.unique(y26[gm])) == 2:
            au_am = float(roc_auc_score(y26[gm], am_raw[gm]))
            au_fa = float(roc_auc_score(y26[gm], am_npz["saprot_650m_frz_am"][gm]))
            au_pa = float(roc_auc_score(y26[gm], am_npz["saprot_650m_pg_am"][gm]))
            g_rows.append((gsym, au_am, au_fa, au_pa))
    mat_g = np.array([[r[1], r[2], r[3]] for r in g_rows])
    ax_b3.imshow(mat_g, aspect="auto", cmap=CMAP_DIV, vmin=0.68, vmax=0.98)
    ax_b3.set_xticks([0, 1, 2]); ax_b3.set_xticklabels(["AM", "AM+F", "AM+PG"], fontsize=4.4, fontweight="bold")
    ax_b3.set_yticks(np.arange(len(g_rows))); ax_b3.set_yticklabels([r[0] for r in g_rows], fontsize=4.3, fontweight="bold")
    for r in range(len(g_rows)):
        for c in range(3):
            ax_b3.text(c, r, f"{mat_g[r, c]:.3f}", ha="center", va="center", fontsize=3.9, fontweight="bold",
                       color="white" if (mat_g[r, c] > 0.90 or mat_g[r, c] < 0.74) else "#0F172A")
    ax_b3.set_title("Within-gene AM+PG", fontsize=5.3, fontweight="bold", pad=2)
    style_box(ax_b3, lw=0.55)

    # b4 [1, 1]: Strict Pre-2022 No-Reactome Audit
    ax_b4 = fig.add_subplot(gs_b[1, 1])
    sp22 = fa["strict_pre2022_no_reactome_clinical"]; x22 = np.arange(2)
    f22 = [sp22["esm2_150m"]["clinvar26_refmatched937_b0_auroc"], sp22["saprot_650m"]["clinvar26_refmatched937_b0_auroc"]]
    p22 = [sp22["esm2_150m"]["clinvar26_refmatched937_no_reactome_auroc"], sp22["saprot_650m"]["clinvar26_refmatched937_no_reactome_auroc"]]
    ax_b4.bar(x22 - 0.18, f22, width=0.34, color=C_NAVY, ec="#111", lw=0.4, label="Frz")
    ax_b4.bar(x22 + 0.18, p22, width=0.34, color=C_CRIMSON, ec="#111", lw=0.4, label="NoReact")
    for xi, (fv, pv) in enumerate(zip(f22, p22)):
        ax_b4.text(xi + 0.18, pv + 0.0007, f"{pv:.3f}", ha="center", va="bottom", fontsize=4.2, fontweight="bold", color=C_CRIMSON)
    ax_b4.set_xticks(x22); ax_b4.set_xticklabels(["ESM-2", "SaProt"], fontsize=5.0, fontweight="bold")
    ax_b4.set_ylim(0.896, 0.925); ax_b4.set_title("Pre-2022 NoReact", fontsize=5.3, fontweight="bold", pad=2)
    ax_b4.legend(loc="upper center", ncol=2, fontsize=3.9, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.8)
    ax_b4.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_b4, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED ROW 2 (y: 0.340..0.656): ASYMMETRIC 53% / 44%
    #   Panel c (53%): 53-gene audit + 3 complex chord maps + Reactome-19 + OT Enrich@K + Top-8 rescues (7 panels)
    #   Panel d (44%): 20-trait Open Targets dumbbell + channel share + 4x5 LORO audit (3 panels)
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.340, 0.526, 0.316, letter="c")
    header_bar(fig, 0.012, 0.639, 0.526, 0.016, "Within-gene ClinVar audit (53 genes), physical complex chords (29/29) & Reactome/OT rescues")

    ax_c0 = fig.add_axes([0.044, 0.368, 0.172, 0.252])
    ga = cv_j["esm2_gene_audit"]["genes"]
    gf_a = np.array([g["au_b0"] for g in ga]); gp_a = np.array([g["au_gr"] for g in ga])
    gn_a = np.array([g["nb"] + g["np"] for g in ga]); dg = gp_a - gf_a
    # Soft diagonal gain/loss zone shading so scatter feels rich and vibrant (NOT plain white!)
    xd_l = np.linspace(0.56, 1.01, 40)
    ax_c0.fill_between(xd_l, xd_l, 1.01, color="#FEE2E2", alpha=0.42, zorder=0)
    ax_c0.fill_between(xd_l, 0.56, xd_l, color="#EFF6FF", alpha=0.45, zorder=0)
    ax_c0.text(0.58, 0.98, "PG gain", fontsize=4.8, fontweight="bold", color=C_CRIMSON, va="top")
    ax_c0.scatter(gf_a, gp_a, s=np.clip(gn_a * 0.42, 14, 115), c=dg, cmap=CMAP_DIV, vmin=-0.08, vmax=0.08, ec="#1E293B", lw=0.45, alpha=0.95, zorder=4)
    ax_c0.plot([0.56, 1.01], [0.56, 1.01], "k--", lw=0.75, zorder=3)
    for g in ga:
        if g["gene"] in ("GRIN2B", "DYSF", "ABCA4", "RPGR", "ATM", "COL6A2", "TSC1"):
            dx, dy = (-26, 3) if g["gene"] == "COL6A2" else (3, 4 if g["delta"] > 0 else -8)
            ax_c0.annotate(g["gene"], (g["au_b0"], g["au_gr"]), textcoords="offset points", xytext=(dx, dy),
                           fontsize=4.6, fontweight="bold", color=C_CRIMSON if g["delta"] > 0 else C_NAVY)
    ax_c0.set_xlim(0.56, 1.01); ax_c0.set_ylim(0.56, 1.01)
    ax_c0.set_xlabel("Frozen gene AUROC", fontsize=5.1, fontweight="bold"); ax_c0.set_ylabel("ProtGraft gene AUROC", fontsize=5.1, fontweight="bold")
    ax_c0.set_title("53 genes (0 inversions)", fontsize=5.5, fontweight="bold", pad=2)
    ax_c0.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_c0, lw=0.55)

    # Lush Circos-style physical complex chord diagrams with soft tinted ring + curved Bezier chords + jewel node pills!
    gs_cr = gridspec.GridSpec(2, 3, left=0.238, right=0.532, top=0.620, bottom=0.368, wspace=0.26, hspace=0.36)
    cpx_titles = ["Mito. Complex I", "Mitoribosome", "PP2A–SGO1"]
    cpx_bgs = ["#FEF2F2", "#EFF6FF", "#F5F3FF"]
    node_pal = [C_CRIMSON, C_NAVY, C_TEAL, C_AMBER, C_VIOLET, C_STEEL]
    for ci, cpx in enumerate(dmeta["complexes"]):
        ax = fig.add_subplot(gs_cr[0, ci])
        ax.set_facecolor("#FFFFFF")
        ax.add_patch(patches.Circle((0, 0), 1.02, fc=cpx_bgs[ci], ec="#CBD5E1", lw=0.9, zorder=0))
        ax.add_patch(patches.Circle((0, 0), 0.90, fc="white", ec="#E2E8F0", lw=0.5, zorder=1))
        genes = cpx["genes"]; n_g = len(genes)
        th = np.linspace(0, 2 * np.pi, n_g, endpoint=False) + np.pi / 6.0
        px = 0.96 * np.cos(th); py = 0.96 * np.sin(th)
        t_bez = np.linspace(0, 1, 24)
        for u, v, r0, r5 in cpx["edges"]:
            resc = (r0 > 25) and (r5 <= 25)
            # Quadratic Bezier curve pulled gently toward center (0, 0) for true Circos look!
            bx = (1 - t_bez)**2 * px[u] + 2*(1 - t_bez)*t_bez * 0.0 + t_bez**2 * px[v]
            by = (1 - t_bez)**2 * py[u] + 2*(1 - t_bez)*t_bez * 0.0 + t_bez**2 * py[v]
            ax.plot(bx, by, color=C_CRIMSON if resc else C_STEEL, lw=1.75 if resc else 0.85,
                    alpha=0.92 if resc else 0.55, zorder=3 if resc else 2)
        for gi, gnm in enumerate(genes):
            nc = node_pal[gi % len(node_pal)]
            ax.scatter([px[gi]], [py[gi]], s=34, c=nc, ec="white", lw=0.8, zorder=5)
            ax.text(px[gi]*1.32, py[gi]*1.26, gnm, ha="center", va="center", fontsize=3.9, fontweight="bold", color="#0F172A")
        ax.set_xlim(-1.76, 1.76); ax.set_ylim(-1.62, 1.62); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(cpx_titles[ci], fontsize=5.3, fontweight="bold", pad=2); style_box(ax, lw=0.55)

    ax_cr1 = fig.add_subplot(gs_cr[1, 0])
    pws = sorted(glm["reactome_19_per_pathway"], key=lambda x: x["gain"], reverse=True)
    ax_cr1.fill_between(np.arange(len(pws)), 0, [p["gain"] for p in pws], color=C_CRIMSON, alpha=0.14)
    ax_cr1.bar(np.arange(len(pws)), [p["gain"] for p in pws], color=[C_CRIMSON if p["p_bh"] < 0.05 else C_SLATE for p in pws], ec="#1E293B", lw=0.3)
    ax_cr1.axhline(0, color="#111", lw=0.55)
    ax_cr1.set_xticks([0, 9, 18]); ax_cr1.set_xticklabels(["#1", "#10", "#19"], fontsize=4.8)
    ax_cr1.set_ylabel("ΔAUPRC", fontsize=4.9, fontweight="bold"); ax_cr1.set_title("Reactome-19 (16 sig)", fontsize=5.3, fontweight="bold", pad=2)
    ax_cr1.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_cr1, lw=0.55)

    ax_cr2 = fig.add_subplot(gs_cr[1, 1])
    ks = dmeta["ot_enrich"]["K"]; crv = dmeta["ot_enrich"]["curves"]
    if "ESM-2 150M (Frozen)" in crv and "ESM-2 + GraphResidual" in crv:
        ax_cr2.fill_between(ks, crv["ESM-2 150M (Frozen)"], crv["ESM-2 + GraphResidual"], color=C_CRIMSON, alpha=0.14)
    if "SaProt 650M (3D Frozen)" in crv and "SaProt 650M + GraphResidual" in crv:
        ax_cr2.fill_between(ks, crv["SaProt 650M (3D Frozen)"], crv["SaProt 650M + GraphResidual"], color=C_TEAL, alpha=0.14)
    for lb, col, ls in [("ESM-2 150M (Frozen)", C_NAVY, "--"), ("ESM-2 + GraphResidual", C_CRIMSON, "-"),
                        ("SaProt 650M (3D Frozen)", C_SLATE, ":"), ("SaProt 650M + GraphResidual", C_TEAL, "-")]:
        if lb in crv:
            ax_cr2.plot(ks, crv[lb], color=col, ls=ls, lw=1.25, marker="o", ms=2.6, label=lb.split()[0] + ("+PG" if "Graph" in lb else ""))
    ax_cr2.set_xscale("log"); ax_cr2.set_xlabel("Top-K", fontsize=4.8, fontweight="bold"); ax_cr2.set_ylabel("Enrich@K", fontsize=4.9, fontweight="bold")
    ax_cr2.set_title("OT Enrichment@K", fontsize=5.3, fontweight="bold", pad=2)
    ax_cr2.legend(loc="lower right", fontsize=3.9, frameon=True, facecolor="white", handlelength=0.9)
    ax_cr2.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_cr2, lw=0.55)

    # Rich nested horizontal rank-rescue bars (NO plain thin lines!)
    ax_cr3 = fig.add_subplot(gs_cr[1, 2])
    oc = dmeta["ot_cases"][:8]; yoc = np.arange(len(oc))
    r_old = [np.log10(r["rank_b0"]) for r in oc]
    r_new = [np.log10(r["rank_gr"]) for r in oc]
    ax_cr3.barh(yoc, r_old, height=0.68, color="#CBD5E1", ec="#475569", lw=0.35, label="Frozen")
    ax_cr3.barh(yoc, r_new, height=0.68, color=C_CRIMSON, ec="#1E293B", lw=0.4, label="PG")
    for yi, row in enumerate(oc):
        ax_cr3.text(np.log10(row["rank_b0"]) - 0.08, yi, f"#{row['rank_gr']}", va="center", ha="right",
                    fontsize=4.2, fontweight="bold", color="#0F172A")
    ax_cr3.set_yticks(yoc); ax_cr3.set_yticklabels([r["gene"] for r in oc], fontsize=4.5, fontweight="bold")
    ax_cr3.invert_yaxis(); ax_cr3.set_xlim(0, 3.5); ax_cr3.set_xlabel("log10 rank (↓)", fontsize=4.8, fontweight="bold")
    ax_cr3.set_title("Top-8 '26 rescues", fontsize=5.3, fontweight="bold", pad=2)
    ax_cr3.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_cr3, lw=0.55)

    # Panel d (44%): RICH NESTED GAIN BARS FOR 20 OPEN TARGETS TRAITS (NOT lonely sticks!) + Channel share + LORO
    draw_enclosure(fig, 0.546, 0.340, 0.442, 0.316, letter="d")
    header_bar(fig, 0.546, 0.639, 0.442, 0.016, "Open Targets 2022→2026 (20 traits, 0-Disease KG), channel share & LORO")
    ot_d = sorted(dmeta["ot_per_dis"], key=lambda x: x["ap_gr"] - x["ap_b0"], reverse=True)
    def short_ot(s: str) -> str:
        rep = {
            "Type 2 diabetes mellitus": "Type 2 diabetes", "Heel bone mineral density": "Heel BMD",
            "Intellectual disability": "Intellect. disab.", "Appendicular lean mass": "Appendic. lean",
            "Educational attainment": "Educ. attain.", "Mean corpuscular hemoglobin": "Mean corp. Hb",
            "Body mass index (BMI)": "Body mass index", "Systolic blood pressure": "Systolic BP",
            "Reticulocyte count": "Reticulocyte cnt", "Erythrocyte count": "Erythrocyte cnt",
        }
        return rep.get(s, s[:17])

    ax_d1 = fig.add_axes([0.626, 0.366, 0.168, 0.256])
    yo = np.arange(len(ot_d))
    ap_f_l = np.array([r["ap_b0"] for r in ot_d]); ap_g_l = np.array([r["ap_gr"] for r in ot_d])
    for yi in range(len(ot_d)):
        if yi % 2 == 0:
            ax_d1.axhspan(yi - 0.5, yi + 0.5, color="#F8FAFC", zorder=0)
    ax_d1.barh(yo, np.minimum(ap_f_l, ap_g_l), height=0.66, color=C_NAVY, alpha=0.80, ec="#1E293B", lw=0.25, label="Frozen", zorder=2)
    gains_ot = np.maximum(ap_g_l - ap_f_l, 0.0)
    ax_d1.barh(yo, gains_ot, left=ap_f_l, height=0.66, color=C_CRIMSON, ec="#1E293B", lw=0.25, label="+PG gain", zorder=3)
    for yi, (af, ag) in enumerate(zip(ap_f_l, ap_g_l)):
        if ag - af >= 0.015:
            ax_d1.text(ag + 0.004, yi, f"+{ag-af:.3f}", va="center", fontsize=4.0, fontweight="bold", color=C_CRIMSON)
    ax_d1.set_yticks(yo); ax_d1.set_yticklabels([short_ot(r["name"]) for r in ot_d], fontsize=4.5, fontweight="bold")
    ax_d1.invert_yaxis(); ax_d1.set_xlim(0, 0.265)
    ax_d1.set_xlabel("Macro-AUPRC (18/20)", fontsize=5.0, fontweight="bold")
    ax_d1.legend(loc="lower right", fontsize=4.2, frameon=True, facecolor="white")
    ax_d1.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_d1, lw=0.55)

    gs_dr = gridspec.GridSpec(2, 1, left=0.824, right=0.982, top=0.622, bottom=0.366, hspace=0.34, height_ratios=[1.1, 1.0])
    ax_d2 = fig.add_subplot(gs_dr[0])
    w_ppi = np.array([r["w_ppi"] for r in ot_d]); w_rct = np.array([r["w_react"] for r in ot_d]); w_ptm = np.array([r["w_ptm"] for r in ot_d])
    ax_d2.barh(yo, w_ptm, height=0.76, color=C_CRIMSON, label="PTM")
    ax_d2.barh(yo, w_ppi, left=w_ptm, height=0.76, color=C_NAVY, label="PPI")
    ax_d2.barh(yo, w_rct, left=w_ptm + w_ppi, height=0.76, color=C_TEAL, label="React")
    ax_d2.set_yticks([]); ax_d2.invert_yaxis(); ax_d2.set_xlim(0, 1.0)
    ax_d2.set_xlabel("Channel share", fontsize=4.9, fontweight="bold"); ax_d2.set_title("0-Disease attribution", fontsize=5.3, fontweight="bold", pad=2)
    ax_d2.legend(loc="lower center", ncol=3, fontsize=4.2, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.8)
    style_box(ax_d2, lw=0.55)

    ax_d3 = fig.add_subplot(gs_dr[1])
    loro_mat = np.array([[0.103, 0.127, 0.120, 0.124, 0.115], [0.104, 0.121, 0.110, 0.118, 0.111],
                         [0.094, 0.118, 0.112, 0.116, 0.107], [0.096, 0.117, 0.111, 0.114, 0.106]])
    l_disp = (loro_mat - loro_mat[:, [0]]) / 0.026 * 0.5 + 0.5
    ax_d3.imshow(np.clip(l_disp, 0, 1), aspect="auto", cmap=CMAP_DIV, vmin=0, vmax=1)
    ax_d3.set_xticks(np.arange(5)); ax_d3.set_xticklabels(["Frz", "Full", "NoR", "NoD", "PPI"], fontsize=4.7, fontweight="bold")
    ax_d3.set_yticks(np.arange(4)); ax_d3.set_yticklabels(["E150", "S650", "PB", "KeAP"], fontsize=4.8, fontweight="bold")
    for r in range(4):
        for c in range(5):
            ax_d3.text(c, r, f"{loro_mat[r,c]:.3f}", ha="center", va="center", fontsize=4.4, fontweight="bold",
                       color="white" if l_disp[r, c] > 0.80 else "#0F172A")
    ax_d3.set_title("LORO leakage audit", fontsize=5.3, fontweight="bold", pad=2)
    style_box(ax_d3, lw=0.55)

    # ------------------------------------------------------------------
    # STAGGERED ROW 3 (y: 0.012..0.332): ASYMMETRIC 67% / 30%
    #   Panel e (67%, 2x4): 4 Multi-Threshold Shaded Hits@K Recall Gain Curves (NO noisy scatter clouds!) + 4 degree-stratified MRR bars
    #   Panel f (30%, 2x1): GO-MF 50-term waterfall + 3-track strip + ridgeline KDE
    # ------------------------------------------------------------------
    draw_enclosure(fig, 0.012, 0.012, 0.668, 0.320, letter="e")
    header_bar(fig, 0.012, 0.315, 0.668, 0.016, "Multi-assay interactome Hits@K recall curves (K = 1–500) & degree-stratified debiasing (n = 1,400 edges each)")
    gs_e = gridspec.GridSpec(2, 4, left=0.046, right=0.674, top=0.296, bottom=0.040, wspace=0.20, hspace=0.36, height_ratios=[1.20, 0.95])

    i_specs = [
        ("ppi_both",    "BioGRID '26 (both)"),
        ("ppi_oneun",   "BioGRID '26 (1-unseen)"),
        ("ppi_bioplex", "BioPlex 3.0 (AP-MS)"),
        ("ppi_huri",    "HuRI (Y2H)"),
    ]
    deg_bins = [(0, 3, "1-3"), (4, 10, "4-10"), (11, 9999, ">10")]
    ks_hk = np.array([1, 2, 5, 10, 20, 35, 50, 75, 100, 150, 250, 500])
    for ci, (pfx, ttl) in enumerate(i_specs):
        r0 = dsc[f"{pfx}_r0"]; r5 = dsc[f"{pfx}_r5"]; md = dsc[f"{pfx}_mindeg"]

        # Row 0: Crisp Multi-Threshold Shaded Hits@K Recall Gain Curve (replaces noisy rank scatter cloud!)
        ax_t = fig.add_subplot(gs_e[0, ci])
        ax_t.set_facecolor("#F8FAFC")
        h0_c = np.array([np.mean(r0 <= k) for k in ks_hk])
        h5_c = np.array([np.mean(r5 <= k) for k in ks_hk])
        ax_t.fill_between(ks_hk, h0_c, h5_c, where=(h5_c >= h0_c), color=C_CRIMSON, alpha=0.24, interpolate=True, zorder=2)
        ax_t.fill_between(ks_hk, h0_c, h5_c, where=(h5_c < h0_c),  color=C_NAVY,    alpha=0.18, interpolate=True, zorder=2)
        ax_t.plot(ks_hk, h0_c, "--", color=C_NAVY, lw=1.15, label="Frozen", zorder=3)
        ax_t.plot(ks_hk, h5_c, "-",  color=C_CRIMSON, lw=1.45, label="ProtGraft", zorder=4)
        ax_t.axvline(25, color="#94A3B8", ls=":", lw=0.65)
        dh25 = (np.mean(r5 <= 25) - np.mean(r0 <= 25)) * 100.0
        ax_t.text(0.04, 0.94, f"↑{100*np.mean(r5<r0):.0f}% edges\nΔH@25 {dh25:+.1f}%", transform=ax_t.transAxes, va="top",
                  fontsize=4.4, fontweight="bold", color=C_CRIMSON,
                  bbox=dict(boxstyle="square,pad=0.07", fc="white", ec="#CBD5E1", lw=0.35, alpha=0.92))
        ax_t.set_xscale("log"); ax_t.set_xlim(1, 500); ax_t.set_ylim(0, 1.02)
        ax_t.set_title(ttl, fontsize=5.5, fontweight="bold", pad=2)
        if ci == 0:
            ax_t.set_ylabel("Hits@K recall", fontsize=5.0, fontweight="bold")
            ax_t.legend(loc="lower right", fontsize=4.0, frameon=True, facecolor="white", handlelength=0.9)
        else:
            ax_t.set_yticklabels([])
        ax_t.set_xlabel("Top-K cutoff (log)", fontsize=4.7, fontweight="bold")
        ax_t.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_t, lw=0.55)

        ax_b = fig.add_subplot(gs_e[1, ci])
        if pfx == "ppi_oneun":
            md_use = dsc[f"{pfx}_meandeg"]; bins_use = [(0, 4, "1-4"), (4.001, 12, "5-12"), (12.001, 9999, ">12")]; xl_deg = "Mean degree"
        else:
            md_use = md; bins_use = deg_bins; xl_deg = "Min degree"
        mrr0_d, mrr5_d = [], []
        for lo, hi, _ in bins_use:
            mk = (md_use >= lo) & (md_use <= hi)
            mrr0_d.append(float(np.mean(1.0 / np.maximum(r0[mk], 1))) if mk.sum() > 5 else 0.0)
            mrr5_d.append(float(np.mean(1.0 / np.maximum(r5[mk], 1))) if mk.sum() > 5 else 0.0)
        xd = np.arange(3)
        ax_b.bar(xd - 0.18, mrr0_d, width=0.34, color=C_NAVY, ec="#111", lw=0.4, label="Frz")
        ax_b.bar(xd + 0.18, mrr5_d, width=0.34, color=C_CRIMSON, ec="#111", lw=0.4, label="PG")
        ax_b.set_xticks(xd); ax_b.set_xticklabels([b[2] for b in bins_use], fontsize=5.0, fontweight="bold")
        ax_b.set_xlabel(xl_deg, fontsize=4.8, fontweight="bold")
        if ci == 0:
            ax_b.set_ylabel("MRR@500", fontsize=5.1, fontweight="bold")
            ax_b.legend(loc="upper left", fontsize=4.3, frameon=True, facecolor="white")
        ax_b.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_b, lw=0.55)

    # Panel f: RICH 50-TERM GO-MF WATERFALL + 3-TRACK HEATMAP RIBBON + RAINCLOUD VIOLINS (NO sparse scatter!)
    draw_enclosure(fig, 0.688, 0.012, 0.300, 0.320, letter="f")
    header_bar(fig, 0.688, 0.315, 0.300, 0.016, "GO-MF 50-term mechanistic audit (39/50 improved)")
    gs_f = gridspec.GridSpec(2, 1, left=0.722, right=0.982, top=0.296, bottom=0.058, hspace=0.34, height_ratios=[1.18, 0.96])

    gt = dmeta["go_terms"]
    gt_s = sorted(gt, key=lambda x: x["eg"] - x["e0"], reverse=True)
    gs_f_top = gs_f[0].subgridspec(1, 2, wspace=0.14, width_ratios=[1.25, 0.85])

    # Top-left: 50-term sorted diverging waterfall bar colored by Context (crimson) vs Structure (navy)!
    ax_f1a = fig.add_subplot(gs_f_top[0])
    d50 = np.array([x["eg"] - x["e0"] for x in gt_s])
    c50 = [C_CRIMSON if x.get("cat", "").lower().startswith("context") else C_NAVY for x in gt_s]
    x50 = np.arange(len(d50))
    ax_f1a.fill_between(x50, 0, np.maximum(d50, 0), color=C_CRIMSON, alpha=0.12)
    ax_f1a.bar(x50, d50, width=0.82, color=c50, lw=0)
    ax_f1a.axhline(0, color="#0F172A", lw=0.65)
    ax_f1a.set_xticks([0, 24, 49]); ax_f1a.set_xticklabels(["#1", "#25", "#50"], fontsize=4.6, fontweight="bold")
    ax_f1a.set_ylabel("ΔAUPRC", fontsize=4.9, fontweight="bold")
    ax_f1a.set_title("50 terms (Context vs Str.)", fontsize=5.2, fontweight="bold", pad=2)
    ax_f1a.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_f1a, lw=0.55)

    # Top-right: 50 x 3 multi-track heatmap ribbon (ESM-2 Obs, SaProt Obs, ESM-2 Cold)!
    ax_f1b = fig.add_subplot(gs_f_top[1])
    mat50 = np.array([[x["eg"] - x["e0"], x.get("sg", x["eg"]) - x.get("s0", x["e0"]), x["ec"] - x["e0"]] for x in gt_s])
    ax_f1b.imshow(mat50, aspect="auto", cmap=CMAP_DIV, vmin=-0.06, vmax=0.12)
    ax_f1b.set_xticks([0, 1, 2]); ax_f1b.set_xticklabels(["E-Obs", "S-Obs", "Cold"], fontsize=4.5, fontweight="bold")
    ax_f1b.set_yticks([0, 24, 49]); ax_f1b.set_yticklabels(["#1", "#25", "#50"], fontsize=4.5)
    ax_f1b.set_title("3-track 50-term strip", fontsize=5.2, fontweight="bold", pad=2)
    style_box(ax_f1b, lw=0.55)

    # Bottom of Panel f: 1x2 CRISP MECHANISTIC PAIR (replaces ridgeline KDE!)
    #   Left: Context vs Structure vs Cold 0-ch Median ΔAUPRC + IQR error bars (ESM-2 & SaProt) with 2.2x bracket
    #   Right: 100%-stacked horizontal outcome composition bars (Strong >=+0.02 / Mild 0..+0.02 / Drop <0)
    gs_f_bot = gs_f[1].subgridspec(1, 2, wspace=0.34, width_ratios=[1.05, 1.05])

    ctx_items = [x for x in gt if x.get("cat", "").lower().startswith("context")]
    str_items = [x for x in gt if not x.get("cat", "").lower().startswith("context")]
    d_ctx_e = np.asarray([x["eg"] - x["e0"] for x in ctx_items], float)
    d_str_e = np.asarray([x["eg"] - x["e0"] for x in str_items], float)
    d_cld_e = np.asarray([x["ec"] - x["e0"] for x in gt], float)
    d_all_e = np.asarray([x["eg"] - x["e0"] for x in gt], float)

    d_ctx_s = np.asarray([x.get("sg", x["eg"]) - x.get("s0", x["e0"]) for x in ctx_items], float)
    d_str_s = np.asarray([x.get("sg", x["eg"]) - x.get("s0", x["e0"]) for x in str_items], float)

    # Bottom-Left: Grouped Median ΔAUPRC + IQR bars (ESM-2 solid vs SaProt light) + 2.2x bracket!
    ax_f2a = fig.add_subplot(gs_f_bot[0])
    ax_f2a.set_facecolor("#FFFFFF")
    xg3 = np.arange(3)
    med_e = [float(np.median(a)) for a in (d_ctx_e, d_str_e, d_cld_e)]
    q25_e = [float(np.percentile(a, 25)) for a in (d_ctx_e, d_str_e, d_cld_e)]
    q75_e = [float(np.percentile(a, 75)) for a in (d_ctx_e, d_str_e, d_cld_e)]
    med_s = [float(np.median(d_ctx_s)), float(np.median(d_str_s)), float(np.mean(d_cld_e))]
    cols_3 = ["#9B1C1C", "#1E3A5F", "#0F766E"]

    ax_f2a.axhline(0, color="#0F172A", lw=0.65, zorder=1)
    ax_f2a.bar(xg3 - 0.17, med_e, width=0.32, color=cols_3, alpha=0.92, ec="#1E293B", lw=0.38, label="ESM-2", zorder=3)
    ax_f2a.bar(xg3[:2] + 0.17, med_s[:2], width=0.32, color=cols_3[:2], alpha=0.40, hatch="///", ec="#1E293B", lw=0.38, label="SaProt", zorder=3)
    ax_f2a.errorbar(xg3 - 0.17, med_e,
                    yerr=[[m - l for m, l in zip(med_e, q25_e)], [h - m for m, h in zip(med_e, q75_e)]],
                    fmt="none", ecolor="#0F172A", elinewidth=0.85, capsize=1.8, zorder=4)
    # 2.2x Context-vs-Structure bracket
    y_brk = max(q75_e[0], med_e[0]) + 0.008
    ax_f2a.plot([-0.17, -0.17, 0.83, 0.83], [y_brk - 0.004, y_brk, y_brk, y_brk - 0.004], color="#9B1C1C", lw=0.85)
    ax_f2a.text(0.33, y_brk + 0.002, "2.2×", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color="#9B1C1C")
    for xi, mv in enumerate(med_e):
        ax_f2a.text(xi - 0.17, q75_e[xi] + 0.002 if xi > 0 else mv * 0.42,
                    f"+{mv:.3f}", ha="center", va="bottom" if xi > 0 else "center",
                    fontsize=3.8, fontweight="bold", color="white" if xi == 0 else cols_3[xi],
                    bbox=dict(boxstyle="square,pad=0.08", fc="#9B1C1C", ec="none") if xi == 0 else None, zorder=6)
    ax_f2a.set_xticks(xg3); ax_f2a.set_xticklabels(["Context", "Struct.", "Cold"], fontsize=4.5, fontweight="bold")
    ax_f2a.set_ylim(-0.015, y_brk + 0.020); ax_f2a.set_ylabel("Med ΔAUPRC", fontsize=4.6, fontweight="bold")
    ax_f2a.set_title("Median lift (IQR)", fontsize=5.0, fontweight="bold", pad=2)
    ax_f2a.legend(loc="upper right", fontsize=3.6, frameon=True, facecolor="white", handlelength=0.8)
    ax_f2a.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_f2a, lw=0.55)

    # Bottom-Right: 100%-Stacked Horizontal Outcome Composition Bars across Context, Structure, Cold, All 50!
    ax_f2b = fig.add_subplot(gs_f_bot[1])
    ax_f2b.set_facecolor("#FFFFFF")
    grp_arrs = [("Context", d_ctx_e), ("Struct.", d_str_e), ("Cold", d_cld_e), ("All 50", d_all_e)]
    strong_p, mild_p, drop_p = [], [], []
    for _, arr in grp_arrs:
        n_a = max(len(arr), 1)
        strong_p.append(100.0 * np.sum(arr >= 0.02) / n_a)
        mild_p.append(100.0 * np.sum((arr > 0.0) & (arr < 0.02)) / n_a)
        drop_p.append(100.0 * np.sum(arr <= 0.0) / n_a)
    y4_g = np.arange(4)
    ax_f2b.barh(y4_g, strong_p, height=0.62, color="#9B1C1C", ec="#1E293B", lw=0.32, label="≥+.02")
    ax_f2b.barh(y4_g, mild_p, left=strong_p, height=0.62, color="#FDBA74", ec="#1E293B", lw=0.32, label="0–.02")
    ax_f2b.barh(y4_g, drop_p, left=np.array(strong_p) + np.array(mild_p), height=0.62, color="#94A3B8", ec="#1E293B", lw=0.32, label="≤0")
    for yi, (sp, mp, dp) in enumerate(zip(strong_p, mild_p, drop_p)):
        if sp >= 16:
            ax_f2b.text(sp * 0.5, yi, f"{sp:.0f}%", va="center", ha="center", fontsize=4.0, fontweight="bold", color="white")
        if mp >= 16:
            ax_f2b.text(sp + mp * 0.5, yi, f"{mp:.0f}%", va="center", ha="center", fontsize=4.0, fontweight="bold", color="#0F172A")
        if dp >= 16:
            ax_f2b.text(sp + mp + dp * 0.5, yi, f"{dp:.0f}%", va="center", ha="center", fontsize=4.0, fontweight="bold", color="white")
    ax_f2b.set_yticks(y4_g); ax_f2b.set_yticklabels([g[0] for g in grp_arrs], fontsize=4.5, fontweight="bold")
    ax_f2b.invert_yaxis(); ax_f2b.set_xlim(0, 100); ax_f2b.set_xlabel("Share of GO terms (%)", fontsize=4.5, fontweight="bold")
    ax_f2b.set_title("Gain tier share", fontsize=5.0, fontweight="bold", pad=2)
    ax_f2b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.39), ncol=3, fontsize=3.6, frameon=False, columnspacing=0.4, handlelength=0.7)
    style_box(ax_f2b, lw=0.55)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig7_master_clinvar_ot_bioplex.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig7_master_clinvar_ot_bioplex.png'}", flush=True)


if __name__ == "__main__":
    make_fig6()
    make_fig7()
    print("[36_plates_6_7] DONE!", flush=True)
