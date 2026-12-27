#!/usr/bin/env python3
"""
41_make_plate_ext_sota_orth3b_noise.py — Extended Data Plate:
  Cross-Dimension Orthogonality (d=640->2560), SOTA OntoProtein & AlphaMissense Synergy,
  Complete 9/9 ClinVar '26, and KG Noise/Sparsity Stress Boundaries.
  - ZERO meaningless scatter clouds / UMAPs!
  - Pure crisp Nature light-canvas multi-panel analytical idioms.
"""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_plate_style import (
    C_AMBER,
    C_CRIMSON,
    C_NAVY,
    C_SLATE,
    C_STEEL,
    C_TEAL,
    C_VIOLET,
    draw_enclosure,
    header_bar,
    init_nature_rc,
    style_box,
)

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results"
OUT = RES / "nature_plates"
OUT.mkdir(parents=True, exist_ok=True)


def get_retrained(cond_dict: dict) -> dict:
    return cond_dict.get("retrained_bio") or cond_dict.get("retrained_bio_15") or {}


def make_plate8():
    init_nature_rc()
    ab = json.loads((RES / "cross_bb_orth_ablation_v1.json").read_text())
    st = json.loads((RES / "kg_noise_sparsity_v1.json").read_text())
    sota = json.loads((RES / "sota_ontoprotein_am_saprot35m_v1.json").read_text())
    am_npz = np.load(RES / "alphamissense_synergy_probs_v1.npz", allow_pickle=True)
    cv_j = json.loads((RES / "clinvar_bioplex_v2_fixed.json").read_text())
    lg9 = json.loads((RES / "large_plms_9bb_v1.json").read_text())

    fig = plt.figure(figsize=(16.5, 20.5), facecolor="white")

    # ==========================================================================
    # PANEL a (TOP, y: 0.728..0.988): CROSS-DIMENSION ORTHOGONALITY ACROSS 640->1280->2560
    # ==========================================================================
    draw_enclosure(fig, 0.012, 0.728, 0.976, 0.260, letter="a")
    header_bar(fig, 0.012, 0.971, 0.976, 0.016, "Cross-dimension subspace-identity ablation across 4× hidden width (ESM-2 150M d=640, 3D SaProt 650M d=1280, ESM-2 3B d=2560)")
    gs_a = gridspec.GridSpec(1, 5, left=0.044, right=0.982, top=0.952, bottom=0.750, wspace=0.28, width_ratios=[1.1, 1.1, 1.15, 1.25, 1.15])

    bb_specs = [
        ("esm2_150m",   "ESM-2 150M (640d)",  C_CRIMSON, "-o"),
        ("saprot_650m", "SaProt 650M (1280d)", C_TEAL,    "-s"),
        ("esm2_3b",     "ESM-2 3B (2560d)",   C_NAVY,    "-^"),
    ]
    ks = [8, 16, 32, 64, 128]
    xk = np.arange(len(ks) + 1)  # 0=No_Orth, 8,16,32,64,128
    k_keys = ["No_Orth", "ProtGraft_k8", "ProtGraft_k16", "ProtGraft_k32", "ProtGraft_k64", "ProtGraft_k128"]
    k_lbls = ["0", "8", "16", "32", "64", "128"]

    # a1: Zero-retrain Legacy GRAVY R² across rank k & 3 dimensions
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a1.axvspan(2.6, 3.4, color="#FEF2F2", alpha=0.85, zorder=0)
    for bk, bl, col, mk in bb_specs:
        vals = [ab[bk]["conditions"][kk]["frozen_probe_zero_retrain"]["gravy_r2"] for kk in k_keys]
        ax_a1.plot(xk, vals, mk, color=col, lw=1.45, ms=3.8, label=bl, zorder=3)
    ax_a1.set_xticks(xk); ax_a1.set_xticklabels(k_lbls, fontsize=5.0, fontweight="bold")
    ax_a1.set_ylim(0.10, 1.03); ax_a1.set_xlabel("Protected rank k", fontsize=5.2, fontweight="bold")
    ax_a1.set_ylabel("Zero-retrain GRAVY R²", fontsize=5.3, fontweight="bold")
    ax_a1.set_title("Legacy hydropathy sweep", fontsize=5.8, fontweight="bold", pad=2)
    ax_a1.legend(loc="lower right", fontsize=4.3, frameon=True, facecolor="white")
    ax_a1.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_a1, lw=0.55)

    # a2: PC 1-32 energy leak % collapse cliff
    ax_a2 = fig.add_subplot(gs_a[1])
    ax_a2.axvspan(2.6, 5.3, color="#ECFDF5", alpha=0.65, zorder=0)
    for bk, bl, col, mk in bb_specs:
        vals = [ab[bk]["conditions"][kk]["geometry"]["pc1_32_energy_pct"] for kk in k_keys]
        ax_a2.plot(xk, vals, mk, color=col, lw=1.45, ms=3.8, label=bl, zorder=3)
    ax_a2.text(3.9, 10.0, "0.00% leak\n(k ≥ 32)", ha="center", fontsize=4.9, fontweight="bold", color=C_TEAL)
    ax_a2.set_xticks(xk); ax_a2.set_xticklabels(k_lbls, fontsize=5.0, fontweight="bold")
    ax_a2.set_ylim(-3, 58); ax_a2.set_xlabel("Protected rank k", fontsize=5.2, fontweight="bold")
    ax_a2.set_ylabel("PC 1–32 leak energy (%)", fontsize=5.3, fontweight="bold")
    ax_a2.set_title("PC 1–32 leak cliff", fontsize=5.8, fontweight="bold", pad=2)
    ax_a2.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_a2, lw=0.55)

    # a3: Legacy Tm R² across ablations (Frozen, k=32, No-Orth, Random-32, Bottom-32, EqNorm-Rnd)
    ax_a3 = fig.add_subplot(gs_a[2])
    abl_names = ["Frozen", "PG k=32", "No-Orth", "Rand-32", "Bot-32", "EqN-Rnd"]
    abl_keys  = ["Frozen", "ProtGraft_k32", "No_Orth", "Random_32", "Bottom_32", "EqualNorm_RandDir"]
    xab = np.arange(len(abl_keys))
    w = 0.25
    for bi, (bk, bl, col, _) in enumerate(bb_specs):
        vs = [ab[bk]["conditions"][ak]["frozen_probe_zero_retrain"]["meltome_tm_r2"] for ak in abl_keys]
        lbl_s = {"esm2_150m": "E150M", "saprot_650m": "S650M", "esm2_3b": "E3.0B"}[bk]
        ax_a3.bar(xab + (bi - 1) * w, vs, width=w * 0.92, color=col, ec="#1E293B", lw=0.35, alpha=0.90, label=lbl_s)
    ax_a3.axhline(0, color="#0F172A", lw=0.75)
    ax_a3.set_xticks(xab); ax_a3.set_xticklabels(abl_names, rotation=26, ha="right", fontsize=4.8, fontweight="bold")
    ax_a3.set_ylim(-1.45, 0.58); ax_a3.set_ylabel("Zero-retrain Tm R²", fontsize=5.3, fontweight="bold")
    ax_a3.set_title("Arbitrary-basis collapse", fontsize=5.8, fontweight="bold", pad=2)
    ax_a3.legend(loc="lower left", ncol=3, fontsize=4.1, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.8)
    ax_a3.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_a3, lw=0.55)

    # a4: Retrained ClinGen & PPI26 heatmap (6 ablations x 6 backbone-metrics)
    ax_a4 = fig.add_subplot(gs_a[3])
    cols_a4 = [
        ("150M CG", "esm2_150m", "clingen_hi_ar"), ("650M CG", "saprot_650m", "clingen_hi_ar"), ("3B CG", "esm2_3b", "clingen_hi_ar"),
        ("150M PPI", "esm2_150m", "biogrid26_mrr"), ("650M PPI", "saprot_650m", "biogrid26_mrr"), ("3B PPI", "esm2_3b", "biogrid26_mrr"),
    ]
    raw_a4 = np.array([[get_retrained(ab[bk]["conditions"][ak])[mk] for _, bk, mk in cols_a4] for ak in abl_keys])
    norm_a4 = (raw_a4 - raw_a4.min(axis=0, keepdims=True)) / np.maximum(raw_a4.max(axis=0, keepdims=True) - raw_a4.min(axis=0, keepdims=True), 1e-6)
    ax_a4.imshow(norm_a4, aspect="auto", cmap="RdYlBu_r", vmin=0, vmax=1)
    ax_a4.axvline(2.5, color="#0F172A", lw=1.2)
    ax_a4.set_xticks(np.arange(6)); ax_a4.set_xticklabels([c[0] for c in cols_a4], rotation=28, ha="right", fontsize=4.6, fontweight="bold")
    ax_a4.set_yticks(np.arange(len(abl_names))); ax_a4.set_yticklabels(abl_names, fontsize=4.9, fontweight="bold")
    for r in range(len(abl_keys)):
        for c in range(6):
            ax_a4.text(c, r, f"{raw_a4[r, c]:.3f}", ha="center", va="center", fontsize=4.2, fontweight="bold",
                       color="white" if (norm_a4[r, c] > 0.80 or norm_a4[r, c] < 0.16) else "#0F172A")
    ax_a4.set_title("Cellular utility across 3B/3D/1D", fontsize=5.8, fontweight="bold", pad=2)
    style_box(ax_a4, lw=0.55)

    # a5: Cumulative variance spectrum across 3 widths (640d, 1280d, 2560d)
    ax_a5 = fig.add_subplot(gs_a[4])
    xkv = np.arange(5)
    for bk, bl, col, mk in bb_specs:
        cv = [ab[bk]["cum_var_pct"][str(k)] for k in ks]
        ax_a5.plot(xkv, cv, mk, color=col, lw=1.45, ms=3.8, label=bl)
    ax_a5.axvline(2, color=C_CRIMSON, ls="--", lw=0.9)
    ax_a5.text(2.1, 66.0, "k=32:\n75–87% var.", fontsize=4.8, fontweight="bold", color=C_CRIMSON)
    ax_a5.set_xticks(xkv); ax_a5.set_xticklabels([str(k) for k in ks], fontsize=5.0, fontweight="bold")
    ax_a5.set_ylim(58, 100); ax_a5.set_xlabel("Subspace rank k", fontsize=5.2, fontweight="bold")
    ax_a5.set_ylabel("Cumulative variance (%)", fontsize=5.3, fontweight="bold")
    ax_a5.set_title("Spectral concentration", fontsize=5.8, fontweight="bold", pad=2)
    ax_a5.legend(loc="lower right", fontsize=4.2, frameon=True, facecolor="white")
    ax_a5.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_a5, lw=0.55)

    # ==========================================================================
    # STAGGERED ROW 2 (y: 0.366..0.718):
    #   LEFT PANEL b (43%): Matched-420M 3-Way SOTA Pair B (ProtBERT vs KeAP vs OntoProtein vs +ProtGraft)
    #   RIGHT PANEL c (54%): ClinVar '26 AlphaMissense Synergy + 9/9 Complete Backbones (incl. SaProt 35M!)
    # ==========================================================================
    draw_enclosure(fig, 0.012, 0.366, 0.428, 0.352, letter="b")
    header_bar(fig, 0.012, 0.699, 0.428, 0.016, "Matched-420M SOTA KG-pLM benchmark: ProtBERT vs KeAP vs OntoProtein vs +ProtGraft")
    gs_b = gridspec.GridSpec(2, 2, left=0.048, right=0.432, top=0.680, bottom=0.390, wspace=0.28, hspace=0.36, width_ratios=[1.25, 1.0])

    pb3 = sota["pair_b_3way_ontoprotein"]
    m6_keys = [
        ("PB Frz",     "ProtBERT_420M_Frozen",    C_SLATE),
        ("KeAP Frz",   "KeAP_420M_Frozen",        C_NAVY),
        ("Onto Frz",   "OntoProtein_420M_Frozen", C_TEAL),
        ("PB + PG",    "ProtBERT_420M+ProtGraft", C_AMBER),
        ("KeAP + PG",  "KeAP_420M+ProtGraft",     "#EA580C"),
        ("Onto + PG",  "OntoProtein_420M+ProtGraft", C_CRIMSON),
    ]
    # b1 [0,0]: Multi-task grouped comparison across GO-MF, Cold, OpenCell, ClinGen, PPI26
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    t_b1 = [("GO-MF", "gomf_obs"), ("Cold", "gomf_cold"), ("PPI'26", "ppi26_mrr"), ("OpenCell", "opencell_auprc"), ("ClinGen", "clingen_auroc")]
    xtb = np.arange(len(t_b1)); wb = 0.13
    for mi, (ml, mk, mc) in enumerate(m6_keys):
        vs = [pb3[mk][tk] for _, tk in t_b1]
        ax_b1.bar(xtb + (mi - 2.5) * wb, vs, width=wb * 0.90, color=mc, ec="#1E293B", lw=0.3, label=ml)
    ax_b1.set_xticks(xtb); ax_b1.set_xticklabels([t[0] for t in t_b1], fontsize=4.8, fontweight="bold")
    ax_b1.set_ylim(0.05, 0.92); ax_b1.set_ylabel("Score", fontsize=5.2, fontweight="bold")
    ax_b1.set_title("5-benchmark SOTA comparison", fontsize=5.6, fontweight="bold", pad=2)
    ax_b1.legend(loc="upper left", ncol=2, fontsize=3.8, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.8)
    ax_b1.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_b1, lw=0.55)

    # b2 [0,1]: Legacy compatibility & Top-32 CKA (OntoProtein + ProtGraft vs Frozen ProtBERT)
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    y6 = np.arange(6)
    cka_b2 = [pb3[mk]["cka_top32"] for _, mk, _ in m6_keys]
    gr2_b2 = [pb3[mk]["legacy_gravy_r2"] for _, mk, _ in m6_keys]
    ax_b2.barh(y6 - 0.18, cka_b2, height=0.34, color=C_NAVY, ec="#1E293B", lw=0.35, label="Top-32 CKA")
    ax_b2.barh(y6 + 0.18, gr2_b2, height=0.34, color=C_CRIMSON, ec="#1E293B", lw=0.35, label="Legacy GRAVY R²")
    for yi, (cv, gv) in enumerate(zip(cka_b2, gr2_b2)):
        ax_b2.text(gv - 0.015, yi + 0.18, f"{gv:.2f}", va="center", ha="right", fontsize=4.2, fontweight="bold", color="white")
    ax_b2.set_yticks(y6); ax_b2.set_yticklabels([m[0] for m in m6_keys], fontsize=4.7, fontweight="bold")
    ax_b2.invert_yaxis(); ax_b2.set_xlim(0.60, 1.04)
    ax_b2.set_xlabel("Alignment / R²", fontsize=5.0, fontweight="bold")
    ax_b2.set_title("Subspace & legacy fidelity", fontsize=5.6, fontweight="bold", pad=2)
    ax_b2.legend(loc="lower left", fontsize=4.0, frameon=True, facecolor="white")
    ax_b2.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_b2, lw=0.55)

    # b3 [1, :]: Complete 6 x 9 exact metric matrix across all 420M models
    ax_b3 = fig.add_subplot(gs_b[1, :])
    cols_b3 = [
        ("GO", "gomf_obs"), ("Cold", "gomf_cold"), ("PPI26", "ppi26_mrr"), ("OC", "opencell_auprc"),
        ("CG", "clingen_auroc"), ("COR", "corum_auroc"), ("GTEx", "gtex_tau"), ("CV26", "clinvar26_auroc"), ("TmR2", "legacy_tm_r2"),
    ]
    raw_b3 = np.array([[pb3[mk][tk] for _, tk in cols_b3] for _, mk, _ in m6_keys])
    nrm_b3 = (raw_b3 - raw_b3.min(axis=0, keepdims=True)) / np.maximum(raw_b3.max(axis=0, keepdims=True) - raw_b3.min(axis=0, keepdims=True), 1e-6)
    ax_b3.imshow(nrm_b3, aspect="auto", cmap="RdBu_r", vmin=0, vmax=1)
    ax_b3.axhline(2.5, color="#0F172A", lw=1.2)
    ax_b3.set_xticks(np.arange(len(cols_b3))); ax_b3.set_xticklabels([c[0] for c in cols_b3], fontsize=4.9, fontweight="bold")
    ax_b3.set_yticks(np.arange(6)); ax_b3.set_yticklabels([m[0] for m in m6_keys], fontsize=4.8, fontweight="bold")
    for r in range(6):
        for c in range(len(cols_b3)):
            ax_b3.text(c, r, f"{raw_b3[r, c]:.3f}", ha="center", va="center", fontsize=4.3, fontweight="bold",
                       color="white" if (nrm_b3[r, c] > 0.80 or nrm_b3[r, c] < 0.16) else "#0F172A")
    ax_b3.set_title("420M complementarity matrix (ProtGraft complements both KeAP and OntoProtein)", fontsize=5.5, fontweight="bold", pad=2)
    style_box(ax_b3, lw=0.55)

    # ==========================================================================
    # RIGHT PANEL c (54%): ClinVar '26 AlphaMissense Synergy + Complete 9/9 Backbones
    # ==========================================================================
    draw_enclosure(fig, 0.448, 0.366, 0.540, 0.352, letter="c")
    header_bar(fig, 0.448, 0.699, 0.540, 0.016, f"ClinVar 2026 AlphaMissense synergy (n={sota['alphamissense_synergy']['n_am_matched_26']:,} matched, {sota['alphamissense_synergy']['match_pct_26']}%) & complete 9-backbone audit")
    gs_c = gridspec.GridSpec(2, 3, left=0.484, right=0.982, top=0.680, bottom=0.390, wspace=0.28, hspace=0.38)

    y26 = am_npz["y26"]; am_raw = am_npz["am_raw"]; g26 = am_npz["g26"]
    ams = sota["alphamissense_synergy"]

    # c1 [0,0]: High-specificity ROC contrasting AlphaMissense solo vs ProtGraft vs AM+ProtGraft
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    roc_specs = [
        (am_raw,                   f"AM solo ({ams['am_standalone']['auroc']:.3f})", C_SLATE, "--"),
        (am_npz["esm2_150m_pg_noam"], f"E150+PG ({ams['backbones']['esm2_150m']['pg_noam_auroc']:.3f})", C_AMBER, "-."),
        (am_npz["saprot_650m_frz_am"], f"AM+S650 ({ams['backbones']['saprot_650m']['frz_am_auroc']:.3f})", C_NAVY, ":"),
        (am_npz["saprot_650m_pg_am"],  f"AM+S650+PG ({ams['backbones']['saprot_650m']['pg_am_auroc']:.3f})", C_CRIMSON, "-"),
    ]
    for arr, lb, col, ls in roc_specs:
        fpr, tpr, _ = roc_curve(y26, arr)
        ax_c1.plot(fpr, tpr, color=col, ls=ls, lw=1.35, label=lb)
    ax_c1.axvline(0.10, color="#DC2626", ls=":", lw=0.75)
    ax_c1.set_xlim(0, 0.25); ax_c1.set_ylim(0.58, 0.985)
    ax_c1.set_xlabel("FPR", fontsize=4.9, fontweight="bold"); ax_c1.set_ylabel("TPR", fontsize=5.1, fontweight="bold")
    ax_c1.set_title("High-specificity ROC", fontsize=5.6, fontweight="bold", pad=2)
    ax_c1.legend(loc="lower right", fontsize=3.9, frameon=True, facecolor="white", handlelength=1.0)
    ax_c1.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax_c1, lw=0.55)

    # c2 [0,1]: Nested AUROC progression bars across 3 backbones (Solo -> Frz+AM -> PG+AM)
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    am_bbs = [("ESM-2 150M", "esm2_150m"), ("SaProt 650M", "saprot_650m"), ("ESM-2 3B", "esm2_3b")]
    xc2 = np.arange(3)
    ax_c2.axhline(ams["am_standalone"]["auroc"], color="#0F172A", ls="--", lw=0.9, label=f"AM solo ({ams['am_standalone']['auroc']:.3f})")
    ax_c2.bar(xc2 - 0.24, [ams["backbones"][b]["pg_noam_auroc"] for _, b in am_bbs], width=0.22, color=C_AMBER, ec="#111", lw=0.35, label="PG (no AM)")
    ax_c2.bar(xc2,        [ams["backbones"][b]["frz_am_auroc"] for _, b in am_bbs], width=0.22, color=C_NAVY, ec="#111", lw=0.35, label="AM+Frozen")
    ax_c2.bar(xc2 + 0.24, [ams["backbones"][b]["pg_am_auroc"] for _, b in am_bbs], width=0.22, color=C_CRIMSON, ec="#111", lw=0.35, label="AM+ProtGraft")
    for xi, (_, bk) in enumerate(am_bbs):
        pv = ams["backbones"][bk]["boot_am"]["p_value"]
        st_s = "***" if pv <= 0.001 else ("**" if pv <= 0.01 else ("*" if pv < 0.05 else "ns"))
        ax_c2.text(xi + 0.24, ams["backbones"][bk]["pg_am_auroc"] + 0.003, st_s, ha="center", fontsize=4.8, fontweight="bold", color=C_CRIMSON)
    ax_c2.set_xticks(xc2); ax_c2.set_xticklabels([x[0] for x in am_bbs], fontsize=4.8, fontweight="bold")
    ax_c2.set_ylim(0.875, 0.990); ax_c2.set_ylabel("ClinVar '26 AUROC", fontsize=5.1, fontweight="bold")
    ax_c2.set_title("AM + ProtGraft synergy", fontsize=5.6, fontweight="bold", pad=2)
    ax_c2.legend(loc="upper right", ncol=2, fontsize=3.7, frameon=True, facecolor="white", columnspacing=0.4, handlelength=0.8)
    ax_c2.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_c2, lw=0.55)

    # c3 [0,2]: FPR=0.10 AlphaMissense false-negative rescue breakdown!
    ax_c3 = fig.add_subplot(gs_c[0, 2])
    r_pgonly = [ams["backbones"][b]["rescued_by_pg_noam"] for _, b in am_bbs]
    r_fram   = [ams["backbones"][b]["rescued_by_frz_am"] for _, b in am_bbs]
    r_pgam   = [ams["backbones"][b]["rescued_by_pg_am"] for _, b in am_bbs]
    miss_n   = ams["backbones"]["esm2_150m"]["am_miss_n_at_fpr10"]
    ax_c3.bar(xc2 - 0.22, r_pgonly, width=0.20, color=C_AMBER, ec="#111", lw=0.35, label="PG only")
    ax_c3.bar(xc2,        r_fram,   width=0.20, color=C_NAVY,  ec="#111", lw=0.35, label="AM+Frz")
    ax_c3.bar(xc2 + 0.22, r_pgam,   width=0.20, color=C_CRIMSON, ec="#111", lw=0.35, label="AM+PG")
    for xi, rv in enumerate(r_pgam):
        ax_c3.text(xi + 0.22, rv + 14, f"{rv}\n({100*rv/miss_n:.0f}%)", ha="center", va="bottom", fontsize=4.1, fontweight="bold", color=C_CRIMSON)
    ax_c3.set_xticks(xc2); ax_c3.set_xticklabels(["E150", "S650", "E3B"], fontsize=4.9, fontweight="bold")
    ax_c3.set_ylim(0, max(r_pgam) * 1.25); ax_c3.set_ylabel("Rescued variants", fontsize=5.0, fontweight="bold")
    ax_c3.set_title(f"AM misses rescued ({miss_n} @ FPR.10)", fontsize=5.2, fontweight="bold", pad=2)
    ax_c3.legend(loc="upper right", fontsize=3.9, frameon=True, facecolor="white")
    ax_c3.grid(axis="y", ls=":", lw=0.35, alpha=0.45); style_box(ax_c3, lw=0.55)

    # c4 [1,0]: Protein-clustered bootstrap ΔAUROC over AM+Frozen AND over AM solo (95% CI bars)
    ax_c4 = fig.add_subplot(gs_c[1, 0])
    yb4 = np.arange(6)
    b4_rows = []
    for bl_s, bk in [("E150", "esm2_150m"), ("S650", "saprot_650m"), ("E3B", "esm2_3b")]:
        b_a = ams["backbones"][bk]["boot_am"]
        b_s = ams["backbones"][bk]["boot_pgam_vs_amsolo"]
        b4_rows.append((f"{bl_s} vs AM+Frz", b_a["delta_auroc"]*1000, (b_a["delta_auroc"]-b_a["ci95_lo"])*1000, (b_a["ci95_hi"]-b_a["delta_auroc"])*1000, b_a["p_value"], C_NAVY))
        b4_rows.append((f"{bl_s} vs AM solo", b_s["delta_auroc"]*1000, (b_s["delta_auroc"]-b_s["ci95_lo"])*1000, (b_s["ci95_hi"]-b_s["delta_auroc"])*1000, b_s["p_value"], C_CRIMSON))
    for yi, (lb, dv, lo, hi, pv, col) in enumerate(b4_rows):
        if yi % 2 == 0: ax_c4.axhspan(yi - 0.5, yi + 0.5, color="#F8FAFC", zorder=0)
        ax_c4.barh(yi, dv, height=0.60, color=col, alpha=0.84, ec="#1E293B", lw=0.35, zorder=2)
        ax_c4.errorbar(dv, yi, xerr=[[lo], [hi]], fmt="none", ecolor="#0F172A", elinewidth=0.9, capsize=2.0, zorder=4)
        ax_c4.text(dv + hi + 0.8, yi, f"p={pv:.3f}" if pv > 0.001 else "***", va="center", fontsize=4.1, fontweight="bold", color=col)
    ax_c4.axvline(0, color="#0F172A", lw=0.65)
    ax_c4.set_yticks(yb4); ax_c4.set_yticklabels([r[0] for r in b4_rows], fontsize=4.3, fontweight="bold")
    ax_c4.invert_yaxis(); ax_c4.set_xlim(-1.5, 34.0); ax_c4.set_xlabel("ΔAUROC (×10⁻³)", fontsize=4.8, fontweight="bold")
    ax_c4.set_title("Clustered bootstrap CI", fontsize=5.4, fontweight="bold", pad=2)
    ax_c4.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_c4, lw=0.55)

    # c5 [1,1]: Top clinical genes within-gene AUROC comparison (AM solo vs AM+Frozen vs AM+PG)
    ax_c5 = fig.add_subplot(gs_c[1, 1])
    import pandas as pd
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
    ax_c5.imshow(mat_g, aspect="auto", cmap="RdYlBu_r", vmin=0.68, vmax=0.98)
    ax_c5.set_xticks([0, 1, 2]); ax_c5.set_xticklabels(["AM solo", "AM+Frz", "AM+PG"], fontsize=4.6, fontweight="bold")
    ax_c5.set_yticks(np.arange(len(g_rows))); ax_c5.set_yticklabels([r[0] for r in g_rows], fontsize=4.6, fontweight="bold")
    for r in range(len(g_rows)):
        for c in range(3):
            ax_c5.text(c, r, f"{mat_g[r, c]:.3f}", ha="center", va="center", fontsize=4.2, fontweight="bold",
                       color="white" if (mat_g[r, c] > 0.90 or mat_g[r, c] < 0.74) else "#0F172A")
    ax_c5.set_title("Within-gene AM+PG AUROC", fontsize=5.3, fontweight="bold", pad=2)
    style_box(ax_c5, lw=0.55)

    # c6 [1,2]: Complete 9/9 Backbones ClinVar '26 Nested Progress Bars (incl. newly filled SaProt 35M!)
    ax_c6 = fig.add_subplot(gs_c[1, 2])
    s35 = sota["saprot_35m_clinvar26"]
    bb9 = [
        ("S35M*", s35["frozen_mean"], s35["protgraft_mean"], s35["bootstrap"]["p_value"]),
        ("E150M", 0.903, 0.909, 0.006), ("PG2-S", 0.895, 0.905, 0.001),
        ("PBERT", 0.903, 0.906, 0.028), ("KeAP",  0.904, 0.912, 0.001),
        ("E650M", 0.905, 0.909, 0.004), ("S650M", 0.902, 0.907, 0.001),
        ("PT5-XL",0.908, 0.910, 0.212), ("E3.0B", 0.892, 0.901, 0.001),
    ]
    y9 = np.arange(9)
    for yi, (nm, vf, vp, pv) in enumerate(bb9):
        if yi % 2 == 0: ax_c6.axhspan(yi - 0.5, yi + 0.5, color="#F8FAFC", zorder=0)
        ax_c6.barh(yi, vf - 0.880, left=0.880, height=0.56, color=C_NAVY, ec="#1E293B", lw=0.3, zorder=2)
        ax_c6.barh(yi, vp - vf, left=vf, height=0.56, color=C_CRIMSON, ec="#7F1D1D", lw=0.3, zorder=3)
        ax_c6.text(vp + 0.001, yi, f"{vp:.3f}" + ("*" if pv < 0.05 else ""), va="center", fontsize=4.1, fontweight="bold", color=C_CRIMSON)
    ax_c6.set_yticks(y9); ax_c6.set_yticklabels([x[0] for x in bb9], fontsize=4.4, fontweight="bold")
    ax_c6.invert_yaxis(); ax_c6.set_xlim(0.880, 0.922); ax_c6.set_xlabel("AUROC", fontsize=4.8, fontweight="bold")
    ax_c6.set_title("Complete 9/9 ClinVar '26", fontsize=5.4, fontweight="bold", pad=2)
    ax_c6.grid(axis="x", ls=":", lw=0.35, alpha=0.45); style_box(ax_c6, lw=0.55)

    # ==========================================================================
    # BOTTOM ROW d (y: 0.012..0.354): KG NOISE INJECTION & EDGE SPARSITY BOUNDARIES
    # ==========================================================================
    draw_enclosure(fig, 0.012, 0.012, 0.976, 0.342, letter="d")
    header_bar(fig, 0.012, 0.337, 0.976, 0.016, "Knowledge-graph noise tolerance (0–75% false positives), edge-sparsity frontier (10–100% edges) & degree-stratified gate attenuation")
    gs_d = gridspec.GridSpec(2, 5, left=0.044, right=0.982, top=0.318, bottom=0.040, wspace=0.28, hspace=0.38)

    noise_keys = ["0pct", "10pct", "25pct", "50pct", "75pct"]
    noise_x = np.array([0, 10, 25, 50, 75])
    spar_keys = ["10pct", "25pct", "50pct", "75pct", "100pct"]
    spar_x = np.array([10, 25, 50, 75, 100])
    m4_specs = [
        ("ProtGraft", C_CRIMSON, "-o"),
        ("No_Orth",   C_AMBER,   "--s"),
        ("Gated_MLP", C_TEAL,    "-.^"),
        ("RGAT",      C_NAVY,    ":D"),
    ]

    # Row 0 (Noise 0-75%): 4 curve panels + 1 Gate-by-degree under noise heatmap!
    for ci, (mk, tit, ylb, ylm) in enumerate([
        ("ppi26_mrr",      "PPI '26 MRR vs noise",   "MRR@500",    (0.05, 0.14)),
        ("gomf_cold",      "Cold 0-ch GO-MF vs noise", "Macro AUPRC", (0.12, 0.24)),
        ("opencell_auprc", "OpenCell GFP vs noise",  "Macro AUPRC", (0.46, 0.67)),
        ("tm_r2_legacy",   "Legacy Tm R² (symlog)",  "Legacy R²",  (-160.0, 1.0)),
    ]):
        ax = fig.add_subplot(gs_d[0, ci])
        if mk == "tm_r2_legacy":
            ax.set_yscale("symlog", linthresh=0.5)
            ax.axhline(0, color="#0F172A", lw=0.7)
        ax.axhline(st["frozen"][mk], color="#475569", ls="--", lw=0.8, label="Frozen")
        for mn, col, sty in m4_specs:
            vs = [st["noise"][nk][mn][mk] for nk in noise_keys]
            ax.plot(noise_x, vs, sty, color=col, lw=1.35 if mn=="ProtGraft" else 1.1, ms=3.5, label=mn.replace("_", "-"))
        ax.set_xticks(noise_x); ax.set_xticklabels([f"{v}%" for v in noise_x], fontsize=4.7, fontweight="bold")
        ax.set_ylim(*ylm); ax.set_ylabel(ylb, fontsize=5.0, fontweight="bold"); ax.set_title(tit, fontsize=5.4, fontweight="bold", pad=2)
        if ci == 0:
            ax.legend(loc="upper right", fontsize=3.9, frameon=True, facecolor="white")
        ax.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax, lw=0.55)

    # Row 0 Col 4: Gate g(c) across degree bins x SPARSITY levels (shows rich 0.75 -> 1.00 gradient!)
    ax_dg = fig.add_subplot(gs_d[0, 4])
    deg_b = ["0", "1", "2-4", "5-15", ">15"]
    gmat_s = np.array([[st["sparsity"][sk]["ProtGraft"]["gate_by_deg"][db] for db in deg_b] for sk in spar_keys])
    ax_dg.imshow(gmat_s, aspect="auto", cmap="YlOrRd", vmin=0.72, vmax=1.00)
    ax_dg.set_xticks(np.arange(5)); ax_dg.set_xticklabels([f"deg={d}" for d in deg_b], rotation=24, ha="right", fontsize=4.5, fontweight="bold")
    ax_dg.set_yticks(np.arange(5)); ax_dg.set_yticklabels([f"{v}% ed" for v in spar_x], fontsize=4.7, fontweight="bold")
    for r in range(5):
        for c in range(5):
            ax_dg.text(c, r, f"{gmat_s[r, c]:.2f}", ha="center", va="center", fontsize=4.4, fontweight="bold",
                       color="white" if gmat_s[r, c] > 0.94 else "#0F172A")
    ax_dg.set_title("Gate g(c) vs degree & sparsity", fontsize=5.2, fontweight="bold", pad=2)
    style_box(ax_dg, lw=0.55)

    # Row 1 (Sparsity 10-100%): 4 curve panels + Top-32 CKA stability heatmap across all 9 conditions!
    for ci, (mk, tit, ylb, ylm) in enumerate([
        ("ppi26_mrr",      "PPI '26 MRR vs sparsity",   "MRR@500",    (0.05, 0.14)),
        ("gomf_cold",      "Cold 0-ch GO-MF vs sparsity", "Macro AUPRC", (0.12, 0.24)),
        ("clingen_auroc",  "ClinGen HI vs sparsity",     "AUROC",      (0.70, 0.89)),
        ("tm_r2_legacy",   "Legacy Tm R² (symlog)",     "Legacy R²",  (-160.0, 1.0)),
    ]):
        ax = fig.add_subplot(gs_d[1, ci])
        if mk == "tm_r2_legacy":
            ax.set_yscale("symlog", linthresh=0.5)
            ax.axhline(0, color="#0F172A", lw=0.7)
        ax.axhline(st["frozen"][mk], color="#475569", ls="--", lw=0.8)
        for mn, col, sty in m4_specs:
            vs = [st["sparsity"][sk][mn][mk] for sk in spar_keys]
            ax.plot(spar_x, vs, sty, color=col, lw=1.35 if mn=="ProtGraft" else 1.1, ms=3.5)
        ax.set_xticks(spar_x); ax.set_xticklabels([f"{v}%" for v in spar_x], fontsize=4.7, fontweight="bold")
        ax.set_xlabel("Retained KG edges (%)", fontsize=4.9, fontweight="bold")
        ax.set_ylabel(ylb, fontsize=5.0, fontweight="bold"); ax.set_title(tit, fontsize=5.4, fontweight="bold", pad=2)
        ax.grid(True, ls=":", lw=0.35, alpha=0.45); style_box(ax, lw=0.55)

    # Row 1 Col 4: Top-32 CKA invariance heatmap across all 9 perturbation regimes x 4 methods
    ax_cka = fig.add_subplot(gs_d[1, 4])
    reg_list = [("N0/S100", st["noise"]["0pct"]), ("N10%", st["noise"]["10pct"]), ("N25%", st["noise"]["25pct"]),
                ("N50%", st["noise"]["50pct"]), ("N75%", st["noise"]["75pct"]),
                ("S75%", st["sparsity"]["75pct"]), ("S50%", st["sparsity"]["50pct"]),
                ("S25%", st["sparsity"]["25pct"]), ("S10%", st["sparsity"]["10pct"])]
    m_cols = ["ProtGraft", "No_Orth", "Gated_MLP", "RGAT"]
    cmat = np.array([[rd[mn]["cka_top32"] for mn in m_cols] for _, rd in reg_list])
    ax_cka.imshow(cmat, aspect="auto", cmap="RdYlGn", vmin=0.25, vmax=1.00)
    ax_cka.set_xticks(np.arange(4)); ax_cka.set_xticklabels(["PG", "NoO", "GMLP", "RGAT"], fontsize=4.7, fontweight="bold")
    ax_cka.set_yticks(np.arange(len(reg_list))); ax_cka.set_yticklabels([r[0] for r in reg_list], fontsize=4.4, fontweight="bold")
    for r in range(len(reg_list)):
        for c in range(4):
            ax_cka.text(c, r, f"{cmat[r, c]:.3f}", ha="center", va="center", fontsize=4.1, fontweight="bold",
                        color="white" if cmat[r, c] < 0.50 else "#0F172A")
    ax_cka.set_title("Top-32 CKA across all stress", fontsize=5.2, fontweight="bold", pad=2)
    style_box(ax_cka, lw=0.55)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig8_ext_sota_orth3b_noise.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig8_ext_sota_orth3b_noise.png'}", flush=True)


if __name__ == "__main__":
    make_plate8()
