#!/usr/bin/env python3
"""
19_make_hieraptm_p12_p13_figures.py — Exact HieraPTM Page-12 (4-Row Bar + Multi-Radar Array)
and Page-13 (4x8 = 32-Cell Representation Geometry Evolution UMAP Grid) Visual Styles,
computed 100% from real ProtGraft embeddings and independent human/yeast datasets.

Outputs:
  - fig16_hieraptm_generalization_bar_radar.{png,pdf}
  - fig17_hieraptm_4x8_umap_geometry_evolution.{png,pdf}
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

for _ttf in sorted((ROOT / "fonts").glob("Arial*.ttf")):
    fm.fontManager.addfont(str(_ttf))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.65,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.3,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

# Restrained HieraPTM cool steel-blue / navy / slate / rose palette
C_PG = "#224B82"     # Deep royal navy (ProtGraft)
C_ORTH = "#3A8F9B"   # Crisp teal (Delta_Orth)
C_U32 = "#84A9C8"    # Soft ice blue (U32)
C_FRZ = "#B8C4D0"    # Cool pale slate (Frozen)
C_ROSE = "#D62758"   # Vivid crimson/rose (UMAP positive)
C_SKY = "#74ADD1"    # Soft sky blue (UMAP background)
C_DARK = "#1E293B"

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)


def clean_bar(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def draw_radar(ax, labels: List[str], series: List[tuple], rmin: float, rmax: float, title: str):
    """Draw a crisp HieraPTM-style circular spider/radar chart."""
    K = len(labels)
    angles = np.linspace(0, 2 * np.pi, K, endpoint=False).tolist()
    angles_c = angles + [angles[0]]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(rmin, rmax)
    # Concentric rings
    ticks = np.linspace(rmin, rmax, 4)[1:]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:.2f}" for t in ticks], fontsize=5.2, color="#64748B")
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=5.7, color=C_DARK, fontweight="bold")
    ax.tick_params(axis="x", pad=2.5)
    ax.spines["polar"].set_color("#94A3B8")
    ax.spines["polar"].set_linewidth(0.6)
    ax.grid(color="#CBD5E1", linewidth=0.45, linestyle="-")

    for name, vals, col, ls, fill_a in series:
        vc = list(vals) + [vals[0]]
        ax.plot(angles_c, vc, color=col, linewidth=1.35 if ls == "-" else 1.0, linestyle=ls, label=name)
        if fill_a > 0:
            ax.fill(angles_c, vc, color=col, alpha=fill_a)
    ax.set_title(title, fontsize=7.0, fontweight="bold", color=C_DARK, pad=9)


def balanced_sep(xy: np.ndarray, pos_mask: np.ndarray) -> float:
    """Fast balanced centroid separation / silhouette proxy on 2D UMAP coordinates."""
    pos = xy[pos_mask]
    neg = xy[~pos_mask]
    if len(pos) < 5 or len(neg) < 5:
        return 0.0
    c_pos = pos.mean(axis=0)
    c_neg = neg.mean(axis=0)
    d_inter = float(np.linalg.norm(c_pos - c_neg))
    r_pos = float(np.mean(np.linalg.norm(pos - c_pos, axis=1)))
    r_neg = float(np.mean(np.linalg.norm(neg - c_neg, axis=1)))
    return d_inter / max(0.5 * (r_pos + r_neg), 1e-6)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(RES / "bio_double_dissociation_v1.json", "r") as f:
        dd = json.load(f)
    with open(RES / "cross_species_platform_v1.json", "r") as f:
        xsp = json.load(f)
    with open(RES / "clinvar_bioplex_v1.json", "r") as f:
        cb = json.load(f)

    # Load metadata & embeddings for 6-organ per-backbone scores + 4x8 UMAP grid
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr = split_arr == "train"
    is_te = split_arr == "test"
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)
    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    hpa = pd.read_csv(BIO / "proteinatlas.tsv", sep="\t", low_memory=False)
    hpa_g2i: Dict[str, int] = {}
    for _, row in hpa.iterrows():
        idx = None
        for u in str(row.get("Uniprot", "")).split(","):
            u = u.strip()
            if u in acc_to_idx:
                idx = acc_to_idx[u]
                break
        g_raw = str(row.get("Gene", ""))
        if idx is None and g_raw in gene_to_idx:
            idx = gene_to_idx[g_raw]
        if idx is not None and g_raw:
            hpa_g2i[g_raw] = idx

    # GTEx 28 organs
    gtex = pd.read_csv(BIO / "rna_tissue_gtex.tsv", sep="\t")
    tissues = sorted(gtex["Tissue"].unique())
    t_to_c = {t: i for i, t in enumerate(tissues)}
    gtex_mat = np.zeros((N, len(tissues)), dtype=np.float32)
    gtex_seen = np.zeros(N, dtype=bool)
    for g, t, v in zip(gtex["Gene name"].astype(str), gtex["Tissue"], gtex["nTPM"]):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None and pd.notna(v):
            gtex_mat[idx, t_to_c[t]] = float(v)
            gtex_seen[idx] = True
    gtex_log = np.log2(1.0 + gtex_mat)

    # Encode 4 backbones once
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    bbs = ["esm2_150m", "progen2_small", "saprot_650m", "keap"]
    bb_titles = ["ESM-2 150M", "ProGen2-small", "SaProt 650M", "KeAP 420M"]
    reps_all: Dict[str, tuple] = {}
    for bb in bbs:
        h_t = torch.load(ROOT / f"data/embeddings_cache/{bb}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
        z_t, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
        h_np, z_np = h_t.cpu().numpy(), z_t.cpu().numpy()
        reps_all[bb] = (h_np, z_np, z_np - h_np)

    # Compute 6-organ Spearman for all 4 backbones (fast Ridge, ~4s total!)
    six_organs = [("Brain", "brain"), ("Liver", "liver"), ("Heart", "heart muscle"),
                  ("Muscle", "skeletal muscle"), ("Spleen", "spleen"), ("Retina", "retina")]
    organ_scores = {bb: {"Frozen": [], "ProtGraft": []} for bb in bbs}
    for olbl, okw in six_organs:
        cols = [t_to_c[t] for t in tissues if okw in t.lower()] or [0]
        y_org = gtex_log[:, cols].max(axis=1)
        m_o = gtex_seen & (y_org > 0.05)
        tr_m, te_m = is_tr & m_o, is_te & m_o
        for bb in bbs:
            h_np, z_np, _ = reps_all[bb]
            for rname, X in [("Frozen", h_np), ("ProtGraft", z_np)]:
                sc = StandardScaler()
                reg = Ridge(alpha=100.0).fit(sc.fit_transform(X[tr_m]), y_org[tr_m])
                pred = reg.predict(sc.transform(X[te_m]))
                organ_scores[bb][rname].append(float(spearmanr(y_org[te_m], pred).statistic))

    # ==================================================================
    # FIGURE 16: Exact HieraPTM Page-12 Style (4 Rows A/B/C/D: Bar + 4 Radars)
    # ==================================================================
    print("[19_hieraptm] Rendering Page-12 style 4-row Bar + 4-Radar Atlas (fig16)...", flush=True)
    fig = plt.figure(figsize=(13.0, 13.8), dpi=300)
    outer = gridspec.GridSpec(4, 1, figure=fig, hspace=0.38, left=0.055, right=0.955, top=0.948, bottom=0.035)

    # Shared top legend
    from matplotlib.patches import Patch
    leg_elems = [
        Patch(facecolor=C_FRZ, label="Frozen Backbone"),
        Patch(facecolor=C_U32, label="Locked U32 Only"),
        Patch(facecolor=C_ORTH, label=r"Orthogonal $\Delta_{\perp}$ Only"),
        Patch(facecolor=C_PG, label="ProtGraft (Ours)"),
    ]
    fig.legend(handles=leg_elems, loc="upper center", bbox_to_anchor=(0.50, 0.991),
               ncol=4, fontsize=7.8, frameon=False, handlelength=1.4)

    def make_row_grid(row_idx: int, letter: str, row_title: str):
        sub = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[row_idx],
                                               width_ratios=[1.52, 1.0, 1.0, 1.0, 1.0], wspace=0.46)
        ax_bar = fig.add_subplot(sub[0, 0])
        ax_rads = [fig.add_subplot(sub[0, j + 1], polar=True) for j in range(4)]
        # Row label A/B/C/D
        pos = ax_bar.get_position()
        fig.text(0.012, pos.y1 + 0.020, letter, fontsize=11.5, fontweight="bold", color=C_DARK)
        fig.text(0.035, pos.y1 + 0.021, row_title, fontsize=8.4, fontweight="bold", color=C_DARK)
        return ax_bar, ax_rads

    # --- ROW A: 5-Scale Independent Human Generalization ---
    axA_b, axA_r = make_row_grid(0, "A", "Five-Scale Independent Human Benchmarks (11 Zero-Bio-KG-Overlap Datasets, <30% Split)")
    t6 = [("HPA\nSub", "hpa_subcellular", "macro_auprc"), ("OpenCell\nLoc", "opencell_localization", "macro_auprc"),
          ("gnomAD\nLOEUF", "gnomad_loeuf", "spearman"), ("ClinGen\nHI/AR", "clingen_hi_vs_ar", "auroc"),
          ("CORUM\nCplx", "corum_complex_retrieval", "auroc"), ("GTEx\nTau", "gtex_tissue_tau", "spearman")]
    x4 = np.arange(4)
    w = 0.20
    for ri, (rname, col) in enumerate([("Frozen", C_FRZ), ("U32_Only", C_U32), ("Delta_Orth", C_ORTH), ("ProtGraft", C_PG)]):
        means = [float(np.mean([dd["backbones"][bb][rname][tk][mk] for _, tk, mk in t6])) for bb in bbs]
        axA_b.bar(x4 + (ri - 1.5) * w, means, width=w * 0.9, color=col)
    axA_b.set_xticks(x4)
    axA_b.set_xticklabels(["ESM-2", "ProGen2", "SaProt", "KeAP"], fontsize=6.8)
    axA_b.set_ylabel("Macro 6-Scale Score")
    axA_b.set_ylim(0.40, 0.80)
    clean_bar(axA_b)
    axA_b.set_title("Macro performance", fontsize=7.4, fontweight="bold", pad=6)
    for j, (bb, bt) in enumerate(zip(bbs, bb_titles)):
        b = dd["backbones"][bb]
        draw_radar(
            axA_r[j], [x[0] for x in t6],
            [
                ("Frozen", [b["Frozen"][tk][mk] for _, tk, mk in t6], C_FRZ, "--", 0.10),
                ("Δ⊥", [b["Delta_Orth"][tk][mk] for _, tk, mk in t6], C_ORTH, ":", 0.0),
                ("ProtGraft", [b["ProtGraft"][tk][mk] for _, tk, mk in t6], C_PG, "-", 0.18),
            ],
            0.15, 0.92, bt,
        )

    # --- ROW B: Zero-Shot Cross-Platform Transfer (HPA IF -> OpenCell GFP) ---
    axB_b, axB_r = make_row_grid(1, "B", "Zero-Shot Cross-Platform Transfer (HPA Immunofluorescence → OpenCell CRISPR-GFP)")
    xp = xsp["cross_platform_hpa_to_opencell"]["backbones"]
    orgs_full = xsp["cross_platform_hpa_to_opencell"]["shared_organelles"]
    orgs_short = ["Nucl.", "Cyto.", "Ves.", "PM", "ER", "Golgi"]
    for ri, (rname, col) in enumerate([("Frozen", C_FRZ), ("Delta_Orth", C_ORTH), ("ProtGraft", C_PG)]):
        aus = [xp[bb][rname]["macro_auroc"] for bb in bbs]
        axB_b.bar(x4 + (ri - 1.0) * 0.25, aus, width=0.23, color=col)
    axB_b.set_xticks(x4)
    axB_b.set_xticklabels(["ESM-2", "ProGen2", "SaProt", "KeAP"], fontsize=6.8)
    axB_b.set_ylabel("Zero-Shot Macro AUROC")
    axB_b.set_ylim(0.55, 0.85)
    clean_bar(axB_b)
    axB_b.set_title("Macro performance", fontsize=7.4, fontweight="bold", pad=6)
    for j, (bb, bt) in enumerate(zip(bbs, bb_titles)):
        draw_radar(
            axB_r[j], orgs_short,
            [
                ("Frozen", [xp[bb]["Frozen"]["per_organelle"][o]["auroc"] for o in orgs_full], C_FRZ, "--", 0.10),
                ("Δ⊥", [xp[bb]["Delta_Orth"]["per_organelle"][o]["auroc"] for o in orgs_full], C_ORTH, ":", 0.0),
                ("ProtGraft", [xp[bb]["ProtGraft"]["per_organelle"][o]["auroc"] for o in orgs_full], C_PG, "-", 0.18),
            ],
            0.55, 0.90, bt,
        )

    # --- ROW C: Multi-Platform & Cross-Assay Interactome Generalization ---
    axC_b, axC_r = make_row_grid(2, "C", "Multi-Platform Interactome Generalization (BioPlex 293T/HCT116, HuRI, OpenCell IP-MS, CORUM)")
    def bp_mean(bb_k: str, m_k: str, ds_k: str) -> float:
        return float(np.mean([x["external_ppi"][ds_k]["mrr"] for x in cb["backbones"][bb_k][m_k]]))
    i_lbls = ["BioPlex\n293T", "BioPlex\nHCT116", "HuRI\nY2H", "OpenCell\nIP-MS", "CORUM\n/10"]
    m_frz_i, m_pg_i = [], []
    per_bb_i = {}
    for bb in bbs:
        vf = [
            bp_mean(bb, "B0_Frozen", "bioplex_293t_novel"),
            bp_mean(bb, "B0_Frozen", "bioplex_hct116_novel"),
            bp_mean(bb, "B0_Frozen", "huri_novel"),
            dd["backbones"][bb]["Frozen"]["opencell_novel_ppi"]["mrr500"],
            dd["backbones"][bb]["Frozen"]["corum_complex_retrieval"]["auroc"] / 10.0,
        ]
        vp = [
            bp_mean(bb, "M5_GraphResidualV2", "bioplex_293t_novel"),
            bp_mean(bb, "M5_GraphResidualV2", "bioplex_hct116_novel"),
            bp_mean(bb, "M5_GraphResidualV2", "huri_novel"),
            dd["backbones"][bb]["ProtGraft"]["opencell_novel_ppi"]["mrr500"],
            dd["backbones"][bb]["ProtGraft"]["corum_complex_retrieval"]["auroc"] / 10.0,
        ]
        per_bb_i[bb] = (vf, vp)
        m_frz_i.append(float(np.mean(vf)))
        m_pg_i.append(float(np.mean(vp)))
    axC_b.bar(x4 - 0.16, m_frz_i, width=0.30, color=C_FRZ)
    axC_b.bar(x4 + 0.16, m_pg_i, width=0.30, color=C_PG)
    axC_b.set_xticks(x4)
    axC_b.set_xticklabels(["ESM-2", "ProGen2", "SaProt", "KeAP"], fontsize=6.8)
    axC_b.set_ylabel("Macro Interactome Score")
    axC_b.set_ylim(0.03, 0.088)
    clean_bar(axC_b)
    axC_b.set_title("Macro performance", fontsize=7.4, fontweight="bold", pad=6)
    for j, (bb, bt) in enumerate(zip(bbs, bb_titles)):
        vf, vp = per_bb_i[bb]
        draw_radar(
            axC_r[j], i_lbls,
            [("Frozen", vf, C_FRZ, "--", 0.10), ("ProtGraft", vp, C_PG, "-", 0.20)],
            0.02, 0.098, bt,
        )

    # --- ROW D: Six-Organ Human Tissue Expression Decoding ---
    axD_b, axD_r = make_row_grid(3, "D", "Six-Organ Human Tissue Expression Decoding (<30% Homology Split)")
    m_org_f = [float(np.mean(organ_scores[bb]["Frozen"])) for bb in bbs]
    m_org_p = [float(np.mean(organ_scores[bb]["ProtGraft"])) for bb in bbs]
    axD_b.bar(x4 - 0.16, m_org_f, width=0.30, color=C_FRZ)
    axD_b.bar(x4 + 0.16, m_org_p, width=0.30, color=C_PG)
    axD_b.set_xticks(x4)
    axD_b.set_xticklabels(["ESM-2", "ProGen2", "SaProt", "KeAP"], fontsize=6.8)
    axD_b.set_ylabel("6-Organ Macro Spearman ρ")
    axD_b.set_ylim(0.35, 0.64)
    clean_bar(axD_b)
    axD_b.set_title("Macro performance", fontsize=7.4, fontweight="bold", pad=6)
    o_lbls = [o[0] for o in six_organs]
    for j, (bb, bt) in enumerate(zip(bbs, bb_titles)):
        draw_radar(
            axD_r[j], o_lbls,
            [("Frozen", organ_scores[bb]["Frozen"], C_FRZ, "--", 0.10),
             ("ProtGraft", organ_scores[bb]["ProtGraft"], C_PG, "-", 0.20)],
            0.35, 0.64, bt,
        )

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig16_hieraptm_generalization_bar_radar.{ext}", dpi=300)
    plt.close(fig)
    print(f"[19_hieraptm] Saved fig16_hieraptm_generalization_bar_radar.{{png,pdf}} ({time.time()-t0:.1f}s)", flush=True)

    # ==================================================================
    # FIGURE 17: Exact HieraPTM Page-13 Style (4 Rows x 8 Columns = 32-Cell UMAP Grid!)
    # ==================================================================
    print("[19_hieraptm] Computing 4-stage UMAP embeddings for 4x8 = 32-cell Geometry Evolution Atlas (fig17)...", flush=True)
    # Build 8 independent biological system masks (ZERO Bio-KG target overlap!)
    sub_df = pd.read_csv(BIO / "subcellular_location.tsv", sep="\t")
    loc_sets: Dict[int, set] = {}
    for g, ml, al in zip(sub_df["Gene name"].astype(str), sub_df["Main location"].fillna(""), sub_df["Additional location"].fillna("")):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None:
            loc_sets[idx] = {x.strip() for x in (str(ml) + ";" + str(al)).split(";") if x.strip()}

    med_all = np.median(gtex_mat, axis=1) + 0.5
    def organ_mask(kws: List[str]) -> np.ndarray:
        cols = [t_to_c[t] for t in tissues if any(k in t.lower() for k in kws)]
        expr = gtex_mat[:, cols].max(axis=1)
        return (expr >= 20.0) & (expr / med_all >= 4.0)

    cg_hi = np.zeros(N, dtype=bool)
    with open(BIO / "clingen_dosage.tsv", "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5 and parts[4].strip() == "3":
                idx = hpa_g2i.get(parts[0].strip(), gene_to_idx.get(parts[0].strip()))
                if idx is not None:
                    cg_hi[idx] = True

    systems = [
        ("Mitochondria\n(HPA IF)", np.array(["Mitochondria" in loc_sets.get(i, set()) for i in range(N)])),
        ("Nucleoplasm\n(HPA IF)", np.array(["Nucleoplasm" in loc_sets.get(i, set()) for i in range(N)])),
        ("Plasma Memb.\n(HPA IF)", np.array(["Plasma membrane" in loc_sets.get(i, set()) for i in range(N)])),
        ("Brain / CNS\n(GTEx)", organ_mask(["brain", "cerebral", "cerebellum", "hippocampus"])),
        ("Liver / Metab.\n(GTEx)", organ_mask(["liver"])),
        ("Heart / Musc.\n(GTEx)", organ_mask(["heart", "skeletal muscle"])),
        ("Immune / Blood\n(GTEx)", organ_mask(["spleen", "bone marrow", "lymphoid", "blood"])),
        ("ClinGen HI\n(Dosage AD)", cg_hi),
    ]

    # Stratified subsample of 3,600 proteins (including positives from all 8 systems) for ultra-clean UMAP!
    rng = np.random.default_rng(42)
    any_pos = np.zeros(N, dtype=bool)
    for _, m in systems:
        any_pos |= m
    pos_pool = np.where(any_pos)[0]
    bg_pool = np.where(~any_pos)[0]
    sub_idx = np.sort(np.concatenate([
        rng.choice(pos_pool, min(2200, len(pos_pool)), replace=False),
        rng.choice(bg_pool, min(1400, len(bg_pool)), replace=False),
    ]))

    # 4 Representation Stages!
    stages = [
        ("Stage 1:\nFrozen 1D\nESM-2 150M", reps_all["esm2_150m"][0][sub_idx]),
        ("Stage 2:\nFrozen 3D\nSaProt 650M", reps_all["saprot_650m"][0][sub_idx]),
        ("Stage 3:\nOrthogonal\n" + r"$\Delta_{\perp}$" + " Subspace", reps_all["esm2_150m"][2][sub_idx]),
        ("Stage 4:\nProtGraft\nUnified", reps_all["esm2_150m"][1][sub_idx]),
    ]

    try:
        import umap
        has_umap = True
    except ImportError:
        has_umap = False
        from sklearn.manifold import TSNE

    cache_umap = ROOT / "cache" / "hieraptm_umap4_v1.npz"
    cache_umap.parent.mkdir(parents=True, exist_ok=True)
    if cache_umap.exists():
        z_u = np.load(cache_umap)
        coords_4 = [z_u[f"s{i}"] for i in range(4)]
        print(f"[19_hieraptm] Loaded cached 4-stage UMAP coords ({time.time()-t0:.1f}s)", flush=True)
    else:
        coords_4 = []
        for sname, X_s in stages:
            Xp = PCA(n_components=min(40, X_s.shape[1]), random_state=42).fit_transform(StandardScaler().fit_transform(X_s))
            if has_umap:
                xy = umap.UMAP(n_neighbors=25, min_dist=0.25, metric="cosine", random_state=42).fit_transform(Xp)
            else:
                xy = TSNE(n_components=2, perplexity=35, metric="cosine", init="pca", random_state=42).fit_transform(Xp)
            coords_4.append(xy)
        np.savez(cache_umap, **{f"s{i}": c for i, c in enumerate(coords_4)})
        print(f"[19_hieraptm] Computed & cached 4-stage 2D manifolds ({'UMAP' if has_umap else 't-SNE'}) in {time.time()-t0:.1f}s", flush=True)

    fig = plt.figure(figsize=(15.2, 8.9), dpi=300)
    gs = gridspec.GridSpec(4, 8, figure=fig, wspace=0.14, hspace=0.28,
                           left=0.074, right=0.992, top=0.862, bottom=0.045)
    fig.suptitle(
        "Orthogonal Context Grafting Reshapes Proteome Representation Geometry Across Eight Independent Biological Systems",
        fontsize=11.5, fontweight="bold", color=C_DARK, y=0.978,
    )

    for r_i, ((sname, _), xy) in enumerate(zip(stages, coords_4)):
        xlo, xhi = np.percentile(xy[:, 0], [1.5, 98.5])
        ylo, yhi = np.percentile(xy[:, 1], [1.5, 98.5])
        pad_x = 0.08 * (xhi - xlo)
        pad_y = 0.08 * (yhi - ylo)
        for c_i, (cname, full_m) in enumerate(systems):
            ax = fig.add_subplot(gs[r_i, c_i])
            pm = full_m[sub_idx]
            # Soft sky-blue background, vivid crimson/rose foreground (exact HieraPTM Page 13!)
            ax.scatter(xy[~pm, 0], xy[~pm, 1], c=C_SKY, s=2.2, alpha=0.18, edgecolors="none", rasterized=True)
            ax.scatter(xy[pm, 0], xy[pm, 1], c=C_ROSE, s=4.8, alpha=0.72, edgecolors="none", rasterized=True)
            ax.set_xlim(xlo - pad_x, xhi + pad_x)
            ax.set_ylim(ylo - pad_y, yhi + pad_y)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#94A3B8")
                sp.set_linewidth(0.55)
            sep = balanced_sep(xy, pm)
            ax.set_xlabel(f"Sep = {sep:.2f} (n={int(pm.sum())})", fontsize=5.8, color="#334155", labelpad=2.5)
            if r_i == 0:
                ax.set_title(cname, fontsize=7.2, fontweight="bold", color=C_DARK, pad=5)
            if c_i == 0:
                ax.set_ylabel(sname, fontsize=6.8, fontweight="bold", color=C_DARK, rotation=0,
                              labelpad=36, va="center", ha="center")

    # Compact legend at top-right
    from matplotlib.lines import Line2D
    leg_u = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SKY, markersize=5.5, alpha=0.7, label="Background proteome"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ROSE, markersize=5.5, label="Positive biological system"),
    ]
    fig.legend(handles=leg_u, loc="upper center", bbox_to_anchor=(0.53, 0.942), ncol=2, fontsize=7.8, frameon=False)

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig17_hieraptm_4x8_umap_geometry_evolution.{ext}", dpi=300)
    plt.close(fig)
    print(f"[19_hieraptm] DONE ALL in {time.time()-t0:.1f}s -> fig16 & fig17 saved!", flush=True)


if __name__ == "__main__":
    main()
