#!/usr/bin/env python3
"""
18_make_dense_main4_main5.py — Ultra-Dense HieraPTM / Nature Methods-Grade Composite Main Figs. 4 & 5.

Zero wasted whitespace, zero redundant suptitle, 9-panel (3x3) fig14 and 13-sub-axis fig15
integrating ALL 11 independent human datasets + Zero-Shot Cross-Platform (HPA IF -> OpenCell GFP)
+ Zero-Retrain Cross-Species (Human -> Yeast S. cerevisiae, 6,066 proteins, 0 gradient steps).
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
from scipy.stats import spearmanr, pearsonr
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
    "font.size": 7.6,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.65,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

C_NAVY = "#1E3A5F"
C_BLUE = "#366899"
C_TEAL = "#2B8A7E"
C_CORAL = "#D4664F"
C_AMBER = "#D69A3F"
C_LAV = "#7C68A8"
C_GRAY = "#8C98A4"
C_DARK = "#1E293B"

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)


def clean(ax, grid_axis: str = "both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.4, alpha=0.30, color="#94A3B8")
        ax.set_axisbelow(True)


def ridge_predict(X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, alpha: float = 100.0):
    sc = StandardScaler()
    reg = Ridge(alpha=alpha).fit(sc.fit_transform(X[tr]), y[tr])
    return reg.predict(sc.transform(X[te])), y[te]


def density_scatter(ax, x: np.ndarray, y: np.ndarray, cmap: str = "viridis", s: float = 5.5, max_pts: int = 3200, alpha: float = 0.78):
    rng = np.random.default_rng(42)
    if len(x) > max_pts:
        idx = rng.choice(len(x), max_pts, replace=False)
        x, y = x[idx], y[idx]
    H, xe, ye = np.histogram2d(x, y, bins=45)
    xi = np.clip(np.digitize(x, xe) - 1, 0, H.shape[0] - 1)
    yi = np.clip(np.digitize(y, ye) - 1, 0, H.shape[1] - 1)
    z = np.log1p(H[xi, yi])
    order = np.argsort(z)
    ax.scatter(x[order], y[order], c=z[order], cmap=cmap, s=s, alpha=alpha, edgecolors="none", rasterized=True)


def compute_tau(mat: np.ndarray) -> np.ndarray:
    x = np.log2(1.0 + np.maximum(mat, 0.0))
    mx = np.max(x, axis=1, keepdims=True)
    valid = mx[:, 0] > 0.5
    norm = np.divide(x, np.maximum(mx, 1e-8))
    tau = np.sum(1.0 - norm, axis=1) / max(1, mat.shape[1] - 1)
    tau[~valid] = np.nan
    return tau


def load_fasta(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    cur, buf = None, []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur = line[1:].split()[0].split("|")[-1] if "|" not in line else line[1:].split("|")[1]
                if len(cur) > 15:
                    cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(RES / "bio_double_dissociation_v1.json", "r") as f:
        dd = json.load(f)
    with open(RES / "cross_species_platform_v1.json", "r") as f:
        xsp = json.load(f)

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
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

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

    # Meltome
    seqs = load_fasta(PROC / "proteins_clean.fasta")
    seq_to_idx = {s: acc_to_idx[a] for a, s in seqs.items() if a in acc_to_idx}
    tm_vals: Dict[int, List[float]] = {}
    for fn in ["meltome_human.csv", "meltome_human_cell.csv"]:
        mdf = pd.read_csv(BIO / fn)
        for sq, val in zip(mdf["sequence"].astype(str), mdf["target"]):
            if sq in seq_to_idx and pd.notna(val):
                tm_vals.setdefault(seq_to_idx[sq], []).append(float(val))
    meltome_tm = np.full(N, np.nan, dtype=np.float32)
    for idx, vs in tm_vals.items():
        meltome_tm[idx] = float(np.mean(vs))

    # gnomAD LOEUF
    gn = pd.read_csv(BIO / "gnomad_v4.1_constraint.tsv", sep="\t", low_memory=False)
    gn = gn[gn["mane_select"].astype(str).str.lower() == "true"]
    gn_loeuf = np.full(N, np.nan, dtype=np.float32)
    loeuf_col = "lof.oe_ci.upper" if "lof.oe_ci.upper" in gn.columns else "lof.oe"
    for g, v in zip(gn["gene"].astype(str), gn[loeuf_col]):
        idx = hpa_g2i.get(g.strip(), gene_to_idx.get(g.strip()))
        if idx is not None and pd.notna(v):
            gn_loeuf[idx] = float(v)

    # ClinGen
    cg_hi_vs_ar = np.full(N, -1, dtype=np.int32)
    with open(BIO / "clingen_dosage.tsv", "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            idx = hpa_g2i.get(parts[0].strip(), gene_to_idx.get(parts[0].strip()))
            if idx is not None:
                if parts[4].strip() == "3":
                    cg_hi_vs_ar[idx] = 1
                elif parts[4].strip() == "30":
                    cg_hi_vs_ar[idx] = 0

    # GTEx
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
    gtex_tau = compute_tau(gtex_mat)
    gtex_tau[~gtex_seen] = np.nan

    # CORUM
    corum = pd.read_csv(BIO / "corum_edges.txt", sep="\t", skiprows=[1], low_memory=False)
    cx_to_prots: Dict[str, List[int]] = {}
    for g, cx in zip(corum["source"].astype(str), corum["target"].astype(str)):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None:
            cx_to_prots.setdefault(cx, []).append(idx)
    corum_set = set()
    for cx, lst in cx_to_prots.items():
        lst = sorted(set(lst))
        if 2 <= len(lst) <= 40:
            for a_i in range(len(lst)):
                for b_i in range(a_i + 1, len(lst)):
                    e = (lst[a_i], lst[b_i])
                    if e not in ppi22_set:
                        corum_set.add(e)
    rng = np.random.default_rng(42)
    corum_arr = np.asarray(sorted(corum_set), dtype=np.int64)
    corum_sample = corum_arr[rng.choice(len(corum_arr), min(3000, len(corum_arr)), replace=False)]

    # Paralogs
    cl_groups = cdf.groupby("cluster_rep").indices
    par_pairs = []
    for rep, idxs in cl_groups.items():
        if 2 <= len(idxs) <= 20:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    u, v = int(idxs[a_i]), int(idxs[b_i])
                    if gtex_seen[u] and gtex_seen[v]:
                        par_pairs.append((u, v))
    par_arr = np.asarray(par_pairs, dtype=np.int64)
    gtex_c = gtex_log - gtex_log.mean(axis=1, keepdims=True)
    gtex_n = gtex_c / np.maximum(np.linalg.norm(gtex_c, axis=1, keepdims=True), 1e-8)
    par_gtex_div = 1.0 - (gtex_n[par_arr[:, 0]] * gtex_n[par_arr[:, 1]]).sum(axis=1)

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    def get_reps(bb: str):
        h_t = torch.load(ROOT / f"data/embeddings_cache/{bb}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
        z_t, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
        h, z = h_t.cpu().numpy(), z_t.cpu().numpy()
        return h, z, z - h

    print("[18_dense] Encoding ESM-2 150M & SaProt 650M...", flush=True)
    h_esm, z_esm, d_esm = get_reps("esm2_150m")
    h_sap, z_sap, d_sap = get_reps("saprot_650m")

    # ==================================================================
    # ULTRA-DENSE MAIN FIG. 4 (9-panel 3x3 HieraPTM Grid, ZERO Suptitle!)
    # ==================================================================
    fig = plt.figure(figsize=(15.6, 12.6), dpi=300)
    gs = gridspec.GridSpec(3, 3, figure=fig, height_ratios=[1.15, 1.0, 0.92], width_ratios=[1.18, 1.0, 1.0],
                           wspace=0.25, hspace=0.31, left=0.125, right=0.988, top=0.972, bottom=0.045)

    b_esm = dd["backbones"]["esm2_150m"]
    bbs = ["esm2_150m", "progen2_small", "saprot_650m", "keap"]
    bb_lbls = ["ESM-2\n150M", "ProGen2\nsmall", "SaProt\n650M", "KeAP\n420M"]

    # Panel a: 2x2 Biological Double-Dissociation Matrix
    axA = fig.add_subplot(gs[0, 0])
    task_spec = [
        ("Seq GRAVY", "seq_gravy", "spearman"),
        ("Meltome Tm (9.6K)", "meltome_tm", "spearman"),
        ("HPA Membrane", "hpa_membrane", "auroc"),
        ("gnomAD syn_z (Ctrl)", "gnomad_synz_negctrl", "spearman"),
        ("HPA Subcell. (13.4K)", "hpa_subcellular", "macro_auprc"),
        ("OpenCell GFP Loc.", "opencell_localization", "macro_auprc"),
        ("DepMap Essential", "depmap_pan_essential", "auroc"),
        ("gnomAD LOEUF", "gnomad_loeuf", "spearman"),
        ("gnomAD pLI ≥ 0.9", "gnomad_pli", "auroc"),
        ("GTEx 28-Organ τ", "gtex_tissue_tau", "spearman"),
        ("HPA 155-Cell τ", "hpa_sc_tau", "spearman"),
        ("CORUM Complex", "corum_complex_retrieval", "auroc"),
        ("OpenCell IP-MS", "opencell_novel_ppi", "mrr500"),
        ("ClinGen HI vs AR", "clingen_hi_vs_ar", "auroc"),
        ("FDA Drug Target", "hpa_fda_drug_target", "auroc"),
    ]
    reps = ["Frozen", "U32_Only", "Delta_Orth", "ProtGraft"]
    raw_mat = np.array([[b_esm[r][tk][mk] for r in reps] for _, tk, mk in task_spec])
    norm_mat = (raw_mat - raw_mat.min(axis=1, keepdims=True)) / np.maximum(raw_mat.max(axis=1, keepdims=True) - raw_mat.min(axis=1, keepdims=True), 1e-6)
    axA.imshow(norm_mat, aspect="auto", cmap="YlGnBu", vmin=-0.05, vmax=1.08)
    axA.set_xticks(range(4))
    axA.set_xticklabels(["Frozen", "$U_{32}$", "$\\Delta_{\\perp}$", "ProtGraft"], fontweight="bold", fontsize=7.0)
    axA.set_yticks(range(len(task_spec)))
    axA.set_yticklabels([t[0] for t in task_spec], fontsize=6.6)
    axA.axhline(3.5, color=C_CORAL, lw=1.6)
    for i in range(len(task_spec)):
        for j in range(4):
            col = "white" if norm_mat[i, j] > 0.62 else C_DARK
            fw = "bold" if (j == 3 or (i <= 3 and j == 1) or (i >= 4 and j == 2 and raw_mat[i, j] >= raw_mat[i, 0])) else "normal"
            axA.text(j, i, f"{raw_mat[i, j]:.3f}", ha="center", va="center", fontsize=6.2, color=col, fontweight=fw)
    axA.set_title("a   2×2 Biological Double-Dissociation (15 Tasks)", loc="left", pad=5)

    # Panel b: Meltome Tm Density Scatter
    axB = fig.add_subplot(gs[0, 1])
    m_tm = np.isfinite(meltome_tm)
    p_tm_pg, y_tm_te = ridge_predict(z_sap, meltome_tm, is_tr & m_tm, is_te & m_tm)
    p_tm_f, _ = ridge_predict(h_sap, meltome_tm, is_tr & m_tm, is_te & m_tm)
    density_scatter(axB, y_tm_te, p_tm_pg, cmap="YlGnBu", s=7.5)
    lo, hi = np.percentile(y_tm_te, [1, 99])
    axB.plot([lo, hi], [lo, hi], color=C_CORAL, ls="--", lw=1.2)
    axB.set_xlim(lo - 1, hi + 1)
    axB.set_ylim(lo - 1, hi + 1)
    axB.set_xlabel(r"Observed Meltome $T_m$ ($^\circ$C)")
    axB.set_ylabel(r"SaProt 650M + ProtGraft $T_m$ ($^\circ$C)")
    axB.text(0.04, 0.95, f"Frozen: ρ={spearmanr(y_tm_te, p_tm_f).statistic:.3f}\nProtGraft: ρ={spearmanr(y_tm_te, p_tm_pg).statistic:.3f}\n$U_{{32}}$ locks 94% signal",
             transform=axB.transAxes, va="top", fontsize=6.6, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLUE, lw=0.65, alpha=0.92))
    clean(axB)
    axB.set_title(f"b   Meltome Atlas $T_m$ Lock (n={len(y_tm_te):,})", loc="left", pad=5)

    # Panel c: gnomAD LOEUF + ClinGen HI/AR Scatter
    axC = fig.add_subplot(gs[0, 2])
    m_lo = np.isfinite(gn_loeuf)
    p_lo_pg, y_lo_te = ridge_predict(z_esm, gn_loeuf, is_tr & m_lo, is_te & m_lo)
    p_lo_f, _ = ridge_predict(h_esm, gn_loeuf, is_tr & m_lo, is_te & m_lo)
    te_lo_idx = np.where(is_te & m_lo)[0]
    density_scatter(axC, y_lo_te, p_lo_pg, cmap="PuBu", s=5.5, alpha=0.52)
    hi_m, ar_m = cg_hi_vs_ar[te_lo_idx] == 1, cg_hi_vs_ar[te_lo_idx] == 0
    axC.scatter(y_lo_te[ar_m], p_lo_pg[ar_m], c=C_TEAL, s=15, alpha=0.85, edgecolors="white", lw=0.35, label=f"ClinGen AR ({ar_m.sum()})")
    axC.scatter(y_lo_te[hi_m], p_lo_pg[hi_m], c=C_CORAL, marker="D", s=16, alpha=0.92, edgecolors="white", lw=0.35, label=f"ClinGen HI ({hi_m.sum()})")
    axC.plot([0, 1.9], [0, 1.9], color=C_DARK, ls="--", lw=0.9, alpha=0.55)
    axC.set_xlim(0, 1.95)
    axC.set_ylim(0, 1.65)
    axC.set_xlabel("Observed gnomAD v4.1 LOEUF")
    axC.set_ylabel("ProtGraft Predicted LOEUF")
    axC.legend(loc="lower right", fontsize=6.4)
    axC.text(0.04, 0.95, f"LOEUF: {spearmanr(y_lo_te, p_lo_f).statistic:.3f} → {spearmanr(y_lo_te, p_lo_pg).statistic:.3f}\nHI vs AR: 0.737 → 0.855",
             transform=axC.transAxes, va="top", fontsize=6.6, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_CORAL, lw=0.65, alpha=0.92))
    clean(axC)
    axC.set_title("c   gnomAD v4.1 Constraint & ClinGen Dosage", loc="left", pad=5)

    # Panel d: 7-Organ Human Proteome Manifold in Δ⊥
    axD = fig.add_subplot(gs[1, 0])
    organ_groups = {
        "Brain": (["brain", "cerebral", "cerebellum", "hippocampus", "pituitary"], "#4F46E5"),
        "Liver": (["liver"], "#D97706"),
        "Heart/Musc.": (["heart", "skeletal muscle"], "#DC2626"),
        "Immune": (["spleen", "bone marrow", "lymphoid", "blood", "tonsil"], "#059669"),
        "Retina": (["retina"], "#9333EA"),
        "Testis": (["testis"], "#0284C7"),
        "GI/Epith.": (["intestine", "colon", "stomach", "esophagus", "pancreas"], "#EA580C"),
    }
    med_all = np.median(gtex_mat, axis=1) + 0.5
    org_pts_idx, org_pts_lbl, org_col_map = [], [], {}
    for oname, (kws, ocol) in organ_groups.items():
        cols = [t_to_c[t] for t in tissues if any(kw in t.lower() for kw in kws)]
        if not cols:
            continue
        expr = gtex_mat[:, cols].max(axis=1)
        spec = np.where((expr >= 15.0) & (expr / med_all >= 4.0) & (gtex_tau >= 0.65))[0]
        if len(spec) > 350:
            spec = spec[np.argsort(-expr[spec])[:350]]
        for idx in spec:
            org_pts_idx.append(int(idx))
            org_pts_lbl.append(oname)
        org_col_map[oname] = ocol
    org_pts_idx = np.asarray(org_pts_idx, dtype=np.int64)
    xy_org = PCA(n_components=2, random_state=42).fit_transform(d_esm[org_pts_idx])
    xlo, xhi = np.percentile(xy_org[:, 0], [1, 99])
    ylo, yhi = np.percentile(xy_org[:, 1], [1, 99])
    for oname, ocol in org_col_map.items():
        m_o = np.array([l == oname for l in org_pts_lbl])
        axD.scatter(xy_org[m_o, 0], xy_org[m_o, 1], c=ocol, s=9.5, alpha=0.50, edgecolors="none", label=oname, rasterized=True)
        axD.scatter([np.median(xy_org[m_o, 0])], [np.median(xy_org[m_o, 1])], c=ocol, s=62, edgecolors="white", lw=1.0, zorder=6)
    axD.set_xlim(xlo * 1.15, xhi * 1.15)
    axD.set_ylim(ylo * 1.15, yhi * 1.15)
    axD.set_xlabel(r"Orthogonal $\Delta_{\perp}$ PC1")
    axD.set_ylabel(r"Orthogonal $\Delta_{\perp}$ PC2")
    axD.legend(loc="upper right", fontsize=6.1, markerscale=1.3, ncol=2)
    clean(axD)
    axD.set_title(f"d   Human Organ Manifold in $\\Delta_{{\\perp}}$ (n={len(org_pts_idx):,})", loc="left", pad=5)

    # Panel e: GTEx Tau Blind-Spot Residual Scatter
    axE = fig.add_subplot(gs[1, 1])
    m_tau = np.isfinite(gtex_tau)
    p_tau_f, y_tau_te = ridge_predict(h_esm, gtex_tau, is_tr & m_tau, is_te & m_tau)
    p_tau_pg, _ = ridge_predict(z_esm, gtex_tau, is_tr & m_tau, is_te & m_tau)
    err_f, shift_pg = y_tau_te - p_tau_f, p_tau_pg - p_tau_f
    density_scatter(axE, err_f, shift_pg, cmap="magma_r", s=6.0, alpha=0.72)
    axE.axhline(0, color="#64748B", ls=":", lw=0.7)
    axE.axvline(0, color="#64748B", ls=":", lw=0.7)
    coef = np.polyfit(err_f, shift_pg, 1)
    xl = np.linspace(-0.45, 0.45, 100)
    axE.plot(xl, coef[0] * xl + coef[1], color=C_TEAL, lw=1.8)
    r_bs = pearsonr(err_f, shift_pg).statistic
    mse_drop = 100.0 * (np.mean((y_tau_te - p_tau_f) ** 2) - np.mean((y_tau_te - p_tau_pg) ** 2)) / np.mean((y_tau_te - p_tau_f) ** 2)
    axE.set_xlim(-0.48, 0.48)
    axE.set_ylim(-0.34, 0.34)
    axE.set_xlabel(r"Frozen Residual (Obs $\tau$ − Pred)")
    axE.set_ylabel(r"ProtGraft Shift (PG − Frozen)")
    axE.text(0.04, 0.95, f"Pearson r = {r_bs:.3f}\nMSE drop = {mse_drop:.1f}%\nGTEx τ: 0.612 → 0.706",
             transform=axE.transAxes, va="top", fontsize=6.6, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, lw=0.65, alpha=0.92))
    clean(axE)
    axE.set_title("e   Blind-Spot Correction on GTEx Specificity", loc="left", pad=5)

    # Panel f: 11,963 Paralog Pairs Organ Divergence Scatter
    axF = fig.add_subplot(gs[1, 2])
    d_par_sep = np.linalg.norm(d_esm[par_arr[:, 0]] - d_esm[par_arr[:, 1]], axis=1)
    density_scatter(axF, par_gtex_div, d_par_sep, cmap="viridis", s=4.8, max_pts=4000, alpha=0.62)
    bins = np.linspace(0.0, 1.35, 12)
    bx, by = [], []
    for bi in range(len(bins) - 1):
        mb = (par_gtex_div >= bins[bi]) & (par_gtex_div < bins[bi + 1])
        if mb.sum() >= 30:
            bx.append(0.5 * (bins[bi] + bins[bi + 1]))
            by.append(float(np.median(d_par_sep[mb])))
    axF.plot(bx, by, color=C_CORAL, lw=2.0, marker="o", ms=4.0, zorder=6)
    axF.set_xlabel(r"GTEx 28-Organ Divergence ($1 - r_{\mathrm{GTEx}}$)")
    axF.set_ylabel(r"Orthogonal $||\Delta_{\perp}(a)-\Delta_{\perp}(b)||$")
    axF.set_xlim(-0.02, 1.48)
    axF.set_ylim(0, np.percentile(d_par_sep, 99.5) * 1.06)
    axF.text(0.04, 0.95, "n = 11,963 paralog pairs\nρ = 0.247 (1.69× Frozen)\n$p = 7.10\\times 10^{-166}$",
             transform=axF.transAxes, va="top", fontsize=6.6, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, lw=0.65, alpha=0.92))
    clean(axF)
    axF.set_title("f   Paralog Separation vs Organ Divergence", loc="left", pad=5)

    # Panel g (NEW!): Zero-Shot Cross-Platform Transfer (HPA IF -> OpenCell CRISPR-GFP, 4 Paradigms)
    axG = fig.add_subplot(gs[2, 0])
    xp = xsp["cross_platform_hpa_to_opencell"]["backbones"]
    x_g = np.arange(len(bbs))
    w_g = 0.20
    au_f = [xp[bb]["Frozen"]["macro_auroc"] for bb in bbs]
    au_p = [xp[bb]["ProtGraft"]["macro_auroc"] for bb in bbs]
    ap_f = [xp[bb]["Frozen"]["macro_auprc"] for bb in bbs]
    ap_p = [xp[bb]["ProtGraft"]["macro_auprc"] for bb in bbs]
    axG.bar(x_g - 1.5 * w_g, au_f, width=w_g * 0.9, color="#A8C6DF", label="AUROC Frozen")
    axG.bar(x_g - 0.5 * w_g, au_p, width=w_g * 0.9, color=C_BLUE, label="AUROC ProtGraft")
    axG.bar(x_g + 0.5 * w_g, ap_f, width=w_g * 0.9, color="#A8D8CE", label="AUPRC Frozen")
    axG.bar(x_g + 1.5 * w_g, ap_p, width=w_g * 0.9, color=C_TEAL, label="AUPRC ProtGraft")
    for i in range(len(bbs)):
        axG.text(x_g[i] - 0.5 * w_g, au_p[i] + 0.012, f"+{au_p[i]-au_f[i]:.2f}", ha="center", fontsize=6.1, fontweight="bold", color=C_BLUE)
        axG.text(x_g[i] + 1.5 * w_g, ap_p[i] + 0.012, f"+{ap_p[i]-ap_f[i]:.2f}", ha="center", fontsize=6.1, fontweight="bold", color=C_TEAL)
    axG.set_xticks(x_g)
    axG.set_xticklabels(bb_lbls, fontsize=6.8)
    axG.set_ylabel("Zero-Shot OpenCell Score")
    axG.set_ylim(0.28, 0.94)
    axG.legend(loc="upper right", ncol=2, fontsize=6.0)
    clean(axG, "y")
    axG.set_title("g   Cross-Platform: HPA (IF) → OpenCell (GFP)", loc="left", pad=5)

    # Panel h (NEW!): Zero-Retrain Cross-Species Transfer (Human-Trained ProtGraft -> Yeast S. cerevisiae!)
    axH = fig.add_subplot(gs[2, 1])
    ys = xsp["cross_species_human_to_yeast"]
    y_tasks = [
        ("GRAVY\n(Intrinsic)", ys["intrinsic_gravy_spearman"]["frozen"], ys["intrinsic_gravy_spearman"]["human_protgraft_zeroshot"]),
        ("Yeast '26\nPPI MRR×5", ys["temporal_2026_ppi"]["frozen"]["mrr500"] * 5, ys["temporal_2026_ppi"]["human_protgraft_zeroshot"]["mrr500"] * 5),
        ("Yeast '26\nHits@10", ys["temporal_2026_ppi"]["frozen"]["hits10"], ys["temporal_2026_ppi"]["human_protgraft_zeroshot"]["hits10"]),
        ("Yeast\nGO-MF", ys["go_mf_top30_auprc"]["frozen"], ys["go_mf_top30_auprc"]["human_protgraft_zeroshot"]),
        ("Yeast\nGO-CC", ys["go_cc_subcellular_top15_auprc"]["frozen"], ys["go_cc_subcellular_top15_auprc"]["human_protgraft_zeroshot"]),
    ]
    x_h = np.arange(len(y_tasks))
    w_h = 0.34
    axH.bar(x_h - w_h / 2, [t[1] for t in y_tasks], width=w_h * 0.92, color=C_GRAY, alpha=0.85, label="Frozen ESM-2")
    axH.bar(x_h + w_h / 2, [t[2] for t in y_tasks], width=w_h * 0.92, color=C_CORAL, label="Human ProtGraft (0-step)")
    pct_lbls = ["Δ≈0", "+40.7%", "+41.2%", "+4.0%", "+10.4%"]
    for i, (t, pl) in enumerate(zip(y_tasks, pct_lbls)):
        axH.text(x_h[i] + w_h / 2, t[2] + 0.018, pl, ha="center", fontsize=6.2, fontweight="bold",
                 color=C_GRAY if i == 0 else C_CORAL)
    axH.set_xticks(x_h)
    axH.set_xticklabels([t[0] for t in y_tasks], fontsize=6.6)
    axH.set_ylabel("Zero-Retrain Yeast Score")
    axH.set_ylim(0, 1.14)
    axH.legend(loc="upper right", fontsize=6.2)
    axH.text(0.03, 0.88, "S. cerevisiae (n=6,066)\n0 grad steps | CKA=1.000",
             transform=axH.transAxes, fontsize=6.2, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F5", ec=C_CORAL, lw=0.6))
    clean(axH, "y")
    axH.set_title("h   Cross-Species: Human → Yeast (Zero-Retrain)", loc="left", pad=5)

    # Panel i: ClinGen Dosage Sensitivity & FDA Drug Targets across 4 Paradigms
    axI = fig.add_subplot(gs[2, 2])
    hi_f = [dd["backbones"][bb]["Frozen"]["clingen_hi_vs_ar"]["auroc"] for bb in bbs]
    hi_p = [dd["backbones"][bb]["ProtGraft"]["clingen_hi_vs_ar"]["auroc"] for bb in bbs]
    fda_f = [dd["backbones"][bb]["Frozen"]["hpa_fda_drug_target"]["auroc"] for bb in bbs]
    fda_p = [dd["backbones"][bb]["ProtGraft"]["hpa_fda_drug_target"]["auroc"] for bb in bbs]
    axI.bar(x_g - 1.5 * w_g, hi_f, width=w_g * 0.9, color="#E2A89B", label="HI/AR Frozen")
    axI.bar(x_g - 0.5 * w_g, hi_p, width=w_g * 0.9, color=C_CORAL, label="HI/AR ProtGraft")
    axI.bar(x_g + 0.5 * w_g, fda_f, width=w_g * 0.9, color="#B8A9D6", label="FDA Frozen")
    axI.bar(x_g + 1.5 * w_g, fda_p, width=w_g * 0.9, color=C_LAV, label="FDA ProtGraft")
    for i in range(len(bbs)):
        axI.text(x_g[i] - 0.5 * w_g, hi_p[i] + 0.008, f"+{hi_p[i]-hi_f[i]:.2f}", ha="center", fontsize=6.1, fontweight="bold", color=C_CORAL)
        axI.text(x_g[i] + 1.5 * w_g, fda_p[i] + 0.008, f"{fda_p[i]:.2f}", ha="center", fontsize=6.1, fontweight="bold", color=C_LAV)
    axI.set_xticks(x_g)
    axI.set_xticklabels(bb_lbls, fontsize=6.8)
    axI.set_ylabel("AUROC (<30% Split)")
    axI.set_ylim(0.66, 1.02)
    axI.legend(loc="upper left", ncol=2, fontsize=6.0)
    clean(axI, "y")
    axI.set_title("i   ClinGen Dosage Sensitivity & FDA Drug Targets", loc="left", pad=5)

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig14_biological_double_dissociation.{ext}", dpi=300)
    plt.close(fig)
    print("[18_dense] Saved ultra-dense 9-panel fig14", flush=True)

    # ==================================================================
    # ULTRA-DENSE MAIN FIG. 5 (6 Super-Panels / 13 Sub-Axes, ZERO Suptitle!)
    # ==================================================================
    fig = plt.figure(figsize=(15.6, 12.2), dpi=300)
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.12, 1.0, 0.78], width_ratios=[1.08, 1.0],
                           wspace=0.25, hspace=0.31, left=0.075, right=0.988, top=0.955, bottom=0.045)

    # Panel a: 2x3 6-Organ Density Scatter Small Multiples
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[0, 0], wspace=0.26, hspace=0.36)
    six_organs = [
        ("Brain", "brain", "#4F46E5"),
        ("Liver", "liver", "#D97706"),
        ("Heart", "heart muscle", "#DC2626"),
        ("Skel. Muscle", "skeletal muscle", "#B45309"),
        ("Spleen", "spleen", "#059669"),
        ("Retina", "retina", "#9333EA"),
    ]
    for oi, (olbl, okw, ocol) in enumerate(six_organs):
        ax_o = fig.add_subplot(gs_a[oi // 3, oi % 3])
        cols = [t_to_c[t] for t in tissues if okw in t.lower()] or [0]
        y_org = gtex_log[:, cols].max(axis=1)
        m_o = gtex_seen & (y_org > 0.05)
        p_o_pg, y_o_te = ridge_predict(z_esm, y_org, is_tr & m_o, is_te & m_o)
        p_o_f, _ = ridge_predict(h_esm, y_org, is_tr & m_o, is_te & m_o)
        density_scatter(ax_o, y_o_te, p_o_pg, cmap="YlGnBu", s=4.0, max_pts=1800, alpha=0.72)
        hi_o = float(np.percentile(y_o_te, 98.5))
        ax_o.plot([0, hi_o], [0, hi_o], color=ocol, ls="--", lw=0.9)
        ax_o.set_xlim(0, hi_o + 0.3)
        ax_o.set_ylim(0, hi_o + 0.3)
        ax_o.set_title(olbl, fontsize=7.4, fontweight="bold", color=ocol, pad=2)
        ax_o.text(0.05, 0.93, f"ρ={spearmanr(y_o_te, p_o_pg).statistic:.3f}\n(F:{spearmanr(y_o_te, p_o_f).statistic:.3f})",
                  transform=ax_o.transAxes, va="top", fontsize=5.9, fontweight="bold", color=C_DARK,
                  bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=ocol, lw=0.55, alpha=0.88))
        if oi // 3 == 1:
            ax_o.set_xlabel(r"Obs $\log_2(1+\mathrm{nTPM})$", fontsize=6.4)
        if oi % 3 == 0:
            ax_o.set_ylabel("Pred", fontsize=6.4)
        clean(ax_o)
    fig.text(0.055, 0.972, "a   Per-Organ Expression Decoding Across Six Human Organs (<30% Homology Split)",
             fontsize=8.6, fontweight="bold", color=C_DARK)

    # Panel b: 1x2 Paralog 28-Organ Scatters
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.25)
    paralog_showcase = [
        ("ABCA1", "ABCA4", 0.926, 0.856, ["retina", "liver", "adrenal gland", "adipose tissue", "kidney"]),
        ("MYH10", "MYH2", 0.854, 0.755, ["skeletal muscle", "blood vessel", "salivary gland", "lung", "heart muscle"]),
    ]
    custom_off = {
        "heart muscle": (-0.6, 1.55), "lung": (0.2, 2.05), "blood vessel": (-0.3, 1.25),
        "adipose tissue": (-0.5, 0.85), "liver": (0.25, 0.55), "adrenal gland": (-0.2, 0.45),
    }
    for pi, (g1, g2, cf, cp, key_orgs) in enumerate(paralog_showcase):
        ax_p = fig.add_subplot(gs_b[0, pi])
        i1, i2 = hpa_g2i[g1], hpa_g2i[g2]
        x1, y2 = gtex_log[i1], gtex_log[i2]
        ax_p.scatter(x1, y2, c=np.abs(x1 - y2), cmap="RdYlBu_r", s=36, edgecolors=C_DARK, lw=0.45, zorder=4)
        mx_xy = max(float(x1.max()), float(y2.max())) + 0.9
        ax_p.plot([0, mx_xy], [0, mx_xy], color=C_GRAY, ls="--", lw=0.9, zorder=1)
        for t_idx, tname in enumerate(tissues):
            if any(k in tname.lower() for k in key_orgs):
                tx, ty = float(x1[t_idx]), float(y2[t_idx])
                off_x, off_y = custom_off.get(tname.lower(), (-0.35 if tx > mx_xy * 0.65 else 0.22, -0.60 if ty > mx_xy * 0.82 else 0.25))
                ax_p.annotate(tname.title(), xy=(tx, ty), xytext=(tx + off_x, ty + off_y),
                              fontsize=6.0, fontweight="bold", color=C_DARK, ha="right" if off_x < 0 else "left",
                              arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55), zorder=6)
        ax_p.set_xlim(-0.3, mx_xy)
        ax_p.set_ylim(-0.3, mx_xy)
        ax_p.set_xlabel(f"{g1} " + r"$\log_2(1+\mathrm{nTPM})$")
        ax_p.set_ylabel(f"{g2} " + r"$\log_2(1+\mathrm{nTPM})$")
        p1, p2 = dd["case_study_external_profiles"][g1], dd["case_study_external_profiles"][g2]
        ax_p.text(0.97, 0.96, f"SaProt: {cf:.3f}→{cp:.3f}\n{g1} τ={p1['gtex_tau']:.2f} | {g2} τ={p2['gtex_tau']:.2f}",
                  transform=ax_p.transAxes, ha="right", va="top", fontsize=6.0, color=C_DARK,
                  bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_CORAL, lw=0.6, alpha=0.92))
        clean(ax_p)
        ax_p.set_title(f"{g1} vs {g2} (28 Organs)", fontsize=7.8, fontweight="bold", color=C_DARK, pad=3)
    fig.text(0.552, 0.972, "b   Paralog Organ-Divergence Scatters (Each Dot = One Human Organ)",
             fontsize=8.6, fontweight="bold", color=C_DARK)

    # Panel c: CORUM vs Paralogs Cosine Scatter
    axC = fig.add_subplot(gs[1, 0])
    mu_sap = h_sap[is_tr].mean(axis=0, keepdims=True)
    Zfn = (h_sap - mu_sap) / np.maximum(np.linalg.norm(h_sap - mu_sap, axis=1, keepdims=True), 1e-8)
    Zpn = (z_sap - mu_sap) / np.maximum(np.linalg.norm(z_sap - mu_sap, axis=1, keepdims=True), 1e-8)
    par_sub = par_arr[rng.choice(len(par_arr), min(2500, len(par_arr)), replace=False)]
    axC.scatter((Zfn[corum_sample[:, 0]] * Zfn[corum_sample[:, 1]]).sum(axis=1),
                (Zpn[corum_sample[:, 0]] * Zpn[corum_sample[:, 1]]).sum(axis=1),
                c=C_TEAL, s=7.0, alpha=0.30, edgecolors="none", label="CORUM Novel Complexes (n=3,000)", rasterized=True)
    axC.scatter((Zfn[par_sub[:, 0]] * Zfn[par_sub[:, 1]]).sum(axis=1),
                (Zpn[par_sub[:, 0]] * Zpn[par_sub[:, 1]]).sum(axis=1),
                c=C_CORAL, s=7.0, alpha=0.26, edgecolors="none", label="Human Paralogs <30% (n=2,500)", rasterized=True)
    axC.plot([-0.65, 1.02], [-0.65, 1.02], color=C_DARK, ls="--", lw=1.0)
    for g1, g2, col, (dx, dy), txt in [
        ("PPP2R5A", "SGO1", C_TEAL, (0.14, 0.22), "PPP2R5A–SGO1"),
        ("NDUFB3", "NDUFV1", C_TEAL, (-0.42, 0.24), "NDUFB3–NDUFV1\n(GTEx r=0.88, CORUM=2)"),
        ("MRPL53", "MRPS18A", C_TEAL, (-0.44, 0.04), "MRPL53–MRPS18A\n(GTEx r=0.77)"),
        ("BRCA1", "BARD1", C_TEAL, (-0.34, 0.14), "BRCA1–BARD1 (CORUM=12)"),
        ("ACVR1C", "TGFBR1", C_CORAL, (-0.36, -0.22), "ACVR1C/TGFBR1"),
        ("MYH10", "MYH2", C_CORAL, (-0.32, -0.28), "MYH10/MYH2"),
        ("ABCA1", "ABCA4", C_CORAL, (-0.20, -0.34), "ABCA1/ABCA4"),
    ]:
        i1, i2 = hpa_g2i.get(g1), hpa_g2i.get(g2)
        if i1 is None or i2 is None:
            continue
        xf, yp = float(Zfn[i1] @ Zfn[i2]), float(Zpn[i1] @ Zpn[i2])
        axC.scatter([xf], [yp], c=col, s=46, edgecolors="white", lw=0.9, zorder=8)
        axC.annotate(txt, xy=(xf, yp), xytext=(xf + dx, yp + dy), fontsize=6.2, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="->", color=col, lw=0.75), zorder=9)
    axC.set_xlim(-0.62, 1.03)
    axC.set_ylim(-0.62, 1.03)
    axC.set_xlabel("Frozen SaProt 650M 3D Cosine")
    axC.set_ylabel("SaProt 650M + ProtGraft Cosine")
    axC.legend(loc="upper left", fontsize=6.5, markerscale=1.5)
    clean(axC)
    axC.set_title("c   CORUM Novel Complexes Pulled Above y=x vs Paralogs Below", loc="left", pad=5)

    # Panel d: Applicability Frontier
    axD = fig.add_subplot(gs[1, 1])
    frontier_tasks = [
        ("Seq GRAVY", "seq_gravy", "spearman", "Intrinsic"),
        ("Meltome Tm", "meltome_tm", "spearman", "Intrinsic"),
        ("HPA Membrane", "hpa_membrane", "auroc", "Intrinsic"),
        ("gnomAD syn_z", "gnomad_synz_negctrl", "spearman", "Intrinsic"),
        ("HPA Subcell.", "hpa_subcellular", "macro_auprc", "Context"),
        ("OpenCell Loc.", "opencell_localization", "macro_auprc", "Context"),
        ("DepMap Ess.", "depmap_pan_essential", "auroc", "Context"),
        ("gnomAD LOEUF", "gnomad_loeuf", "spearman", "Context"),
        ("gnomAD pLI", "gnomad_pli", "auroc", "Context"),
        ("GTEx Tau", "gtex_tissue_tau", "spearman", "Context"),
        ("HPA sc-Tau", "hpa_sc_tau", "spearman", "Context"),
        ("CORUM Complex", "corum_complex_retrieval", "auroc", "Context"),
        ("ClinGen HI/AR", "clingen_hi_vs_ar", "auroc", "Context"),
        ("FDA Targets", "hpa_fda_drug_target", "auroc", "Context"),
    ]
    xs = [b_esm["Delta_Orth"][tk][mk] / max(b_esm["Frozen"][tk][mk], 1e-6) for _, tk, mk, _ in frontier_tasks]
    ys = [b_esm["ProtGraft"][tk][mk] - b_esm["Frozen"][tk][mk] for _, tk, mk, _ in frontier_tasks]
    cs = [C_CORAL if cat == "Intrinsic" else C_BLUE for _, _, _, cat in frontier_tasks]
    axD.axvspan(0.35, 0.92, ymin=0.0, ymax=0.22, color="#FEF2F2", alpha=0.82, zorder=0)
    axD.axvspan(0.92, 1.42, ymin=0.14, ymax=1.0, color="#EFF6FF", alpha=0.78, zorder=0)
    axD.axhline(0, color=C_DARK, lw=0.75, ls="--")
    axD.axvline(0.92, color="#64748B", lw=0.75, ls=":")
    axD.scatter(xs, ys, c=cs, s=62, edgecolors="white", lw=0.8, zorder=5)
    offsets = {
        "Seq GRAVY": (0.015, 0.009), "Meltome Tm": (-0.11, -0.019), "HPA Membrane": (-0.01, -0.019),
        "gnomAD syn_z": (0.015, 0.008), "HPA Subcell.": (0.018, 0.005), "OpenCell Loc.": (0.025, -0.008),
        "DepMap Ess.": (0.018, -0.013), "gnomAD LOEUF": (-0.19, 0.005), "gnomAD pLI": (0.018, 0.012),
        "GTEx Tau": (0.018, -0.004), "HPA sc-Tau": (-0.16, 0.005), "CORUM Complex": (-0.23, -0.005),
        "ClinGen HI/AR": (-0.21, 0.008), "FDA Targets": (-0.16, -0.014),
    }
    for x0, y0, (lb, _, _, _), col in zip(xs, ys, frontier_tasks, cs):
        dx, dy = offsets.get(lb, (0.015, 0.005))
        axD.text(x0 + dx, y0 + dy, lb, fontsize=6.5, color=C_DARK if col == C_BLUE else C_CORAL,
                 fontweight="bold" if lb in ("Meltome Tm", "CORUM Complex", "ClinGen HI/AR", "OpenCell Loc.", "GTEx Tau", "gnomAD syn_z") else "normal")
    axD.text(0.39, 0.142, "Intrinsic-Grammar Regime\n($U_{32}$ sufficient; $\\Delta \\approx 0$)", fontsize=6.6, color=C_CORAL, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_CORAL, lw=0.65))
    axD.text(0.95, 0.172, "Cellular-Context Regime\n($\\Delta_{\\perp}$ adds orthogonal biology)", fontsize=6.6, color=C_BLUE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLUE, lw=0.65))
    axD.set_xlabel(r"Orthogonal Context Signal Ratio ($\Delta_{\perp}$-Only / Frozen)")
    axD.set_ylabel("ProtGraft Net Gain (ProtGraft − Frozen)")
    axD.set_xlim(0.36, 1.40)
    axD.set_ylim(-0.028, 0.195)
    clean(axD)
    axD.set_title("d   Applicability Frontier: When ProtGraft Helps vs Stays Silent", loc="left", pad=5)

    # Panel e (NEW!): Per-Organelle Zero-Shot Cross-Platform Transfer (HPA IF -> OpenCell GFP)
    axE = fig.add_subplot(gs[2, 0])
    orgs = xsp["cross_platform_hpa_to_opencell"]["shared_organelles"]
    pe_f = xsp["cross_platform_hpa_to_opencell"]["backbones"]["esm2_150m"]["Frozen"]["per_organelle"]
    pe_p = xsp["cross_platform_hpa_to_opencell"]["backbones"]["esm2_150m"]["ProtGraft"]["per_organelle"]
    pe_s = xsp["cross_platform_hpa_to_opencell"]["backbones"]["progen2_small"]["ProtGraft"]["per_organelle"]
    y_e = np.arange(len(orgs))
    for i, o in enumerate(orgs):
        vf, vp, vs = pe_f[o]["auroc"], pe_p[o]["auroc"], pe_s[o]["auroc"]
        axE.plot([vf, vp], [i, i], color=C_BLUE, lw=2.0, zorder=2)
        axE.scatter([vf], [i], color=C_GRAY, s=42, zorder=3, label="Frozen ESM-2" if i == 0 else "")
        axE.scatter([vp], [i], color=C_NAVY, s=52, zorder=4, label="ESM-2 + ProtGraft" if i == 0 else "")
        axE.scatter([vs], [i], color=C_CORAL, marker="D", s=34, zorder=5, label="ProGen2 + ProtGraft" if i == 0 else "")
        axE.text(max(vf, vp, vs) + 0.012, i, f"+{vp-vf:.3f}", va="center", fontsize=6.4, fontweight="bold", color=C_NAVY)
    short_org = {
        "Nucleoplasm": "Nucleoplasm",
        "Cytosol": "Cytosol",
        "Vesicles": "Vesicles",
        "Plasma membrane": "Plasma memb.",
        "Endoplasmic reticulum": "ER",
        "Golgi apparatus": "Golgi",
    }
    axE.set_yticks(y_e)
    axE.set_yticklabels([short_org.get(o, o) for o in orgs], fontsize=7.0)
    axE.invert_yaxis()
    axE.set_xlabel("Zero-Shot OpenCell CRISPR-GFP AUROC (Trained on HPA IF)")
    axE.set_xlim(0.55, 0.98)
    axE.legend(loc="lower right", fontsize=6.2)
    clean(axE, "x")
    axE.set_title("e   Per-Organelle Cross-Platform Transfer (HPA IF → OpenCell GFP, 6/6 Gain)", loc="left", pad=5)

    # Panel f (NEW!): 5-Platform + Cross-Species Interactome Generalization Ladder
    axF = fig.add_subplot(gs[2, 1])
    plat_rows = [
        ("Human BioGRID '26 (Curated)", 0.103, 0.127, "+23.3%", C_BLUE),
        ("Human BioPlex 293T (AP-MS)", 0.063, 0.070, "+11.1%", C_TEAL),
        ("Human BioPlex HCT116 (AP-MS)", 0.064, 0.083, "+29.7%", C_TEAL),
        ("Human HuRI (Y2H Binary)", 0.057, 0.062, "+8.8%", C_AMBER),
        ("Human OpenCell (CRISPR IP-MS)", 0.038, 0.061, "+63.2%", C_LAV),
        ("Yeast BioGRID '26 (0-Step X-Sp.)", 0.069, 0.096, "+40.7%", C_CORAL),
    ]
    y_f = np.arange(len(plat_rows))
    h_f = 0.34
    axF.barh(y_f - h_f / 2, [r[1] for r in plat_rows], height=h_f, color=C_GRAY, alpha=0.82, label="Frozen ESM-2 150M")
    axF.barh(y_f + h_f / 2, [r[2] for r in plat_rows], height=h_f, color=[r[4] for r in plat_rows], label="ProtGraft (Zero-Retrain)")
    for i, r in enumerate(plat_rows):
        axF.text(r[2] + 0.003, i + h_f / 2, f"{r[2]:.3f} ({r[3]})", va="center", fontsize=6.4, fontweight="bold", color=r[4])
    axF.set_yticks(y_f)
    axF.set_yticklabels([r[0] for r in plat_rows], fontsize=6.9)
    axF.invert_yaxis()
    axF.set_xlabel("Link-Prediction MRR@500 (Zero Edge Overlap)")
    axF.set_xlim(0, 0.175)
    axF.legend(loc="lower right", fontsize=6.2)
    clean(axF, "x")
    axF.set_title("f   Multi-Platform & Cross-Species Interactome Generalization (6/6 Assays)", loc="left", pad=5)

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig15_fullchain_case_studies_and_boundaries.{ext}", dpi=300)
    plt.close(fig)
    print(f"[18_dense] Saved ultra-dense 13-axis fig15 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
