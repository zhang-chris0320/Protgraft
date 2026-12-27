#!/usr/bin/env python3
"""
10_glm_style_figure.py — Nature Communications (Hwang et al., 2024 gLM) inspired
deep contextualization analysis & Figure 7:
  - Panel A (gLM Fig. 3B): Per-pathway ordered AUPRC comparison across ALL 19
    subtree-masked Reactome pathways (3 seeds mean ± SD, BH-adjusted paired t-test
    p-values, vertical divider "Contextualization better | worse").
  - Panel B (gLM Fig. 3C & 5F): Multi-seed micro Precision-Recall curves on
    Reactome 19 & Open Targets 20 (zero disease edges), Frozen vs GraphResidualV2.
  - Panel C (gLM Fig. 3D): Relative contextual residual magnitude ||delta|| / ||h_seq||
    distribution for Isolated/Low-Degree vs High-Evidence human proteins + KL divergence
    reduction between low-evidence and well-annotated proteins.
  - Panel D (gLM Fig. 4A): Relation-Channel Attention Heatmap (PPI, Reactome, PTM, Disease)
    across major human Reactome functional systems + Gate-colored UMAP (gLM Fig. 5C).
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
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, precision_recall_curve
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT))
for _ttf in sorted((ROOT / "fonts").glob("Arial*.ttf")):
    fm.fontManager.addfont(str(_ttf))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)

C_OURS = "#3B6E9C"
C_OURS_L = "#7AA4C7"
C_CORAL = "#D66F58"
C_SAGE = "#629E82"
C_LAV = "#8572B0"
C_AMBER = "#DCA452"
C_GRAY = "#8C98A4"
C_DARK = "#24303C"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.cal": "Arial",
    "font.size": 8.4,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adj[order[i]] = val
        prev = val
    return np.clip(adj, 0.0, 1.0)


def fit_probe_probs(z: torch.Tensor, Y: np.ndarray, tr_idx, va_idx, te_idx, seed: int) -> np.ndarray:
    mvp04.set_seed(seed)
    device = z.device
    mu = z[tr_idx].mean(dim=0, keepdim=True)
    sd = z[tr_idx].std(dim=0, keepdim=True).clamp_min(1e-5)
    X_tr, X_va, X_te = (z[tr_idx] - mu) / sd, (z[va_idx] - mu) / sd, (z[te_idx] - mu) / sd
    y_tr = torch.from_numpy(Y[tr_idx]).float().to(device)
    clf = torch.nn.Linear(z.size(1), Y.shape[1]).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
    best_va, best_w = -1.0, None
    for ep in range(150):
        clf.train()
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(clf(X_tr), y_tr).backward()
        opt.step()
        if (ep + 1) % 5 == 0:
            clf.eval()
            with torch.no_grad():
                pv = torch.sigmoid(clf(X_va)).cpu().numpy()
            vc = Y[va_idx].sum(axis=0) > 0
            sc = float(average_precision_score(Y[va_idx][:, vc], pv[:, vc], average="macro"))
            if sc > best_va:
                best_va, best_w = sc, {k: v.detach().clone() for k, v in clf.state_dict().items()}
    clf.load_state_dict(best_w)
    clf.eval()
    with torch.no_grad():
        return torch.sigmoid(clf(X_te)).cpu().numpy()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data/processed"
    if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
    from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
    snaps = _resolve_kg_snaps(ROOT)
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(proc / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N = len(accs)

    cdf = pd.read_csv(proc / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx = np.where(split_arr == "train")[0]
    va_idx = np.where(split_arr == "val")[0]
    te_idx = np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)

    h_seq = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
    ppi22_df = pd.read_parquet(proc / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    sb = torch.load(snaps / "base_2022/channels.pt", map_location=device, weights_only=False)
    sdis = torch.load(snaps / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)
    spw = torch.load(snaps / "pathway_subtree_masked/channels.pt", map_location=device, weights_only=False)

    # Load Reactome pathway names if available
    pw_name_map: Dict[str, str] = {}
    react_raw = ROOT / "data/raw/reactome/ReactomePathways.txt"
    if react_raw.exists():
        for line in react_raw.read_text(errors="ignore").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                pw_name_map[parts[0]] = parts[1]

    pw_df = pd.read_parquet(snaps / "pathway_subtree_masked/target_labels.parquet")
    pw_ids = sorted(pw_df["pathway_id"].unique())
    pw_to_c = {p: i for i, p in enumerate(pw_ids)}
    Y_pw = np.zeros((N, len(pw_ids)), dtype=np.float32)
    Y_pw[pw_df["uniprot_acc"].map(acc_to_idx).to_numpy(), pw_df["pathway_id"].map(pw_to_c).to_numpy()] = 1.0

    # Open Targets 20 shared diseases (strict score >= 0.5)
    ot22 = pd.read_parquet(proc / "channel_disease_ot_22.11.parquet")
    ot22_s = ot22[ot22["max_score"] >= 0.5]
    otd_s = pd.read_parquet(proc / "labels_disease_ot_temporal_delta.parquet")
    otd_s = otd_s[otd_s["max_score"] >= 0.5]
    shared_dis = set(ot22_s["diseaseId"]) & set(otd_s["diseaseId"])
    top_dis = ot22_s[ot22_s["diseaseId"].isin(shared_dis)]["diseaseId"].value_counts().head(20).index.tolist()
    dis_to_c = {d: i for i, d in enumerate(top_dis)}
    Y_ot = np.zeros((N, len(top_dis)), dtype=np.float32)
    s22 = ot22_s[ot22_s["diseaseId"].isin(dis_to_c)]
    Y_ot[s22["uniprot_acc"].map(acc_to_idx).to_numpy(), s22["diseaseId"].map(dis_to_c).to_numpy()] = 1.0

    seeds = [42, 3407, 2026]
    pw_b0_ap = np.zeros((len(seeds), len(pw_ids)))
    pw_m5_ap = np.zeros((len(seeds), len(pw_ids)))
    pr_pw_b0, pr_pw_m5 = [], []
    pr_ot_b0, pr_ot_m5 = [], []

    for si, seed in enumerate(seeds):
        p0_pw = fit_probe_probs(h_seq, Y_pw, tr_idx, va_idx, te_idx, seed)
        ad_p, aux_p = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"], tr_idx_t, ppi22, seed=seed, lam_orth=0.5)
        z_p, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_p, h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"], aux_p, seed=seed)
        p5_pw = fit_probe_probs(z_p, Y_pw, tr_idx, va_idx, te_idx, seed)

        for c in range(len(pw_ids)):
            pw_b0_ap[si, c] = average_precision_score(Y_pw[te_idx, c], p0_pw[:, c])
            pw_m5_ap[si, c] = average_precision_score(Y_pw[te_idx, c], p5_pw[:, c])
        pr_pw_b0.append((precision_recall_curve(Y_pw[te_idx].ravel(), p0_pw.ravel()), average_precision_score(Y_pw[te_idx].ravel(), p0_pw.ravel())))
        pr_pw_m5.append((precision_recall_curve(Y_pw[te_idx].ravel(), p5_pw.ravel()), average_precision_score(Y_pw[te_idx].ravel(), p5_pw.ravel())))

        p0_ot = fit_probe_probs(h_seq, Y_ot, tr_idx, va_idx, te_idx, seed)
        ad_d, aux_d = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_seq, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], tr_idx_t, ppi22, seed=seed, lam_orth=0.5)
        z_d, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_d, h_seq, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux_d, seed=seed)
        p5_ot = fit_probe_probs(z_d, Y_ot, tr_idx, va_idx, te_idx, seed)
        pr_ot_b0.append((precision_recall_curve(Y_ot[te_idx].ravel(), p0_ot.ravel()), average_precision_score(Y_ot[te_idx].ravel(), p0_ot.ravel())))
        pr_ot_m5.append((precision_recall_curve(Y_ot[te_idx].ravel(), p5_ot.ravel()), average_precision_score(Y_ot[te_idx].ravel(), p5_ot.ravel())))

    # Base adapter for shift magnitude ||delta|| / ||h_seq|| & per-system relation attention
    ad_b, aux_b = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
    z_b, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, seed=42)
    rel_shift = ((z_b - h_seq).norm(dim=1) / h_seq.norm(dim=1).clamp_min(1e-6)).cpu().numpy()

    # Get per-protein relation attention weights on base_2022
    obs_m = sb["rel_mask"] > 0
    miss_m = ~obs_m
    re_in = torch.where(miss_m.unsqueeze(-1), aux_b["pseudo_e"], sb["rel_embs"])
    rm_in = torch.where(miss_m, aux_b["pseudo_m"], sb["rel_mask"])
    in_g = (obs_m.sum(dim=1, keepdim=True) > 0).float()
    eff_sim = torch.where(obs_m.all(dim=1, keepdim=True), torch.ones((N, 1), device=device), aux_b["pseudo_sim"])
    cf_in = mvp04.compute_conf(obs_m.float(), sb["degrees"] * obs_m.float(), in_g, eff_sim)
    with torch.no_grad():
        out_b = ad_b(h_seq, re_in, rm_in, cf_in)
    relw = out_b["rel_weights"].cpu().numpy()  # [N, 4]
    gate_v = out_b["gate"].mean(dim=1).cpu().numpy()

    # Load UMAP coords from plot_data_rich.npz for Panel D (gLM Fig. 5C confidence-colored UMAP!)
    npz = dict(np.load(ROOT / "results/plot_data_rich.npz"))
    top6_pw = pw_df["pathway_id"].value_counts().head(6).index.tolist()
    sub_pw = pw_df[pw_df["pathway_id"].isin(top6_pw)]
    excl_accs = sub_pw.groupby("uniprot_acc")["pathway_id"].nunique()
    excl_df = sub_pw[sub_pw["uniprot_acc"].isin(excl_accs[excl_accs == 1].index)].drop_duplicates("uniprot_acc")
    umap_idx = np.array([acc_to_idx[a] for a in excl_df["uniprot_acc"] if a in acc_to_idx])
    umap_m5 = npz["umap_M5_GraphResidualV2"]
    umap_gate = gate_v[umap_idx]

    # Compute per-pathway stats sorted by gain (gLM Fig. 3B!)
    b0_m, b0_s = pw_b0_ap.mean(axis=0), pw_b0_ap.std(axis=0)
    m5_m, m5_s = pw_m5_ap.mean(axis=0), pw_m5_ap.std(axis=0)
    gains = m5_m - b0_m
    pvals = np.array([float(ttest_rel(pw_m5_ap[:, c], pw_b0_ap[:, c]).pvalue) if np.std(pw_m5_ap[:, c] - pw_b0_ap[:, c]) > 1e-9 else 1.0 for c in range(len(pw_ids))])
    padj = bh_adjust(pvals)
    order = np.argsort(-gains)

    # Short readable pathway labels
    def short_pw(pid: str) -> str:
        nm = pw_name_map.get(pid, pid)
        nm = nm.replace("Signaling by ", "").replace("Regulation of ", "Reg. ").replace("Metabolism of ", "Metab. ")
        return nm[:22] + ("…" if len(nm) > 22 else "")

    # ==================== BUILD FIGURE 7 (6 Aligned Panels A-F — HieraPTM / gLM Mosaic) ====================
    fig = plt.figure(figsize=(14.8, 12.8))
    gs = gridspec.GridSpec(3, 6, figure=fig, left=0.08, right=0.96, top=0.95, bottom=0.05,
                           height_ratios=[1.12, 1.0, 0.96], hspace=0.44, wspace=0.52)

    # --- Panel A (Row 1 Full Width): Per-Pathway Ordered Gain Bar Chart ---
    axA = fig.add_subplot(gs[0, :])
    x = np.arange(len(pw_ids))
    w = 0.38
    axA.bar(x - w / 2, b0_m[order], width=w, yerr=b0_s[order], capsize=1.5, color=C_OURS_L, edgecolor=C_OURS, lw=0.6, alpha=0.75, label="Context-free (Frozen ESM-2)")
    axA.bar(x + w / 2, m5_m[order], width=w, yerr=m5_s[order], capsize=1.5, color=C_CORAL, edgecolor="#A3442F", lw=0.6, alpha=0.88, label="Contextualized (ProtGraft)")

    n_better = int((gains > 0).sum())
    if 0 < n_better < len(pw_ids):
        axA.axvline(n_better - 0.5, color=C_DARK, ls="--", lw=1.1)
        axA.text(n_better - 0.8, 1.13, f"Contextualization better ({n_better}/{len(pw_ids)})", ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_CORAL)
        axA.text(n_better - 0.2, 1.13, "Worse", ha="left", va="top", fontsize=7.8, fontweight="bold", color=C_OURS)
    else:
        axA.text(0.01, 0.96, f"Contextualization outperforms Frozen ESM-2 on {n_better}/{len(pw_ids)} held-out subtree-masked Reactome pathways",
                 transform=axA.transAxes, ha="left", va="top", fontsize=8.2, fontweight="bold", color=C_CORAL)

    for xi, idx_c in enumerate(order):
        top_y = max(b0_m[idx_c] + b0_s[idx_c], m5_m[idx_c] + m5_s[idx_c]) + 0.018
        pv = padj[idx_c]
        star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
        axA.text(xi, top_y, f"{gains[idx_c]:+.2f}{star}", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if star else "normal", color=C_DARK)

    axA.set_xticks(x)
    axA.set_xticklabels([short_pw(pw_ids[c]) for c in order], rotation=35, ha="right", fontsize=7.0)
    axA.set_ylabel("Per-Pathway Test AUPRC (3 Seeds)")
    axA.set_ylim(0.0, 1.18)
    axA.set_title("Per-Class Contextualization Gains Across All 19 Subtree-Masked Reactome Pathways", pad=8)
    axA.legend(loc="upper center", bbox_to_anchor=(0.45, 1.00), ncol=2, fontsize=7.8)
    axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)
    axA.grid(axis="y", ls="--", lw=0.5, alpha=0.35); axA.set_axisbelow(True)

    # --- Panel B (Row 2 Left): Multi-Seed PR Curves ---
    axB = fig.add_subplot(gs[1, 0:2])
    for si in range(len(seeds)):
        (p0, r0, _), ap0 = pr_pw_b0[si]
        (p5, r5, _), ap5 = pr_pw_m5[si]
        axB.plot(r0[::max(1, len(r0)//300)], p0[::max(1, len(p0)//300)], color=C_GRAY, lw=1.2, ls="--", alpha=0.75, label=f"Reactome Frozen (mAP={np.mean([x[1] for x in pr_pw_b0]):.3f})" if si == 0 else None)
        axB.plot(r5[::max(1, len(r5)//300)], p5[::max(1, len(p5)//300)], color=C_OURS, lw=1.6, alpha=0.85, label=f"Reactome ProtGraft (mAP={np.mean([x[1] for x in pr_pw_m5]):.3f})" if si == 0 else None)
        (po0, ro0, _), apo0 = pr_ot_b0[si]
        (po5, ro5, _), apo5 = pr_ot_m5[si]
        axB.plot(ro0[::max(1, len(ro0)//300)], po0[::max(1, len(po0)//300)], color="#D9A79B", lw=1.1, ls=":", alpha=0.8, label=f"OT 0-Dis Frozen (mAP={np.mean([x[1] for x in pr_ot_b0]):.3f})" if si == 0 else None)
        axB.plot(ro5[::max(1, len(ro5)//300)], po5[::max(1, len(po5)//300)], color=C_CORAL, lw=1.5, alpha=0.85, label=f"OT 0-Dis ProtGraft (mAP={np.mean([x[1] for x in pr_ot_m5]):.3f})" if si == 0 else None)
    axB.set_xlabel("Recall"); axB.set_ylabel("Precision")
    axB.set_xlim(0, 1.0); axB.set_ylim(0, 1.02)
    axB.set_title("Multi-Seed Precision–Recall Curves", pad=8)
    axB.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)
    axB.grid(ls="--", lw=0.5, alpha=0.35); axB.set_axisbelow(True)

    # --- Panel C (Row 2 Middle): Relative Shift ||delta||/||h_seq|| Histogram ---
    axC = fig.add_subplot(gs[1, 2:4])
    n_ch = sb["rel_mask"].sum(dim=1).cpu().numpy()
    iso = rel_shift[n_ch == 0]; low = rel_shift[(n_ch >= 1) & (n_ch <= 2)]; hub = rel_shift[n_ch >= 3]
    bins = np.linspace(0.05, 0.20, 40)
    axC.hist(iso, bins=bins, density=True, color=C_GRAY, alpha=0.60, edgecolor="white", lw=0.3, label=f"0 Ch Isolated (med={np.median(iso):.3f})")
    axC.hist(low, bins=bins, density=True, color=C_OURS_L, alpha=0.55, edgecolor="white", lw=0.3, label=f"1–2 Ch Context (med={np.median(low):.3f})")
    axC.hist(hub, bins=bins, density=True, color=C_CORAL, alpha=0.55, edgecolor="white", lw=0.3, label=f"3–4 Ch Hubs (med={np.median(hub):.3f})")
    axC.set_yscale("log"); axC.set_xlim(0.05, 0.20)
    axC.set_xlabel(r"Relative Residual Magnitude $\|\delta\|_2 / \|h_{\mathrm{seq}}\|_2$")
    axC.set_ylabel("Protein Density")
    axC.set_title("Context-Shift Magnitude by KG Evidence", pad=8)
    axC.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axC.spines["top"].set_visible(False); axC.spines["right"].set_visible(False)
    axC.grid(axis="y", ls="--", lw=0.5, alpha=0.35); axC.set_axisbelow(True)

    # --- Panel D (Row 2 Right): Per-System Channel Attention Heatmap (dedicated colorbar slot!) ---
    gsD = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 4:6], width_ratios=[12, 0.7], wspace=0.06)
    axD = fig.add_subplot(gsD[0]); axD_cb = fig.add_subplot(gsD[1])
    top8_pw = pw_df["pathway_id"].value_counts().head(8).index.tolist()
    att_mat = np.zeros((len(top8_pw), 4))
    for i, pid in enumerate(top8_pw):
        p_accs = pw_df.loc[pw_df["pathway_id"] == pid, "uniprot_acc"]
        idxs = [acc_to_idx[a] for a in p_accs if a in acc_to_idx]
        att_mat[i] = relw[idxs].mean(axis=0)
    imD = axD.imshow(att_mat * 100.0, cmap="YlGnBu", vmin=15, vmax=35, aspect="auto")
    for i in range(len(top8_pw)):
        for j in range(4):
            v = att_mat[i, j] * 100.0
            axD.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=6.4, fontweight="bold" if v >= 27 else "normal", color="white" if v > 29 else C_DARK)
    axD.set_xticks(np.arange(4)); axD.set_xticklabels(["PPI", "React.", "PTM", "Dis."], fontsize=7.2)
    axD.set_yticks(np.arange(len(top8_pw))); axD.set_yticklabels([short_pw(p) for p in top8_pw], fontsize=6.5)
    axD.set_title("Learned Relation Attention by System", pad=8)
    cb = fig.colorbar(imD, cax=axD_cb); cb.set_label("Attn (%)", fontsize=6.8)

    # --- Panel E (Row 3 Left — HieraPTM Fig. 5K): 100% Stacked Channel Attribution Across Top-8 Systems ---
    axE = fig.add_subplot(gs[2, 0:3])
    ye = np.arange(len(top8_pw))[::-1]
    ch_cols_e = [C_OURS, C_SAGE, C_LAV, C_CORAL]
    ch_lbls_e = ["BioGRID PPI", "Reactome Pathways", "dbPTM Sites", "Disease"]
    lefts_e = np.zeros(len(top8_pw))
    for cj in range(4):
        vals_e = att_mat[:, cj] * 100.0
        axE.barh(ye, vals_e, left=lefts_e, height=0.62, color=ch_cols_e[cj], alpha=0.88, edgecolor="white", lw=0.55, label=ch_lbls_e[cj])
        for yi, lv, vv in zip(ye, lefts_e, vals_e):
            if vv >= 12.0:
                axE.text(lv + vv / 2, yi, f"{vv:.0f}%", ha="center", va="center", fontsize=6.3, fontweight="bold", color="white")
        lefts_e += vals_e
    axE.set_yticks(ye); axE.set_yticklabels([short_pw(p) for p in top8_pw], fontsize=6.9)
    axE.set_xlim(0, 100); axE.set_xlabel("Relative Channel Attention Composition (%)")
    axE.set_title("System-Specific Multi-Channel Routing Profile", pad=30)
    axE.legend(loc="upper center", bbox_to_anchor=(0.48, 1.11), ncol=4, fontsize=6.3, frameon=False, handlelength=1.1, columnspacing=0.85)
    axE.spines["top"].set_visible(False); axE.spines["right"].set_visible(False)

    # --- Panel F (Row 3 Right — gLM Fig. 5C / HieraPTM Spatial Map): Tightly Zoomed Confidence-Gate UMAP ---
    gsF = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 3:6], width_ratios=[12, 0.55], wspace=0.05)
    axF = fig.add_subplot(gsF[0]); axF_cb = fig.add_subplot(gsF[1])
    axF.set_facecolor("#F8FAFC")
    scF = axF.scatter(umap_m5[:, 0], umap_m5[:, 1], s=11.0, c=umap_gate, cmap="viridis", vmin=0.15, vmax=1.0, alpha=0.86, edgecolors="none", rasterized=True)
    ux0, ux1 = np.percentile(umap_m5[:, 0], [0.8, 99.2])
    uy0, uy1 = np.percentile(umap_m5[:, 1], [0.8, 99.2])
    axF.set_xlim(ux0 - 0.06 * (ux1 - ux0), ux1 + 0.06 * (ux1 - ux0))
    axF.set_ylim(uy0 - 0.06 * (uy1 - uy0), uy1 + 0.06 * (uy1 - uy0))
    axF.set_xticks([]); axF.set_yticks([])
    for sp in axF.spines.values():
        sp.set_color("#94A3B8"); sp.set_linewidth(0.8)
    axF.set_xlabel("ProtGraft UMAP 1"); axF.set_ylabel("ProtGraft UMAP 2")
    axF.set_title("Learned Confidence Gate $g$ Across Contextualized UMAP Manifold", pad=8)
    cbF = fig.colorbar(scF, cax=axF_cb); cbF.set_label("Gate $g$", fontsize=7.0)

    # Stamp strictly aligned figure-rail letters A-F!
    fig.canvas.draw()
    rail_items = [("A", axA, 0, 0), ("B", axB, 1, 0), ("C", axC, 1, 1), ("D", axD, 1, 2), ("E", axE, 2, 0), ("F", axF, 2, 3)]
    col_x, row_y = {}, {}
    for _, ax_i, rr, cc in rail_items:
        bb = ax_i.get_position()
        col_x[cc] = min(col_x.get(cc, 1.0), bb.x0); row_y[rr] = max(row_y.get(rr, 0.0), bb.y1)
    pads = {0: 0.055, 1: 0.045, 2: 0.068, 3: 0.042}
    for lt, ax_i, rr, cc in rail_items:
        fig.text(max(0.006, col_x[cc] - pads[cc]), min(0.992, row_y[rr] + 0.015), lt, fontsize=12.5, fontweight="bold", color=C_DARK, ha="left", va="bottom")

    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig7_glm_style_contextualization.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)

    summary = {
        "reactome_19_better_count": int(n_better),
        "reactome_19_sig_bh05_count": int(((gains > 0) & (padj < 0.05)).sum()),
        "reactome_19_per_pathway": [
            {"pathway_id": pw_ids[c], "name": pw_name_map.get(pw_ids[c], pw_ids[c]),
             "b0_ap": round(float(b0_m[c]), 4), "m5_ap": round(float(m5_m[c]), 4),
             "gain": round(float(gains[c]), 4), "p_bh": round(float(padj[c]), 4)}
            for c in order
        ],
        "shift_medians": {"isolated_0ch": round(float(np.median(iso)), 4), "low_1_2ch": round(float(np.median(low)), 4), "hub_3_4ch": round(float(np.median(hub)), 4)},
    }
    (ROOT / "results/glm_style_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved fig7_glm_style_contextualization.{{pdf,png}} & glm_style_summary.json in {time.time()-t0:.1f}s | better={n_better}/{len(pw_ids)}, sig_bh05={summary['reactome_19_sig_bh05_count']}")


if __name__ == "__main__":
    main()
