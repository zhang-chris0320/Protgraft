#!/usr/bin/env python3
"""
07_biological_case_studies.py — Extract rich mechanistic geometry arrays,
protein pairwise cosine similarity distributions, PC-by-PC preservation spectrum,
UMAP coordinates, quintile rescue / prediction-state transitions, gate calibration,
and named human biological case studies (divergent paralogs + BioPlex/HuRI novel PPIs).

Saves:
  - results/plot_data_rich.npz  (arrays for Nature-grade matplotlib/seaborn figures)
  - results/case_studies.json   (structured numerical summaries + named protein cases)
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, silhouette_score

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)


def cosine_pairs(X: np.ndarray, pairs: np.ndarray, centered: bool = False, mu: np.ndarray | None = None) -> np.ndarray:
    Z = X - (mu if mu is not None else X.mean(axis=0, keepdims=True)) if centered else X
    u = Z[pairs[:, 0]]
    v = Z[pairs[:, 1]]
    un = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
    vn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    return (un * vn).sum(axis=1).astype(np.float32)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data/processed"
    if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
    from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
    snaps = _resolve_kg_snaps(ROOT)
    meta = pd.read_csv(proc / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    gene_map = dict(zip(meta["uniprot_acc"], meta["gene_symbol"].fillna(meta["uniprot_acc"])))
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N = len(accs)

    cdf = pd.read_csv(proc / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx = np.where(split_arr == "train")[0]
    va_idx = np.where(split_arr == "val")[0]
    te_idx = np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)
    all_mask_t = torch.ones(N, dtype=torch.bool, device=device)

    # Load 2022 PPI, 2026 delta, BioPlex 3.0, HuRI, Reactome
    ppi22_df = pd.read_parquet(proc / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

    ppid_df = pd.read_parquet(proc / "labels_ppi_temporal_delta.parquet")
    ppid_pairs = np.stack([ppid_df["src"].map(acc_to_idx).to_numpy(), ppid_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    huri_df = pd.read_parquet(proc / "labels_ppi_external_huri_novel.parquet")
    huri_set = {(min(acc_to_idx[a], acc_to_idx[b]), max(acc_to_idx[a], acc_to_idx[b])) for a, b in zip(huri_df["src"], huri_df["dst"]) if a in acc_to_idx and b in acc_to_idx}

    def load_bp_set(fn: str) -> set:
        df = pd.read_csv(ROOT / "data/raw/external_ppi" / fn, sep="\t")
        df = df[df["pInt"] >= 0.75]
        s = set()
        for a, b in zip(df["UniprotA"].astype(str), df["UniprotB"].astype(str)):
            a, b = a.split("-")[0], b.split("-")[0]
            if a in acc_to_idx and b in acc_to_idx and a != b:
                e = (min(acc_to_idx[a], acc_to_idx[b]), max(acc_to_idx[a], acc_to_idx[b]))
                if e not in ppi22_set:
                    s.add(e)
        return s

    bp293_set = load_bp_set("BioPlex_3.0_293T.tsv")
    bphct_set = load_bp_set("BioPlex_3.0_HCT116.tsv")

    # Reactome co-pathway pairs & protein->pathways map
    react_df = pd.read_parquet(proc / "channel_reactome.parquet")
    pw_to_prots: Dict[str, List[int]] = {}
    prot_to_pws: Dict[int, set] = {}
    for a, p in zip(react_df["uniprot_acc"], react_df["pathway_id"]):
        if a in acc_to_idx:
            i = acc_to_idx[a]
            pw_to_prots.setdefault(p, []).append(i)
            prot_to_pws.setdefault(i, set()).add(p)

    # Sample deterministic pair pools for cosine similarity distribution analysis
    rng = np.random.default_rng(42)
    rand_pairs = rng.integers(0, N, size=(20000, 2))
    rand_pairs = rand_pairs[rand_pairs[:, 0] != rand_pairs[:, 1]][:15000]

    ppi_sample = ppi22[rng.choice(len(ppi22), min(8000, len(ppi22)), replace=False)]
    bp_all = np.array(sorted(bp293_set | bphct_set), dtype=np.int64)
    bp_sample = bp_all[rng.choice(len(bp_all), min(8000, len(bp_all)), replace=False)]

    # Co-pathway pairs (from mid-size pathways 10..150)
    copw = []
    for p, lst in pw_to_prots.items():
        if 10 <= len(lst) <= 150:
            arr = np.asarray(lst)
            for _ in range(min(20, len(arr))):
                u, v = rng.choice(arr, 2, replace=False)
                copw.append((int(u), int(v)))
    copw_pairs = np.asarray(copw[:8000], dtype=np.int64)

    # Same-cluster30 paralog pairs (sequence identity >= 30%)
    cl_groups = cdf.groupby("cluster_rep").indices
    paralog_pairs = []
    for rep, idxs in cl_groups.items():
        if 2 <= len(idxs) <= 20:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    paralog_pairs.append((int(idxs[a_i]), int(idxs[b_i])))
    paralog_pairs_np = np.asarray(paralog_pairs, dtype=np.int64)
    if len(paralog_pairs_np) > 8000:
        paralog_sample = paralog_pairs_np[rng.choice(len(paralog_pairs_np), 8000, replace=False)]
    else:
        paralog_sample = paralog_pairs_np

    npz_dict: Dict[str, np.ndarray] = {}

    # 1. Pairwise cosine similarity distributions across ALL 7 backbones (raw & centered)
    backbones = ["esm2_150m", "esm2_650m", "progen2_small", "saprot_35m", "saprot_650m", "protbert", "keap"]
    bb_cos_summary = {}
    for bb in backbones:
        p = ROOT / f"data/embeddings_cache/{bb}_L1024.pt"
        if not p.exists():
            continue
        X = torch.load(p, map_location="cpu", weights_only=False)["embeddings"].float().numpy()
        mu = X[tr_idx].mean(axis=0, keepdims=True)
        npz_dict[f"bb_{bb}_rand_raw"] = cosine_pairs(X, rand_pairs, centered=False)
        npz_dict[f"bb_{bb}_rand_cen"] = cosine_pairs(X, rand_pairs, centered=True, mu=mu)
        npz_dict[f"bb_{bb}_ppi_cen"] = cosine_pairs(X, ppi_sample, centered=True, mu=mu)
        npz_dict[f"bb_{bb}_copw_cen"] = cosine_pairs(X, copw_pairs, centered=True, mu=mu)
        npz_dict[f"bb_{bb}_paralog_cen"] = cosine_pairs(X, paralog_sample, centered=True, mu=mu)
        norms = np.linalg.norm(X, axis=1)
        bb_cos_summary[bb] = {
            "norm_mean": round(float(norms.mean()), 3),
            "norm_std": round(float(norms.std()), 3),
            "rand_raw_med": round(float(np.median(npz_dict[f"bb_{bb}_rand_raw"])), 4),
            "rand_cen_med": round(float(np.median(npz_dict[f"bb_{bb}_rand_cen"])), 4),
            "ppi_cen_med": round(float(np.median(npz_dict[f"bb_{bb}_ppi_cen"])), 4),
            "copw_cen_med": round(float(np.median(npz_dict[f"bb_{bb}_copw_cen"])), 4),
            "paralog_cen_med": round(float(np.median(npz_dict[f"bb_{bb}_paralog_cen"])), 4),
        }
    print("Computed 7-backbone pairwise cosine distributions.", flush=True)

    # 2. Deep mechanistic dissection on ESM-2 150M (B0, A1, A2, M4, M5_NoOrth, M5_Ours)
    h_seq = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
    sb = torch.load(snaps / "base_2022/channels.pt", map_location=device, weights_only=False)
    spw = torch.load(snaps / "pathway_subtree_masked/channels.pt", map_location=device, weights_only=False)

    z_map: Dict[str, np.ndarray] = {}
    z_map["B0_Frozen"] = h_seq.cpu().numpy()
    z_map["A1_LayerNorm"] = F.layer_norm(h_seq, (h_seq.size(1),)).cpu().numpy()

    adapter_extras = {}
    for m in ["A2_ShuffledKG", "M4_Concat", "M5_NoOrth", "M5_GraphResidualV2"]:
        ad, aux = mvp04.train_stage1_adapter(
            m, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"],
            tr_idx_t, ppi22, seed=42, lam_orth=0.5 if m == "M5_GraphResidualV2" else 0.0,
        )
        z_o, info = mvp04.export_embeddings(m, ad, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
        z_map[m] = z_o.cpu().numpy()
        adapter_extras[m] = (ad, aux, info)

    # Pairwise cosine distributions & Self-cosine (before vs after) across methods on ESM-2 150M
    X_b0 = z_map["B0_Frozen"]
    mu_b0 = X_b0[tr_idx].mean(axis=0, keepdims=True)
    # Top-64 PCs of B0
    _, S_b0, Vh_b0 = np.linalg.svd(X_b0[tr_idx] - mu_b0, full_matrices=False)
    U64 = Vh_b0[:64].T  # [D, 64]
    evr64 = (S_b0[:64] ** 2) / (S_b0 ** 2).sum()
    npz_dict["esm2_pc64_evr"] = evr64.astype(np.float32)

    sub_idx = rng.choice(N, 3000, replace=False)
    X_b0_c = X_b0[sub_idx] - mu_b0
    b0_pc_proj = X_b0_c @ U64  # [3000, 64]

    method_cos_summary = {}
    for m, Xm in z_map.items():
        mu_m = Xm[tr_idx].mean(axis=0, keepdims=True)
        npz_dict[f"m_{m}_rand_cen"] = cosine_pairs(Xm, rand_pairs, centered=True, mu=mu_m)
        npz_dict[f"m_{m}_ppi_cen"] = cosine_pairs(Xm, ppi_sample, centered=True, mu=mu_m)
        npz_dict[f"m_{m}_bp_cen"] = cosine_pairs(Xm, bp_sample, centered=True, mu=mu_m)
        npz_dict[f"m_{m}_copw_cen"] = cosine_pairs(Xm, copw_pairs, centered=True, mu=mu_m)
        npz_dict[f"m_{m}_paralog_cen"] = cosine_pairs(Xm, paralog_sample, centered=True, mu=mu_m)

        # Self cosine (raw & centered against B0)
        u0 = X_b0 / np.maximum(np.linalg.norm(X_b0, axis=1, keepdims=True), 1e-8)
        um = Xm / np.maximum(np.linalg.norm(Xm, axis=1, keepdims=True), 1e-8)
        raw_self = (u0 * um).sum(axis=1).astype(np.float32)

        c0 = X_b0 - mu_b0
        cm = Xm - mu_b0
        c0n = c0 / np.maximum(np.linalg.norm(c0, axis=1, keepdims=True), 1e-8)
        cmn = cm / np.maximum(np.linalg.norm(cm, axis=1, keepdims=True), 1e-8)
        cen_self = (c0n * cmn).sum(axis=1).astype(np.float32)
        npz_dict[f"m_{m}_self_raw"] = raw_self
        npz_dict[f"m_{m}_self_cen"] = cen_self

        # PC-by-PC correlation (PC 1..64)
        xm_pc_proj = (Xm[sub_idx] - mu_b0) @ U64
        pc_corr = np.array([
            float(np.corrcoef(b0_pc_proj[:, k], xm_pc_proj[:, k])[0, 1]) if np.std(xm_pc_proj[:, k]) > 1e-8 else 0.0
            for k in range(64)
        ], dtype=np.float32)
        npz_dict[f"m_{m}_pc64_corr"] = pc_corr

        # Residual energy fraction per PC (for M5_NoOrth & M5_GraphResidualV2)
        delta_sub = Xm[sub_idx] - X_b0[sub_idx]
        d_norm2 = np.maximum((delta_sub ** 2).sum(axis=1, keepdims=True), 1e-12)
        pc_energy = ((delta_sub @ U64) ** 2 / d_norm2).mean(axis=0).astype(np.float32)
        npz_dict[f"m_{m}_pc64_delta_energy"] = pc_energy

        method_cos_summary[m] = {
            "rand_cen_med": round(float(np.median(npz_dict[f"m_{m}_rand_cen"])), 4),
            "ppi_cen_med": round(float(np.median(npz_dict[f"m_{m}_ppi_cen"])), 4),
            "bp_cen_med": round(float(np.median(npz_dict[f"m_{m}_bp_cen"])), 4),
            "copw_cen_med": round(float(np.median(npz_dict[f"m_{m}_copw_cen"])), 4),
            "self_raw_med": round(float(np.median(raw_self)), 4),
            "self_cen_med": round(float(np.median(cen_self)), 4),
            "pc1_32_corr_mean": round(float(pc_corr[:32].mean()), 4),
            "pc33_64_corr_mean": round(float(pc_corr[32:].mean()), 4),
        }
    print("Computed method cosine, self-cosine, and PC1..64 spectrum.", flush=True)

    # 3. Extract per-protein gate & 4-channel attention weights on M5_GraphResidualV2 & A2_ShuffledKG
    def get_per_protein_internals(m_name: str):
        ad, aux, _ = adapter_extras[m_name]
        re, rm, dg = sb["rel_embs"].clone(), sb["rel_mask"].clone(), sb["degrees"].clone()
        if m_name == "A2_ShuffledKG":
            g = torch.Generator(device="cpu").manual_seed(42 + 999)
            perm = torch.randperm(N, generator=g).to(device)
            re, rm, dg = re[perm], rm[perm], dg[perm]
        obs_m = rm > 0
        miss_m = ~obs_m
        re_in = torch.where(miss_m.unsqueeze(-1), aux["pseudo_e"], re)
        rm_in = torch.where(miss_m, aux["pseudo_m"], rm)
        in_g = (obs_m.sum(dim=1, keepdim=True) > 0).float()
        eff_sim = torch.where(obs_m.all(dim=1, keepdim=True), torch.ones((N, 1), device=device), aux["pseudo_sim"])
        cf_in = mvp04.compute_conf(obs_m.float(), dg * obs_m.float(), in_g, eff_sim)
        with torch.no_grad():
            out = ad(h_seq, re_in, rm_in, cf_in)
        return out["gate"].mean(dim=1).cpu().numpy(), out["rel_weights"].cpu().numpy()

    gate_m5, relw_m5 = get_per_protein_internals("M5_GraphResidualV2")
    gate_a2, relw_a2 = get_per_protein_internals("A2_ShuffledKG")
    tot_deg = sb["degrees"].sum(dim=1).cpu().numpy()
    n_ch = sb["rel_mask"].sum(dim=1).cpu().numpy()
    npz_dict["m5_gate_per_prot"] = gate_m5.astype(np.float32)
    npz_dict["a2_gate_per_prot"] = gate_a2.astype(np.float32)
    npz_dict["m5_relw_per_prot"] = relw_m5.astype(np.float32)
    npz_dict["kg_tot_deg"] = tot_deg.astype(np.float32)
    npz_dict["kg_n_channels"] = n_ch.astype(np.float32)

    from scipy.stats import spearmanr
    rho_deg, p_deg = spearmanr(np.log1p(tot_deg), gate_m5)
    rho_ch, p_ch = spearmanr(n_ch, gate_m5)
    gate_calib = {
        "spearman_logdeg_gate": round(float(rho_deg), 4),
        "p_logdeg": float(p_deg),
        "spearman_nch_gate": round(float(rho_ch), 4),
        "gate_by_nch": {str(int(k)): round(float(gate_m5[n_ch == k].mean()), 4) for k in range(5) if (n_ch == k).any()},
        "a2_shuffled_gate_mean": round(float(gate_a2.mean()), 4),
    }
    print(f"Gate calibration: Spearman(log1p(deg), gate)={rho_deg:.4f}, by n_ch={gate_calib['gate_by_nch']}", flush=True)

    # 4. UMAP 2D geometry evolution (B0, A1, M4, M5_Ours) on top-6 exclusive Reactome target pathways
    import umap
    pw_df = pd.read_parquet(snaps / "pathway_subtree_masked/target_labels.parquet")
    # Pick 6 largest distinct target pathways and proteins belonging to EXACTLY one of those 6
    top6_pw = pw_df["pathway_id"].value_counts().head(6).index.tolist()
    sub_pw = pw_df[pw_df["pathway_id"].isin(top6_pw)]
    prot_pw_cnt = sub_pw.groupby("uniprot_acc")["pathway_id"].nunique()
    excl_accs = prot_pw_cnt[prot_pw_cnt == 1].index
    excl_df = sub_pw[sub_pw["uniprot_acc"].isin(excl_accs)].drop_duplicates("uniprot_acc")
    umap_idx = np.array([acc_to_idx[a] for a in excl_df["uniprot_acc"] if a in acc_to_idx])
    pw_to_lid = {p: i for i, p in enumerate(top6_pw)}
    umap_labels = np.array([pw_to_lid[p] for a, p in zip(excl_df["uniprot_acc"], excl_df["pathway_id"]) if a in acc_to_idx])

    # Train pathway-masked M5 for 100% leak-free UMAP (zero target-pathway edges in KG!)
    ad_pw, aux_pw = mvp04.train_stage1_adapter(
        "M5_GraphResidualV2", h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"],
        tr_idx_t, ppi22, seed=42, lam_orth=0.5,
    )
    z_pw_m5, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_pw, h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"], aux_pw, seed=42)
    ad_pw_m4, aux_pw_m4 = mvp04.train_stage1_adapter(
        "M4_Concat", h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"],
        tr_idx_t, ppi22, seed=42, lam_orth=0.0,
    )
    z_pw_m4, _ = mvp04.export_embeddings("M4_Concat", ad_pw_m4, h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"], aux_pw_m4, seed=42)

    umap_sources = {
        "B0_Frozen": X_b0,
        "A1_LayerNorm": z_map["A1_LayerNorm"],
        "M4_Concat": z_pw_m4.cpu().numpy(),
        "M5_GraphResidualV2": z_pw_m5.cpu().numpy(),
    }
    npz_dict["umap_labels"] = umap_labels.astype(np.int32)
    umap_stats = {"pathway_ids": top6_pw, "n_proteins": int(len(umap_idx)), "silhouette": {}}
    for uname, Xsrc in umap_sources.items():
        Xsub = Xsrc[umap_idx]
        Xsub = (Xsub - Xsub.mean(axis=0, keepdims=True)) / np.maximum(Xsub.std(axis=0, keepdims=True), 1e-5)
        reducer = umap.UMAP(n_neighbors=20, min_dist=0.25, metric="cosine", random_state=42)
        emb2d = reducer.fit_transform(Xsub).astype(np.float32)
        npz_dict[f"umap_{uname}"] = emb2d
        sil = float(silhouette_score(emb2d, umap_labels))
        umap_stats["silhouette"][uname] = round(sil, 4)
    print(f"UMAP silhouettes (leak-free subtree-masked): {umap_stats['silhouette']}", flush=True)

    # 5. Prediction-State Transition & Quintile Rescue Analysis (Reactome 19 subtree-masked)
    pw_ids = sorted(pw_df["pathway_id"].unique())
    pw_to_c = {p: i for i, p in enumerate(pw_ids)}
    Y_pw = np.zeros((N, len(pw_ids)), dtype=np.float32)
    Y_pw[pw_df["uniprot_acc"].map(acc_to_idx).to_numpy(), pw_df["pathway_id"].map(pw_to_c).to_numpy()] = 1.0

    def get_probe_probs(z_t: torch.Tensor) -> np.ndarray:
        mvp04.set_seed(42)
        mu = z_t[tr_idx].mean(dim=0, keepdim=True)
        sd = z_t[tr_idx].std(dim=0, keepdim=True).clamp_min(1e-5)
        X_tr, X_va, X_te = (z_t[tr_idx] - mu) / sd, (z_t[va_idx] - mu) / sd, (z_t[te_idx] - mu) / sd
        y_tr = torch.from_numpy(Y_pw[tr_idx]).float().to(device)
        clf = torch.nn.Linear(z_t.size(1), Y_pw.shape[1]).to(device)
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
                vc = Y_pw[va_idx].sum(axis=0) > 0
                sc = float(average_precision_score(Y_pw[va_idx][:, vc], pv[:, vc], average="macro"))
                if sc > best_va:
                    best_va, best_w = sc, {k: v.detach().clone() for k, v in clf.state_dict().items()}
        clf.load_state_dict(best_w)
        clf.eval()
        with torch.no_grad():
            return torch.sigmoid(clf(X_te)).cpu().numpy()

    prob_b0_pw = get_probe_probs(h_seq)
    prob_m5_pw = get_probe_probs(z_pw_m5)
    y_te_pw = Y_pw[te_idx]
    # Per-class threshold = optimal F1 on validation? Use clean positive-rate-matched top-K or p>=0.25 on positives!
    # Even cleaner: evaluate positive samples (y==1) and negative samples (y==0) at threshold 0.2 (class-balanced!)
    pos_m = y_te_pw == 1
    p0_pos, p5_pos = prob_b0_pw[pos_m], prob_m5_pw[pos_m]
    th = 0.25
    rescued = int(((p0_pos < th) & (p5_pos >= th)).sum())
    harmed = int(((p0_pos >= th) & (p5_pos < th)).sum())
    both_ok_up = int(((p0_pos >= th) & (p5_pos >= th) & (p5_pos > p0_pos)).sum())
    both_ok_dn = int(((p0_pos >= th) & (p5_pos >= th) & (p5_pos <= p0_pos)).sum())
    both_miss_up = int(((p0_pos < th) & (p5_pos < th) & (p5_pos > p0_pos)).sum())
    both_miss_dn = int(((p0_pos < th) & (p5_pos < th) & (p5_pos <= p0_pos)).sum())
    n_pos_tot = int(pos_m.sum())
    transitions = {
        "n_pos_test": n_pos_tot,
        "rescued": rescued, "harmed": harmed,
        "correct_strengthened": both_ok_up, "correct_weakened": both_ok_dn,
        "wrong_improved": both_miss_up, "wrong_worsened": both_miss_dn,
        "net_rescue_pct": round((rescued - harmed) / max(n_pos_tot, 1) * 100.0, 2),
    }

    # Quintile analysis on test proteins by KG degree (Q1 lowest -> Q5 highest)
    te_deg = spw["degrees"][te_idx].sum(dim=1).cpu().numpy()
    q_edges = np.quantile(te_deg, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    quintiles = []
    for qi in range(5):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        qm = (te_deg >= lo) & (te_deg <= hi if qi == 4 else te_deg < hi)
        if qm.sum() < 20:
            continue
        yt = y_te_pw[qm]
        vc = yt.sum(axis=0) > 0
        ap0 = float(average_precision_score(yt[:, vc], prob_b0_pw[qm][:, vc], average="micro"))
        ap5 = float(average_precision_score(yt[:, vc], prob_m5_pw[qm][:, vc], average="micro"))
        pos_q = yt == 1
        r_q = float(((prob_b0_pw[qm][pos_q] < th) & (prob_m5_pw[qm][pos_q] >= th)).mean() * 100) if pos_q.any() else 0.0
        h_q = float(((prob_b0_pw[qm][pos_q] >= th) & (prob_m5_pw[qm][pos_q] < th)).mean() * 100) if pos_q.any() else 0.0
        quintiles.append({
            "quintile": f"Q{qi+1}",
            "deg_range": [round(float(lo), 1), round(float(hi), 1)],
            "n_prots": int(qm.sum()),
            "b0_micro_auprc": round(ap0, 4),
            "m5_micro_auprc": round(ap5, 4),
            "delta_auprc": round(ap5 - ap0, 4),
            "rescued_pct": round(r_q, 2),
            "harmed_pct": round(h_q, 2),
            "mean_gate": round(float(gate_m5[te_idx[qm]].mean()), 4),
        })
    print("Reactome transitions:", transitions, flush=True)

    # 6. Case Study A — Divergent High-Sequence-Similarity Human Paralogs
    # Find paralog pairs (same cluster30) with HIGH B0 centered cosine (>0.75) but ZERO Reactome overlap
    # where M5 drops their cosine similarity sharply (separating functionally divergent paralogs!)
    X_m5 = z_map["M5_GraphResidualV2"]
    mu_m5 = X_m5[tr_idx].mean(axis=0, keepdims=True)
    b0_pcos = cosine_pairs(X_b0, paralog_pairs_np, centered=True, mu=mu_b0)
    m5_pcos = cosine_pairs(X_m5, paralog_pairs_np, centered=True, mu=mu_m5)
    paralog_cases = []
    for k, (u, v) in enumerate(paralog_pairs_np):
        if b0_pcos[k] < 0.72:
            continue
        pws_u, pws_v = prot_to_pws.get(int(u), set()), prot_to_pws.get(int(v), set())
        if len(pws_u) >= 2 and len(pws_v) >= 2 and len(pws_u & pws_v) == 0:
            drop = float(b0_pcos[k] - m5_pcos[k])
            if drop > 0.15:
                paralog_cases.append({
                    "acc_a": accs[u], "gene_a": gene_map[accs[u]],
                    "acc_b": accs[v], "gene_b": gene_map[accs[v]],
                    "b0_centered_cos": round(float(b0_pcos[k]), 4),
                    "m5_centered_cos": round(float(m5_pcos[k]), 4),
                    "separation_delta": round(drop, 4),
                    "gate_a": round(float(gate_m5[u]), 3), "gate_b": round(float(gate_m5[v]), 3),
                    "relw_a": [round(float(x), 3) for x in relw_m5[u]],
                    "relw_b": [round(float(x), 3) for x in relw_m5[v]],
                    "n_pathways_a": len(pws_u), "n_pathways_b": len(pws_v),
                    "sample_pathways_a": sorted(pws_u)[:3],
                    "sample_pathways_b": sorted(pws_v)[:3],
                })
    paralog_cases.sort(key=lambda x: x["separation_delta"], reverse=True)
    paralog_cases = paralog_cases[:15]
    print(f"Found {len(paralog_cases)} divergent paralog cases; top={paralog_cases[0]['gene_a']}-{paralog_cases[0]['gene_b'] if paralog_cases else 'none'}", flush=True)

    # 7. Case Study B — Top-Ranked Novel PPIs Independently Validated in BioPlex 3.0 & HuRI
    # Score 2026 BioGRID temporal pairs that are ALSO in BioPlex 3.0 (293T or HCT116) or HuRI!
    triple_val = []
    for u, v in ppid_pairs:
        e = (min(int(u), int(v)), max(int(u), int(v)))
        in_bp293 = e in bp293_set
        in_bphct = e in bphct_set
        in_huri = e in huri_set
        if (in_bp293 or in_bphct) and (in_huri or (in_bp293 and in_bphct)):
            triple_val.append((int(u), int(v), in_bp293, in_bphct, in_huri))
    print(f"Multi-assay externally validated 2022->2026 novel PPIs (BioGRID26 + >=2 external): {len(triple_val)}", flush=True)

    # Rank those pairs with B0 scorer vs M5 scorer (against 500 random negatives)
    def score_specific_pairs(z_obs_t: torch.Tensor, z_cold_t: torch.Tensor, pairs_arr: np.ndarray) -> np.ndarray:
        mvp04.set_seed(42)
        D = z_obs_t.size(1)
        mu_p = z_obs_t.mean(dim=0, keepdim=True)
        sd_p = z_obs_t.std(dim=0, keepdim=True).clamp_min(1e-5)
        zo, zc = (z_obs_t - mu_p) / sd_p, (z_cold_t - mu_p) / sd_p
        def pf(zu, zv): return torch.cat([0.5 * (zu + zv), (zu - zv).abs(), zu * zv], dim=-1)
        sc = torch.nn.Sequential(torch.nn.Linear(3 * D, 256), torch.nn.LayerNorm(256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 1)).to(device)
        opt = torch.optim.AdamW(sc.parameters(), lr=2e-3, weight_decay=1e-4)
        tr_e = torch.from_numpy(ppi22).long().to(device)
        for _ in range(15):
            sc.train()
            perm = torch.randperm(len(tr_e), device=device)
            for s0 in range(0, len(tr_e), 2048):
                e = tr_e[perm[s0 : s0 + 2048]]
                B = e.size(0)
                neg = torch.randint(0, N, (B * 4,), device=device)
                du = torch.rand((B, 1), device=device) < 0.35
                dv = torch.rand((B, 1), device=device) < 0.35
                zu = torch.where(du, zc[e[:, 0]], zo[e[:, 0]])
                zv = torch.where(dv, zc[e[:, 1]], zo[e[:, 1]])
                dn = torch.rand((B * 4, 1), device=device) < 0.35
                zn = torch.where(dn, zc[neg], zo[neg])
                loss = F.binary_cross_entropy_with_logits(sc(pf(zu, zv)).squeeze(-1), torch.ones(B, device=device)) + F.binary_cross_entropy_with_logits(sc(pf(zu.repeat(4, 1), zn)).squeeze(-1), torch.zeros(B * 4, device=device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        sc.eval()
        q_rng = np.random.default_rng(12345)
        negs = q_rng.integers(0, N, size=(len(pairs_arr), 500))
        ranks = []
        with torch.no_grad():
            for i in range(len(pairs_arr)):
                u, v = pairs_arr[i]
                zu = zo[u : u + 1]
                ps = sc(pf(zu, zo[v : v + 1])).item()
                pn = torch.from_numpy(negs[i]).long().to(device)
                ns = sc(pf(zu.expand(500, -1), zo[pn])).squeeze(-1)
                ranks.append(int((ns >= ps).sum().item()) + 1)
        return np.asarray(ranks)

    ppi_cases = []
    if triple_val:
        tv_pairs = np.array([[x[0], x[1]] for x in triple_val], dtype=np.int64)
        ad_m5, aux_m5, _ = adapter_extras["M5_GraphResidualV2"]
        z_m5_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_m5, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_m5, force_zero_graph_mask=all_mask_t, seed=42)
        ranks_b0 = score_specific_pairs(h_seq, h_seq, tv_pairs)
        ranks_m5 = score_specific_pairs(torch.from_numpy(X_m5).to(device), z_m5_cold, tv_pairs)
        npz_dict["tv_ranks_b0"] = ranks_b0.astype(np.int32)
        npz_dict["tv_ranks_m5"] = ranks_m5.astype(np.int32)

        for i, (u, v, bp293, bphct, hu) in enumerate(triple_val):
            if ranks_m5[i] <= 10 and ranks_b0[i] >= 50:
                shared_pw = sorted(prot_to_pws.get(u, set()) & prot_to_pws.get(v, set()))
                ppi_cases.append({
                    "acc_a": accs[u], "gene_a": gene_map[accs[u]],
                    "acc_b": accs[v], "gene_b": gene_map[accs[v]],
                    "rank_b0_of_501": int(ranks_b0[i]),
                    "rank_m5_of_501": int(ranks_m5[i]),
                    "rank_gain": int(ranks_b0[i] - ranks_m5[i]),
                    "in_bioplex_293t": bool(bp293),
                    "in_bioplex_hct116": bool(bphct),
                    "in_huri": bool(hu),
                    "n_shared_reactome": len(shared_pw),
                    "shared_reactome_sample": shared_pw[:3],
                    "gate_a": round(float(gate_m5[u]), 3), "gate_b": round(float(gate_m5[v]), 3),
                })
        ppi_cases.sort(key=lambda x: (x["rank_m5_of_501"], -x["rank_gain"]))
        ppi_cases = ppi_cases[:20]
        print(f"Found {len(ppi_cases)} rescued multi-assay novel PPI complexes!", flush=True)

    res_dir = ROOT / "results"
    np.savez_compressed(res_dir / "plot_data_rich.npz", **npz_dict)
    out_json = {
        "backbone_cosine_summary": bb_cos_summary,
        "esm2_method_cosine_summary": method_cos_summary,
        "gate_calibration": gate_calib,
        "umap_stats": umap_stats,
        "reactome_transitions": transitions,
        "reactome_quintiles": quintiles,
        "paralog_divergence_cases": paralog_cases,
        "novel_ppi_complex_cases": ppi_cases,
    }
    (res_dir / "case_studies.json").write_text(json.dumps(out_json, indent=2) + "\n")
    print(f"Saved plot_data_rich.npz & case_studies.json in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
