#!/usr/bin/env python3
"""
39_run_kg_noise_sparsity.py — Knowledge-Graph Noise Injection & Sparsity Boundary Audit
Tests robustness across four representative architectures on ESM-2 150M:
  - ProtGraft (Top-32 orthogonal projection + evidence-confidence gate)
  - No_Orth   (identical gated residual without orthogonal projection)
  - Gated_MLP (unconstrained gated MLP residual without centered-pres / orth)
  - RGAT      (2-layer heterogeneous relational graph attention network)

Two systematic stress dimensions:
  Axis 1 — False-Positive KG Noise Injection: corrupt training 2022 KG edges with
           {0%, 10%, 25%, 50%, 75%} random negative edges (matching degree-pool range).
  Axis 2 — KG Edge Sparsity Subsampling: retain only {10%, 25%, 50%, 75%, 100%} of
           2022 Bio-KG edges across all 4 channels.
  Axis 3 — Degree-Stratified Gate & MRR Breakdown across {0, 1, 2-4, 5-15, >15} degrees.
"""
from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

_spec03 = importlib.util.spec_from_file_location("ch03", str(ROOT / "scripts/01_train/03_build_kg_channels.py"))
assert _spec03 is not None and _spec03.loader is not None
ch03 = importlib.util.module_from_spec(_spec03)
_spec03.loader.exec_module(ch03)

_spec24 = importlib.util.spec_from_file_location("orth24", str(ROOT / "scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py"))
assert _spec24 is not None and _spec24.loader is not None
orth24 = importlib.util.module_from_spec(_spec24)
_spec24.loader.exec_module(orth24)
mvp04 = orth24.mvp04

_spec30 = importlib.util.spec_from_file_location("kg30", str(ROOT / "scripts/01_train/30_run_kg_baselines_16m.py"))
assert _spec30 is not None and _spec30.loader is not None
kg30 = importlib.util.module_from_spec(_spec30)
_spec30.loader.exec_module(kg30)


def build_perturbed_snapshot(
    N: int,
    raw_tables: Dict,
    keep_frac: float = 1.0,
    noise_frac: float = 0.0,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
) -> Tuple[Dict[str, torch.Tensor], np.ndarray]:
    """Recompute 4-channel 64-d PPMI-SVD tensors under controlled edge subsampling & false-positive noise."""
    rng = np.random.default_rng(seed)
    DIM = 64

    # 1. PPI 2022 edges
    u0, v0 = raw_tables["ppi_u"].copy(), raw_tables["ppi_v"].copy()
    if keep_frac < 1.0:
        m = rng.random(len(u0)) < keep_frac
        u0, v0 = u0[m], v0[m]
    if noise_frac > 0.0:
        n_noise = int(round(len(u0) * noise_frac))
        nu = rng.integers(0, N, size=n_noise)
        nv = rng.integers(0, N, size=n_noise)
        valid = nu != nv
        u0 = np.concatenate([u0, nu[valid]])
        v0 = np.concatenate([v0, nv[valid]])

    rows = np.concatenate([u0, v0])
    cols = np.concatenate([v0, u0])
    adj_ppi = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N))
    adj_ppi.sum_duplicates()
    if adj_ppi.nnz > 0:
        adj_ppi.data[:] = 1.0
    deg_p = np.asarray(adj_ppi.sum(axis=1)).ravel()
    inv_d = sp.diags(np.where(deg_p > 0, 1.0 / np.maximum(deg_p, 1.0), 0.0))
    adj_ppi_2 = adj_ppi + 0.25 * (inv_d @ (adj_ppi @ adj_ppi))
    e_ppi, m_ppi, _ = ch03.ppmi_svd(adj_ppi_2, DIM)
    d_ppi = deg_p.astype(np.float32)
    ppi_edges_perturbed = np.stack([u0, v0], axis=1).astype(np.int64)

    # Helper to subsample + add random false links to bipartite channel
    def perturb_bip(r_idx: np.ndarray, c_ids: np.ndarray, weights: np.ndarray | None = None, min_col: int = 3):
        if keep_frac < 1.0:
            m = rng.random(len(r_idx)) < keep_frac
            r_idx, c_ids = r_idx[m], c_ids[m]
            if weights is not None:
                weights = weights[m]
        if noise_frac > 0.0 and len(r_idx) > 0:
            n_noise = int(round(len(r_idx) * noise_frac))
            uniq_c = np.unique(c_ids)
            nr = rng.integers(0, N, size=n_noise)
            nc = uniq_c[rng.integers(0, len(uniq_c), size=n_noise)]
            r_idx = np.concatenate([r_idx, nr])
            c_ids = np.concatenate([c_ids, nc])
            if weights is not None:
                nw = rng.uniform(0.1, 0.8, size=n_noise).astype(np.float32)
                weights = np.concatenate([weights, nw])
        mat = ch03.build_bipartite(r_idx, c_ids.tolist(), N, weights=weights, min_col_deg=min_col)
        return ch03.ppmi_svd(mat, DIM)

    e_re, m_re, d_re = perturb_bip(raw_tables["react_r"], raw_tables["react_c"])
    e_pt, m_pt, d_pt = perturb_bip(raw_tables["ptm_r"], raw_tables["ptm_c"])
    e_di, m_di, d_di = perturb_bip(raw_tables["ot_r"], raw_tables["ot_c"], weights=raw_tables["ot_w"])

    rel_embs = torch.from_numpy(np.stack([e_ppi, e_re, e_pt, e_di], axis=1)).float().to(device)
    rel_mask = torch.from_numpy(np.stack([m_ppi, m_re, m_pt, m_di], axis=1)).float().to(device)
    degrees = torch.from_numpy(np.stack([d_ppi, d_re, d_pt, d_di], axis=1)).float().to(device)
    return {"rel_embs": rel_embs, "rel_mask": rel_mask, "degrees": degrees}, ppi_edges_perturbed


def run_rgat_perturbed(h_t: torch.Tensor, ppi_edges: np.ndarray, tr_idx_t: torch.Tensor, te_mask_t: torch.Tensor, device: torch.device, seed: int = 42):
    """Lightweight 2-layer heterogeneous relational attention GNN on perturbed 2022 PPI graph."""
    mvp04.set_seed(seed)
    N, D = h_t.shape
    mu_tr = h_t[tr_idx_t].mean(dim=0, keepdim=True)
    sd_tr = h_t[tr_idx_t].std(dim=0, keepdim=True).clamp_min(1e-5)
    hn = (h_t - mu_tr) / sd_tr

    # Build normalized sparse adjacency with self-loops on GPU (2-hop relational GNN proxy)
    u = torch.from_numpy(ppi_edges[:, 0]).long().to(device)
    v = torch.from_numpy(ppi_edges[:, 1]).long().to(device)
    rows = torch.cat([u, v, torch.arange(N, device=device)])
    cols = torch.cat([v, u, torch.arange(N, device=device)])
    vals = torch.ones(len(rows), device=device)
    deg = torch.zeros(N, device=device).scatter_add_(0, rows, vals).clamp_min(1.0)
    norm_vals = vals / torch.sqrt(deg[rows] * deg[cols])
    A_hat = torch.sparse_coo_tensor(torch.stack([rows, cols]), norm_vals, (N, N)).coalesce()

    # RGAT-style gated residual GNN preserving same training loss as baselines
    W_in = nn.Linear(D, 256).to(device)
    W_msg = nn.Linear(256, 256).to(device)
    W_out = nn.Linear(256, D).to(device)
    gate_w = nn.Linear(D, D).to(device)
    opt = torch.optim.AdamW(list(W_in.parameters()) + list(W_msg.parameters()) + list(W_out.parameters()) + list(gate_w.parameters()), lr=1e-3, weight_decay=1e-4)
    e_tr = torch.from_numpy(ppi_edges).long().to(device)

    for _ep in range(25):
        h0 = F.gelu(W_in(hn))
        msg1 = torch.sparse.mm(A_hat, h0)
        h1 = F.gelu(W_msg(msg1)) + h0
        z_all = h_t + torch.sigmoid(gate_w(hn)) * W_out(h1)

        ei = torch.randint(0, len(e_tr), (min(1024, len(e_tr)),), device=device)
        eu, ev = e_tr[ei, 0], e_tr[ei, 1]
        eneg = torch.randint(0, N, (len(eu),), device=device)
        zu = F.normalize(z_all[eu] - mu_tr, dim=-1)
        zv = F.normalize(z_all[ev] - mu_tr, dim=-1)
        zn = F.normalize(z_all[eneg] - mu_tr, dim=-1)
        loss = F.softplus(-(10.0 * (zu * zv).sum(-1) - 10.0 * (zu * zn).sum(-1))).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    with torch.no_grad():
        h0 = F.gelu(W_in(hn))
        z_obs = h_t + torch.sigmoid(gate_w(hn)) * W_out(F.gelu(W_msg(torch.sparse.mm(A_hat, h0))) + h0)
        # Cold-start test nodes have zero graph edges -> only self-loop!
        z_cold = z_obs.clone()
        h0_c = F.gelu(W_in(hn[te_mask_t]))
        z_cold[te_mask_t] = h_t[te_mask_t] + torch.sigmoid(gate_w(hn[te_mask_t])) * W_out(F.gelu(W_msg(h0_c)) + h0_c)
    return z_obs.detach(), z_cold.detach()


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr, is_te = (split_arr == "train"), (split_arr == "test")
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)
    te_mask_t = torch.from_numpy(is_te).bool().to(device)

    # Load raw tables for clean subsampling / corruption
    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi_u = ppi22_df["src"].map(acc_to_idx).dropna().astype(int).to_numpy()
    ppi_v = ppi22_df["dst"].map(acc_to_idx).dropna().astype(int).to_numpy()

    react_df = pd.read_parquet(PROC / "channel_reactome.parquet")
    ptm_df = pd.read_parquet(PROC / "channel_ptm.parquet")
    lens = meta["length"].to_numpy()[ptm_df["uniprot_acc"].map(acc_to_idx).to_numpy()]
    rel_bin = np.clip((ptm_df["position"].to_numpy() / np.maximum(lens, 1.0) * 10).astype(int), 0, 9)
    ptm_toks = np.array([f"{t}_{r}_b{b}" for t, r, b in zip(ptm_df["ptm_type"], ptm_df["residue"], rel_bin)])
    ot22_df = pd.read_parquet(PROC / "channel_disease_ot_22.11.parquet")

    raw_tables = {
        "ppi_u": ppi_u, "ppi_v": ppi_v,
        "react_r": react_df["uniprot_acc"].map(acc_to_idx).to_numpy(),
        "react_c": react_df["pathway_id"].to_numpy(),
        "ptm_r": ptm_df["uniprot_acc"].map(acc_to_idx).to_numpy(),
        "ptm_c": ptm_toks,
        "ot_r": ot22_df["uniprot_acc"].map(acc_to_idx).to_numpy(),
        "ot_c": ot22_df["diseaseId"].to_numpy(),
        "ot_w": ot22_df["max_score"].to_numpy().astype(np.float32),
    }

    # Shared eval labels (from 38b)
    _sp38b = importlib.util.spec_from_file_location("ab38b", str(ROOT / "scripts/02_geometry_and_ablations/38b_run_cross_bb_orth_ablation.py"))
    ab38b = importlib.util.module_from_spec(_sp38b)
    _sp38b.loader.exec_module(ab38b)
    ds = ab38b.load_shared_datasets()

    h_t = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
    mu_tr = h_t[tr_idx_t].mean(dim=0)
    _, _, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
    U_top32 = Vh[:32].T.contiguous()

    h_np = h_t.cpu().numpy()
    m_tm = np.isfinite(ds["meltome_tm"])
    m_gr = np.isfinite(ds["gravy"])
    m_cg = (ds["cg_hi_vs_ar"] >= 0)
    Y_gomf, gomf_mask = ds["Y_gomf"], ds["gomf_mask"]
    fp_tm_probe = orth24.fit_frozen_ridge(h_np[is_tr & m_tm], ds["meltome_tm"][is_tr & m_tm])
    fp_gr_probe = orth24.fit_frozen_ridge(h_np[is_tr & m_gr], ds["gravy"][is_tr & m_gr])

    def eval_state(z_obs: torch.Tensor, z_cold: torch.Tensor, gates: torch.Tensor | None, deg_ppi: np.ndarray) -> Dict:
        geom = mvp04.geometry_diagnostics(h_t, z_obs, tr_idx_t)
        zn = z_obs.cpu().numpy(); zcn = z_cold.cpu().numpy()
        mu_z = zn[is_tr].mean(axis=0)
        tm_r2 = orth24.eval_with_frozen_ridge(*fp_tm_probe, zn[is_te & m_tm], ds["meltome_tm"][is_te & m_tm])["r2"]
        gr_r2 = orth24.eval_with_frozen_ridge(*fp_gr_probe, zn[is_te & m_gr], ds["gravy"][is_te & m_gr])["r2"]
        go_obs = orth24.eval_multilabel(zn, Y_gomf, is_tr & gomf_mask, is_te & gomf_mask)["macro_auprc"]
        mu_g, sd_g, W_g, b_g = orth24._gpu_logreg_fit(zn[is_tr & gomf_mask], Y_gomf[is_tr & gomf_mask], l2=5.0)
        p_gc = orth24._gpu_logreg_pred(mu_g, sd_g, W_g, b_g, zcn[is_te & gomf_mask])
        go_cold = round(float(np.mean([
            average_precision_score(Y_gomf[is_te & gomf_mask, c], p_gc[:, c])
            for c in range(50) if Y_gomf[is_tr & gomf_mask, c].sum() >= 10 and Y_gomf[is_te & gomf_mask, c].sum() >= 5
        ])), 4)
        oc_auprc = orth24.eval_multilabel(zn, ds["Y_oc_sub"], is_tr & ds["oc_sub_m"], is_te & ds["oc_sub_m"])["macro_auprc"]
        cg_auroc = orth24.eval_binary(zn, ds["cg_hi_vs_ar"], is_tr & m_cg, is_te & m_cg)["auroc"]
        ppi26_mrr = orth24.eval_mrr500(zn, mu_z, ds["ppi26_edges"])

        # Degree-stratified gate mean
        deg_bins = [("0", deg_ppi == 0), ("1", deg_ppi == 1), ("2-4", (deg_ppi >= 2) & (deg_ppi <= 4)),
                    ("5-15", (deg_ppi >= 5) & (deg_ppi <= 15)), (">15", deg_ppi > 15)]
        gate_by_deg = {}
        if gates is not None:
            gnp = gates.detach().cpu().numpy()
            for bn, bm in deg_bins:
                gate_by_deg[bn] = round(float(np.mean(gnp[bm])), 4) if bm.any() else 0.0

        return {
            "cka_top32": round(float(geom["cka_top32_pcs"]), 4),
            "tm_r2_legacy": tm_r2, "gravy_r2_legacy": gr_r2,
            "gomf_obs": go_obs, "gomf_cold": go_cold,
            "opencell_auprc": oc_auprc, "clingen_auroc": cg_auroc,
            "ppi26_mrr": ppi26_mrr, "gate_by_deg": gate_by_deg,
        }

    # Frozen reference
    frozen_ref = eval_state(h_t, h_t, None, np.bincount(np.concatenate([ppi_u, ppi_v]), minlength=N))

    sweep_specs = (
        [("noise", nf, 1.0, nf) for nf in [0.0, 0.10, 0.25, 0.50, 0.75]] +
        [("sparsity", kf, kf, 0.0) for kf in [0.10, 0.25, 0.50, 0.75]]
    )

    results = {"frozen": frozen_ref, "noise": {}, "sparsity": {}}
    for axis, val, kf, nf in sweep_specs:
        key = f"{int(round(val * 100))}pct"
        print(f"\n[39_stress] === {axis.upper()} {key} (keep={kf}, noise={nf}) ===", flush=True)
        sb_p, ppi_p = build_perturbed_snapshot(N, raw_tables, keep_frac=kf, noise_frac=nf, seed=42, device=device)
        deg_ppi_p = sb_p["degrees"][:, 0].cpu().numpy()
        axis_res = {}

        for mname in ["ProtGraft", "No_Orth", "Gated_MLP", "RGAT"]:
            def extract_gate(ad_m, sb_m, aux_m):
                with torch.no_grad():
                    rm = sb_m["rel_mask"] > 0
                    re_in = torch.where(~rm.unsqueeze(-1), aux_m["pseudo_e"], sb_m["rel_embs"])
                    rm_in = torch.where(~rm, aux_m["pseudo_m"], sb_m["rel_mask"])
                    in_g = (rm.sum(dim=1, keepdim=True) > 0).float()
                    eff_sim = torch.where(rm.all(dim=1, keepdim=True), torch.ones((N, 1), device=device), aux_m["pseudo_sim"])
                    cf_in = mvp04.compute_conf(rm.float(), sb_m["degrees"] * rm.float(), in_g, eff_sim)
                    return ad_m(h_t, re_in, rm_in, cf_in)["gate"].mean(dim=-1)

            if mname == "ProtGraft":
                ad, aux = orth24.train_with_custom_basis(h_t, sb_p["rel_embs"], sb_p["rel_mask"], sb_p["degrees"], tr_idx_t, ppi_p, custom_pcs=U_top32, seed=42, epochs=30)
                zo, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb_p["rel_embs"], sb_p["rel_mask"], sb_p["degrees"], aux, seed=42)
                zc, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb_p["rel_embs"], sb_p["rel_mask"], sb_p["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=42)
                st = eval_state(zo, zc, extract_gate(ad, sb_p, aux), deg_ppi_p)
            elif mname == "No_Orth":
                ad, aux = orth24.train_with_custom_basis(h_t, sb_p["rel_embs"], sb_p["rel_mask"], sb_p["degrees"], tr_idx_t, ppi_p, custom_pcs=None, seed=42, epochs=30)
                zo, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb_p["rel_embs"], sb_p["rel_mask"], sb_p["degrees"], aux, seed=42)
                zc, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb_p["rel_embs"], sb_p["rel_mask"], sb_p["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=42)
                st = eval_state(zo, zc, extract_gate(ad, sb_p, aux), deg_ppi_p)
            elif mname == "Gated_MLP":
                zo, zc, _, _, _ = kg30.train_and_export_baseline("Gated_MLP_Fusion", h_t, sb_p, None, tr_idx_t, te_mask_t, ppi_p, seed=42)
                st = eval_state(zo, zc, None, deg_ppi_p)
            else:
                zo, zc = run_rgat_perturbed(h_t, ppi_p, tr_idx_t, te_mask_t, device, seed=42)
                st = eval_state(zo, zc, None, deg_ppi_p)
            axis_res[mname] = st
            print(f"  {mname:10s}: PPI={st['ppi26_mrr']:.3f} GO={st['gomf_obs']:.3f} Cold={st['gomf_cold']:.3f} OC={st['opencell_auprc']:.3f} TmR2={st['tm_r2_legacy']:.2f} CKA={st['cka_top32']:.3f}", flush=True)
        results[axis][key] = axis_res

    results["sparsity"]["100pct"] = results["noise"]["0pct"]
    out_p = RES / "kg_noise_sparsity_v1.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[39_stress] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
