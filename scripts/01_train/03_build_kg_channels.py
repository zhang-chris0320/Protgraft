#!/usr/bin/env python3
"""
03_build_kg_channels.py — Construct deterministic, leakage-free, 4-channel
disentangled KG node embeddings (PPI, Reactome, PTM, Disease) using PPMI +
Truncated SVD (NetMF-style closed-form spectral embeddings, 64d per channel).

Builds strictly task-isolated snapshots:
  1. base_2022              : PPI(2022) + Reactome + PTM(2021) + Disease(OT 22.11)
                              (used for PPI temporal 2022->2026 & GO-MF intrinsic control)
  2. disease_cross_scale    : PPI(2022) + Reactome + PTM(2021) + ZERO Disease channel!
                              (strictly molecular-layer KG -> predicts clinical Open Targets)
  3. pathway_subtree_masked : PPI(2022) + Reactome(19 targets + 164 subtree REMOVED!) + PTM + Disease(22.11)
                              (strictly predicts 19 Reactome target pathways)
"""

from __future__ import annotations
import os

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD

CHANNEL_NAMES = ["ppi", "reactome", "ptm", "disease"]
DIM = 64
SEED = 42


def ppmi_svd(mat: sp.csr_matrix, dim: int = DIM) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute row embeddings [N, dim] from sparse incidence/adjacency matrix [N, M]
    using Shifted PPMI weighting + TruncatedSVD.
    Returns: (embs [N, dim] L2-normalized, mask [N] in {0,1}, degrees [N]).
    """
    n = mat.shape[0]
    mat = mat.tocsr().astype(np.float32)
    mat.sum_duplicates()
    deg_r = np.asarray(mat.sum(axis=1)).ravel()
    deg_c = np.asarray(mat.sum(axis=0)).ravel()
    mask = (deg_r > 0).astype(np.float32)
    total = float(deg_r.sum())
    if total == 0 or mat.nnz < dim:
        return np.zeros((n, dim), dtype=np.float32), mask, deg_r

    # Compute PPMI: max(0, log( (A_ij * total) / (deg_r[i] * deg_c[j]) ))
    coo = mat.tocoo()
    denom = np.maximum(deg_r[coo.row] * deg_c[coo.col], 1e-8)
    pmi = np.log(np.maximum(coo.data * total / denom, 1e-8))
    ppmi_vals = np.maximum(pmi, 0.0).astype(np.float32)
    ppmi = sp.csr_matrix((ppmi_vals, (coo.row, coo.col)), shape=mat.shape)
    ppmi.eliminate_zeros()

    k = min(dim, min(ppmi.shape) - 1)
    if k <= 1 or ppmi.nnz < k:
        return np.zeros((n, dim), dtype=np.float32), mask, deg_r

    svd = TruncatedSVD(n_components=k, random_state=SEED, n_iter=7)
    U = svd.fit_transform(ppmi).astype(np.float32)
    if k < dim:
        U = np.pad(U, ((0, 0), (0, dim - k)))
    # L2-normalize non-zero rows
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    nz = (norms.ravel() > 1e-8) & (mask > 0)
    U[nz] = U[nz] / norms[nz]
    U[~nz] = 0.0
    mask = nz.astype(np.float32)
    return U, mask, deg_r


def build_bipartite(src_idx: np.ndarray, dst_ids: List[str], n_rows: int, weights: np.ndarray | None = None, min_col_deg: int = 2) -> sp.csr_matrix:
    if len(src_idx) == 0:
        return sp.csr_matrix((n_rows, 1), dtype=np.float32)
    uniq, col_idx = np.unique(dst_ids, return_inverse=True)
    if weights is None:
        w = np.ones(len(src_idx), dtype=np.float32)
    else:
        w = weights.astype(np.float32)
    mat = sp.csr_matrix((w, (src_idx, col_idx)), shape=(n_rows, len(uniq)))
    mat.sum_duplicates()
    if min_col_deg > 1:
        col_deg = np.asarray((mat > 0).sum(axis=0)).ravel()
        keep = col_deg >= min_col_deg
        if keep.sum() > 0:
            mat = mat[:, keep]
    return mat


def main() -> None:
    root = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
    proc = root / "data/processed"
    snaps = root / "data/kg_snapshots"
    snaps.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(proc / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    n = len(accs)
    print(f"Building 64d PPMI-SVD disentangled KG channels for N={n:,} proteins...")

    t0 = time.time()

    # 1. Channel PPI (2022 MV-Physical ONLY — symmetric adjacency + 2-hop smoothing)
    ppi22 = pd.read_parquet(proc / "channel_ppi_2022.parquet")
    u = ppi22["src"].map(acc_to_idx).dropna().astype(int).to_numpy()
    v = ppi22["dst"].map(acc_to_idx).dropna().astype(int).to_numpy()
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    adj_ppi = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    adj_ppi.sum_duplicates()
    adj_ppi.data[:] = 1.0
    # Slight 2-hop propagation (A + 0.25 * D^-1 A^2) captures neighborhood overlap cleanly
    deg_p = np.asarray(adj_ppi.sum(axis=1)).ravel()
    inv_d = sp.diags(np.where(deg_p > 0, 1.0 / np.maximum(deg_p, 1.0), 0.0))
    adj_ppi_2 = adj_ppi + 0.25 * (inv_d @ (adj_ppi @ adj_ppi))
    e_ppi, m_ppi, d_ppi = ppmi_svd(adj_ppi_2, DIM)
    d_ppi = deg_p.astype(np.float32)  # store true 1-hop degree
    print(f"  [ppi_2022] covered={int(m_ppi.sum()):,}/{n:,}, edges={len(ppi22):,}")

    # 2. Channel Reactome (full)
    react_full = pd.read_parquet(proc / "channel_reactome.parquet")
    r_idx = react_full["uniprot_acc"].map(acc_to_idx).to_numpy()
    mat_react_full = build_bipartite(r_idx, react_full["pathway_id"].tolist(), n, min_col_deg=3)
    e_react_full, m_react_full, d_react_full = ppmi_svd(mat_react_full, DIM)
    print(f"  [reactome_full] covered={int(m_react_full.sum()):,}/{n:,}, edges={len(react_full):,}, kept_cols={mat_react_full.shape[1]}")

    # 2b. Channel Reactome (subtree-masked for Task 3B!)
    react_mask = pd.read_parquet(snaps / "pathway_subtree_masked/kg_reactome_masked.parquet")
    rm_idx = react_mask["uniprot_acc"].map(acc_to_idx).to_numpy()
    mat_react_mask = build_bipartite(rm_idx, react_mask["pathway_id"].tolist(), n, min_col_deg=3)
    e_react_mask, m_react_mask, d_react_mask = ppmi_svd(mat_react_mask, DIM)
    print(f"  [reactome_masked] covered={int(m_react_mask.sum()):,}/{n:,}, edges={len(react_mask):,}, kept_cols={mat_react_mask.shape[1]}")

    # 3. Channel PTM (binned relative position + residue + PTM_type tokens — shared across proteins!)
    # Note: raw site_id is unique per protein, so use (ptm_type, residue, relative_pos_bin, ptm_density_bin) + PMID co-occurrence!
    ptm = pd.read_parquet(proc / "channel_ptm.parquet")
    p_idx = ptm["uniprot_acc"].map(acc_to_idx).to_numpy()
    lens = meta["length"].to_numpy()[p_idx]
    rel_bin = np.clip((ptm["position"].to_numpy() / np.maximum(lens, 1.0) * 10).astype(int), 0, 9)
    ptm_toks = [f"{t}_{r}_b{b}" for t, r, b in zip(ptm["ptm_type"], ptm["residue"], rel_bin)]
    # Also include shared PMIDs (experimental study / phospho-proteomics co-regulation)
    pm_rows, pm_cols = [], []
    for pi, pm_str in zip(p_idx, ptm["pmids"]):
        if not pm_str or pm_str == "-":
            continue
        for pm in str(pm_str).split(";")[:5]:
            pm = pm.strip()
            if pm:
                pm_rows.append(pi)
                pm_cols.append(f"PMID_{pm}")
    all_ptm_r = np.concatenate([p_idx, np.asarray(pm_rows, dtype=np.int64)])
    all_ptm_c = ptm_toks + pm_cols
    mat_ptm = build_bipartite(all_ptm_r, all_ptm_c, n, min_col_deg=3)
    e_ptm, m_ptm, d_ptm_raw = ppmi_svd(mat_ptm, DIM)
    # Store true PTM site count as degree
    d_ptm = np.bincount(p_idx, minlength=n).astype(np.float32)
    print(f"  [ptm_2021] covered={int(m_ptm.sum()):,}/{n:,}, sites={len(ptm):,}, kept_cols={mat_ptm.shape[1]}")

    # 4. Channel Disease (Open Targets 22.11 ONLY — genetic_association + known_drug, score>=0.1)
    ot22 = pd.read_parquet(proc / "channel_disease_ot_22.11.parquet")
    o_idx = ot22["uniprot_acc"].map(acc_to_idx).to_numpy()
    mat_dis = build_bipartite(o_idx, ot22["diseaseId"].tolist(), n, weights=ot22["max_score"].to_numpy(), min_col_deg=3)
    e_dis, m_dis, d_dis_w = ppmi_svd(mat_dis, DIM)
    d_dis = np.bincount(o_idx, minlength=n).astype(np.float32)
    print(f"  [disease_ot22] covered={int(m_dis.sum()):,}/{n:,}, pairs={len(ot22):,}, kept_cols={mat_dis.shape[1]}")

    z_e = np.zeros((n, DIM), dtype=np.float32)
    z_m = np.zeros((n,), dtype=np.float32)
    z_d = np.zeros((n,), dtype=np.float32)

    def save_snapshot(name: str, embs_list, masks_list, degs_list, info: Dict) -> None:
        out_dir = snaps / name
        out_dir.mkdir(parents=True, exist_ok=True)
        rel_embs = torch.from_numpy(np.stack(embs_list, axis=1))   # [N, 4, 64]
        rel_mask = torch.from_numpy(np.stack(masks_list, axis=1))  # [N, 4]
        degrees = torch.from_numpy(np.stack(degs_list, axis=1))    # [N, 4]
        payload = {
            "rel_embs": rel_embs,
            "rel_mask": rel_mask,
            "degrees": degrees,
            "channel_names": CHANNEL_NAMES,
            "uniprot_acc": accs,
            "info": info,
        }
        torch.save(payload, out_dir / "channels.pt")
        any_cov = int((rel_mask.sum(dim=1) > 0).sum().item())
        print(f"Saved snapshot '{name}': {any_cov:,}/{n:,} proteins have >=1 channel ({out_dir / 'channels.pt'})")

    save_snapshot(
        "base_2022",
        [e_ppi, e_react_full, e_ptm, e_dis],
        [m_ppi, m_react_full, m_ptm, m_dis],
        [d_ppi, d_react_full, d_ptm, d_dis],
        {"ppi_edges": len(ppi22), "reactome_edges": len(react_full), "ptm_sites": len(ptm), "disease_pairs": len(ot22)},
    )
    save_snapshot(
        "disease_cross_scale",
        [e_ppi, e_react_full, e_ptm, z_e],
        [m_ppi, m_react_full, m_ptm, z_m],
        [d_ppi, d_react_full, d_ptm, z_d],
        {"ppi_edges": len(ppi22), "reactome_edges": len(react_full), "ptm_sites": len(ptm), "disease_pairs": 0},
    )
    save_snapshot(
        "pathway_subtree_masked",
        [e_ppi, e_react_mask, e_ptm, e_dis],
        [m_ppi, m_react_mask, m_ptm, m_dis],
        [d_ppi, d_react_mask, d_ptm, d_dis],
        {"ppi_edges": len(ppi22), "reactome_edges": len(react_mask), "ptm_sites": len(ptm), "disease_pairs": len(ot22)},
    )
    print(f"All KG channel snapshots built in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
