#!/usr/bin/env python3
"""
08_gnn_baselines.py — Field-standard Heterogeneous GNN baselines (pure PyTorch,
zero PyG dependency) evaluated on the EXACT SAME 3-seed leak-free protocol as 04_run_mvp.py:

  - G1_HGT  : 2-layer Heterogeneous Graph Transformer (Hu et al., WWW 2020) over
              4 relation-specific protein-protein / co-annotation graphs (PPI, Reactome,
              PTM, Disease) initialized with frozen ESM-2 150M embeddings.
  - G2_RGAT : 2-layer Multi-Relation Attention GNN (PINNACLE / ProtHGT-style relation-
              conditioned message passing + LayerNorm + residual skip).

Evaluates:
  - GO-MF (obs / cold), BioGRID PPI temporal (both / 1un / cold), HuRI, BioPlex 3.0 (293T/HCT116),
    Open Targets (zero disease edges: obs / cold / new), Reactome 19 (subtree-masked: obs / cold),
    Geometry (CKA32, centered_self_cos, raw_self_cos), train_time_sec, peak_vram_gb.
"""

from __future__ import annotations
import os

import argparse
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

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)

from protgraft.model import centered_pairwise_preservation_loss


def build_normalized_adj(edge_u: np.ndarray, edge_v: np.ndarray, n: int, device: torch.device) -> torch.Tensor:
    """Build symmetric D^{-1/2} A D^{-1/2} sparse COO tensor on device."""
    if len(edge_u) == 0:
        idx = torch.zeros((2, 0), dtype=torch.long, device=device)
        val = torch.zeros((0,), dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(idx, val, (n, n), device=device).coalesce()
    rows = np.concatenate([edge_u, edge_v])
    cols = np.concatenate([edge_v, edge_u])
    mat = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    mat.sum_duplicates()
    mat.data[:] = 1.0
    deg = np.asarray(mat.sum(axis=1)).ravel()
    inv_s = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0).astype(np.float32)
    coo = mat.tocoo()
    vals = (coo.data * inv_s[coo.row] * inv_s[coo.col]).astype(np.float32)
    idx = torch.from_numpy(np.vstack([coo.row, coo.col])).long().to(device)
    val = torch.from_numpy(vals).float().to(device)
    return torch.sparse_coo_tensor(idx, val, (n, n), device=device).coalesce()


def build_bipartite_sparse(src_idx: np.ndarray, dst_ids: List[str], n: int, device: torch.device, min_deg: int = 3, max_deg: int = 400) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build normalized protein<->entity bipartite incidence operators (P->E and E->P) for exact 2-step message passing without dense N*N blowup."""
    if len(src_idx) == 0:
        z_pe = torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long, device=device), torch.zeros(0, device=device), (1, n), device=device).coalesce()
        z_ep = torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long, device=device), torch.zeros(0, device=device), (n, 1), device=device).coalesce()
        return z_pe, z_ep
    uniq, col_idx = np.unique(dst_ids, return_inverse=True)
    mat = sp.csr_matrix((np.ones(len(src_idx), dtype=np.float32), (src_idx, col_idx)), shape=(n, len(uniq)))
    mat.sum_duplicates()
    mat.data[:] = 1.0
    cdeg = np.asarray(mat.sum(axis=0)).ravel()
    keep = (cdeg >= min_deg) & (cdeg <= max_deg)
    if keep.sum() == 0:
        keep = cdeg >= 2
    mat = mat[:, keep].tocsr()
    m_ent = mat.shape[1]
    rdeg = np.asarray(mat.sum(axis=1)).ravel()
    cdeg = np.asarray(mat.sum(axis=0)).ravel()
    coo = mat.tocoo()
    # P -> E (row-normalized by entity degree)
    w_pe = (1.0 / np.maximum(cdeg[coo.col], 1.0)).astype(np.float32)
    idx_pe = torch.from_numpy(np.vstack([coo.col, coo.row])).long().to(device)
    sp_pe = torch.sparse_coo_tensor(idx_pe, torch.from_numpy(w_pe).to(device), (m_ent, n), device=device).coalesce()
    # E -> P (row-normalized by protein degree)
    w_ep = (1.0 / np.maximum(rdeg[coo.row], 1.0)).astype(np.float32)
    idx_ep = torch.from_numpy(np.vstack([coo.row, coo.col])).long().to(device)
    sp_ep = torch.sparse_coo_tensor(idx_ep, torch.from_numpy(w_ep).to(device), (n, m_ent), device=device).coalesce()
    return sp_pe, sp_ep


class HGTLayer(nn.Module):
    """Heterogeneous Graph Transformer layer with relation-specific K/Q/V/W_msg + multi-relation attention."""

    def __init__(self, dim: int, num_rels: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim = dim
        self.num_rels = num_rels
        self.rel_v = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_rels)])
        self.rel_q = nn.ModuleList([nn.Linear(dim, dim // 4, bias=False) for _ in range(num_rels)])
        self.rel_k = nn.ModuleList([nn.Linear(dim, dim // 4, bias=False) for _ in range(num_rels)])
        self.rel_prior = nn.Parameter(torch.ones(num_rels))
        self.self_lin = nn.Linear(dim, dim)
        self.out_lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, ops: List) -> torch.Tensor:
        msgs = []
        att_logits = []
        scale = (self.dim // 4) ** -0.5
        for r, op in enumerate(ops):
            v = self.rel_v[r](h)
            if isinstance(op, tuple):
                sp_pe, sp_ep = op
                if sp_pe._nnz() == 0:
                    m = torch.zeros_like(h)
                else:
                    m = torch.sparse.mm(sp_ep, torch.sparse.mm(sp_pe, v))
            else:
                m = torch.sparse.mm(op, v) if op._nnz() > 0 else torch.zeros_like(h)
            q = self.rel_q[r](h)
            k = self.rel_k[r](m)
            score = (q * k).sum(dim=-1, keepdim=True) * scale * self.rel_prior[r]
            msgs.append(m)
            att_logits.append(score)
        att = F.softmax(torch.cat(att_logits, dim=-1), dim=-1)  # [N, R]
        agg = sum(att[:, r : r + 1] * msgs[r] for r in range(self.num_rels))
        out = self.norm(self.self_lin(h) + self.drop(F.gelu(self.out_lin(agg))))
        return out


class RGATLayer(nn.Module):
    """Multi-relation GNN layer (PINNACLE / ProtHGT-style relation-specific projection + gated residual)."""

    def __init__(self, dim: int, num_rels: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_rels = num_rels
        self.rel_w = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_rels)])
        self.rel_gate = nn.Linear(dim * 2, num_rels)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, ops: List) -> torch.Tensor:
        msgs = []
        for r, op in enumerate(ops):
            w_h = self.rel_w[r](h)
            if isinstance(op, tuple):
                sp_pe, sp_ep = op
                m = torch.sparse.mm(sp_ep, torch.sparse.mm(sp_pe, w_h)) if sp_pe._nnz() > 0 else torch.zeros_like(h)
            else:
                m = torch.sparse.mm(op, w_h) if op._nnz() > 0 else torch.zeros_like(h)
            msgs.append(m)
        mean_m = sum(msgs) / max(len(msgs), 1)
        w_r = F.softmax(self.rel_gate(torch.cat([h, mean_m], dim=-1)), dim=-1)
        agg = sum(w_r[:, r : r + 1] * msgs[r] for r in range(self.num_rels))
        return self.norm(h + self.drop(F.gelu(agg)))


class HeteroGNNModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, kind: str = "HGT", num_rels: int = 4) -> None:
        super().__init__()
        self.register_buffer("seq_mean", torch.zeros(in_dim))
        self.register_buffer("seq_std", torch.ones(in_dim))
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        layer_cls = HGTLayer if kind == "HGT" else RGATLayer
        self.l1 = layer_cls(hidden_dim, num_rels=num_rels)
        self.l2 = layer_cls(hidden_dim, num_rels=num_rels)
        self.out_proj = nn.Linear(hidden_dim, in_dim)

    @torch.no_grad()
    def set_stats(self, tr_h: torch.Tensor) -> None:
        self.seq_mean.copy_(tr_h.mean(dim=0))
        self.seq_std.copy_(tr_h.std(dim=0).clamp_min(1e-5))

    def forward(self, h_seq: torch.Tensor, ops: List, mask_nodes: torch.Tensor | None = None) -> torch.Tensor:
        hn = (h_seq - self.seq_mean) / self.seq_std
        x = F.gelu(self.in_proj(hn))
        if mask_nodes is not None:
            # Zero-graph cold-start inference: bypass message passing for masked nodes
            h1 = self.l1(x, ops)
            h2 = self.l2(h1, ops)
            # Isolated/cold nodes pass through self-only (empty ops)
            empty_ops = [torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long, device=h_seq.device), torch.zeros(0, device=h_seq.device), (h_seq.size(0), h_seq.size(0)), device=h_seq.device).coalesce() for _ in ops]
            h2_cold = self.l2(self.l1(x, empty_ops), empty_ops)
            z_obs = self.out_proj(h2)
            z_cold = self.out_proj(h2_cold)
            return torch.where(mask_nodes.unsqueeze(-1), z_cold, z_obs)
        h1 = self.l1(x, ops)
        h2 = self.l2(h1, ops)
        return self.out_proj(h2)


def train_gnn(
    kind: str,
    h_seq: torch.Tensor,
    ops: List,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    tr_idx_t: torch.Tensor,
    ppi_edges: np.ndarray,
    seed: int,
    epochs: int = 80,
    lam_pres: float = 0.25,
) -> Tuple[HeteroGNNModel, float, float]:
    mvp04.set_seed(seed)
    device = h_seq.device
    N, D = h_seq.shape
    _, R, Dr = rel_embs.shape
    seq_mean = h_seq[tr_idx_t].mean(dim=0)

    torch.cuda.reset_peak_memory_stats(device)
    model = HeteroGNNModel(D, hidden_dim=256, kind=kind, num_rels=R).to(device)
    model.set_stats(h_seq[tr_idx_t])
    head = mvp04.DistMultHead(D, R, Dr).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    rng = np.random.default_rng(seed)
    ep = rng.permutation(len(ppi_edges))
    nv = max(1000, int(0.1 * len(ppi_edges)))
    val_e = torch.from_numpy(ppi_edges[ep[:nv]]).long().to(device)
    tr_e = torch.from_numpy(ppi_edges[ep[nv:]]).long().to(device)

    best_va = 1e9
    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    for ep_i in range(1, epochs + 1):
        model.train()
        head.train()
        z = model(h_seq, ops)
        # Sample 8192 edges + 2048 nodes per full-graph step
        ei = torch.randint(0, len(tr_e), (8192,), device=device)
        eu, ev = tr_e[ei, 0], tr_e[ei, 1]
        eneg = torch.randint(0, N, (8192,), device=device)
        loss_ppi = F.softplus(-(head.ppi_score(z[eu], z[ev]) - head.ppi_score(z[eu], z[eneg]))).mean()
        ni = torch.randint(0, N, (2048,), device=device)
        loss_align = head.channel_align_loss(z[ni], rel_embs[ni], rel_mask[ni])
        loss_pres = centered_pairwise_preservation_loss(h_seq[ni], z[ni], seq_mean)
        loss = loss_ppi + loss_align + lam_pres * loss_pres

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        sched.step()

        if ep_i % 5 == 0 or ep_i == epochs:
            model.eval()
            head.eval()
            with torch.no_grad():
                zv = model(h_seq, ops)
                vn = torch.randint(0, N, (len(val_e),), device=device, generator=torch.Generator(device=device).manual_seed(seed))
                v_ppi = F.softplus(-(head.ppi_score(zv[val_e[:, 0]], zv[val_e[:, 1]]) - head.ppi_score(zv[val_e[:, 0]], zv[vn]))).mean()
                v_al = head.channel_align_loss(zv[:2048], rel_embs[:2048], rel_mask[:2048])
                v_pr = centered_pairwise_preservation_loss(h_seq[:1024], zv[:1024], seq_mean)
                vt = float((v_ppi + 0.5 * v_al + lam_pres * v_pr).item())
                if ep_i >= 15 and vt < best_va:
                    best_va = vt
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    tr_time = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return model, tr_time, peak_gb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, default="esm2_150m")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 3407, 2026])
    ap.add_argument("--tag", type=str, default="v1")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data/processed"
    if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
    from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
    snaps = _resolve_kg_snaps(ROOT)
    emb_data = torch.load(ROOT / f"data/embeddings_cache/{args.backbone}_L1024.pt", map_location="cpu", weights_only=False)
    h_seq = emb_data["embeddings"].float().to(device)
    accs = emb_data["uniprot_acc"]
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N = len(accs)

    cdf = pd.read_csv(proc / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx = np.where(split_arr == "train")[0]
    va_idx = np.where(split_arr == "val")[0]
    te_idx = np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)
    te_mask_t = torch.from_numpy(split_arr == "test").to(device)
    all_mask_t = torch.ones(N, dtype=torch.bool, device=device)

    # Build sparse graph operators for all 4 channels (strictly leak-free!)
    ppi22_df = pd.read_parquet(proc / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}
    op_ppi = build_normalized_adj(ppi22[:, 0], ppi22[:, 1], N, device)

    react_full = pd.read_parquet(proc / "channel_reactome.parquet")
    op_react_full = build_bipartite_sparse(react_full["uniprot_acc"].map(acc_to_idx).to_numpy(), react_full["pathway_id"].tolist(), N, device)

    react_mask = pd.read_parquet(snaps / "pathway_subtree_masked/kg_reactome_masked.parquet")
    op_react_mask = build_bipartite_sparse(react_mask["uniprot_acc"].map(acc_to_idx).to_numpy(), react_mask["pathway_id"].tolist(), N, device)

    ptm = pd.read_parquet(proc / "channel_ptm.parquet")
    meta = pd.read_csv(proc / "proteins_meta.tsv", sep="\t")
    p_idx = ptm["uniprot_acc"].map(acc_to_idx).to_numpy()
    rel_bin = np.clip((ptm["position"].to_numpy() / np.maximum(meta["length"].to_numpy()[p_idx], 1.0) * 10).astype(int), 0, 9)
    ptm_toks = [f"{t}_{r}_b{b}" for t, r, b in zip(ptm["ptm_type"], ptm["residue"], rel_bin)]
    op_ptm = build_bipartite_sparse(p_idx, ptm_toks, N, device, max_deg=5000)

    ot22 = pd.read_parquet(proc / "channel_disease_ot_22.11.parquet")
    op_dis = build_bipartite_sparse(ot22["uniprot_acc"].map(acc_to_idx).to_numpy(), ot22["diseaseId"].tolist(), N, device)
    op_empty = build_normalized_adj(np.array([], dtype=np.int64), np.array([], dtype=np.int64), N, device)

    ops_base = [op_ppi, op_react_full, op_ptm, op_dis]
    ops_dis = [op_ppi, op_react_full, op_ptm, op_empty]       # ZERO disease edges!
    ops_pw = [op_ppi, op_react_mask, op_ptm, op_dis]          # 164 subtree pathways REMOVED!

    # Task targets (identical to 04_run_mvp + BioPlex 3.0)
    ppid_df = pd.read_parquet(proc / "labels_ppi_temporal_delta.parquet")
    rng_q = np.random.default_rng(42)
    both_df = ppid_df[ppid_df["regime"] == "both_seen"]
    if len(both_df) > 2000:
        both_df = both_df.iloc[rng_q.choice(len(both_df), 2000, replace=False)]
    one_df = ppid_df[ppid_df["regime"] == "one_unseen"]
    one_u = np.where(one_df["src_in_2022"].to_numpy() == 0, one_df["src"].map(acc_to_idx).to_numpy(), one_df["dst"].map(acc_to_idx).to_numpy())
    one_v = np.where(one_df["src_in_2022"].to_numpy() == 0, one_df["dst"].map(acc_to_idx).to_numpy(), one_df["src"].map(acc_to_idx).to_numpy())
    both_pairs = np.stack([both_df["src"].map(acc_to_idx).to_numpy(), both_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    one_pairs = np.stack([one_u, one_v], axis=1)

    huri_df = pd.read_parquet(proc / "labels_ppi_external_huri_novel.parquet")
    if len(huri_df) > 2000:
        huri_df = huri_df.iloc[rng_q.choice(len(huri_df), 2000, replace=False)]
    huri_pairs = np.stack([huri_df["src"].map(acc_to_idx).to_numpy(), huri_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    def load_bp(fn: str) -> np.ndarray:
        df = pd.read_csv(ROOT / "data/raw/external_ppi" / fn, sep="\t")
        df = df[df["pInt"] >= 0.75]
        s = set()
        for a, b in zip(df["UniprotA"].astype(str), df["UniprotB"].astype(str)):
            a, b = a.split("-")[0], b.split("-")[0]
            if a in acc_to_idx and b in acc_to_idx and a != b:
                e = (min(acc_to_idx[a], acc_to_idx[b]), max(acc_to_idx[a], acc_to_idx[b]))
                if e not in ppi22_set:
                    s.add(e)
        arr = np.array(sorted(s), dtype=np.int64)
        return arr[np.random.default_rng(42).choice(len(arr), min(2000, len(arr)), replace=False)]

    ppi_queries = {
        "biogrid_both_seen": both_pairs,
        "biogrid_one_unseen": one_pairs,
        "biogrid_one_unseen_cold": one_pairs,
        "huri_novel": huri_pairs,
        "bioplex_293t_novel": load_bp("BioPlex_3.0_293T.tsv"),
        "bioplex_hct116_novel": load_bp("BioPlex_3.0_HCT116.tsv"),
    }

    go_df = pd.read_parquet(proc / "labels_go_experimental.parquet")
    gomf = go_df[go_df["aspect"] == "F"]
    top_go = gomf["go_id"].value_counts().head(50).index.tolist()
    go_to_c = {g: i for i, g in enumerate(top_go)}
    Y_go = np.zeros((N, len(top_go)), dtype=np.float32)
    sub_go = gomf[gomf["go_id"].isin(go_to_c)]
    Y_go[sub_go["uniprot_acc"].map(acc_to_idx).to_numpy(), sub_go["go_id"].map(go_to_c).to_numpy()] = 1.0

    ot22_s = ot22[ot22["max_score"] >= 0.5]
    otd_s = pd.read_parquet(proc / "labels_disease_ot_temporal_delta.parquet")
    otd_s = otd_s[otd_s["max_score"] >= 0.5]
    shared_dis = set(ot22_s["diseaseId"]) & set(otd_s["diseaseId"])
    top_dis = ot22_s[ot22_s["diseaseId"].isin(shared_dis)]["diseaseId"].value_counts().head(20).index.tolist()
    dis_to_c = {d: i for i, d in enumerate(top_dis)}
    Y_ot22 = np.zeros((N, len(top_dis)), dtype=np.float32)
    s22 = ot22_s[ot22_s["diseaseId"].isin(dis_to_c)]
    Y_ot22[s22["uniprot_acc"].map(acc_to_idx).to_numpy(), s22["diseaseId"].map(dis_to_c).to_numpy()] = 1.0
    Y_ot26_new = np.zeros((N, len(top_dis)), dtype=np.float32)
    sd = otd_s[otd_s["diseaseId"].isin(dis_to_c)]
    Y_ot26_new[sd["uniprot_acc"].map(acc_to_idx).to_numpy(), sd["diseaseId"].map(dis_to_c).to_numpy()] = 1.0

    pw_df = pd.read_parquet(snaps / "pathway_subtree_masked/target_labels.parquet")
    pw_ids = sorted(pw_df["pathway_id"].unique())
    pw_to_c = {p: i for i, p in enumerate(pw_ids)}
    Y_pw = np.zeros((N, len(pw_ids)), dtype=np.float32)
    Y_pw[pw_df["uniprot_acc"].map(acc_to_idx).to_numpy(), pw_df["pathway_id"].map(pw_to_c).to_numpy()] = 1.0

    sb = torch.load(snaps / "base_2022/channels.pt", map_location=device, weights_only=False)
    sdis = torch.load(snaps / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)
    spw = torch.load(snaps / "pathway_subtree_masked/channels.pt", map_location=device, weights_only=False)

    out_all: Dict = {"backbone": args.backbone, "seeds": args.seeds, "methods": {}}

    for mname, kind in [("G1_HGT", "HGT"), ("G2_RGAT", "RGAT")]:
        print(f"\n==================== {mname} ====================", flush=True)
        runs = []
        for seed in args.seeds:
            m_b, tr_t, vram = train_gnn(kind, h_seq, ops_base, sb["rel_embs"], sb["rel_mask"], tr_idx_t, ppi22, seed)
            n_par = sum(p.numel() for p in m_b.parameters() if p.requires_grad)
            with torch.no_grad():
                z_b_obs = m_b(h_seq, ops_base)
                z_b_cold_te = m_b(h_seq, ops_base, mask_nodes=te_mask_t)
                z_b_cold_all = m_b(h_seq, ops_base, mask_nodes=all_mask_t)
            geom = mvp04.geometry_diagnostics(h_seq, z_b_obs, tr_idx_t)
            go_o = mvp04.eval_multilabel_probe(z_b_obs, Y_go, tr_idx, va_idx, te_idx, seed)
            go_c = mvp04.eval_multilabel_probe(z_b_obs, Y_go, tr_idx, va_idx, te_idx, seed, z_te_override=z_b_cold_te)
            ppi_r = mvp04.train_ppi_scorer_and_eval(z_b_obs, z_b_cold_all, ppi22, ppi_queries, seed)

            m_d, _, _ = train_gnn(kind, h_seq, ops_dis, sdis["rel_embs"], sdis["rel_mask"], tr_idx_t, ppi22, seed)
            with torch.no_grad():
                z_d_obs = m_d(h_seq, ops_dis)
                z_d_cold = m_d(h_seq, ops_dis, mask_nodes=te_mask_t)
            ot_o = mvp04.eval_multilabel_probe(z_d_obs, Y_ot22, tr_idx, va_idx, te_idx, seed)
            ot_c = mvp04.eval_multilabel_probe(z_d_obs, Y_ot22, tr_idx, va_idx, te_idx, seed, z_te_override=z_d_cold)
            ot_n = mvp04.eval_multilabel_probe(z_d_obs, np.where(np.isin(np.arange(N), te_idx)[:, None], Y_ot26_new, Y_ot22), tr_idx, va_idx, te_idx, seed)

            m_p, _, _ = train_gnn(kind, h_seq, ops_pw, spw["rel_embs"], spw["rel_mask"], tr_idx_t, ppi22, seed)
            with torch.no_grad():
                z_p_obs = m_p(h_seq, ops_pw)
                z_p_cold = m_p(h_seq, ops_pw, mask_nodes=te_mask_t)
            pw_o = mvp04.eval_multilabel_probe(z_p_obs, Y_pw, tr_idx, va_idx, te_idx, seed)
            pw_c = mvp04.eval_multilabel_probe(z_p_obs, Y_pw, tr_idx, va_idx, te_idx, seed, z_te_override=z_p_cold)

            rec = {
                "seed": seed,
                "compute": {"trainable_params": int(n_par), "train_time_sec": round(tr_t, 1), "peak_vram_gb": round(vram, 2)},
                "geom_base": geom,
                "go_mf_obs": go_o, "go_mf_cold": go_c,
                "ppi": ppi_r,
                "ot_cluster30_obs": ot_o, "ot_cluster30_cold": ot_c, "ot_temporal_new": ot_n,
                "reactome_19_obs": pw_o, "reactome_19_cold": pw_c,
            }
            runs.append(rec)
            print(
                f"  seed={seed} ({tr_t:.1f}s, {n_par/1e6:.2f}M) | GO={go_o['macro_auprc']:.3f}/{go_c['macro_auprc']:.3f} | "
                f"PPI both={ppi_r['biogrid_both_seen']['mrr']:.3f} 1un={ppi_r['biogrid_one_unseen']['mrr']:.3f} cold={ppi_r['biogrid_one_unseen_cold']['mrr']:.3f} "
                f"HuRI={ppi_r['huri_novel']['mrr']:.3f} BP293={ppi_r['bioplex_293t_novel']['mrr']:.3f} BPHCT={ppi_r['bioplex_hct116_novel']['mrr']:.3f} | "
                f"OT={ot_o['macro_auprc']:.3f}/{ot_n['macro_auprc']:.3f} | PW={pw_o['macro_auprc']:.3f}/{pw_c['macro_auprc']:.3f} | "
                f"CKA32={geom['cka_top32_pcs']:.3f} cen={geom['centered_self_cos_med']:.3f}",
                flush=True,
            )
        out_all["methods"][mname] = runs

    out_path = ROOT / f"results/gnn_baselines_{args.backbone}_{args.tag}.json"
    out_path.write_text(json.dumps(out_all, indent=2) + "\n")
    print(f"\nSaved GNN baseline results to {out_path}")


if __name__ == "__main__":
    main()
