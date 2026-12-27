#!/usr/bin/env python3
"""
04_run_mvp.py — Fast, rigorous, 3-seed MVP truth test on a single RTX 4090D.

Evaluates 6 representation/injection methods on any cached pLM backbone:
  - B0_Frozen          : Raw frozen pLM embedding (no KG)
  - A1_LayerNorm       : LayerNorm(h_seq) ablation (no KG)
  - A2_ShuffledKG      : GraphResidualV2 with row-permuted KG channels
  - M4_Concat          : Naive post-hoc [h_seq_norm; flatten(rel_embs)] -> MLP
  - M5_GraphResidualV2 : Unified zero-init scale-adaptive gated residual +
                         centered pairwise preservation + orthogonal PC penalty +
                         inductive kNN fallback + modality dropout
  - M5_NoOrth          : Ablation without orthogonal PC penalty

Across 5 multi-scale, strictly leak-free evaluations:
  - 1A: GO-MF (top 50 experimental, no IEA, MMseqs2 <30% cluster-disjoint) [Do-No-Harm]
  - 2A: BioGRID MV-Physical PPI temporal 2022->2026 (MRR@500, Hits@10)
        [both_seen, one_unseen, zero_graph_coldstart + Leave-One-Relation-Out]
  - 2B: External unbiased HuRI PPI (zero-retrain transfer, 2,000 novel pairs)
  - 3A: Cross-scale Open Targets Disease (ZERO disease edges in KG! score>=0.5,
        top 20 shared diseases: cluster30_test + temporal_2026_new)
  - 3B: Reactome Pathway (19 targets, 164 ancestor/descendant pathways REMOVED!)
"""

from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from protgraft.model import (
    GraphResidualV2,
    centered_pairwise_preservation_loss,
    inductive_knn_fallback,
)

SEEDS = [42, 3407, 2026]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    hsic = (Xc.T @ Yc).pow(2).sum()
    nx = (Xc.T @ Xc).pow(2).sum().sqrt().clamp_min(1e-12)
    ny = (Yc.T @ Yc).pow(2).sum().sqrt().clamp_min(1e-12)
    return float((hsic / (nx * ny)).item())


def compute_conf(rel_mask: torch.Tensor, degrees: torch.Tensor, in_graph: torch.Tensor, max_sim: torch.Tensor) -> torch.Tensor:
    # [N, 4]: [in_graph, log1p(total_deg)/10, cov_frac, max_knn_sim]
    tot_deg = degrees.sum(dim=1, keepdim=True).clamp_min(0.0)
    log_deg = torch.log1p(tot_deg) / 10.0
    cov = rel_mask.mean(dim=1, keepdim=True)
    return torch.cat([in_graph, log_deg, cov, max_sim], dim=-1)


class NaiveConcatAdapter(nn.Module):
    """Parameter-matched naive post-hoc concatenation fusion baseline (M4)."""

    def __init__(self, seq_dim: int, num_relations: int, rel_in_dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_std", torch.ones(seq_dim))
        in_dim = seq_dim + num_relations * rel_in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, seq_dim),
        )

    @torch.no_grad()
    def set_sequence_stats(self, train_h: torch.Tensor) -> None:
        self.seq_mean.copy_(train_h.mean(dim=0))
        self.seq_std.copy_(train_h.std(dim=0).clamp_min(1e-5))

    def forward(self, h_seq: torch.Tensor, rel_embs: torch.Tensor) -> torch.Tensor:
        hn = (h_seq - self.seq_mean) / self.seq_std
        x = torch.cat([hn, rel_embs.flatten(1)], dim=-1)
        return self.net(x)


class DistMultHead(nn.Module):
    """Bilinear link-prediction head for Stage 1 self-supervised KG adaptation."""

    def __init__(self, dim: int, num_channels: int, rel_in_dim: int) -> None:
        super().__init__()
        self.ppi_rel = nn.Parameter(torch.ones(dim) * 0.5)
        self.ch_projs = nn.ModuleList([nn.Linear(dim, rel_in_dim) for _ in range(num_channels)])

    def ppi_score(self, zu: torch.Tensor, zv: torch.Tensor) -> torch.Tensor:
        zu_n = F.normalize(zu, dim=-1)
        zv_n = F.normalize(zv, dim=-1)
        return (zu_n * self.ppi_rel * zv_n).sum(dim=-1) * 10.0

    def channel_align_loss(self, z: torch.Tensor, rel_embs: torch.Tensor, rel_mask: torch.Tensor) -> torch.Tensor:
        loss = z.new_zeros(())
        cnt = 0
        for r, proj in enumerate(self.ch_projs):
            m = rel_mask[:, r] > 0
            if m.sum() < 4:
                continue
            pred = F.normalize(proj(z[m]), dim=-1)
            tgt = F.normalize(rel_embs[m, r, :], dim=-1)
            # Cosine alignment
            loss = loss + (1.0 - (pred * tgt).sum(dim=-1)).mean()
            cnt += 1
        return loss / max(cnt, 1)


def train_stage1_adapter(
    method: str,
    h_seq: torch.Tensor,          # [N, D] on device
    rel_embs: torch.Tensor,       # [N, R, Dr] on device
    rel_mask: torch.Tensor,       # [N, R] on device
    degrees: torch.Tensor,        # [N, R] on device
    train_node_idx: torch.Tensor, # train-cluster nodes for kNN ref & stats
    ppi_edges: np.ndarray,        # [E, 2] 2022 MV PPI edges
    seed: int,
    epochs: int = 30,
    batch_size: int = 1024,
    lam_pres: float = 0.25,
    lam_orth: float = 0.5,
    lam_reg_obs: float = 0.0,
    lam_reg_ind: float = 0.15,
    node_drop: float = 0.15,
    ch_drop: float = 0.25,
) -> Tuple[nn.Module, Dict]:
    set_seed(seed)
    device = h_seq.device
    N, D = h_seq.shape
    _, R, Dr = rel_embs.shape

    if method == "A2_ShuffledKG":
        g = torch.Generator(device="cpu").manual_seed(seed + 999)
        perm = torch.randperm(N, generator=g).to(device)
        rel_embs = rel_embs[perm].clone()
        rel_mask = rel_mask[perm].clone()
        degrees = degrees[perm].clone()

    # Precompute reference kNN pool (train-cluster nodes with >=1 active channel)
    ref_valid = train_node_idx[rel_mask[train_node_idx].sum(dim=1) > 0]
    if len(ref_valid) < 16:
        ref_valid = train_node_idx

    if method == "M4_Concat":
        adapter: nn.Module = NaiveConcatAdapter(D, R, Dr, hidden=512).to(device)
        adapter.set_sequence_stats(h_seq[train_node_idx])
    else:
        adapter = GraphResidualV2(
            seq_dim=D, num_relations=R, rel_in_dim=Dr, graph_dim=256, conf_dim=4, gamma_max=0.5, dropout=0.1
        ).to(device)
        adapter.set_sequence_stats(h_seq[train_node_idx], num_orth_pcs=32 if lam_orth > 0 else 0)

    seq_mean = adapter.seq_mean
    # Precompute static inductive fallback for every node (over train-only ref pool, excluding self)
    with torch.no_grad():
        pseudo_e = torch.zeros_like(rel_embs)
        pseudo_m = torch.zeros_like(rel_mask)
        pseudo_sim = torch.zeros((N, 1), device=device)
        r_c = F.normalize(h_seq[ref_valid] - seq_mean, dim=-1)
        ref_e = rel_embs[ref_valid]
        ref_m = rel_mask[ref_valid]
        for s0 in range(0, N, 2048):
            s1 = min(N, s0 + 2048)
            q_c = F.normalize(h_seq[s0:s1] - seq_mean, dim=-1)
            sim = q_c @ r_c.T  # [B, N_ref]
            # Mask exact self matches (diagonal when node is in ref_valid)
            sim = sim.masked_fill(sim > 0.99999, -1e9)
            top_sim, top_idx = sim.topk(8, dim=-1)
            w = F.softmax(top_sim / 0.07, dim=-1)
            ne = ref_e[top_idx]
            nm = ref_m[top_idx]
            ew = w.unsqueeze(-1) * nm
            den = ew.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
            pseudo_e[s0:s1] = (ew.unsqueeze(-1) * ne).sum(dim=1) / den
            pseudo_m[s0:s1] = (ew.sum(dim=1) > 0).float()
            pseudo_sim[s0:s1] = top_sim[:, 0:1].clamp(0.0, 1.0)

    head = DistMultHead(D, R, Dr).to(device)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Split 2022 PPI edges 90/10 for Stage-1 validation checkpoint selection
    rng = np.random.default_rng(seed)
    ep = rng.permutation(len(ppi_edges))
    n_val_e = max(1000, int(0.1 * len(ppi_edges)))
    val_e = torch.from_numpy(ppi_edges[ep[:n_val_e]]).long().to(device)
    tr_e = torch.from_numpy(ppi_edges[ep[n_val_e:]]).long().to(device)

    best_val = 1e9
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    in_graph_all = (rel_mask.sum(dim=1, keepdim=True) > 0).float()
    conf_obs = compute_conf(rel_mask, degrees, in_graph_all, torch.ones((N, 1), device=device))
    conf_ind = compute_conf(pseudo_m, torch.zeros_like(degrees), torch.zeros((N, 1), device=device), pseudo_sim)

    def build_inputs(idx: torch.Tensor, do_drop: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = idx.size(0)
        obs_m = (rel_mask[idx] > 0).clone()  # [B, R]
        if do_drop:
            nd = (torch.rand((B, 1), device=device) < node_drop)
            cd = (torch.rand((B, R), device=device) < ch_drop)
            keep_m = obs_m & (~nd) & (~cd)
        else:
            keep_m = obs_m
        # Per-channel kNN fallback: fill EVERY missing/dropped channel individually!
        miss_m = ~keep_m  # [B, R]
        re_in = torch.where(miss_m.unsqueeze(-1), pseudo_e[idx], rel_embs[idx])
        rm_in = torch.where(miss_m, pseudo_m[idx], rel_mask[idx])
        obs_deg = degrees[idx] * keep_m.float()
        in_g = (keep_m.sum(dim=1, keepdim=True) > 0).float()
        eff_sim = torch.where(keep_m.all(dim=1, keepdim=True), torch.ones((B, 1), device=device), pseudo_sim[idx])
        # Pass TRUE observed channel fraction (before kNN imputation) into conf!
        cf_in = compute_conf(keep_m.float(), obs_deg, in_g, eff_sim)
        return re_in, rm_in, cf_in, keep_m

    for ep_i in range(1, epochs + 1):
        adapter.train()
        head.train()
        perm_n = torch.randperm(N, device=device)
        n_steps = max(1, (N + batch_size - 1) // batch_size)
        for st in range(n_steps):
            ni = perm_n[st * batch_size : (st + 1) * batch_size]
            re_in, rm_in, cf_in, keep_m = build_inputs(ni, do_drop=True)
            is_cold = (keep_m.sum(dim=1, keepdim=True) == 0).float()

            if method == "M4_Concat":
                re_c = rel_embs[ni] * keep_m.float().unsqueeze(-1)
                z = adapter(h_seq[ni], re_c)
                loss_orth = z.new_zeros(())
                loss_reg = z.new_zeros(())
            else:
                out = adapter(h_seq[ni], re_in, rm_in, cf_in)
                z = out["h_final"]
                loss_orth = adapter.orthogonal_penalty(out["gated_dir"]) if lam_orth > 0 else z.new_zeros(())
                g2 = out["gate"].pow(2).mean(dim=1, keepdim=True)
                reg_scale = min(1.0, max(0.0, (ep_i - 1) / 3.0))
                loss_reg = reg_scale * ((1.0 - is_cold) * lam_reg_obs * g2 + is_cold * lam_reg_ind * g2).mean()

            # Align to TRUE (non-dropped) observed channels + preserve centered geometry
            loss_align = head.channel_align_loss(z, rel_embs[ni], rel_mask[ni])
            loss_pres = centered_pairwise_preservation_loss(h_seq[ni], z, seq_mean)

            # PPI link loss on a mini-batch of 2022 edges WITH per-channel & node dropout!
            ei = torch.randint(0, len(tr_e), (batch_size,), device=device)
            eu, ev = tr_e[ei, 0], tr_e[ei, 1]
            eneg = torch.randint(0, N, (batch_size,), device=device)
            uniq_e, inv = torch.unique(torch.cat([eu, ev, eneg]), return_inverse=True)
            iu, iv, ineg = inv[:batch_size], inv[batch_size : 2 * batch_size], inv[2 * batch_size :]
            re_e, rm_e, cf_e, km_e = build_inputs(uniq_e, do_drop=True)
            if method == "M4_Concat":
                ze = adapter(h_seq[uniq_e], rel_embs[uniq_e] * km_e.float().unsqueeze(-1))
            else:
                ze = adapter(h_seq[uniq_e], re_e, rm_e, cf_e)["h_final"]
            pos_s = head.ppi_score(ze[iu], ze[iv])
            neg_s = head.ppi_score(ze[iu], ze[ineg])
            loss_ppi = F.softplus(-(pos_s - neg_s)).mean()  # BPR ranking loss

            loss = loss_ppi + loss_align + lam_pres * loss_pres + lam_orth * loss_orth + loss_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(head.parameters()), 1.0)
            opt.step()
        sched.step()

        # Validation every 5 epochs
        if ep_i % 5 == 0 or ep_i == epochs:
            adapter.eval()
            head.eval()
            with torch.no_grad():
                vu, vv = val_e[:, 0], val_e[:, 1]
                vneg = torch.randint(0, N, (len(val_e),), device=device, generator=torch.Generator(device=device).manual_seed(seed))
                uv, inv = torch.unique(torch.cat([vu, vv, vneg]), return_inverse=True)
                iu, iv, ineg = inv[: len(val_e)], inv[len(val_e) : 2 * len(val_e)], inv[2 * len(val_e) :]
                re_v, rm_v, cf_v, km_v = build_inputs(uv, do_drop=False)
                if method == "M4_Concat":
                    zv = adapter(h_seq[uv], rel_embs[uv] * km_v.float().unsqueeze(-1))
                else:
                    zv = adapter(h_seq[uv], re_v, rm_v, cf_v)["h_final"]
                v_ppi = F.softplus(-(head.ppi_score(zv[iu], zv[iv]) - head.ppi_score(zv[iu], zv[ineg]))).mean()
                v_pres = centered_pairwise_preservation_loss(h_seq[uv[:1024]], zv[:1024], seq_mean)
                v_align = head.channel_align_loss(zv, rel_embs[uv], rel_mask[uv])
                v_tot = float((v_ppi + 0.5 * v_align + lam_pres * v_pres).item())
                if (ep_i >= 10 or epochs < 10) and v_tot < best_val:
                    best_val = v_tot
                    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    adapter.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    adapter.eval()
    return adapter, {"best_val_loss": best_val, "pseudo_e": pseudo_e, "pseudo_m": pseudo_m, "pseudo_sim": pseudo_sim}


@torch.no_grad()
def export_embeddings(
    method: str,
    adapter: Optional[nn.Module],
    h_seq: torch.Tensor,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    degrees: torch.Tensor,
    aux: Dict,
    force_zero_graph_mask: Optional[torch.Tensor] = None,
    channel_keep: Optional[List[int]] = None,
    seed: int = 42,
) -> Tuple[torch.Tensor, Dict]:
    device = h_seq.device
    N, D = h_seq.shape
    if method == "B0_Frozen":
        return h_seq.clone(), {}
    if method == "A1_LayerNorm":
        return F.layer_norm(h_seq, (D,)), {}

    re = rel_embs.clone()
    rm = rel_mask.clone()
    dg = degrees.clone()
    pe = aux["pseudo_e"].clone()
    pm = aux["pseudo_m"].clone()
    ps = aux["pseudo_sim"].clone()

    if method == "A2_ShuffledKG":
        g = torch.Generator(device="cpu").manual_seed(seed + 999)
        perm = torch.randperm(N, generator=g).to(device)
        re, rm, dg = re[perm], rm[perm], dg[perm]

    if channel_keep is not None:
        keep_t = torch.zeros(re.size(1), device=device)
        keep_t[channel_keep] = 1.0
        re = re * keep_t.view(1, -1, 1)
        rm = rm * keep_t.view(1, -1)
        dg = dg * keep_t.view(1, -1)
        pe = pe * keep_t.view(1, -1, 1)
        pm = pm * keep_t.view(1, -1)

    obs_m = rm > 0  # [N, R]
    if force_zero_graph_mask is not None:
        obs_m = obs_m & (~force_zero_graph_mask.unsqueeze(-1))

    # Per-channel kNN fallback: fill EVERY missing channel r individually
    miss_m = ~obs_m  # [N, R]
    in_g = (obs_m.sum(dim=1, keepdim=True) > 0).float()
    use_ind_any = miss_m.any(dim=1, keepdim=True)
    re_in = torch.where(miss_m.unsqueeze(-1), pe, re)
    rm_in = torch.where(miss_m, pm, rm)
    obs_deg = dg * obs_m.float()
    eff_sim = torch.where(obs_m.all(dim=1, keepdim=True), torch.ones((N, 1), device=device), ps)
    cf_in = compute_conf(obs_m.float(), obs_deg, in_g, eff_sim)

    if method == "M4_Concat":
        re_c = re * obs_m.float().unsqueeze(-1)
        z = adapter(h_seq, re_c)
        return z, {}

    out = adapter(h_seq, re_in, rm_in, cf_in)
    is_fully_cold = in_g.squeeze(-1) <= 0
    is_has_obs = ~is_fully_cold
    info = {
        "gamma": float(out["gamma"].item()),
        "rel_weights_mean": out["rel_weights"].mean(dim=0).cpu().tolist(),
        "gate_mean_obs": float(out["gate"][is_has_obs].mean().item()) if is_has_obs.any() else 0.0,
        "gate_mean_ind": float(out["gate"][is_fully_cold].mean().item()) if is_fully_cold.any() else 0.0,
    }
    return out["h_final"], info


@torch.no_grad()
def geometry_diagnostics(h_seq: torch.Tensor, h_final: torch.Tensor, train_idx: torch.Tensor) -> Dict[str, float]:
    mu = h_seq[train_idx].mean(dim=0)
    raw_cos = F.cosine_similarity(h_seq, h_final, dim=-1).median().item()
    cen_cos = F.cosine_similarity(h_seq - mu, h_final - mu, dim=-1).median().item()
    # Top-32 PC subspace CKA on a 2,000-protein sample
    sub = torch.randperm(len(h_seq), generator=torch.Generator().manual_seed(42))[:2000].to(h_seq.device)
    _, _, Vh = torch.linalg.svd((h_seq[train_idx] - mu).float(), full_matrices=False)
    U32 = Vh[:32].T
    cka_top32 = linear_cka((h_seq[sub] - mu) @ U32, (h_final[sub] - mu) @ U32)
    cka_all = linear_cka(h_seq[sub] - mu, h_final[sub] - mu)
    return {
        "raw_self_cos_med": round(float(raw_cos), 4),
        "centered_self_cos_med": round(float(cen_cos), 4),
        "cka_top32_pcs": round(float(cka_top32), 4),
        "cka_all_centered": round(float(cka_all), 4),
    }


def eval_multilabel_probe(
    z: torch.Tensor,
    Y: np.ndarray,           # [N, C] binary
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int,
    z_te_override: Optional[torch.Tensor] = None,
    epochs: int = 150,
    lr: float = 1e-2,
) -> Dict[str, float]:
    set_seed(seed)
    device = z.device
    D = z.size(1)
    C = Y.shape[1]
    # Standardize features strictly using TRAIN split stats (fair across all raw/adapted/LayerNorm spaces!)
    mu = z[tr_idx].mean(dim=0, keepdim=True)
    sd = z[tr_idx].std(dim=0, keepdim=True).clamp_min(1e-5)
    X_tr = (z[tr_idx] - mu) / sd
    X_va = (z[va_idx] - mu) / sd
    X_te_raw = z_te_override[te_idx] if z_te_override is not None else z[te_idx]
    X_te = (X_te_raw - mu) / sd
    y_tr = torch.from_numpy(Y[tr_idx]).float().to(device)
    y_va_np = Y[va_idx]
    y_te_np = Y[te_idx]

    clf = nn.Linear(D, C).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-2)
    best_va = -1.0
    best_w = None

    for ep in range(epochs):
        clf.train()
        opt.zero_grad(set_to_none=True)
        logits = clf(X_tr)
        loss = F.binary_cross_entropy_with_logits(logits, y_tr)
        loss.backward()
        opt.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            clf.eval()
            with torch.no_grad():
                pv = torch.sigmoid(clf(X_va)).cpu().numpy()
            valid_c = y_va_np.sum(axis=0) > 0
            va_macro = float(average_precision_score(y_va_np[:, valid_c], pv[:, valid_c], average="macro"))
            if va_macro > best_va:
                best_va = va_macro
                best_w = {k: v.detach().clone() for k, v in clf.state_dict().items()}

    clf.load_state_dict(best_w)
    clf.eval()
    with torch.no_grad():
        pt = torch.sigmoid(clf(X_te)).cpu().numpy()
    valid_c = y_te_np.sum(axis=0) > 0
    macro = float(average_precision_score(y_te_np[:, valid_c], pt[:, valid_c], average="macro"))
    micro = float(average_precision_score(y_te_np[:, valid_c], pt[:, valid_c], average="micro"))
    return {"macro_auprc": round(macro, 4), "micro_auprc": round(micro, 4)}


def train_ppi_scorer_and_eval(
    z_obs: torch.Tensor,
    z_cold: torch.Tensor,
    ppi_2022: np.ndarray,
    queries: Dict[str, np.ndarray],
    seed: int,
    n_neg: int = 500,
    epochs: int = 20,
    batch_size: int = 2048,
) -> Dict[str, Dict[str, float]]:
    set_seed(seed)
    device = z_obs.device
    N, D = z_obs.shape
    mu_p = z_obs.mean(dim=0, keepdim=True)
    sd_p = z_obs.std(dim=0, keepdim=True).clamp_min(1e-5)
    z_obs = (z_obs - mu_p) / sd_p
    z_cold = (z_cold - mu_p) / sd_p

    def pair_feat(zu: torch.Tensor, zv: torch.Tensor) -> torch.Tensor:
        return torch.cat([0.5 * (zu + zv), (zu - zv).abs(), zu * zv], dim=-1)

    scorer = nn.Sequential(
        nn.Linear(3 * D, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(256, 1),
    ).to(device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=2e-3, weight_decay=1e-4)

    rng = np.random.default_rng(seed)
    ep = rng.permutation(len(ppi_2022))
    nv = max(2000, int(0.1 * len(ppi_2022)))
    va_e = torch.from_numpy(ppi_2022[ep[:nv]]).long().to(device)
    tr_e = torch.from_numpy(ppi_2022[ep[nv:]]).long().to(device)

    best_va = 1e9
    best_st = None
    endpoint_drop_p = 0.35  # Prevent scorer from relying on "has 2022 PPI channel" shortcut!
    for ep_i in range(epochs):
        scorer.train()
        perm = torch.randperm(len(tr_e), device=device)
        for s0 in range(0, len(tr_e), batch_size):
            e = tr_e[perm[s0 : s0 + batch_size]]
            B = e.size(0)
            neg = torch.randint(0, N, (B * 4,), device=device)
            u_rep = e[:, 0].repeat(4)
            # Randomly drop 35% of endpoints to cold-start embeddings during training
            du = (torch.rand((B, 1), device=device) < endpoint_drop_p)
            dv = (torch.rand((B, 1), device=device) < endpoint_drop_p)
            zu = torch.where(du, z_cold[e[:, 0]], z_obs[e[:, 0]])
            zv = torch.where(dv, z_cold[e[:, 1]], z_obs[e[:, 1]])
            zu_n = zu.repeat(4, 1)
            dn = (torch.rand((B * 4, 1), device=device) < endpoint_drop_p)
            zn = torch.where(dn, z_cold[neg], z_obs[neg])
            ps = scorer(pair_feat(zu, zv)).squeeze(-1)
            ns = scorer(pair_feat(zu_n, zn)).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(ps, torch.ones_like(ps)) + F.binary_cross_entropy_with_logits(ns, torch.zeros_like(ns))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scorer.eval()
        with torch.no_grad():
            vn = torch.randint(0, N, (len(va_e),), device=device, generator=torch.Generator(device=device).manual_seed(seed))
            vp = scorer(pair_feat(z_obs[va_e[:, 0]], z_obs[va_e[:, 1]])).squeeze(-1)
            vns = scorer(pair_feat(z_obs[va_e[:, 0]], z_obs[vn])).squeeze(-1)
            vl = float((F.binary_cross_entropy_with_logits(vp, torch.ones_like(vp)) + F.binary_cross_entropy_with_logits(vns, torch.zeros_like(vns))).item())
            if vl < best_va:
                best_va = vl
                best_st = {k: v.detach().clone() for k, v in scorer.state_dict().items()}

    scorer.load_state_dict(best_st)
    scorer.eval()

    @torch.no_grad()
    def score_ranking(pairs: np.ndarray, z_q: torch.Tensor, z_c: torch.Tensor) -> Dict[str, float]:
        if len(pairs) == 0:
            return {"mrr": 0.0, "hits10": 0.0, "n": 0}
        # Deterministic candidate pool (1 pos + n_neg random) per query
        q_rng = np.random.default_rng(12345)
        negs = q_rng.integers(0, N, size=(len(pairs), n_neg))
        ranks = []
        for s0 in range(0, len(pairs), 128):
            s1 = min(len(pairs), s0 + 128)
            pu = torch.from_numpy(pairs[s0:s1, 0]).long().to(device)
            pv = torch.from_numpy(pairs[s0:s1, 1]).long().to(device)
            pn = torch.from_numpy(negs[s0:s1]).long().to(device)  # [B, K]
            B = pu.size(0)
            zu = z_q[pu]  # [B, D]
            ps = scorer(pair_feat(zu, z_c[pv])).squeeze(-1)  # [B]
            # Score negatives in chunks of 100
            higher = torch.zeros(B, device=device)
            for k0 in range(0, n_neg, 100):
                k1 = min(n_neg, k0 + 100)
                zc = z_c[pn[:, k0:k1]]  # [B, k, D]
                zu_e = zu.unsqueeze(1).expand_as(zc)
                ns = scorer(pair_feat(zu_e.reshape(-1, D), zc.reshape(-1, D))).view(B, -1)
                higher += (ns >= ps.unsqueeze(1)).float().sum(dim=1)
            ranks.extend((higher + 1.0).cpu().tolist())
        ranks_np = np.asarray(ranks)
        return {
            "mrr": round(float(np.mean(1.0 / ranks_np)), 4),
            "hits10": round(float(np.mean(ranks_np <= 10)), 4),
            "n": len(pairs),
        }

    res = {}
    for qname, pairs in queries.items():
        if qname.endswith("_cold"):
            res[qname] = score_ranking(pairs, z_cold, z_obs)
        else:
            res[qname] = score_ranking(pairs, z_obs, z_obs)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, default="esm2_150m")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--methods", type=str, nargs="+", default=["B0_Frozen", "A1_LayerNorm", "A2_ShuffledKG", "M4_Concat", "M5_NoOrth", "M5_GraphResidualV2"])
    ap.add_argument("--tag", type=str, default="v3")
    ap.add_argument("--lam-orth", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data/processed"
    if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
    from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
    snaps = _resolve_kg_snaps(ROOT)
    emb_data = torch.load(ROOT / f"data/embeddings_cache/{args.backbone}_L{args.max_len}.pt", map_location="cpu", weights_only=False)
    h_seq = emb_data["embeddings"].float().to(device)
    accs = emb_data["uniprot_acc"]
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N, D = h_seq.shape
    print(f"Loaded {args.backbone}: {N:,} x {D} | raw_cos={emb_data['raw_pairwise_cos_mean']:.4f}, centered_cos={emb_data['centered_pairwise_cos_mean']:.4f}")

    # Cluster-30 splits
    cdf = pd.read_csv(proc / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx = np.where(split_arr == "train")[0]
    va_idx = np.where(split_arr == "val")[0]
    te_idx = np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)
    te_mask_t = torch.from_numpy(split_arr == "test").to(device)

    # Load 2022 PPI + temporal delta + HuRI
    ppi22_df = pd.read_parquet(proc / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    ppid_df = pd.read_parquet(proc / "labels_ppi_temporal_delta.parquet")
    rng_q = np.random.default_rng(42)
    both_df = ppid_df[ppid_df["regime"] == "both_seen"]
    if len(both_df) > 2000:
        both_df = both_df.iloc[rng_q.choice(len(both_df), 2000, replace=False)]
    one_df = ppid_df[ppid_df["regime"] == "one_unseen"]
    # Put the unseen node in column 0 so z_cold masks the unseen node cleanly!
    one_u = np.where(one_df["src_in_2022"].to_numpy() == 0, one_df["src"].map(acc_to_idx).to_numpy(), one_df["dst"].map(acc_to_idx).to_numpy())
    one_v = np.where(one_df["src_in_2022"].to_numpy() == 0, one_df["dst"].map(acc_to_idx).to_numpy(), one_df["src"].map(acc_to_idx).to_numpy())
    both_pairs = np.stack([both_df["src"].map(acc_to_idx).to_numpy(), both_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    one_pairs = np.stack([one_u, one_v], axis=1)

    huri_df = pd.read_parquet(proc / "labels_ppi_external_huri_novel.parquet")
    if len(huri_df) > 2000:
        huri_df = huri_df.iloc[rng_q.choice(len(huri_df), 2000, replace=False)]
    huri_pairs = np.stack([huri_df["src"].map(acc_to_idx).to_numpy(), huri_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    ppi_queries = {
        "biogrid_both_seen": both_pairs,
        "biogrid_one_unseen": one_pairs,
        "biogrid_one_unseen_cold": one_pairs,
        "huri_novel": huri_pairs,
    }
    unseen_mask_t = torch.zeros(N, dtype=torch.bool, device=device)
    unseen_mask_t[torch.from_numpy(one_u).long().to(device)] = True

    # Task 1A: GO-MF top 50 experimental terms
    go_df = pd.read_parquet(proc / "labels_go_experimental.parquet")
    gomf = go_df[go_df["aspect"] == "F"]
    top_go = gomf["go_id"].value_counts().head(50).index.tolist()
    go_to_c = {g: i for i, g in enumerate(top_go)}
    Y_go = np.zeros((N, len(top_go)), dtype=np.float32)
    sub_go = gomf[gomf["go_id"].isin(go_to_c)]
    Y_go[sub_go["uniprot_acc"].map(acc_to_idx).to_numpy(), sub_go["go_id"].map(go_to_c).to_numpy()] = 1.0

    # Task 3A: Open Targets top 20 shared diseases (strict score >= 0.5)
    ot22 = pd.read_parquet(proc / "channel_disease_ot_22.11.parquet")
    ot22_s = ot22[ot22["max_score"] >= 0.5]
    otd = pd.read_parquet(proc / "labels_disease_ot_temporal_delta.parquet")
    otd_s = otd[otd["max_score"] >= 0.5]
    shared_dis = set(ot22_s["diseaseId"]) & set(otd_s["diseaseId"])
    top_dis = ot22_s[ot22_s["diseaseId"].isin(shared_dis)]["diseaseId"].value_counts().head(20).index.tolist()
    dis_to_c = {d: i for i, d in enumerate(top_dis)}
    Y_ot22 = np.zeros((N, len(top_dis)), dtype=np.float32)
    s22 = ot22_s[ot22_s["diseaseId"].isin(dis_to_c)]
    Y_ot22[s22["uniprot_acc"].map(acc_to_idx).to_numpy(), s22["diseaseId"].map(dis_to_c).to_numpy()] = 1.0
    Y_ot26_new = np.zeros((N, len(top_dis)), dtype=np.float32)
    sd = otd_s[otd_s["diseaseId"].isin(dis_to_c)]
    Y_ot26_new[sd["uniprot_acc"].map(acc_to_idx).to_numpy(), sd["diseaseId"].map(dis_to_c).to_numpy()] = 1.0
    print(f"Tasks ready: GO-MF={Y_go.shape}, OT-strict(>=0.5) 22.11={int(Y_ot22.sum())} / 26_new={int(Y_ot26_new.sum())}")

    # Task 3B: Reactome 19 subtree-masked target pathways
    pw_df = pd.read_parquet(snaps / "pathway_subtree_masked/target_labels.parquet")
    pw_ids = sorted(pw_df["pathway_id"].unique())
    pw_to_c = {p: i for i, p in enumerate(pw_ids)}
    Y_pw = np.zeros((N, len(pw_ids)), dtype=np.float32)
    Y_pw[pw_df["uniprot_acc"].map(acc_to_idx).to_numpy(), pw_df["pathway_id"].map(pw_to_c).to_numpy()] = 1.0

    # Load 3 snapshots
    snap_data = {}
    for sname in ["base_2022", "disease_cross_scale", "pathway_subtree_masked"]:
        sd_pt = torch.load(snaps / f"{sname}/channels.pt", map_location=device, weights_only=False)
        snap_data[sname] = sd_pt

    all_results: Dict = {"backbone": args.backbone, "seeds": args.seeds, "methods": {}}

    for method in args.methods:
        print(f"\n==================== {method} ====================", flush=True)
        seed_runs = []
        for seed in args.seeds:
            t_s = time.time()
            rec: Dict = {"seed": seed}

            # --- Snapshot 1: base_2022 (GO-MF + PPI temporal + HuRI) ---
            sb = snap_data["base_2022"]
            if method in ("B0_Frozen", "A1_LayerNorm"):
                ad_b, aux_b = None, {}
            else:
                ad_b, aux_b = train_stage1_adapter(
                    method, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"],
                    tr_idx_t, ppi22, seed=seed, epochs=args.epochs,
                    lam_orth=args.lam_orth if method == "M5_GraphResidualV2" else 0.0,
                )
            z_b_obs, info_b = export_embeddings(method, ad_b, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, seed=seed)
            z_b_cold_te, _ = export_embeddings(method, ad_b, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, force_zero_graph_mask=te_mask_t, seed=seed)
            all_mask_t = torch.ones(N, dtype=torch.bool, device=device)
            z_b_cold_all, info_b_cold = export_embeddings(method, ad_b, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, force_zero_graph_mask=all_mask_t, seed=seed)
            if info_b and info_b_cold:
                info_b["gate_mean_all_cold"] = info_b_cold["gate_mean_ind"]

            rec["geom_base"] = geometry_diagnostics(h_seq, z_b_obs, tr_idx_t)
            rec["adapter_info_base"] = info_b
            rec["go_mf_obs"] = eval_multilabel_probe(z_b_obs, Y_go, tr_idx, va_idx, te_idx, seed)
            rec["go_mf_cold"] = eval_multilabel_probe(z_b_obs, Y_go, tr_idx, va_idx, te_idx, seed, z_te_override=z_b_cold_te)
            rec["ppi"] = train_ppi_scorer_and_eval(z_b_obs, z_b_cold_all, ppi22, ppi_queries, seed)

            # Leave-One-Relation-Out on M5 (inference-time ablation)
            if method == "M5_GraphResidualV2":
                loro = {}
                for cname, keep in [("no_reactome", [0, 2, 3]), ("no_disease", [0, 1, 2]), ("ppi_only", [0])]:
                    z_ab, _ = export_embeddings(method, ad_b, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, channel_keep=keep, seed=seed)
                    loro[cname] = train_ppi_scorer_and_eval(z_ab, z_b_cold_all, ppi22, {"biogrid_both_seen": both_pairs, "biogrid_one_unseen": one_pairs}, seed, epochs=12)
                rec["ppi_loro"] = loro

            # --- Snapshot 2: disease_cross_scale (ZERO disease edges!) ---
            sdis = snap_data["disease_cross_scale"]
            if method in ("B0_Frozen", "A1_LayerNorm"):
                z_d_obs, z_d_cold = z_b_obs, z_b_cold_te
            else:
                ad_d, aux_d = train_stage1_adapter(
                    method, h_seq, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"],
                    tr_idx_t, ppi22, seed=seed, epochs=args.epochs,
                    lam_orth=args.lam_orth if method == "M5_GraphResidualV2" else 0.0,
                )
                z_d_obs, info_d = export_embeddings(method, ad_d, h_seq, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux_d, seed=seed)
                z_d_cold, _ = export_embeddings(method, ad_d, h_seq, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux_d, force_zero_graph_mask=te_mask_t, seed=seed)
                rec["adapter_info_disease"] = info_d
            rec["ot_cluster30_obs"] = eval_multilabel_probe(z_d_obs, Y_ot22, tr_idx, va_idx, te_idx, seed)
            rec["ot_cluster30_cold"] = eval_multilabel_probe(z_d_obs, Y_ot22, tr_idx, va_idx, te_idx, seed, z_te_override=z_d_cold)
            # Temporal 2026 new targets (train on 22.11 train clusters, eval on 26.12 new labels in test clusters)
            rec["ot_temporal_new"] = eval_multilabel_probe(z_d_obs, np.where(np.isin(np.arange(N), te_idx)[:, None], Y_ot26_new, Y_ot22), tr_idx, va_idx, te_idx, seed)

            # --- Snapshot 3: pathway_subtree_masked (19 targets, 164 subtree removed!) ---
            spw = snap_data["pathway_subtree_masked"]
            if method in ("B0_Frozen", "A1_LayerNorm"):
                z_p_obs, z_p_cold = z_b_obs, z_b_cold_te
            else:
                ad_p, aux_p = train_stage1_adapter(
                    method, h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"],
                    tr_idx_t, ppi22, seed=seed, epochs=args.epochs,
                    lam_orth=args.lam_orth if method == "M5_GraphResidualV2" else 0.0,
                )
                z_p_obs, info_p = export_embeddings(method, ad_p, h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"], aux_p, seed=seed)
                z_p_cold, _ = export_embeddings(method, ad_p, h_seq, spw["rel_embs"], spw["rel_mask"], spw["degrees"], aux_p, force_zero_graph_mask=te_mask_t, seed=seed)
                rec["adapter_info_pathway"] = info_p
            rec["reactome_19_obs"] = eval_multilabel_probe(z_p_obs, Y_pw, tr_idx, va_idx, te_idx, seed)
            rec["reactome_19_cold"] = eval_multilabel_probe(z_p_obs, Y_pw, tr_idx, va_idx, te_idx, seed, z_te_override=z_p_cold)

            seed_runs.append(rec)
            print(
                f"  seed={seed} ({time.time()-t_s:.1f}s) | "
                f"GO={rec['go_mf_obs']['macro_auprc']:.3f}/{rec['go_mf_cold']['macro_auprc']:.3f} | "
                f"PPI(both)={rec['ppi']['biogrid_both_seen']['mrr']:.3f} PPI(1un)={rec['ppi']['biogrid_one_unseen']['mrr']:.3f} "
                f"PPI(cold)={rec['ppi']['biogrid_one_unseen_cold']['mrr']:.3f} HuRI={rec['ppi']['huri_novel']['mrr']:.3f} | "
                f"OT={rec['ot_cluster30_obs']['macro_auprc']:.3f}/{rec['ot_temporal_new']['macro_auprc']:.3f} | "
                f"PW={rec['reactome_19_obs']['macro_auprc']:.3f}/{rec['reactome_19_cold']['macro_auprc']:.3f} | "
                f"CKA32={rec['geom_base']['cka_top32_pcs']:.3f}",
                flush=True,
            )

        all_results["methods"][method] = seed_runs

    # Print summary table (mean ± sd)
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_json = res_dir / f"mvp_{args.backbone}_{args.tag}.json"
    out_json.write_text(json.dumps(all_results, indent=2) + "\n")

    print("\n================ SUMMARY (mean ± sd over 3 seeds) ================")
    def ms(vals):
        return f"{np.mean(vals):.3f}±{np.std(vals):.3f}"
    hdr = f"{'Method':<20} {'GO_obs':>11} {'GO_cold':>11} {'PPI_both':>11} {'PPI_1un':>11} {'PPI_cold':>11} {'HuRI':>11} {'OT_obs':>11} {'OT_new':>11} {'PW_obs':>11} {'CKA32':>11}"
    print(hdr)
    for m, runs in all_results["methods"].items():
        print(
            f"{m:<20} "
            f"{ms([r['go_mf_obs']['macro_auprc'] for r in runs]):>11} "
            f"{ms([r['go_mf_cold']['macro_auprc'] for r in runs]):>11} "
            f"{ms([r['ppi']['biogrid_both_seen']['mrr'] for r in runs]):>11} "
            f"{ms([r['ppi']['biogrid_one_unseen']['mrr'] for r in runs]):>11} "
            f"{ms([r['ppi']['biogrid_one_unseen_cold']['mrr'] for r in runs]):>11} "
            f"{ms([r['ppi']['huri_novel']['mrr'] for r in runs]):>11} "
            f"{ms([r['ot_cluster30_obs']['macro_auprc'] for r in runs]):>11} "
            f"{ms([r['ot_temporal_new']['macro_auprc'] for r in runs]):>11} "
            f"{ms([r['reactome_19_obs']['macro_auprc'] for r in runs]):>11} "
            f"{ms([r['geom_base']['cka_top32_pcs'] for r in runs]):>11}"
        )
    print(f"\nSaved full JSON results to {out_json}")


if __name__ == "__main__":
    main()
