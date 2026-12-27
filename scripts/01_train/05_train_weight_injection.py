#!/usr/bin/env python3
"""
05_train_weight_injection.py — Fair Parametric vs. Non-Parametric KG Injection
comparison on a single RTX 4090D (24 GB VRAM).

Compares 5 injection strategies on ESM-2 150M (same 2022 KG, same loss, same eval):
  - B0_Frozen          : Raw frozen pLM (0 trainable params)
  - M1_KG_FullFT       : Full fine-tuning of all 150M pLM weights (parametric)
  - M2_KG_LoRA         : LoRA PEFT on q/k/v/dense (r=16, ~2.8M params, parametric)
  - M3_GraphPrefix     : Frozen pLM + 4 KG-conditioned soft-prefix tokens (layer-level)
  - M5_GraphResidualV2 : Frozen pLM + post-hoc zero-init gated orthogonal residual (ours)

Across 3 fair arenas:
  - Arena A (Zero-Graph Inductive Cold-Start): GO-MF cluster30, PPI one_unseen, HuRI novel
  - Arena B (2026 Knowledge Hot-Swap, 0-retrain): Fold-in 50% of 2022->2026 BioGRID delta
    into the locked 2022 SVD basis via Nystrom projection -> evaluate on held-out 50% delta
    and strictly disjoint HuRI novel (M1/M2 stay frozen; M3/M5 absorb without retraining)
  - Arena C (Forgetting & Compute Pareto): CKA32, centered self-cosine, GO-MF retention,
    trainable params, train time, hot-swap inference latency, peak VRAM (GB)

Usage:
  python scripts/05_train_weight_injection.py --seeds 42 --steps 800 --tag s1
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from transformers import AutoModel, AutoTokenizer

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from protgraft.model import (
    RelationDisentangledEncoder,
    centered_pairwise_preservation_loss,
)

# Import exact evaluation utilities from scripts/04_run_mvp.py for 100% parity
_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_conf(rel_mask: torch.Tensor, degrees: torch.Tensor, in_graph: torch.Tensor, max_sim: torch.Tensor) -> torch.Tensor:
    tot_deg = degrees.sum(dim=1, keepdim=True).clamp_min(0.0)
    log_deg = torch.log1p(tot_deg) / 10.0
    cov = rel_mask.mean(dim=1, keepdim=True)
    return torch.cat([in_graph, log_deg, cov, max_sim], dim=-1)


@torch.no_grad()
def precompute_knn_fallback(
    h_seq: torch.Tensor,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    train_idx: torch.Tensor,
    k: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = h_seq.device
    N = h_seq.size(0)
    seq_mean = h_seq[train_idx].mean(dim=0, keepdim=True)
    ref_valid = train_idx[rel_mask[train_idx].sum(dim=1) > 0]
    if len(ref_valid) < 16:
        ref_valid = train_idx
    r_c = F.normalize(h_seq[ref_valid] - seq_mean, dim=-1)
    ref_e = rel_embs[ref_valid]
    ref_m = rel_mask[ref_valid]

    pseudo_e = torch.zeros_like(rel_embs)
    pseudo_m = torch.zeros_like(rel_mask)
    pseudo_sim = torch.zeros((N, 1), device=device)
    for s0 in range(0, N, 2048):
        s1 = min(N, s0 + 2048)
        q_c = F.normalize(h_seq[s0:s1] - seq_mean, dim=-1)
        sim = q_c @ r_c.T
        sim = sim.masked_fill(sim > 0.99999, -1e9)
        top_sim, top_idx = sim.topk(k, dim=-1)
        w = F.softmax(top_sim / 0.07, dim=-1)
        ne = ref_e[top_idx]
        nm = ref_m[top_idx]
        ew = w.unsqueeze(-1) * nm
        den = ew.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
        pseudo_e[s0:s1] = (ew.unsqueeze(-1) * ne).sum(dim=1) / den
        pseudo_m[s0:s1] = (ew.sum(dim=1) > 0).float()
        pseudo_sim[s0:s1] = top_sim[:, 0:1].clamp(0.0, 1.0)
    return pseudo_e, pseudo_m, pseudo_sim


def build_ppi_foldin_channel(
    n_proteins: int,
    ppi_2022: np.ndarray,
    ppi_extra: np.ndarray,
    dim: int = 64,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build 2022 PPI PPMI-SVD basis (V_2022) and fold-in (ppi_2022 + ppi_extra) into
    the EXACT SAME locked 2022 orthogonal basis (zero basis rotation, zero retraining!).
    Returns (e22, m22, d22, e26_fold, m26_fold, d26_fold).
    """
    def make_ppmi(edges: np.ndarray) -> Tuple[sp.csr_matrix, np.ndarray]:
        u, v = edges[:, 0], edges[:, 1]
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_proteins, n_proteins))
        adj.sum_duplicates()
        adj.data[:] = 1.0
        deg_1 = np.asarray(adj.sum(axis=1)).ravel()
        inv_d = sp.diags(np.where(deg_1 > 0, 1.0 / np.maximum(deg_1, 1.0), 0.0))
        adj2 = (adj + 0.25 * (inv_d @ (adj @ adj))).tocsr().astype(np.float32)
        adj2.sum_duplicates()
        dr = np.asarray(adj2.sum(axis=1)).ravel()
        dc = np.asarray(adj2.sum(axis=0)).ravel()
        tot = float(dr.sum())
        coo = adj2.tocoo()
        pmi = np.log(np.maximum(coo.data * tot / np.maximum(dr[coo.row] * dc[coo.col], 1e-8), 1e-8))
        ppmi = sp.csr_matrix((np.maximum(pmi, 0.0).astype(np.float32), (coo.row, coo.col)), shape=adj2.shape)
        ppmi.eliminate_zeros()
        return ppmi, deg_1.astype(np.float32)

    ppmi22, d22 = make_ppmi(ppi_2022)
    svd = TruncatedSVD(n_components=dim, random_state=seed, n_iter=7)
    U22 = svd.fit_transform(ppmi22).astype(np.float32)  # ppmi22 @ V.T

    def norm_rows(U: np.ndarray, d1: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        nz = (norms.ravel() > 1e-8) & (d1 > 0)
        out = np.zeros_like(U, dtype=np.float32)
        out[nz] = U[nz] / norms[nz]
        return torch.from_numpy(out), torch.from_numpy(nz.astype(np.float32)), torch.from_numpy(d1)

    e22, m22, td22 = norm_rows(U22, d22)

    # Fold-in updated graph: svd.transform computes ppmi_new @ V_2022^T directly in the locked 2022 basis!
    all_edges = np.concatenate([ppi_2022, ppi_extra], axis=0)
    ppmi26, d26 = make_ppmi(all_edges)
    U26 = svd.transform(ppmi26).astype(np.float32)
    e26, m26, td26 = norm_rows(U26, d26)
    return e22, m22, td22, e26, m26, td26


class GraphPrefixModule(nn.Module):
    """M3: Generates K=4 KG-conditioned soft-prefix tokens for frozen ESM-2."""

    def __init__(self, seq_dim: int, num_relations: int, rel_in_dim: int, n_prefix: int = 4, graph_dim: int = 256) -> None:
        super().__init__()
        self.n_prefix = n_prefix
        self.seq_dim = seq_dim
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_std", torch.ones(seq_dim))
        self.rel_enc = RelationDisentangledEncoder(num_relations, rel_in_dim, seq_dim, graph_dim)
        self.to_prefix = nn.Sequential(
            nn.Linear(graph_dim + 4, graph_dim),
            nn.LayerNorm(graph_dim),
            nn.GELU(),
            nn.Linear(graph_dim, n_prefix * seq_dim),
        )
        # Near-zero initialization so ESM-2 starts close to its pretrained state
        nn.init.normal_(self.to_prefix[-1].weight, std=1e-3)
        nn.init.zeros_(self.to_prefix[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def set_sequence_stats(self, train_h: torch.Tensor) -> None:
        self.seq_mean.copy_(train_h.mean(dim=0))
        self.seq_std.copy_(train_h.std(dim=0).clamp_min(1e-5))

    def forward(self, h_seq: torch.Tensor, rel_embs: torch.Tensor, rel_mask: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
        hn = (h_seq - self.seq_mean) / self.seq_std
        g, _ = self.rel_enc(hn, rel_embs, rel_mask)
        p = self.to_prefix(torch.cat([g, conf], dim=-1)).view(-1, self.n_prefix, self.seq_dim)
        return torch.tanh(self.alpha) * p


def encode_esm_batch(
    backbone: nn.Module,
    tokenizer,
    seqs: List[str],
    device: torch.device,
    max_len: int = 1024,
    prefix_tokens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Length-sorted 2-microbatch encoding cuts quadratic attention padding ~2x with identical gradients!
    n = len(seqs)
    if n > 12 and torch.is_grad_enabled():
        order = sorted(range(n), key=lambda i: len(seqs[i]))
        mid = n // 2
        z1 = _encode_esm_chunk(backbone, tokenizer, [seqs[i] for i in order[:mid]], device, max_len, prefix_tokens[order[:mid]] if prefix_tokens is not None else None)
        z2 = _encode_esm_chunk(backbone, tokenizer, [seqs[i] for i in order[mid:]], device, max_len, prefix_tokens[order[mid:]] if prefix_tokens is not None else None)
        z_cat = torch.cat([z1, z2], dim=0)
        inv = torch.empty(n, dtype=torch.long, device=device)
        inv[torch.tensor(order, dtype=torch.long, device=device)] = torch.arange(n, device=device)
        return z_cat[inv]
    return _encode_esm_chunk(backbone, tokenizer, seqs, device, max_len, prefix_tokens)


def _encode_esm_chunk(
    backbone: nn.Module,
    tokenizer,
    seqs: List[str],
    device: torch.device,
    max_len: int = 1024,
    prefix_tokens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    tok = tokenizer(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len + 2)
    input_ids = tok["input_ids"].to(device, non_blocking=True)
    attn_mask = tok["attention_mask"].to(device, non_blocking=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if prefix_tokens is None:
            out = backbone(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)
            hidden = out.last_hidden_state
        else:
            # Handle ESM-2 embeddings (including token_dropout) cleanly before prepending prefix
            base_model = backbone
            emb = base_model.embeddings(input_ids=input_ids, attention_mask=attn_mask)
            B, K, D = prefix_tokens.shape
            full_emb = torch.cat([prefix_tokens.to(emb.dtype), emb], dim=1)
            full_mask = torch.cat([torch.ones((B, K), device=device, dtype=attn_mask.dtype), attn_mask], dim=1)
            ext_mask = base_model.get_extended_attention_mask(full_mask, full_mask.shape, device=device)
            enc_out = base_model.encoder(full_emb, attention_mask=ext_mask, return_dict=True)
            # EsmEncoder.forward already applies emb_layer_norm_after internally
            hidden = enc_out.last_hidden_state[:, K:, :]

    hidden_f = hidden.float()
    pool_mask = attn_mask.clone().float()
    if tokenizer.cls_token_id is not None:
        pool_mask[input_ids == tokenizer.cls_token_id] = 0.0
    if tokenizer.eos_token_id is not None:
        pool_mask[input_ids == tokenizer.eos_token_id] = 0.0
    denom = pool_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (hidden_f * pool_mask.unsqueeze(-1)).sum(dim=1) / denom


@torch.no_grad()
def extract_all_esm(
    backbone: nn.Module,
    tokenizer,
    trunc_seqs: List[str],
    device: torch.device,
    max_len: int = 1024,
    batch_tokens: int = 20480,
    prefix_all: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    backbone.eval()
    n = len(trunc_seqs)
    dim = backbone.config.hidden_size
    order = sorted(range(n), key=lambda i: len(trunc_seqs[i]))
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max = 0
    for idx in order:
        L = len(trunc_seqs[idx]) + 2
        if cur and (max(cur_max, L) * (len(cur) + 1) > batch_tokens or len(cur) >= 64):
            batches.append(cur)
            cur = [idx]
            cur_max = L
        else:
            cur.append(idx)
            cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)

    out_embs = torch.empty((n, dim), dtype=torch.float32)
    for b_idx in batches:
        b_seqs = [trunc_seqs[i] for i in b_idx]
        p_tok = prefix_all[b_idx].to(device, non_blocking=True) if prefix_all is not None else None
        z = encode_esm_batch(backbone, tokenizer, b_seqs, device, max_len=max_len, prefix_tokens=p_tok)
        out_embs[b_idx] = z.cpu()
    return out_embs


class InBatchKGHead(nn.Module):
    """Same bilinear PPI + channel-alignment loss head as Stage-1 adapter."""

    def __init__(self, dim: int, num_channels: int, rel_in_dim: int) -> None:
        super().__init__()
        self.ppi_rel = nn.Parameter(torch.ones(dim) * 0.5)
        self.ch_projs = nn.ModuleList([nn.Linear(dim, rel_in_dim) for _ in range(num_channels)])

    def ppi_inbatch_bpr(self, zu: torch.Tensor, zv: torch.Tensor) -> torch.Tensor:
        # Pairwise scores among B positive pairs using all off-diagonal zv as negatives
        zu_n = F.normalize(zu, dim=-1)
        zv_n = F.normalize(zv, dim=-1)
        logits = (zu_n * self.ppi_rel) @ zv_n.T * 10.0  # [B, B]
        pos = logits.diag().unsqueeze(1)
        mask = ~torch.eye(logits.size(0), dtype=torch.bool, device=logits.device)
        neg = logits[mask].view(logits.size(0), -1)
        return F.softplus(-(pos - neg)).mean()

    def channel_align_loss(self, z: torch.Tensor, rel_embs: torch.Tensor, rel_mask: torch.Tensor) -> torch.Tensor:
        loss = z.new_zeros(())
        cnt = 0
        for r, proj in enumerate(self.ch_projs):
            m = rel_mask[:, r] > 0
            if m.sum() < 2:
                continue
            pred = F.normalize(proj(z[m]), dim=-1)
            tgt = F.normalize(rel_embs[m, r, :], dim=-1)
            loss = loss + (1.0 - (pred * tgt).sum(dim=-1)).mean()
            cnt += 1
        return loss / max(cnt, 1)


def make_prefix_inputs(
    idx: torch.Tensor,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    degrees: torch.Tensor,
    pseudo_e: torch.Tensor,
    pseudo_m: torch.Tensor,
    pseudo_sim: torch.Tensor,
    do_drop: bool = False,
    force_cold: bool = False,
    node_drop: float = 0.25,
    ch_drop: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = rel_embs.device
    B, R = idx.size(0), rel_mask.size(1)
    if force_cold:
        keep_m = torch.zeros((B, R), dtype=torch.bool, device=device)
    else:
        obs_m = rel_mask[idx] > 0
        if do_drop:
            nd = torch.rand((B, 1), device=device) < node_drop
            cd = torch.rand((B, R), device=device) < ch_drop
            keep_m = obs_m & (~nd) & (~cd)
        else:
            keep_m = obs_m
    miss_m = ~keep_m
    re_in = torch.where(miss_m.unsqueeze(-1), pseudo_e[idx], rel_embs[idx])
    rm_in = torch.where(miss_m, pseudo_m[idx], rel_mask[idx])
    obs_deg = degrees[idx] * keep_m.float()
    in_g = (keep_m.sum(dim=1, keepdim=True) > 0).float()
    eff_sim = torch.where(keep_m.all(dim=1, keepdim=True), torch.ones((B, 1), device=device), pseudo_sim[idx])
    cf_in = compute_conf(keep_m.float(), obs_deg, in_g, eff_sim)
    return re_in, rm_in, cf_in


def train_and_extract_parametric(
    method: str,
    repo: str,
    trunc_seqs: List[str],
    h_seq: torch.Tensor,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    degrees: torch.Tensor,
    rel_embs_26: torch.Tensor,
    rel_mask_26: torch.Tensor,
    degrees_26: torch.Tensor,
    tr_idx_t: torch.Tensor,
    ppi22: np.ndarray,
    seed: int,
    steps: int = 800,
    pairs_per_step: int = 16,
    max_len: int = 1024,
    lam_pres: float = 0.25,
) -> Dict:
    set_seed(seed)
    device = h_seq.device
    N, D = h_seq.shape
    _, R, Dr = rel_embs.shape
    seq_mean = h_seq[tr_idx_t].mean(dim=0)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(repo)
    backbone = AutoModel.from_pretrained(repo)
    prefix_mod: Optional[GraphPrefixModule] = None

    if method == "M1_KG_FullFT":
        backbone.gradient_checkpointing_enable()
        lr = 2e-5
    elif method == "M2_KG_LoRA":
        from peft import LoraConfig, get_peft_model
        backbone.gradient_checkpointing_enable()
        lcfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["query", "key", "value", "dense"],
            bias="none",
        )
        backbone = get_peft_model(backbone, lcfg)
        lr = 2e-4
    elif method == "M3_GraphPrefix":
        for p in backbone.parameters():
            p.requires_grad_(False)
        backbone.gradient_checkpointing_enable()
        # Keep backbone in train() mode so HF EsmEncoder activates gradient_checkpointing,
        # while disabling dropout layers so frozen backbone features remain deterministic!
        for mod in backbone.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = 0.0
        prefix_mod = GraphPrefixModule(D, R, Dr, n_prefix=4, graph_dim=256).to(device)
        prefix_mod.set_sequence_stats(h_seq[tr_idx_t])
        lr = 5e-4
    else:
        raise ValueError(method)

    backbone.to(device)
    head = InBatchKGHead(D, R, Dr).to(device)

    train_params = [p for p in backbone.parameters() if p.requires_grad]
    if prefix_mod is not None:
        train_params += list(prefix_mod.parameters())
    n_trainable = sum(p.numel() for p in train_params)
    opt = torch.optim.AdamW(train_params + list(head.parameters()), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    pseudo_e, pseudo_m, pseudo_sim = precompute_knn_fallback(h_seq, rel_embs, rel_mask, tr_idx_t)
    # Use 90% of 2022 PPI for training (same split seed as 04_run_mvp)
    rng = np.random.default_rng(seed)
    ep = rng.permutation(len(ppi22))
    nv = max(1000, int(0.1 * len(ppi22)))
    tr_e = ppi22[ep[nv:]]

    # Cap max_len during FT forward to 512 for speed if needed? Keep 768 (covers >82% of human proteins) for 4090D speed+accuracy!
    # Wait: keep 1024 for exact consistency with cached embeddings (only slightly longer on 11% longest proteins).
    train_max_len = min(max_len, 768)

    t0 = time.time()
    backbone.train()
    if prefix_mod is not None:
        prefix_mod.train()
    head.train()

    for st in range(1, steps + 1):
        ei = rng.integers(0, len(tr_e), size=pairs_per_step)
        eu = tr_e[ei, 0]
        ev = tr_e[ei, 1]
        # Deduplicate proteins in batch so we never encode the same protein twice
        uniq_np, inv_np = np.unique(np.concatenate([eu, ev]), return_inverse=True)
        uniq_t = torch.from_numpy(uniq_np).long().to(device)
        inv_t = torch.from_numpy(inv_np).long().to(device)
        iu, iv = inv_t[:pairs_per_step], inv_t[pairs_per_step:]
        b_seqs = [trunc_seqs[i] for i in uniq_np]

        p_tok = None
        if prefix_mod is not None:
            re_in, rm_in, cf_in = make_prefix_inputs(uniq_t, rel_embs, rel_mask, degrees, pseudo_e, pseudo_m, pseudo_sim, do_drop=True)
            p_tok = prefix_mod(h_seq[uniq_t], re_in, rm_in, cf_in)

        z = encode_esm_batch(backbone, tokenizer, b_seqs, device, max_len=train_max_len, prefix_tokens=p_tok)
        loss_ppi = head.ppi_inbatch_bpr(z[iu], z[iv])
        loss_align = head.channel_align_loss(z, rel_embs[uniq_t], rel_mask[uniq_t])
        loss_pres = centered_pairwise_preservation_loss(h_seq[uniq_t], z, seq_mean)
        loss = loss_ppi + loss_align + lam_pres * loss_pres

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params + list(head.parameters()), 1.0)
        opt.step()
        sched.step()

        if st % 200 == 0 or st == steps:
            print(
                f"    [{method} seed={seed}] step {st:4d}/{steps} | "
                f"loss={loss.item():.4f} (ppi={loss_ppi.item():.3f} align={loss_align.item():.3f} pres={loss_pres.item():.3f}) | "
                f"{time.time()-t0:.1f}s",
                flush=True,
            )

    train_time = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # Extract full-proteome embeddings (2022 obs, cold-start, and 2026 hot-swap)
    if hasattr(backbone, "gradient_checkpointing_disable"):
        backbone.gradient_checkpointing_disable()
    backbone.eval()

    all_idx = torch.arange(N, device=device)
    if prefix_mod is None:
        t_inf = time.time()
        z_obs = extract_all_esm(backbone, tokenizer, trunc_seqs, device, max_len=max_len).to(device)
        inf_time = time.time() - t_inf
        z_cold = z_obs  # Parametric methods have no graph input at inference
        z_hotswap = z_obs  # Frozen weights cannot absorb 2026 edges without retraining
        hotswap_time = 0.0
    else:
        prefix_mod.eval()
        with torch.no_grad():
            re_o, rm_o, cf_o = make_prefix_inputs(all_idx, rel_embs, rel_mask, degrees, pseudo_e, pseudo_m, pseudo_sim, do_drop=False)
            p_obs = prefix_mod(h_seq, re_o, rm_o, cf_o).cpu()
            re_c, rm_c, cf_c = make_prefix_inputs(all_idx, rel_embs, rel_mask, degrees, pseudo_e, pseudo_m, pseudo_sim, force_cold=True)
            p_cold = prefix_mod(h_seq, re_c, rm_c, cf_c).cpu()
        t_inf = time.time()
        z_obs = extract_all_esm(backbone, tokenizer, trunc_seqs, device, max_len=max_len, prefix_all=p_obs).to(device)
        inf_time = time.time() - t_inf
        z_cold = extract_all_esm(backbone, tokenizer, trunc_seqs, device, max_len=max_len, prefix_all=p_cold).to(device)

        # Hot-swap 2026: M3 must re-run full 30-layer ESM-2 forward pass!
        t_hs = time.time()
        pe26, pm26, ps26 = precompute_knn_fallback(h_seq, rel_embs_26, rel_mask_26, tr_idx_t)
        with torch.no_grad():
            re_h, rm_h, cf_h = make_prefix_inputs(all_idx, rel_embs_26, rel_mask_26, degrees_26, pe26, pm26, ps26, do_drop=False)
            p_hs = prefix_mod(h_seq, re_h, rm_h, cf_h).cpu()
        z_hotswap = extract_all_esm(backbone, tokenizer, trunc_seqs, device, max_len=max_len, prefix_all=p_hs).to(device)
        hotswap_time = time.time() - t_hs

    del backbone, head, opt, sched, tokenizer
    if prefix_mod is not None:
        del prefix_mod
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "z_obs": z_obs,
        "z_cold": z_cold,
        "z_hotswap": z_hotswap,
        "compute": {
            "trainable_params": int(n_trainable),
            "train_time_sec": round(train_time, 1),
            "extract_time_sec": round(inf_time, 1),
            "hotswap_time_sec": round(hotswap_time, 3),
            "peak_vram_gb": round(peak_vram_gb, 2),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--methods", type=str, nargs="+", default=["B0_Frozen", "M1_KG_FullFT", "M2_KG_LoRA", "M3_GraphPrefix", "M5_GraphResidualV2"])
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--pairs-per-step", type=int, default=16)
    ap.add_argument("--lam-pres", type=float, default=0.25)
    ap.add_argument("--lam-orth", type=float, default=0.5)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--tag", type=str, default="s1")
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data/processed"
    if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
    from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
    snaps = _resolve_kg_snaps(ROOT)
    repo = "facebook/esm2_t30_150M_UR50D"

    emb_data = torch.load(ROOT / f"data/embeddings_cache/esm2_150m_L{args.max_len}.pt", map_location="cpu", weights_only=False)
    h_seq = emb_data["embeddings"].float().to(device)
    accs = emb_data["uniprot_acc"]
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N, D = h_seq.shape

    pdf = pd.read_parquet(proc / "proteins.parquet")
    seq_map = dict(zip(pdf["uniprot_acc"], pdf["sequence"]))
    trunc_seqs = [seq_map[a][: args.max_len] for a in accs]

    cdf = pd.read_csv(proc / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx = np.where(split_arr == "train")[0]
    va_idx = np.where(split_arr == "val")[0]
    te_idx = np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)
    te_mask_t = torch.from_numpy(split_arr == "test").to(device)

    # Load 2022 PPI + split 2022->2026 delta 50/50 into hot-swap A (inject) and eval B (held-out)
    ppi22_df = pd.read_parquet(proc / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    ppid_df = pd.read_parquet(proc / "labels_ppi_temporal_delta.parquet")
    rng_sp = np.random.default_rng(2026)
    perm_d = rng_sp.permutation(len(ppid_df))
    half = len(ppid_df) // 2
    delta_a_df = ppid_df.iloc[perm_d[:half]].reset_index(drop=True)
    delta_b_df = ppid_df.iloc[perm_d[half:]].reset_index(drop=True)
    delta_a = np.stack([delta_a_df["src"].map(acc_to_idx).to_numpy(), delta_a_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    delta_a_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in delta_a}

    # Build locked 2022 basis + 2026 fold-in PPI channel (zero leakage into delta_b!)
    print(f"Building locked 2022 PPI SVD basis & folding in {len(delta_a):,} hot-swap A edges...", flush=True)
    e22, m22, d22, e26, m26, d26 = build_ppi_foldin_channel(N, ppi22, delta_a, dim=64, seed=42)

    sb = torch.load(snaps / "base_2022/channels.pt", map_location="cpu", weights_only=False)
    rel_embs_22 = sb["rel_embs"].clone()
    rel_mask_22 = sb["rel_mask"].clone()
    degrees_22 = sb["degrees"].clone()
    rel_embs_22[:, 0] = e22
    rel_mask_22[:, 0] = m22
    degrees_22[:, 0] = d22

    rel_embs_26 = rel_embs_22.clone()
    rel_mask_26 = rel_mask_22.clone()
    degrees_26 = degrees_22.clone()
    rel_embs_26[:, 0] = e26
    rel_mask_26[:, 0] = m26
    degrees_26[:, 0] = d26

    rel_embs_22_d, rel_mask_22_d, degrees_22_d = rel_embs_22.to(device), rel_mask_22.to(device), degrees_22.to(device)
    rel_embs_26_d, rel_mask_26_d, degrees_26_d = rel_embs_26.to(device), rel_mask_26.to(device), degrees_26.to(device)

    # Queries strictly from delta_b (disjoint from 2022 & delta_a!) + HuRI disjoint from 2022 & delta_a
    both_b = delta_b_df[delta_b_df["regime"] == "both_seen"]
    rng_q = np.random.default_rng(42)
    if len(both_b) > 2000:
        both_b = both_b.iloc[rng_q.choice(len(both_b), 2000, replace=False)]
    both_pairs = np.stack([both_b["src"].map(acc_to_idx).to_numpy(), both_b["dst"].map(acc_to_idx).to_numpy()], axis=1)

    one_b = delta_b_df[delta_b_df["regime"] == "one_unseen"]
    one_u = np.where(one_b["src_in_2022"].to_numpy() == 0, one_b["src"].map(acc_to_idx).to_numpy(), one_b["dst"].map(acc_to_idx).to_numpy())
    one_v = np.where(one_b["src_in_2022"].to_numpy() == 0, one_b["dst"].map(acc_to_idx).to_numpy(), one_b["src"].map(acc_to_idx).to_numpy())
    one_pairs = np.stack([one_u, one_v], axis=1)

    huri_df = pd.read_parquet(proc / "labels_ppi_external_huri_novel.parquet")
    hu_u = huri_df["src"].map(acc_to_idx).to_numpy()
    hu_v = huri_df["dst"].map(acc_to_idx).to_numpy()
    keep_hu = np.array([(min(int(u), int(v)), max(int(u), int(v))) not in delta_a_set for u, v in zip(hu_u, hu_v)])
    huri_clean = np.stack([hu_u[keep_hu], hu_v[keep_hu]], axis=1)
    if len(huri_clean) > 2000:
        huri_clean = huri_clean[rng_q.choice(len(huri_clean), 2000, replace=False)]

    # Verify zero overlap between delta_a and both_pairs / one_pairs / huri_clean
    for qname, qp in [("both_b", both_pairs), ("one_b", one_pairs), ("huri_clean", huri_clean)]:
        ov = sum((min(int(u), int(v)), max(int(u), int(v))) in delta_a_set for u, v in qp)
        assert ov == 0, f"Leakage detected in {qname}: {ov}"
    print(f"Verified 0 leakage against hot-swap A | eval queries: both_b={len(both_pairs)}, one_b={len(one_pairs)}, huri={len(huri_clean)}", flush=True)

    ppi_queries = {
        "biogrid_both_seen_b": both_pairs,
        "biogrid_one_unseen_b": one_pairs,
        "biogrid_one_unseen_b_cold": one_pairs,
        "huri_novel": huri_clean,
    }

    # Task 1A: GO-MF top 50 experimental (Do-No-Harm)
    go_df = pd.read_parquet(proc / "labels_go_experimental.parquet")
    gomf = go_df[go_df["aspect"] == "F"]
    top_go = gomf["go_id"].value_counts().head(50).index.tolist()
    go_to_c = {g: i for i, g in enumerate(top_go)}
    Y_go = np.zeros((N, len(top_go)), dtype=np.float32)
    sub_go = gomf[gomf["go_id"].isin(go_to_c)]
    Y_go[sub_go["uniprot_acc"].map(acc_to_idx).to_numpy(), sub_go["go_id"].map(go_to_c).to_numpy()] = 1.0

    out_path = ROOT / f"results/weight_injection_esm2_150m_{args.tag}.json"
    if out_path.exists():
        results = json.loads(out_path.read_text())
        results["config"] = vars(args)
    else:
        results = {"config": vars(args), "methods": {}}

    for method in args.methods:
        print(f"\n==================== {method} ====================", flush=True)
        runs = []
        for seed in args.seeds:
            if method == "B0_Frozen":
                z_obs = z_cold = z_hs = h_seq.clone()
                comp = {"trainable_params": 0, "train_time_sec": 0.0, "extract_time_sec": 0.0, "hotswap_time_sec": 0.0, "peak_vram_gb": 0.0}
            elif method == "M5_GraphResidualV2":
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.time()
                ad, aux = mvp04.train_stage1_adapter(
                    "M5_GraphResidualV2", h_seq, rel_embs_22_d, rel_mask_22_d, degrees_22_d,
                    tr_idx_t, ppi22, seed=seed, epochs=30, lam_pres=args.lam_pres, lam_orth=args.lam_orth,
                )
                tr_t = time.time() - t0
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                n_par = sum(p.numel() for p in ad.parameters() if p.requires_grad)

                t_inf = time.time()
                z_obs, info_b = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_seq, rel_embs_22_d, rel_mask_22_d, degrees_22_d, aux, seed=seed)
                inf_t = time.time() - t_inf
                all_m = torch.ones(N, dtype=torch.bool, device=device)
                z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_seq, rel_embs_22_d, rel_mask_22_d, degrees_22_d, aux, force_zero_graph_mask=all_m, seed=seed)

                # Zero-retrain 2026 hot-swap!
                t_hs = time.time()
                pe26, pm26, ps26 = precompute_knn_fallback(h_seq, rel_embs_26_d, rel_mask_26_d, tr_idx_t)
                aux26 = {"pseudo_e": pe26, "pseudo_m": pm26, "pseudo_sim": ps26}
                z_hs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_seq, rel_embs_26_d, rel_mask_26_d, degrees_26_d, aux26, seed=seed)
                torch.cuda.synchronize(device)
                hs_t = time.time() - t_hs

                comp = {
                    "trainable_params": int(n_par),
                    "train_time_sec": round(tr_t, 1),
                    "extract_time_sec": round(inf_t, 3),
                    "hotswap_time_sec": round(hs_t, 3),
                    "peak_vram_gb": round(peak_gb, 2),
                }
            else:
                pack = train_and_extract_parametric(
                    method, repo, trunc_seqs, h_seq,
                    rel_embs_22_d, rel_mask_22_d, degrees_22_d,
                    rel_embs_26_d, rel_mask_26_d, degrees_26_d,
                    tr_idx_t, ppi22, seed=seed,
                    steps=args.steps, pairs_per_step=args.pairs_per_step,
                    max_len=args.max_len, lam_pres=args.lam_pres,
                )
                z_obs, z_cold, z_hs, comp = pack["z_obs"], pack["z_cold"], pack["z_hotswap"], pack["compute"]

            geom = mvp04.geometry_diagnostics(h_seq, z_obs, tr_idx_t)
            go_obs = mvp04.eval_multilabel_probe(z_obs, Y_go, tr_idx, va_idx, te_idx, seed)
            go_cold = mvp04.eval_multilabel_probe(z_obs, Y_go, tr_idx, va_idx, te_idx, seed, z_te_override=z_cold)
            ppi_22 = mvp04.train_ppi_scorer_and_eval(z_obs, z_cold, ppi22, ppi_queries, seed)

            # Evaluate 2026 hot-swap using a scorer trained strictly on 2022 embeddings?
            # Even better: re-train ONLY the lightweight linear-MLP scorer on 2022 PPI with z_hs vs z_obs
            # (or apply the exact 2022 scorer directly via zero-retrain!). Here train scorer on 2022 PPI with z_hs
            # for 100% fair comparison (neither method trains the scorer on delta_a).
            if method in ("M3_GraphPrefix", "M5_GraphResidualV2"):
                ppi_hs = mvp04.train_ppi_scorer_and_eval(z_hs, z_cold, ppi22, {
                    "biogrid_both_seen_b": both_pairs,
                    "biogrid_one_unseen_b": one_pairs,
                    "huri_novel": huri_clean,
                }, seed)
            else:
                ppi_hs = {k: ppi_22[k] for k in ("biogrid_both_seen_b", "biogrid_one_unseen_b", "huri_novel")}

            rec = {
                "seed": seed,
                "compute": comp,
                "geom": geom,
                "go_mf_obs": go_obs,
                "go_mf_cold": go_cold,
                "ppi_2022": ppi_22,
                "ppi_hotswap_2026": ppi_hs,
            }
            runs.append(rec)
            print(
                f"  seed={seed} | params={comp['trainable_params']/1e6:.2f}M train={comp['train_time_sec']}s hs={comp['hotswap_time_sec']}s vram={comp['peak_vram_gb']}GB | "
                f"GO={go_obs['macro_auprc']:.3f}/{go_cold['macro_auprc']:.3f} | "
                f"PPI22 both={ppi_22['biogrid_both_seen_b']['mrr']:.3f} 1un={ppi_22['biogrid_one_unseen_b']['mrr']:.3f} cold={ppi_22['biogrid_one_unseen_b_cold']['mrr']:.3f} huri={ppi_22['huri_novel']['mrr']:.3f} | "
                f"HS26 both={ppi_hs['biogrid_both_seen_b']['mrr']:.3f} 1un={ppi_hs['biogrid_one_unseen_b']['mrr']:.3f} huri={ppi_hs['huri_novel']['mrr']:.3f} | "
                f"CKA32={geom['cka_top32_pcs']:.3f} cen={geom['centered_self_cos_med']:.3f}",
                flush=True,
            )
            del z_obs, z_cold, z_hs
            gc.collect()
            torch.cuda.empty_cache()

        results["methods"][method] = runs
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"  [checkpoint saved -> {out_path}]", flush=True)

    print(f"\nSaved weight-injection comparison results to {out_path}")


if __name__ == "__main__":
    main()
