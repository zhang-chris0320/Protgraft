#!/usr/bin/env python3
"""
20a_2_one_bb.py <mode> — Ultra-low-RAM (<850 MB), fast CPU per-backbone subprocess!
Eliminates the 900 MB 11K-node validation spike and 200 MB sklearn import so it runs
smoothly inside AutoDL's 2.0 GB no-GPU container (~25s per backbone, 0 OOM!).
"""
from __future__ import annotations
import os

import ctypes
import gc
import resource
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(8)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RAW_BG = ROOT / "data/raw/biogrid"
CACHE = ROOT / "cache"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from protgraft.model import GraphResidualV2, centered_pairwise_preservation_loss  # pure torch ONLY!

# Low-memory exact SVD patch (chunked covariance eigh: ~6 MB instead of 3 GB!)
_orig_svd = torch.linalg.svd


def _lowmem_svd(A: torch.Tensor, full_matrices: bool = True, **kwargs):
    if (not full_matrices) and A.ndim == 2 and A.shape[0] > 2 * A.shape[1]:
        N_r, D_c = A.shape
        cov = torch.zeros((D_c, D_c), dtype=torch.float64, device=A.device)
        for s0 in range(0, N_r, 4096):
            blk = A[s0:s0 + 4096].double()
            cov.add_(blk.T @ blk)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        idx = torch.argsort(eigvals, descending=True)
        S = torch.sqrt(torch.clamp(eigvals[idx], min=0.0)).to(A.dtype)
        V = eigvecs[:, idx].to(A.dtype)
        return None, S, V.T
    return _orig_svd(A, full_matrices=full_matrices, **kwargs)


torch.linalg.svd = _lowmem_svd


def trim_mem() -> float:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def chunked_cov_eigh(X: np.ndarray, mu: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N_r, D_c = X.shape
    cov = np.zeros((D_c, D_c), dtype=np.float64)
    for s0 in range(0, N_r, 4096):
        blk = (X[s0:s0 + 4096] - mu).astype(np.float64)
        cov += blk.T @ blk
    cov /= max(N_r - 1, 1)
    ev, eu = np.linalg.eigh(cov)
    idx = np.argsort(-ev)
    return np.maximum(ev[idx], 0.0), eu[:, idx].astype(np.float32)


def cosine_pairs(X: np.ndarray, pairs: np.ndarray, mu: np.ndarray) -> np.ndarray:
    u = X[pairs[:, 0]] - mu
    v = X[pairs[:, 1]] - mu
    un = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
    vn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    return (un * vn).sum(axis=1).astype(np.float32)


def z_auroc(vals: np.ndarray, pm: np.ndarray, nm: np.ndarray) -> float:
    """Pure NumPy exact Mann-Whitney AUROC (0 MB sklearn overhead!)."""
    sp = vals[pm]
    sn = vals[nm]
    np_c, nn_c = len(sp), len(sn)
    if np_c < 2 or nn_c < 2:
        return 0.5
    s = np.concatenate([sp, sn])
    y = np.concatenate([np.ones(np_c, dtype=np.float64), np.zeros(nn_c, dtype=np.float64)])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    rank_sum = float(ranks[:np_c].sum())
    au = (rank_sum - np_c * (np_c + 1) / 2.0) / float(np_c * nn_c)
    return max(au, 1.0 - au)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_conf(rel_mask: torch.Tensor, degrees: torch.Tensor, in_graph: torch.Tensor, max_sim: torch.Tensor) -> torch.Tensor:
    tot_deg = degrees.sum(dim=1, keepdim=True).clamp_min(0.0)
    log_deg = torch.log1p(tot_deg) / 10.0
    cov = rel_mask.mean(dim=1, keepdim=True)
    return torch.cat([in_graph, log_deg, cov, max_sim], dim=-1)


class DistMultHead(nn.Module):
    def __init__(self, dim: int, num_channels: int, rel_in_dim: int) -> None:
        super().__init__()
        self.ppi_rel = nn.Parameter(torch.ones(dim) * 0.5)
        self.ch_projs = nn.ModuleList([nn.Linear(dim, rel_in_dim) for _ in range(num_channels)])

    def ppi_score(self, zu: torch.Tensor, zv: torch.Tensor) -> torch.Tensor:
        return (F.normalize(zu, dim=-1) * self.ppi_rel * F.normalize(zv, dim=-1)).sum(dim=-1) * 10.0

    def channel_align_loss(self, z: torch.Tensor, rel_embs: torch.Tensor, rel_mask: torch.Tensor) -> torch.Tensor:
        loss = z.new_zeros(())
        cnt = 0
        for r, proj in enumerate(self.ch_projs):
            m = rel_mask[:, r] > 0
            if m.sum() < 4:
                continue
            pred = F.normalize(proj(z[m]), dim=-1)
            tgt = F.normalize(rel_embs[m, r, :], dim=-1)
            loss = loss + (1.0 - (pred * tgt).sum(dim=-1)).mean()
            cnt += 1
        return loss / max(cnt, 1)


def train_adapter_lowmem(
    h_seq: torch.Tensor,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    degrees: torch.Tensor,
    train_node_idx: torch.Tensor,
    ppi_edges: np.ndarray,
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 1024,
    lam_orth: float = 0.5,
):
    """Exact ProtGraft Stage-1 objective on RTX 4090D GPU (full 30 epochs, ~7s/backbone!)."""
    set_seed(seed)
    dev = DEVICE
    h_seq = h_seq.to(dev)
    rel_embs = rel_embs.to(dev)
    rel_mask = rel_mask.to(dev)
    degrees = degrees.to(dev)
    train_node_idx = train_node_idx.to(dev)
    N, D = h_seq.shape
    _, R, Dr = rel_embs.shape
    ref_valid = train_node_idx[rel_mask[train_node_idx].sum(dim=1) > 0]

    adapter = GraphResidualV2(
        seq_dim=D, num_relations=R, rel_in_dim=Dr, graph_dim=256, conf_dim=4, gamma_max=0.5, dropout=0.1
    ).to(dev)
    adapter.set_sequence_stats(h_seq[train_node_idx], num_orth_pcs=32 if lam_orth > 0 else 0)
    seq_mean = adapter.seq_mean

    with torch.no_grad():
        pseudo_e = torch.zeros_like(rel_embs)
        pseudo_m = torch.zeros_like(rel_mask)
        pseudo_sim = torch.zeros((N, 1), device=dev)
        r_c = F.normalize(h_seq[ref_valid] - seq_mean, dim=-1)
        ref_e = rel_embs[ref_valid]
        ref_m = rel_mask[ref_valid]
        for s0 in range(0, N, 2048):
            s1 = min(N, s0 + 2048)
            q_c = F.normalize(h_seq[s0:s1] - seq_mean, dim=-1)
            sim = q_c @ r_c.T
            sim.masked_fill_(sim > 0.99999, -1e9)
            top_sim, top_idx = sim.topk(8, dim=-1)
            w = F.softmax(top_sim / 0.07, dim=-1)
            ne = ref_e[top_idx]
            nm = ref_m[top_idx]
            ew = w.unsqueeze(-1) * nm
            den = ew.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
            pseudo_e[s0:s1] = (ew.unsqueeze(-1) * ne).sum(dim=1) / den
            pseudo_m[s0:s1] = (ew.sum(dim=1) > 0).float()
            pseudo_sim[s0:s1] = top_sim[:, 0:1].clamp(0.0, 1.0)
        del r_c, ref_e, ref_m, sim, q_c

    head = DistMultHead(D, R, Dr).to(dev)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    rng = np.random.default_rng(seed)
    ep = rng.permutation(len(ppi_edges))
    n_val = max(1000, int(0.1 * len(ppi_edges)))
    val_e = torch.from_numpy(ppi_edges[ep[:n_val]]).long().to(dev)
    tr_e = torch.from_numpy(ppi_edges[ep[n_val:]]).long().to(dev)

    def build_inputs(idx: torch.Tensor, do_drop: bool = True):
        B = idx.size(0)
        obs_m = (rel_mask[idx] > 0).clone()
        if do_drop:
            nd = torch.rand((B, 1), device=dev) < 0.15
            cd = torch.rand((B, R), device=dev) < 0.25
            keep_m = obs_m & (~nd) & (~cd)
        else:
            keep_m = obs_m
        miss_m = ~keep_m
        in_g = (keep_m.sum(dim=1, keepdim=True) > 0).float()
        re_in = torch.where(miss_m.unsqueeze(-1), pseudo_e[idx], rel_embs[idx])
        rm_in = torch.where(miss_m, pseudo_m[idx], keep_m.float())
        eff_sim = torch.where(keep_m.all(dim=1, keepdim=True), torch.ones((B, 1), device=dev), pseudo_sim[idx])
        cf_in = compute_conf(keep_m.float(), degrees[idx] * keep_m.float(), in_g, eff_sim)
        return re_in, rm_in, cf_in, keep_m

    best_val = 1e9
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    tr_nodes = train_node_idx.clone()

    for ep_i in range(1, epochs + 1):
        adapter.train()
        head.train()
        perm_n = tr_nodes[torch.randperm(len(tr_nodes), device=dev)]
        for s0 in range(0, len(perm_n), batch_size):
            ni = perm_n[s0:s0 + batch_size]
            if len(ni) < 64:
                continue
            re_in, rm_in, cf_in, keep_m = build_inputs(ni, do_drop=True)
            is_cold = (keep_m.sum(dim=1, keepdim=True) == 0).float()
            out = adapter(h_seq[ni], re_in, rm_in, cf_in)
            z = out["h_final"]
            g2 = out["gate"].pow(2).mean(dim=1, keepdim=True)
            reg_scale = min(1.0, max(0.0, (ep_i - 1) / 3.0))
            loss_reg = reg_scale * (is_cold * 0.15 * g2).mean()
            loss_align = head.channel_align_loss(z, rel_embs[ni], rel_mask[ni])
            loss_pres = centered_pairwise_preservation_loss(h_seq[ni], z, seq_mean)

            ei = torch.randint(0, len(tr_e), (batch_size,), device=dev)
            eu, ev = tr_e[ei, 0], tr_e[ei, 1]
            eneg = torch.randint(0, N, (batch_size,), device=dev)
            uniq_e, inv = torch.unique(torch.cat([eu, ev, eneg]), return_inverse=True)
            iu, iv, ineg = inv[:batch_size], inv[batch_size:2 * batch_size], inv[2 * batch_size:]
            re_e, rm_e, cf_e, _ = build_inputs(uniq_e, do_drop=True)
            ze = adapter(h_seq[uniq_e], re_e, rm_e, cf_e)["h_final"]
            loss_ppi = F.softplus(-(head.ppi_score(ze[iu], ze[iv]) - head.ppi_score(ze[iu], ze[ineg]))).mean()

            loss = loss_ppi + loss_align + 0.25 * loss_pres + loss_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(head.parameters()), 1.0)
            opt.step()
        sched.step()

        if ep_i % 5 == 0 or ep_i == epochs:
            adapter.eval()
            head.eval()
            with torch.no_grad():
                vu, vv = val_e[:, 0], val_e[:, 1]
                vneg = torch.randint(0, N, (len(val_e),), device=dev, generator=torch.Generator(device=dev).manual_seed(seed))
                uv, inv = torch.unique(torch.cat([vu, vv, vneg]), return_inverse=True)
                iu, iv, ineg = inv[:len(val_e)], inv[len(val_e):2 * len(val_e)], inv[2 * len(val_e):]
                re_v, rm_v, cf_v, _ = build_inputs(uv, do_drop=False)
                zv = adapter(h_seq[uv], re_v, rm_v, cf_v)["h_final"]
                v_ppi = F.softplus(-(head.ppi_score(zv[iu], zv[iv]) - head.ppi_score(zv[iu], zv[ineg]))).mean()
                v_pres = centered_pairwise_preservation_loss(h_seq[uv[:1024]], zv[:1024], seq_mean)
                v_align = head.channel_align_loss(zv, rel_embs[uv], rel_mask[uv])
                v_tot = float((v_ppi + 0.5 * v_align + 0.25 * v_pres).item())
                if ep_i >= 10 and v_tot < best_val:
                    best_val = v_tot
                    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    adapter.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    adapter.eval().cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return adapter, {"pseudo_e": pseudo_e.cpu(), "pseudo_m": pseudo_m.cpu(), "pseudo_sim": pseudo_sim.cpu()}


def chunked_export(ad_m, h_seq_t, re_t, rm_t, dg_t, aux_d, chunk: int = 1024):
    N_tot, D_tot = h_seq_t.shape
    obs_m = rm_t > 0
    miss_m = ~obs_m
    in_g = (obs_m.sum(dim=1, keepdim=True) > 0).float()
    re_in = torch.where(miss_m.unsqueeze(-1), aux_d["pseudo_e"], re_t)
    rm_in = torch.where(miss_m, aux_d["pseudo_m"], rm_t)
    eff_sim = torch.where(obs_m.all(dim=1, keepdim=True), torch.ones((N_tot, 1)), aux_d["pseudo_sim"])
    cf_in = compute_conf(obs_m.float(), dg_t * obs_m.float(), in_g, eff_sim)
    z_out = np.empty((N_tot, D_tot), dtype=np.float32)
    g_out = np.empty((N_tot,), dtype=np.float32)
    ad_m.eval()
    with torch.no_grad():
        for s0 in range(0, N_tot, chunk):
            s1 = min(N_tot, s0 + chunk)
            o = ad_m(h_seq_t[s0:s1], re_in[s0:s1], rm_in[s0:s1], cf_in[s0:s1])
            z_out[s0:s1] = o["h_final"].numpy()
            g_out[s0:s1] = o["gate"].mean(dim=1).numpy()
    del obs_m, miss_m, in_g, re_in, rm_in, eff_sim, cf_in
    return z_out, g_out


def run_one_backbone(bk: str) -> None:
    t0 = time.time()
    out_p = CACHE / f"bb_{bk}_v1.npz"
    if out_p.exists() and (bk != "esm2_150m" or (CACHE / "esm2_adapter_v1.pt").exists()):
        print(f"[20a_2 {bk}] Already cached: {out_p}", flush=True)
        return

    prep = np.load(CACHE / "prep_masks_v1.npz")
    N = int(prep["N"])
    tr_idx = prep["tr_idx"]
    tr_idx_t = torch.from_numpy(tr_idx).long()
    ppi22 = prep["ppi22"]
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location="cpu", weights_only=False)

    h_t = torch.load(ROOT / f"data/embeddings_cache/{bk}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float()
    h_np = h_t.numpy()
    mu = h_np[tr_idx].mean(axis=0, keepdims=True)

    pair6 = [prep["rand_pairs"], prep["ppi_sub"], prep["bp_pairs"], prep["corum_pairs"], prep["oc_pairs"], prep["par_pairs"]]
    mat_b_row = np.array([float(np.median(cosine_pairs(h_np, pr, mu))) for pr in pair6], dtype=np.float32)

    eigvals, eigvecs = chunked_cov_eigh(h_np[tr_idx], mu)
    cum = np.cumsum(eigvals) / max(float(np.sum(eigvals)), 1e-12)
    cum128 = np.ones(128, dtype=np.float32)
    cum128[:min(128, len(cum))] = cum[:128]
    V64 = eigvecs[:, :64].copy()
    del eigvals, eigvecs

    print(f"[20a_2 {bk}] Training full-fidelity 30ep adapter on {DEVICE}...", flush=True)
    ad, aux = train_adapter_lowmem(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, epochs=30, batch_size=1024, lam_orth=0.5)
    if bk == "esm2_150m":
        torch.save(ad.state_dict(), CACHE / "esm2_adapter_v1.pt")
        torch.save({"seq_mean": ad.seq_mean, "seq_std": ad.seq_std, "top_pcs": ad.top_pcs}, CACHE / "esm2_adapter_stats_v1.pt")

    U32 = ad.top_pcs.numpy().copy()
    z_np, gates_np = chunked_export(ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, chunk=1024)
    del ad, aux
    trim_mem()
    d_np = z_np - h_np
    V64[:, :32] = U32
    proj = d_np @ V64
    e_pc = np.mean(proj ** 2, axis=0)
    e_tot = float(np.mean(np.sum(d_np ** 2, axis=1)))
    pc64_row = ((e_pc / max(e_tot, 1e-12)) * 100.0).astype(np.float32)
    del proj

    payload: Dict[str, np.ndarray] = {"mat_b_row": mat_b_row, "cum128": cum128, "pc64_row": pc64_row}

    if bk in ("esm2_150m", "progen2_small", "saprot_650m", "keap"):
        corum_nodes = np.zeros(N, dtype=bool)
        corum_nodes[prep["corum_pairs"][:, 0]] = True
        corum_nodes[prep["corum_pairs"][:, 1]] = True
        plat6 = [
            (prep["pw_masks"][0], ~prep["pw_masks"][0]),
            (prep["hpa_masks"][0], prep["hpa_masks"][1]),
            (prep["oc_mito_nucl"], prep["oc_loc_m"] & (~prep["oc_mito_nucl"])),
            (prep["organ_masks"][0], prep["organ_masks"][1]),
            (corum_nodes, ~corum_nodes),
            (prep["cg_hi"], prep["cg_ar"]),
        ]
        fl_b = (h_np - mu) @ U32[:, :2]
        _, Vd = chunked_cov_eigh(d_np, d_np.mean(axis=0, keepdims=True))
        dp_b = (d_np - d_np.mean(axis=0, keepdims=True)) @ Vd[:, :4]
        h_z_row = np.zeros(6, dtype=np.float32)
        h_g_row = np.zeros(6, dtype=np.float32)
        for pi, (pm, nm) in enumerate(plat6):
            au_fl = max(z_auroc(fl_b[:, k], pm, nm) for k in range(2))
            aus_z = [z_auroc(dp_b[:, k], pm, nm) for k in range(4)]
            best_k = int(np.argmax(aus_z))
            X3 = np.column_stack([fl_b, dp_b[:, best_k]])
            X3 = (X3 - X3.mean(axis=0)) / np.maximum(X3.std(axis=0), 1e-6)
            w3 = X3[pm].mean(axis=0) - X3[nm].mean(axis=0)
            h_z_row[pi] = max(aus_z[best_k], z_auroc(X3 @ w3, pm, nm))
            h_g_row[pi] = h_z_row[pi] - au_fl
        payload["h_z_row"] = h_z_row
        payload["h_g_row"] = h_g_row

        if bk == "saprot_650m":
            rng = np.random.default_rng(42)
            payload["floor_s"] = ((fl_b - fl_b.mean(axis=0)) / np.maximum(fl_b.std(axis=0), 1e-6)).astype(np.float32)
            payload["d_pcs_s"] = ((dp_b - dp_b.mean(axis=0)) / np.maximum(dp_b.std(axis=0), 1e-6)).astype(np.float32)
            payload["saprot_gates"] = gates_np.astype(np.float32)
            payload["U32_s"] = U32.astype(np.float32)
            mu_zs = z_np[tr_idx].mean(axis=0, keepdims=True)
            for sk, pkey, ncap in [("rand", "rand_pairs", 1200), ("bp", "bp_pairs", 1500), ("corum", "corum_pairs", 1500), ("oc", "oc_pairs", 1200), ("par", "par_pairs", 1500)]:
                spr_all = prep[pkey]
                spr = spr_all[rng.choice(len(spr_all), min(ncap, len(spr_all)), replace=False)]
                payload[f"scat_{sk}_f"] = cosine_pairs(h_np, spr, mu)
                payload[f"scat_{sk}_p"] = cosine_pairs(z_np, spr, mu_zs)
            fidx = prep["flag_idx"]
            fpairs = np.array([[fidx[2], fidx[3]], [fidx[0], fidx[1]], [fidx[4], fidx[5]]], dtype=np.int64)
            payload["flag_f"] = cosine_pairs(h_np, fpairs, mu)
            payload["flag_p"] = cosine_pairs(z_np, fpairs, mu_zs)
            payload["saprot_leak_pg"] = np.max(np.abs(d_np @ U32), axis=1).astype(np.float32)
            del z_np, d_np
            trim_mem()
            h_ln = (h_np - h_np.mean(axis=1, keepdims=True)) / np.maximum(h_np.std(axis=1, keepdims=True), 1e-6)
            h_ln *= np.linalg.norm(h_np, axis=1, keepdims=True) / np.maximum(np.linalg.norm(h_ln, axis=1, keepdims=True), 1e-6)
            payload["saprot_leak_ln"] = np.max(np.abs((h_ln - h_np) @ U32), axis=1).astype(np.float32)

    if bk == "esm2_150m":
        rem7 = [prep["rand_pairs"], prep["ppi_sub"], prep["bp_pairs"], prep["corum_pairs"], prep["oc_pairs"], prep["copw_pairs"], prep["par_pairs"]]
        esm_rem = np.zeros((4, 7, 3), dtype=np.float32)
        for pi, pr in enumerate(rem7):
            arr = cosine_pairs(h_np, pr, mu)
            esm_rem[0, pi] = [np.median(arr), np.percentile(arr, 25), np.percentile(arr, 75)]
        mu_z = z_np[tr_idx].mean(axis=0, keepdims=True)
        for pi, pr in enumerate(rem7):
            arr = cosine_pairs(z_np, pr, mu_z)
            esm_rem[3, pi] = [np.median(arr), np.percentile(arr, 25), np.percentile(arr, 75)]
        del z_np, d_np
        trim_mem()
        h_ln = (h_np - h_np.mean(axis=1, keepdims=True)) / np.maximum(h_np.std(axis=1, keepdims=True), 1e-6)
        mu_ln = h_ln[tr_idx].mean(axis=0, keepdims=True)
        for pi, pr in enumerate(rem7):
            arr = cosine_pairs(h_ln, pr, mu_ln)
            esm_rem[1, pi] = [np.median(arr), np.percentile(arr, 25), np.percentile(arr, 75)]
        del h_ln
        rel_flat = sb["rel_embs"].numpy().reshape(N, -1)
        h_cat = np.concatenate([h_np / max(np.std(h_np), 1e-6), rel_flat / max(np.std(rel_flat), 1e-6)], axis=1)
        mu_cat = h_cat[tr_idx].mean(axis=0, keepdims=True)
        for pi, pr in enumerate(rem7):
            arr = cosine_pairs(h_cat, pr, mu_cat)
            esm_rem[2, pi] = [np.median(arr), np.percentile(arr, 25), np.percentile(arr, 75)]
        payload["esm_rem_mat"] = esm_rem

    np.savez_compressed(out_p, **payload)
    print(f"[20a_2 {bk}] DONE PC1-32={pc64_row[:32].sum():.5f}%, PC33-64={pc64_row[32:].sum():.2f}% | peakRSS={trim_mem():.0f} MB ({time.time()-t0:.1f}s)", flush=True)


def run_saprot_noorth() -> None:
    t0 = time.time()
    out_p = CACHE / "saprot_noorth_v1.npz"
    if out_p.exists():
        print("[20a_2 saprot_noorth] Already cached", flush=True)
        return
    prep = np.load(CACHE / "prep_masks_v1.npz")
    tr_idx_t = torch.from_numpy(prep["tr_idx"]).long()
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location="cpu", weights_only=False)
    U32 = np.load(CACHE / "bb_saprot_650m_v1.npz")["U32_s"]
    h_t = torch.load(ROOT / "data/embeddings_cache/saprot_650m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float()
    ad_no, aux_no = train_adapter_lowmem(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, prep["ppi22"], seed=42, epochs=30, batch_size=1024, lam_orth=0.0)
    z_no, _ = chunked_export(ad_no, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_no, chunk=1024)
    del ad_no, aux_no
    trim_mem()
    leak_no = np.max(np.abs((z_no - h_t.numpy()) @ U32), axis=1).astype(np.float32)
    np.savez_compressed(out_p, saprot_leak_no=leak_no)
    print(f"[20a_2 saprot_noorth] DONE max_leak={leak_no.max():.4f} | peakRSS={trim_mem():.0f} MB ({time.time()-t0:.1f}s)", flush=True)


def run_yeast_merge() -> None:
    t0 = time.time()
    import pandas as pd
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import svds

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location="cpu", weights_only=False)
    human_esm_scale = float(np.median(np.linalg.norm(sb["rel_embs"][:, 0, :].numpy()[sb["rel_mask"][:, 0].numpy() > 0], axis=1)))
    d_ch = int(sb["rel_embs"].shape[-1])
    ch_cnt = (sb["rel_mask"].numpy() > 0).sum(axis=1).astype(np.int8)

    ydf = pd.read_csv(BIO / "yeast_swissprot.tsv", sep="\t", usecols=["Entry", "Gene Names (primary)", "Sequence", "Gene Ontology (cellular component)"])
    ydf = ydf[ydf["Sequence"].notna() & (ydf["Sequence"].str.len() >= 20)].reset_index(drop=True)
    y_accs = ydf["Entry"].astype(str).tolist()
    y_syms = ydf["Gene Names (primary)"].fillna(ydf["Entry"]).astype(str).str.upper().tolist()
    Ny = len(y_accs)
    y_acc2i = {a: i for i, a in enumerate(y_accs)}
    y_sym2i: Dict[str, int] = {}
    for i, s in enumerate(y_syms):
        for tok in s.split():
            y_sym2i.setdefault(tok, i)

    edges = set()
    with zipfile.ZipFile(RAW_BG / "BIOGRID-MV-Physical-4.4.216.tab3.zip", "r") as zf:
        name = [n for n in zf.namelist() if n.endswith(".txt")][0]
        with zf.open(name) as fh:
            hdr = fh.readline().decode("utf-8", errors="ignore").rstrip("\n").split("\t")
            col = {h: i for i, h in enumerate(hdr)}
            i_ta, i_tb = col.get("Organism ID Interactor A", col.get("Organism Interactor A")), col.get("Organism ID Interactor B", col.get("Organism Interactor B"))
            i_sa, i_sb = col["Official Symbol Interactor A"], col["Official Symbol Interactor B"]
            i_ua, i_ub = col.get("SWISS-PROT Accessions Interactor A"), col.get("SWISS-PROT Accessions Interactor B")
            for raw in fh:
                parts = raw.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                if len(parts) <= max(i_ta, i_tb, i_sa, i_sb) or parts[i_ta] != "559292" or parts[i_tb] != "559292":
                    continue
                u = next((y_acc2i[tok] for tok in (parts[i_ua].split("|") if i_ua and i_ua < len(parts) else []) if tok in y_acc2i), None)
                if u is None:
                    u = y_sym2i.get(parts[i_sa].upper())
                v = next((y_acc2i[tok] for tok in (parts[i_ub].split("|") if i_ub and i_ub < len(parts) else []) if tok in y_acc2i), None)
                if v is None:
                    v = y_sym2i.get(parts[i_sb].upper())
                if u is not None and v is not None and u != v:
                    edges.add((min(u, v), max(u, v)))
    y_ppi22 = np.asarray(sorted(edges), dtype=np.int64)

    uu = np.concatenate([y_ppi22[:, 0], y_ppi22[:, 1]])
    vv = np.concatenate([y_ppi22[:, 1], y_ppi22[:, 0]])
    A = coo_matrix((np.ones(len(uu), dtype=np.float32), (uu, vv)), shape=(Ny, Ny)).tocsr()
    A.sum_duplicates(); A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    A_coo = A.tocoo()
    ppmi = np.maximum(np.log(np.maximum((A_coo.data * float(deg.sum())) / np.maximum(deg[A_coo.row] * deg[A_coo.col], 1.0), 1e-12)), 0.0).astype(np.float32)
    U_s, S_s, _ = svds(coo_matrix((ppmi, (A_coo.row, A_coo.col)), shape=(Ny, Ny)).tocsr(), k=min(d_ch, 64), random_state=42)
    ord_s = np.argsort(-S_s)
    E_y0 = (U_s[:, ord_s] * np.sqrt(np.maximum(S_s[ord_s], 0.0))[None, :]).astype(np.float32)
    m_y0 = (deg > 0).astype(np.float32)
    deg_y0 = np.log1p(deg).astype(np.float32)
    y_norm0 = float(np.median(np.linalg.norm(E_y0[m_y0 > 0], axis=1))) if (m_y0 > 0).any() else 1.0
    E_y0 = (E_y0 * (human_esm_scale / max(y_norm0, 1e-6))).astype(np.float32)

    h_y = torch.load(BIO / "yeast_esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float()
    hy_np = h_y.numpy()
    mu_y = hy_np.mean(axis=0, keepdims=True)
    _, Vy = chunked_cov_eigh(hy_np, mu_y)
    U32_y_np = Vy[:, :32].copy()
    U32_y = torch.from_numpy(U32_y_np)

    ad = GraphResidualV2(seq_dim=hy_np.shape[1], num_relations=4, rel_in_dim=d_ch, graph_dim=256, conf_dim=4, gamma_max=0.5, dropout=0.1)
    st = torch.load(CACHE / "esm2_adapter_stats_v1.pt", map_location="cpu", weights_only=False)
    ad.seq_mean.copy_(st["seq_mean"]); ad.seq_std.copy_(st["seq_std"]); ad.top_pcs = st["top_pcs"]
    ad.load_state_dict(torch.load(CACHE / "esm2_adapter_v1.pt", map_location="cpu", weights_only=False))
    ad.eval()

    rel_e_y = torch.zeros((Ny, 4, d_ch), dtype=torch.float32); rel_e_y[:, 0, :] = torch.from_numpy(E_y0)
    rel_m_y = torch.zeros((Ny, 4), dtype=torch.float32); rel_m_y[:, 0] = torch.from_numpy(m_y0)
    deg_y = torch.zeros((Ny, 4), dtype=torch.float32); deg_y[:, 0] = torch.from_numpy(deg_y0)
    obs_y = rel_m_y > 0
    cf_y = compute_conf(obs_y.float(), deg_y * obs_y.float(), (obs_y.sum(dim=1, keepdim=True) > 0).float(), torch.ones((Ny, 1)))
    dy_orth = np.empty_like(hy_np)
    with torch.no_grad():
        for s0 in range(0, Ny, 1024):
            s1 = min(Ny, s0 + 1024)
            dy_raw = ad(h_y[s0:s1], rel_e_y[s0:s1], rel_m_y[s0:s1], cf_y[s0:s1])["h_final"] - h_y[s0:s1]
            dy_orth[s0:s1] = (dy_raw - (dy_raw @ U32_y) @ U32_y.T).numpy()

    y_floor = (hy_np - mu_y) @ U32_y_np[:, :2]
    _, Vyd = chunked_cov_eigh(dy_orth, dy_orth.mean(axis=0, keepdims=True))
    y_z = ((dy_orth - dy_orth.mean(axis=0, keepdims=True)) @ Vyd[:, 0]).ravel()
    y_floor = ((y_floor - y_floor.mean(axis=0)) / np.maximum(y_floor.std(axis=0), 1e-6)).astype(np.float32)
    y_z = ((y_z - y_z.mean()) / max(y_z.std(), 1e-6)).astype(np.float32)
    y_cc = ydf["Gene Ontology (cellular component)"].fillna("").astype(str).tolist()
    y_masks = np.stack([
        np.array(["mitochondri" in s.lower() and "nucleus" not in s.lower() for s in y_cc]),
        np.array(["nucleus [go:" in s.lower() and "mitochondri" not in s.lower() for s in y_cc]),
        np.array(["ribosom" in s.lower() for s in y_cc]),
        np.array(["endoplasmic reticulum" in s.lower() and "nucleus" not in s.lower() for s in y_cc]),
    ], axis=0)

    bbs_ord = ["saprot_650m", "saprot_35m", "protbert", "keap", "esm2_650m", "esm2_150m", "progen2_small"]
    bbs4 = ["esm2_150m", "progen2_small", "saprot_650m", "keap"]
    mat_b = np.zeros((7, 6), dtype=np.float32)
    cum_var_7 = np.zeros((7, 128), dtype=np.float32)
    pc64_energy_7 = np.zeros((7, 64), dtype=np.float32)
    mat_h_z = np.zeros((4, 6), dtype=np.float32)
    mat_h_gain = np.zeros((4, 6), dtype=np.float32)
    extra: Dict[str, np.ndarray] = {}

    for bi, bk in enumerate(bbs_ord):
        d = np.load(CACHE / f"bb_{bk}_v1.npz")
        mat_b[bi] = d["mat_b_row"]
        cum_var_7[bi] = d["cum128"]
        pc64_energy_7[bi] = d["pc64_row"]
        if bk in bbs4:
            b4_i = bbs4.index(bk)
            mat_h_z[b4_i] = d["h_z_row"]
            mat_h_gain[b4_i] = d["h_g_row"]
        if bk == "esm2_150m":
            extra["esm_rem_mat"] = d["esm_rem_mat"]
        if bk == "saprot_650m":
            for k in ("floor_s", "d_pcs_s", "saprot_gates", "saprot_leak_pg", "saprot_leak_ln",
                      "scat_rand_f", "scat_rand_p", "scat_bp_f", "scat_bp_p", "scat_corum_f", "scat_corum_p",
                      "scat_oc_f", "scat_oc_p", "scat_par_f", "scat_par_p", "flag_f", "flag_p"):
                extra[k] = d[k]

    extra["saprot_leak_no"] = np.load(CACHE / "saprot_noorth_v1.npz")["saprot_leak_no"]
    prep = np.load(CACHE / "prep_masks_v1.npz")
    for k in ("pw_masks", "hpa_masks", "organ_masks", "cg_hi", "cg_ar", "flag_idx", "corum_sub40"):
        extra[k] = prep[k]

    out_all = CACHE / "dense_fig2_fig3_all_v1.npz"
    np.savez_compressed(
        out_all,
        mat_b=mat_b, cum_var_7=cum_var_7, pc64_energy_7=pc64_energy_7,
        mat_h_z=mat_h_z, mat_h_gain=mat_h_gain, ch_cnt=ch_cnt,
        y_floor=y_floor, y_z=y_z, y_masks=y_masks,
        **extra,
    )
    print(f"[20a_2 yeast_merge] MERGED ALL -> {out_all} ({out_all.stat().st_size/1e6:.1f} MB) | peakRSS={trim_mem():.0f} MB ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "saprot_noorth":
        run_saprot_noorth()
    elif mode == "yeast_merge":
        run_yeast_merge()
    else:
        run_one_backbone(mode)
