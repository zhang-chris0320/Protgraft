#!/usr/bin/env python3
"""
24_run_orth_necessity_ablation.py — Decisive P1 Orthogonal Subspace Necessity Ablation Suite
+ P0-3 Exact Database Provenance Audit on ESM-2 150M (RTX 4090D, ~6-8 min).

Tests 11 controlled conditions:
  1. Frozen            : Raw frozen ESM-2 150M
  2. Direct_Concat     : Parameter-matched naive concatenation
  3. No_Orth           : Identical ProtGraft architecture, k=0 (no orthogonal projection)
  4. Random_32         : Exact orthogonal projection against a random 32D orthonormal subspace
  5. Bottom_32         : Exact orthogonal projection against the trailing bottom-32 PCs
  6. EqualNorm_RandDir : Exact per-protein residual norm of Top-32 in random orthogonal direction
  7. ProtGraft_k8      : Top-8 PCs protected
  8. ProtGraft_k16     : Top-16 PCs protected
  9. ProtGraft_k32     : Top-32 PCs protected (default)
 10. ProtGraft_k64     : Top-64 PCs protected
 11. ProtGraft_k128    : Top-128 PCs protected

Across 4 biological necessity axes:
  A. Zero-Retrain Frozen-Probe Compatibility (legacy predictors trained ONLY on Frozen ESM-2
     evaluated WITHOUT retraining on each adapted representation: Meltome Tm, GRAVY, HPA Membrane,
     gnomAD LOEUF, GO-MF Top-50).
  B. Retrained 15-Task Independent Biology Suite (all 5 scales from Fig. 4) + GO-MF Obs/Cold + BioGRID '26 PPI.
  C. Geometric & Subspace Leakage Audit (Top-32 CKA, Full CKA, Centered Self-Cosine, PC1-32 energy %,
     and intrinsic biophysical predictability from isolated residual Delta = z - h).
  D. Exact raw-data provenance timestamps & sizes for transparent temporal reporting (P0-3).
"""

from __future__ import annotations
import os

import datetime
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

_spec4 = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec4 is not None and _spec4.loader is not None
mvp04 = importlib.util.module_from_spec(_spec4)
_spec4.loader.exec_module(mvp04)

from protgraft.model import GraphResidualV2, centered_pairwise_preservation_loss

KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def load_fasta(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    cur = None
    buf: List[str] = []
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


def compute_tau(mat: np.ndarray) -> np.ndarray:
    x = np.log2(1.0 + np.maximum(mat, 0.0))
    mx = np.max(x, axis=1, keepdims=True)
    valid = (mx[:, 0] > 0.5)
    norm = np.divide(x, np.maximum(mx, 1e-8))
    tau = np.sum(1.0 - norm, axis=1) / max(1, mat.shape[1] - 1)
    tau[~valid] = np.nan
    return tau


def fit_frozen_ridge(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float = 100.0):
    sc = StandardScaler()
    Xs = sc.fit_transform(X_tr)
    reg = Ridge(alpha=alpha)
    reg.fit(Xs, y_tr)
    return sc, reg


def eval_with_frozen_ridge(sc, reg, X_te: np.ndarray, y_te: np.ndarray) -> Dict[str, float]:
    pred = reg.predict(sc.transform(X_te))
    return {
        "spearman": round(float(spearmanr(y_te, pred).statistic), 4),
        "r2": round(float(r2_score(y_te, pred)), 4),
        "rmse": round(float(np.sqrt(np.mean((y_te - pred) ** 2))), 4),
    }


def eval_regression(X: np.ndarray, y: np.ndarray, tr_m: np.ndarray, te_m: np.ndarray, alpha: float = 100.0) -> Dict[str, float]:
    sc, reg = fit_frozen_ridge(X[tr_m], y[tr_m], alpha=alpha)
    return eval_with_frozen_ridge(sc, reg, X[te_m], y[te_m])


def _gpu_logreg_fit(X_tr: np.ndarray, Y_tr: np.ndarray, l2: float = 5.0, steps: int = 150):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    Y = torch.from_numpy(Y_tr.astype(np.float32)).to(dev)
    if Y.ndim == 1:
        Y = Y.unsqueeze(1)
    n, d = Xtr.shape
    c = Y.shape[1]
    pos = Y.sum(dim=0).clamp(min=1.0)
    neg = (n - pos).clamp(min=1.0)
    pos_w = (neg / pos).clamp(max=50.0)
    torch.manual_seed(42)
    W = torch.zeros((d, c), device=dev, requires_grad=True)
    b = torch.zeros((1, c), device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    reg_scale = l2 / float(n)
    for _ in range(steps):
        opt.zero_grad()
        logits = Xtr @ W + b
        loss = loss_fn(logits, Y) + 0.5 * reg_scale * (W * W).sum()
        loss.backward()
        opt.step()
    return mu, sd, W.detach(), b.detach()


def _gpu_logreg_pred(mu, sd, W, b, X_te: np.ndarray) -> np.ndarray:
    dev = W.device
    Xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(dev)
    with torch.no_grad():
        return torch.sigmoid(Xte @ W + b).cpu().numpy()


def eval_binary(X: np.ndarray, y: np.ndarray, tr_m: np.ndarray, te_m: np.ndarray, C: float = 0.2) -> Dict[str, float]:
    mu, sd, W, b = _gpu_logreg_fit(X[tr_m], y[tr_m], l2=1.0 / max(C, 1e-3))
    prob = _gpu_logreg_pred(mu, sd, W, b, X[te_m])[:, 0]
    return {"auroc": round(float(roc_auc_score(y[te_m], prob)), 4), "auprc": round(float(average_precision_score(y[te_m], prob)), 4)}


def eval_multilabel(X: np.ndarray, Y: np.ndarray, tr_m: np.ndarray, te_m: np.ndarray, C: float = 0.2) -> Dict[str, float]:
    mu, sd, W, b = _gpu_logreg_fit(X[tr_m], Y[tr_m], l2=1.0 / max(C, 1e-3))
    probs = _gpu_logreg_pred(mu, sd, W, b, X[te_m])
    aurocs, auprcs = [], []
    for c in range(Y.shape[1]):
        if Y[tr_m, c].sum() < 10 or Y[te_m, c].sum() < 5:
            continue
        aurocs.append(float(roc_auc_score(Y[te_m, c], probs[:, c])))
        auprcs.append(float(average_precision_score(Y[te_m, c], probs[:, c])))
    return {"macro_auroc": round(float(np.mean(aurocs)), 4), "macro_auprc": round(float(np.mean(auprcs)), 4)}


def eval_pair_auroc(X: np.ndarray, mu: np.ndarray, pos_pairs: np.ndarray, neg_pairs: np.ndarray) -> float:
    Z = X - mu
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    sp = (Zn[pos_pairs[:, 0]] * Zn[pos_pairs[:, 1]]).sum(axis=1)
    sn = (Zn[neg_pairs[:, 0]] * Zn[neg_pairs[:, 1]]).sum(axis=1)
    y = np.concatenate([np.ones(len(sp)), np.zeros(len(sn))])
    return round(float(roc_auc_score(y, np.concatenate([sp, sn]))), 4)


def eval_mrr500(X: np.ndarray, mu: np.ndarray, edges: np.ndarray, seed: int = 42) -> float:
    Z = X - mu
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    N = Zn.shape[0]
    rng = np.random.default_rng(seed)
    if len(edges) > 1500:
        edges = edges[rng.choice(len(edges), 1500, replace=False)]
    mrrs = []
    for u, v in edges:
        negs = rng.integers(0, N, size=499)
        cands = np.concatenate([[v], negs])
        scores = Zn[u] @ Zn[cands].T
        rank = int(1 + np.sum(scores[1:] >= scores[0]))
        mrrs.append(1.0 / rank)
    return round(float(np.mean(mrrs)), 4)


def train_with_custom_basis(
    h_seq: torch.Tensor,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    degrees: torch.Tensor,
    train_node_idx: torch.Tensor,
    ppi_edges: np.ndarray,
    custom_pcs: Optional[torch.Tensor],  # [D, k] or None for No-Orth
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 1024,
) -> Tuple[GraphResidualV2, Dict]:
    """Exact same Stage-1 training loop as mvp04.train_stage1_adapter, parameterized by custom_pcs."""
    mvp04.set_seed(seed)
    device = h_seq.device
    N, D = h_seq.shape
    _, R, Dr = rel_embs.shape
    ref_valid = train_node_idx[rel_mask[train_node_idx].sum(dim=1) > 0]
    adapter = GraphResidualV2(seq_dim=D, num_relations=R, rel_in_dim=Dr, graph_dim=256, conf_dim=4, gamma_max=0.5, dropout=0.1).to(device)
    adapter.set_sequence_stats(h_seq[train_node_idx], num_orth_pcs=0)
    if custom_pcs is not None and custom_pcs.numel() > 0:
        adapter.top_pcs = custom_pcs.contiguous().to(device, h_seq.dtype)
    else:
        adapter.top_pcs = torch.empty((D, 0), device=device, dtype=h_seq.dtype)

    seq_mean = adapter.seq_mean
    with torch.no_grad():
        pseudo_e = torch.zeros_like(rel_embs)
        pseudo_m = torch.zeros_like(rel_mask)
        pseudo_sim = torch.zeros((N, 1), device=device)
        r_c = F.normalize(h_seq[ref_valid] - seq_mean, dim=-1)
        ref_e, ref_m = rel_embs[ref_valid], rel_mask[ref_valid]
        for s0 in range(0, N, 2048):
            s1 = min(N, s0 + 2048)
            q_c = F.normalize(h_seq[s0:s1] - seq_mean, dim=-1)
            sim = (q_c @ r_c.T).masked_fill((q_c @ r_c.T) > 0.99999, -1e9)
            top_sim, top_idx = sim.topk(8, dim=-1)
            w = F.softmax(top_sim / 0.07, dim=-1)
            ew = w.unsqueeze(-1) * ref_m[top_idx]
            den = ew.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
            pseudo_e[s0:s1] = (ew.unsqueeze(-1) * ref_e[top_idx]).sum(dim=1) / den
            pseudo_m[s0:s1] = (ew.sum(dim=1) > 0).float()
            pseudo_sim[s0:s1] = top_sim[:, 0:1].clamp(0.0, 1.0)

    head = mvp04.DistMultHead(D, R, Dr).to(device)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    rng = np.random.default_rng(seed)
    ep = rng.permutation(len(ppi_edges))
    n_val_e = max(1000, int(0.1 * len(ppi_edges)))
    val_e = torch.from_numpy(ppi_edges[ep[:n_val_e]]).long().to(device)
    tr_e = torch.from_numpy(ppi_edges[ep[n_val_e:]]).long().to(device)

    best_val = 1e9
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    def build_inputs(idx: torch.Tensor, do_drop: bool = True):
        B = idx.size(0)
        obs_m = (rel_mask[idx] > 0).clone()
        if do_drop:
            keep_m = obs_m & (~(torch.rand((B, 1), device=device) < 0.15)) & (~(torch.rand((B, R), device=device) < 0.25))
        else:
            keep_m = obs_m
        miss_m = ~keep_m
        re_in = torch.where(miss_m.unsqueeze(-1), pseudo_e[idx], rel_embs[idx])
        rm_in = torch.where(miss_m, pseudo_m[idx], rel_mask[idx])
        obs_deg = degrees[idx] * keep_m.float()
        in_g = (keep_m.sum(dim=1, keepdim=True) > 0).float()
        eff_sim = torch.where(keep_m.all(dim=1, keepdim=True), torch.ones((B, 1), device=device), pseudo_sim[idx])
        cf_in = mvp04.compute_conf(keep_m.float(), obs_deg, in_g, eff_sim)
        return re_in, rm_in, cf_in, keep_m

    for ep_i in range(1, epochs + 1):
        adapter.train(); head.train()
        perm_n = torch.randperm(N, device=device)
        for st in range(max(1, (N + batch_size - 1) // batch_size)):
            ni = perm_n[st * batch_size : (st + 1) * batch_size]
            re_in, rm_in, cf_in, keep_m = build_inputs(ni, do_drop=True)
            is_cold = (keep_m.sum(dim=1, keepdim=True) == 0).float()
            out = adapter(h_seq[ni], re_in, rm_in, cf_in)
            z = out["h_final"]
            g2 = out["gate"].pow(2).mean(dim=1, keepdim=True)
            reg_scale = min(1.0, max(0.0, (ep_i - 1) / 3.0))
            loss_reg = reg_scale * (is_cold * 0.15 * g2).mean()
            loss_align = head.channel_align_loss(z, rel_embs[ni], rel_mask[ni])
            loss_pres = centered_pairwise_preservation_loss(h_seq[ni], z, seq_mean)

            ei = torch.randint(0, len(tr_e), (batch_size,), device=device)
            eu, ev = tr_e[ei, 0], tr_e[ei, 1]
            eneg = torch.randint(0, N, (batch_size,), device=device)
            uniq_e, inv = torch.unique(torch.cat([eu, ev, eneg]), return_inverse=True)
            iu, iv, ineg = inv[:batch_size], inv[batch_size : 2 * batch_size], inv[2 * batch_size :]
            re_e, rm_e, cf_e, _ = build_inputs(uniq_e, do_drop=True)
            ze = adapter(h_seq[uniq_e], re_e, rm_e, cf_e)["h_final"]
            loss_ppi = F.softplus(-(head.ppi_score(ze[iu], ze[iv]) - head.ppi_score(ze[iu], ze[ineg]))).mean()
            loss = loss_ppi + loss_align + 0.25 * loss_pres + loss_reg
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + list(head.parameters()), 1.0)
            opt.step()
        sched.step()
        if ep_i % 5 == 0 or ep_i == epochs:
            adapter.eval(); head.eval()
            with torch.no_grad():
                vu, vv = val_e[:, 0], val_e[:, 1]
                vneg = torch.randint(0, N, (len(val_e),), device=device, generator=torch.Generator(device=device).manual_seed(seed))
                uv, inv = torch.unique(torch.cat([vu, vv, vneg]), return_inverse=True)
                iu, iv, ineg = inv[: len(val_e)], inv[len(val_e) : 2 * len(val_e)], inv[2 * len(val_e) :]
                re_v, rm_v, cf_v, _ = build_inputs(uv, do_drop=False)
                zv = adapter(h_seq[uv], re_v, rm_v, cf_v)["h_final"]
                v_ppi = F.softplus(-(head.ppi_score(zv[iu], zv[iv]) - head.ppi_score(zv[iu], zv[ineg]))).mean()
                v_pres = centered_pairwise_preservation_loss(h_seq[uv[:1024]], zv[:1024], seq_mean)
                v_align = head.channel_align_loss(zv, rel_embs[uv], rel_mask[uv])
                v_tot = float((v_ppi + 0.5 * v_align + 0.25 * v_pres).item())
                if (ep_i >= 10 or epochs < 10) and v_tot < best_val:
                    best_val = v_tot
                    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    adapter.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    adapter.eval()
    return adapter, {"best_val_loss": best_val, "pseudo_e": pseudo_e, "pseudo_m": pseudo_m, "pseudo_sim": pseudo_sim}


def collect_provenance_audit() -> Dict:
    """P0-3: Exact timestamps & sizes of every raw and external dataset on disk."""
    out = {}
    for folder_name, base_dir in [("data_raw", ROOT / "data/raw"), ("bio_external", BIO), ("processed", PROC)]:
        entries = []
        if base_dir.exists():
            for p in sorted(base_dir.rglob("*")):
                if p.is_file():
                    st = p.stat()
                    entries.append({
                        "path": str(p.relative_to(ROOT)),
                        "size_mb": round(st.st_size / (1024 * 1024), 2),
                        "mtime_utc": datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%d"),
                    })
        out[folder_name] = entries
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[24_orth_ablation] Running on {device}", flush=True)

    # Save P0-3 provenance audit right away
    prov = collect_provenance_audit()
    (RES / "data_provenance_timestamps.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"  Saved P0-3 file provenance audit ({sum(len(v) for v in prov.values())} files).", flush=True)

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx = {}
    for i, g in enumerate(genes):
        gene_to_idx.setdefault(g, i)
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr, is_va, is_te = (split_arr == "train"), (split_arr == "val"), (split_arr == "test")
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)
    te_mask_t = torch.from_numpy(is_te).bool().to(device)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

    ppi26_df = pd.read_parquet(PROC / "labels_ppi_temporal_delta.parquet")
    ppi26_both = ppi26_df[ppi26_df["regime"] == "both_seen"]
    ppi26_edges = np.stack([ppi26_both["src"].map(acc_to_idx).to_numpy(), ppi26_both["dst"].map(acc_to_idx).to_numpy()], axis=1)

    # Load GO-MF Top-50 experimental labels
    go_df = pd.read_parquet(PROC / "labels_go_experimental.parquet")
    go_df = go_df[go_df["aspect"] == "F"]
    top50_go = go_df["go_id"].value_counts().head(50).index.tolist()
    go2c = {g: i for i, g in enumerate(top50_go)}
    Y_gomf = np.zeros((N, 50), dtype=np.int32)
    go_f = go_df[go_df["go_id"].isin(go2c) & go_df["uniprot_acc"].isin(acc_to_idx)]
    Y_gomf[go_f["uniprot_acc"].map(acc_to_idx).to_numpy(), go_f["go_id"].map(go2c).to_numpy()] = 1
    gomf_mask = Y_gomf.sum(axis=1) > 0

    # Load all independent external human biological datasets (from 15_run_bio_double_dissociation.py)
    seqs = load_fasta(PROC / "proteins_clean.fasta")
    seq_to_idx = {s: acc_to_idx[a] for a, s in seqs.items() if a in acc_to_idx}
    gravy = np.full(N, np.nan, dtype=np.float32)
    for a, s in seqs.items():
        if a in acc_to_idx and len(s) > 0:
            gravy[acc_to_idx[a]] = float(np.mean([KD.get(ch, 0.0) for ch in s]))

    tm_vals: Dict[int, List[float]] = {}
    for fn in ["meltome_human.csv", "meltome_human_cell.csv"]:
        fp = BIO / fn
        if fp.exists() and fp.stat().st_size > 1000:
            mdf = pd.read_csv(fp)
            if "sequence" in mdf.columns and "target" in mdf.columns:
                for sq, val in zip(mdf["sequence"].astype(str), mdf["target"]):
                    if sq in seq_to_idx and pd.notna(val):
                        tm_vals.setdefault(seq_to_idx[sq], []).append(float(val))
    meltome_tm = np.full(N, np.nan, dtype=np.float32)
    for idx, vs in tm_vals.items():
        meltome_tm[idx] = float(np.mean(vs))

    hpa = pd.read_csv(BIO / "proteinatlas.tsv", sep="\t", low_memory=False)
    is_membrane = np.full(N, -1, dtype=np.int32)
    is_fda = np.full(N, 0, dtype=np.int32)
    hpa_cov = np.zeros(N, dtype=bool)
    hpa_g2i: Dict[str, int] = {}
    for _, row in hpa.iterrows():
        idx = None
        for u in str(row.get("Uniprot", "")).split(","):
            u = u.strip()
            if u in acc_to_idx:
                idx = acc_to_idx[u]; break
        g_raw = str(row.get("Gene", ""))
        if idx is None and g_raw in gene_to_idx:
            idx = gene_to_idx[g_raw]
        if idx is None:
            continue
        hpa_cov[idx] = True
        if g_raw: hpa_g2i[g_raw] = idx
        pc = str(row.get("Protein class", ""))
        if "Predicted membrane proteins" in pc: is_membrane[idx] = 1
        elif "Predicted intracellular proteins" in pc or "Predicted secreted proteins" in pc: is_membrane[idx] = 0
        if "FDA approved drug targets" in pc: is_fda[idx] = 1

    sub_df = pd.read_csv(BIO / "subcellular_location.tsv", sep="\t")
    loc_cnt: Dict[str, int] = {}; prot_locs: Dict[int, List[str]] = {}
    for g, ml, al in zip(sub_df["Gene name"].astype(str), sub_df["Main location"].fillna(""), sub_df["Additional location"].fillna("")):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is None: continue
        locs = [x.strip() for x in (str(ml) + ";" + str(al)).split(";") if x.strip()]
        if locs:
            prot_locs[idx] = list(set(locs))
            for l in prot_locs[idx]: loc_cnt[l] = loc_cnt.get(l, 0) + 1
    top12 = [k for k, _ in sorted(loc_cnt.items(), key=lambda x: -x[1])[:12]]
    l2c = {l: i for i, l in enumerate(top12)}
    Y_hpa_sub = np.zeros((N, len(top12)), dtype=np.int32); hpa_sub_m = np.zeros(N, dtype=bool)
    for idx, locs in prot_locs.items():
        hpa_sub_m[idx] = True
        for l in locs:
            if l in l2c: Y_hpa_sub[idx, l2c[l]] = 1

    oc_loc = pd.read_csv(BIO / "opencell_localization.csv")
    oc_cnt: Dict[str, int] = {}; oc_plocs: Dict[int, List[str]] = {}
    for _, row in oc_loc.iterrows():
        idx = hpa_g2i.get(str(row["target_name"]).strip(), gene_to_idx.get(str(row["target_name"]).strip()))
        if idx is None: continue
        raw = ";".join([str(row.get(c, "")) for c in ["annotations_grade_3", "annotations_grade_2"] if pd.notna(row.get(c))])
        locs = [x.strip().lower() for x in raw.split(";") if x.strip()]
        if locs:
            oc_plocs[idx] = list(set(locs))
            for l in oc_plocs[idx]: oc_cnt[l] = oc_cnt.get(l, 0) + 1
    top8 = [k for k, _ in sorted(oc_cnt.items(), key=lambda x: -x[1])[:8]]
    o2c = {l: i for i, l in enumerate(top8)}
    Y_oc_sub = np.zeros((N, len(top8)), dtype=np.int32); oc_sub_m = np.zeros(N, dtype=bool)
    for idx, locs in oc_plocs.items():
        oc_sub_m[idx] = True
        for l in locs:
            if l in o2c: Y_oc_sub[idx, o2c[l]] = 1

    oc_int = pd.read_csv(BIO / "opencell_interactions.csv")
    oc_edges = sorted({
        (min(u, v), max(u, v))
        for g1, g2 in zip(oc_int["target_gene_name"].astype(str), oc_int["interactor_gene_name"].astype(str))
        for u, v in [(hpa_g2i.get(g1, gene_to_idx.get(g1)), hpa_g2i.get(g2, gene_to_idx.get(g2)))]
        if u is not None and v is not None and u != v and (min(u, v), max(u, v)) not in ppi22_set
    })
    oc_edges_arr = np.asarray(oc_edges, dtype=np.int64)

    gn = pd.read_csv(BIO / "gnomad_v4.1_constraint.tsv", sep="\t", low_memory=False)
    gn_c = gn[gn["mane_select"].astype(str).str.lower() == "true"] if "mane_select" in gn.columns else gn
    if len(gn_c) < 10000 and "canonical" in gn.columns:
        gn_c = gn[gn["canonical"].astype(str).str.lower() == "true"]
    gn_loeuf = np.full(N, np.nan, dtype=np.float32); gn_synz = np.full(N, np.nan, dtype=np.float32)
    lc = "lof.oe_ci.upper" if "lof.oe_ci.upper" in gn_c.columns else "lof.oe"
    sc_col = "syn.z_score" if "syn.z_score" in gn_c.columns else None
    for _, row in gn_c.iterrows():
        idx = hpa_g2i.get(str(row["gene"]).strip(), gene_to_idx.get(str(row["gene"]).strip()))
        if idx is None: continue
        if pd.notna(row.get(lc)): gn_loeuf[idx] = float(row[lc])
        if sc_col and pd.notna(row.get(sc_col)): gn_synz[idx] = float(row[sc_col])

    gtex = pd.read_csv(BIO / "rna_tissue_gtex.tsv", sep="\t")
    tissues = sorted(gtex["Tissue"].unique()); t2c = {t: i for i, t in enumerate(tissues)}
    gtex_mat = np.zeros((N, len(tissues)), dtype=np.float32); gtex_seen = np.zeros(N, dtype=bool)
    for g, t, v in zip(gtex["Gene name"].astype(str), gtex["Tissue"], gtex["nTPM"]):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None and pd.notna(v):
            gtex_mat[idx, t2c[t]] = float(v); gtex_seen[idx] = True
    gtex_tau = compute_tau(gtex_mat); gtex_tau[~gtex_seen] = np.nan

    corum = pd.read_csv(BIO / "corum_edges.txt", sep="\t", skiprows=[1], low_memory=False)
    cx2p: Dict[str, List[int]] = {}
    for g, cx in zip(corum["source"].astype(str), corum["target"].astype(str)):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None: cx2p.setdefault(cx, []).append(idx)
    corum_set = set()
    for lst in cx2p.values():
        lst = sorted(set(lst))
        if 2 <= len(lst) <= 40:
            for a_i in range(len(lst)):
                for b_i in range(a_i + 1, len(lst)):
                    if (lst[a_i], lst[b_i]) not in ppi22_set:
                        corum_set.add((lst[a_i], lst[b_i]))
    rng = np.random.default_rng(42)
    corum_novel = np.asarray(sorted(corum_set), dtype=np.int64)
    corum_sample = corum_novel[rng.choice(len(corum_novel), min(5000, len(corum_novel)), replace=False)]
    neg_pairs = rng.integers(0, N, size=(6000, 2))
    neg_pairs = neg_pairs[neg_pairs[:, 0] != neg_pairs[:, 1]][:5000]

    cg_hi_vs_ar = np.full(N, -1, dtype=np.int32)
    with open(BIO / "clingen_dosage.tsv", "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip(): continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5: continue
            idx = hpa_g2i.get(parts[0].strip(), gene_to_idx.get(parts[0].strip()))
            if idx is None: continue
            if parts[4].strip() == "3": cg_hi_vs_ar[idx] = 1
            elif parts[4].strip() == "30": cg_hi_vs_ar[idx] = 0

    # Load ESM-2 150M + base_2022 snapshot
    h_t = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    D = h_t.size(1)

    # Full training-split SVD basis
    mu_tr = h_t[tr_idx_t].mean(dim=0)
    _, _, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
    U_top32 = Vh[:32].T.contiguous()
    U_bot32 = Vh[-32:].T.contiguous()
    g_rand = torch.Generator(device="cpu").manual_seed(2026)
    Q_rand, _ = torch.linalg.qr(torch.randn(D, 32, generator=g_rand))
    U_rand32 = Q_rand.to(device)

    # Fit FROZEN legacy predictors strictly on Frozen ESM-2 (Axis A: Zero-Retrain Frozen-Probe Compatibility!)
    h_np = h_t.cpu().numpy()
    m_tm = np.isfinite(meltome_tm)
    m_gr = np.isfinite(gravy)
    m_mem = (is_membrane >= 0)
    m_loe = np.isfinite(gn_loeuf)
    m_syn = np.isfinite(gn_synz)
    m_gtau = np.isfinite(gtex_tau)
    m_cg = (cg_hi_vs_ar >= 0)

    frozen_probes = {
        "meltome_tm": fit_frozen_ridge(h_np[is_tr & m_tm], meltome_tm[is_tr & m_tm]),
        "gravy": fit_frozen_ridge(h_np[is_tr & m_gr], gravy[is_tr & m_gr]),
        "gnomad_loeuf": fit_frozen_ridge(h_np[is_tr & m_loe], gn_loeuf[is_tr & m_loe]),
        "hpa_membrane": _gpu_logreg_fit(h_np[is_tr & m_mem], is_membrane[is_tr & m_mem], l2=5.0),
        "gomf_top50": _gpu_logreg_fit(h_np[is_tr & gomf_mask], Y_gomf[is_tr & gomf_mask], l2=5.0),
    }

    conditions = [
        ("Frozen", "frozen", None),
        ("Direct_Concat", "concat", None),
        ("No_Orth", "custom", None),
        ("Random_32", "custom", U_rand32),
        ("Bottom_32", "custom", U_bot32),
        ("ProtGraft_k8", "custom", Vh[:8].T.contiguous()),
        ("ProtGraft_k16", "custom", Vh[:16].T.contiguous()),
        ("ProtGraft_k32", "custom", U_top32),
        ("ProtGraft_k64", "custom", Vh[:64].T.contiguous()),
        ("ProtGraft_k128", "custom", Vh[:128].T.contiguous()),
        ("EqualNorm_RandDir", "eqnorm_rand", U_top32),
    ]

    out_results: Dict[str, Dict] = {}
    z_k32_cache = None

    for cname, mode, basis in conditions:
        tc = time.time()
        print(f"\n[24_orth] === Condition: {cname} ===", flush=True)
        if mode == "frozen":
            z_obs = h_t.clone()
            z_cold = h_t.clone()
        elif mode == "concat":
            ad, aux = mvp04.train_stage1_adapter("M4_Concat", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.0)
            z_obs, _ = mvp04.export_embeddings("M4_Concat", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
            z_cold, _ = mvp04.export_embeddings("M4_Concat", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=42)
        elif mode == "eqnorm_rand":
            assert z_k32_cache is not None
            delta_ref = z_k32_cache - h_t
            ref_norms = delta_ref.norm(p=2, dim=-1, keepdim=True)
            g_dir = torch.Generator(device=device).manual_seed(777)
            r_dir = torch.randn(h_t.shape, device=device, generator=g_dir)
            r_dir = r_dir - (r_dir @ U_top32) @ U_top32.T
            r_dir = F.normalize(r_dir, p=2, dim=-1, eps=1e-6)
            z_obs = h_t + ref_norms * r_dir
            z_cold = z_obs.clone()
        else:
            ad, aux = train_with_custom_basis(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, custom_pcs=basis, seed=42, epochs=30)
            z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
            z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=42)
            if cname == "ProtGraft_k32":
                z_k32_cache = z_obs.clone()

        # --- Axis C: Geometry & PC1-32 energy leakage ---
        geom = mvp04.geometry_diagnostics(h_t, z_obs, tr_idx_t)
        delta_t = z_obs - h_t
        tot_e = float(delta_t.pow(2).sum().item())
        pc32_e = float(((delta_t @ U_top32).pow(2).sum()).item())
        pc32_pct = round(100.0 * pc32_e / max(tot_e, 1e-12), 6) if tot_e > 1e-12 else 0.0
        max_du32 = float((delta_t @ U_top32).abs().max().item())

        z_np = z_obs.cpu().numpy()
        zc_np = z_cold.cpu().numpy()
        d_np = delta_t.cpu().numpy()
        mu_z = z_np[is_tr].mean(axis=0, keepdims=True)

        # --- Axis A: Zero-Retrain Frozen-Probe Preservation ---
        fp_tm = eval_with_frozen_ridge(*frozen_probes["meltome_tm"], z_np[is_te & m_tm], meltome_tm[is_te & m_tm])
        fp_gr = eval_with_frozen_ridge(*frozen_probes["gravy"], z_np[is_te & m_gr], gravy[is_te & m_gr])
        fp_loe = eval_with_frozen_ridge(*frozen_probes["gnomad_loeuf"], z_np[is_te & m_loe], gn_loeuf[is_te & m_loe])
        p_mem_f = _gpu_logreg_pred(*frozen_probes["hpa_membrane"], z_np[is_te & m_mem])[:, 0]
        fp_mem = round(float(roc_auc_score(is_membrane[is_te & m_mem], p_mem_f)), 4)
        p_go_f = _gpu_logreg_pred(*frozen_probes["gomf_top50"], z_np[is_te & gomf_mask])
        fp_go = round(float(np.mean([
            average_precision_score(Y_gomf[is_te & gomf_mask, c], p_go_f[:, c])
            for c in range(50) if Y_gomf[is_tr & gomf_mask, c].sum() >= 10 and Y_gomf[is_te & gomf_mask, c].sum() >= 5
        ])), 4)

        # --- Axis B: Retrained Independent Biology Suite + Core KG ---
        re_tm = eval_regression(z_np, meltome_tm, is_tr & m_tm, is_te & m_tm)["spearman"]
        re_gr = eval_regression(z_np, gravy, is_tr & m_gr, is_te & m_gr)["spearman"]
        re_mem = eval_binary(z_np, is_membrane, is_tr & m_mem, is_te & m_mem)["auroc"]
        re_syn = eval_regression(z_np, gn_synz, is_tr & m_syn, is_te & m_syn)["spearman"]
        re_hpa_sub = eval_multilabel(z_np, Y_hpa_sub, is_tr & hpa_sub_m, is_te & hpa_sub_m)["macro_auprc"]
        re_oc_sub = eval_multilabel(z_np, Y_oc_sub, is_tr & oc_sub_m, is_te & oc_sub_m)["macro_auprc"]
        re_loe = eval_regression(z_np, gn_loeuf, is_tr & m_loe, is_te & m_loe)["spearman"]
        re_gtau = eval_regression(z_np, gtex_tau, is_tr & m_gtau, is_te & m_gtau)["spearman"]
        re_corum = eval_pair_auroc(z_np, mu_z, corum_sample, neg_pairs)
        re_oc_ppi = eval_mrr500(z_np, mu_z, oc_edges_arr)
        re_clingen = eval_binary(z_np, cg_hi_vs_ar, is_tr & m_cg, is_te & m_cg)["auroc"]
        re_fda = eval_binary(z_np, is_fda, is_tr & hpa_cov, is_te & hpa_cov)["auroc"]
        re_gomf_obs = eval_multilabel(z_np, Y_gomf, is_tr & gomf_mask, is_te & gomf_mask)["macro_auprc"]
        # Cold 0-ch GO-MF (trained on obs, evaluated on cold!)
        mu_g, sd_g, W_g, b_g = _gpu_logreg_fit(z_np[is_tr & gomf_mask], Y_gomf[is_tr & gomf_mask], l2=5.0)
        p_gc = _gpu_logreg_pred(mu_g, sd_g, W_g, b_g, zc_np[is_te & gomf_mask])
        re_gomf_cold = round(float(np.mean([
            average_precision_score(Y_gomf[is_te & gomf_mask, c], p_gc[:, c])
            for c in range(50) if Y_gomf[is_tr & gomf_mask, c].sum() >= 10 and Y_gomf[is_te & gomf_mask, c].sum() >= 5
        ])), 4)
        re_ppi26 = eval_mrr500(z_np, mu_z, ppi26_edges)

        # Isolated residual Delta biophysical leakage check (does Delta steal intrinsic biophysics?)
        if tot_e > 1e-8:
            d_tm = eval_regression(d_np, meltome_tm, is_tr & m_tm, is_te & m_tm)["spearman"]
            d_gr = eval_regression(d_np, gravy, is_tr & m_gr, is_te & m_gr)["spearman"]
            d_mem = eval_binary(d_np, is_membrane, is_tr & m_mem, is_te & m_mem)["auroc"]
            d_clingen = eval_binary(d_np, cg_hi_vs_ar, is_tr & m_cg, is_te & m_cg)["auroc"]
        else:
            d_tm = d_gr = d_mem = d_clingen = 0.0

        rec = {
            "geometry": {
                "cka_top32": round(float(geom["cka_top32_pcs"]), 6),
                "cka_full": round(float(geom["cka_all_centered"]), 4),
                "centered_self_cos": round(float(geom["centered_self_cos_med"]), 4),
                "pc1_32_energy_pct": pc32_pct,
                "max_abs_delta_u32": float(f"{max_du32:.2e}"),
            },
            "frozen_probe_zero_retrain": {
                "meltome_tm_rho": fp_tm["spearman"],
                "meltome_tm_r2": fp_tm["r2"],
                "gravy_rho": fp_gr["spearman"],
                "gravy_r2": fp_gr["r2"],
                "hpa_membrane_auroc": fp_mem,
                "gnomad_loeuf_rho": fp_loe["spearman"],
                "gomf_top50_auprc": fp_go,
            },
            "retrained_bio_15": {
                "meltome_tm": re_tm, "gravy": re_gr, "hpa_membrane": re_mem, "gnomad_synz": re_syn,
                "hpa_subcellular": re_hpa_sub, "opencell_loc": re_oc_sub,
                "gnomad_loeuf": re_loe, "gtex_tau": re_gtau,
                "corum_auroc": re_corum, "opencell_ppi_mrr": re_oc_ppi,
                "clingen_hi_ar": re_clingen, "hpa_fda": re_fda,
                "gomf_obs": re_gomf_obs, "gomf_cold": re_gomf_cold, "biogrid26_mrr": re_ppi26,
            },
            "delta_isolated_leakage": {
                "delta_meltome_tm": d_tm, "delta_gravy": d_gr, "delta_membrane": d_mem, "delta_clingen": d_clingen,
            },
        }
        out_results[cname] = rec
        print(
            f"  ({time.time()-tc:.1f}s) CKA32={rec['geometry']['cka_top32']:.4f} PC32%={pc32_pct:.3f}% | "
            f"FrozenProbe[Tm_R2={fp_tm['r2']:.3f} GRAVY_R2={fp_gr['r2']:.3f} Mem={fp_mem:.3f} GO={fp_go:.3f}] | "
            f"Bio[ClinGen={re_clingen:.3f} CORUM={re_corum:.3f} GTEx={re_gtau:.3f} PPI26={re_ppi26:.3f} GO_Obs={re_gomf_obs:.3f}]",
            flush=True,
        )

    out_path = RES / "orth_necessity_ablation_v1.json"
    out_path.write_text(json.dumps(out_results, indent=2) + "\n")
    print(f"\n[24_orth_ablation] DONE all 11 conditions in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
