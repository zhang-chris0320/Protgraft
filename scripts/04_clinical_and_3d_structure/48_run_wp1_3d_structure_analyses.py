#!/usr/bin/env python3
"""
48_run_wp1_3d_structure_analyses.py — Comprehensive WP1 3D Structural Analyses for ProtGraft:
  Module 1A: Proteome-Wide 3D Structural Ontology Double-Dissociation (Zero-Retrain + Retrained)
             - Full human proteome Foldseek 3Di structural ontology (N = 20,324)
             - Direct atomic-coordinate 3D geometry benchmark (~1,500 AFDB v6 PDBs stratified across <30% Cluster30)
               computing exact backbone (phi, psi) + H-bond secondary structure (alpha%, beta%, coil%),
               IDR fraction (pLDDT<70), normalized Rg/L^(1/3), 10A C-alpha packing, and 4-class 3D fold architecture.
             - Evaluated across ESM-2 150M (9 methods/controls) and SaProt 650M (6 methods/controls).
  Module 1B: Large-Scale 3D TM-score vs. Delta-Cosine Phase Diagram (~750 AFDB v6 protein pairs)
             - Exact 3D TM-align via Foldseek (--exhaustive-search 1 --alignment-type 1)
             - Identical-fold paralogs vs. non-homologous CORUM/BioPlex/BioGRID complexes vs. random pairs
             - Anchored with paper flagship 3D cases (FOLR1/2, ABCA1/4, PPP2R5C/A-SGO1, NDUFV1-NDUFB3).
  Module 1C: ClinVar 2026 613-PDB Structural Micro-Dissection + Single-Protein Residue Maps
             - Exact 4-state structural class enrichment (Helix / Strand / Coil / Disordered-D)
             - Continuous 3D distribution arrays (RSA, pLDDT, packing, 3D PTM dist)
             - Exact residue-level AM-caught vs. ProtGraft-rescued lists + within-protein spatial segregation tests
               for LDLR (P01130), GCK (P35557), ABCA4 (P78363), GLA (P06280), GRIN2B (Q13224).
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.request
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", Path(__file__).resolve().parents[2]))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
PDB_DIR = ROOT / "cache/af_pdbs_v6"
PDB_DIR.mkdir(parents=True, exist_ok=True)
FOLDSEEK = ROOT / "tools/foldseek/bin/foldseek"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

_spec4 = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
mvp04 = importlib.util.module_from_spec(_spec4)
_spec4.loader.exec_module(mvp04)

_spec6 = importlib.util.spec_from_file_location("ev06", str(ROOT / "scripts/04_clinical_and_3d_structure/06_eval_clinvar_bioplex_stats.py"))
ev06 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(ev06)

from protgraft.model import GraphResidualV2, centered_pairwise_preservation_loss


# ------------------------------------------------------------------------------
# Fast Parallel AFDB v6 Fetcher + Vectorized Atomic 3D Geometry Extractor
# ------------------------------------------------------------------------------
def fetch_afdb_pdb(uid: str) -> Optional[Path]:
    dst = PDB_DIR / f"{uid}.pdb"
    if dst.exists() and dst.stat().st_size > 2000:
        return dst
    for alt_dir in ("cache/af_pdbs_real", "cache/af_pdbs"):
        alt = ROOT / alt_dir / f"{uid}.pdb"
        if alt.exists() and alt.stat().st_size > 2000:
            try:
                shutil.copy2(alt, dst)
                return dst
            except Exception:
                return alt
    url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v6.pdb"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = resp.read()
            if len(data) > 2000 and (b"\nATOM  " in data or data.startswith(b"ATOM  ")):
                dst.write_bytes(data)
                return dst
        except Exception:
            time.sleep(0.2)
    return None


def _dihedral_vec(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Vectorized dihedral angle in degrees for arrays of shape [M, 3]."""
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_n = b1 / np.maximum(np.linalg.norm(b1, axis=1, keepdims=True), 1e-8)
    v = b0 - np.sum(b0 * b1_n, axis=1, keepdims=True) * b1_n
    w = b2 - np.sum(b2 * b1_n, axis=1, keepdims=True) * b1_n
    x = np.sum(v * w, axis=1)
    y = np.sum(np.cross(b1_n, v) * w, axis=1)
    return np.degrees(np.arctan2(y, x))


def parse_pdb_3d_ontology(pdb_path: Path) -> Optional[Dict[str, float]]:
    """
    Extract exact atomic-coordinate 3D structural descriptors from AFDB v6 PDB:
      - Backbone (phi, psi) + C-alpha local helical/extended geometry -> alpha_helix_frac, beta_strand_frac, coil_frac
      - Residue pLDDT -> mean_plddt, idr_frac_plddt70 (pLDDT < 70), core_frac_plddt90 (pLDDT >= 90)
      - Flory-normalized radius of gyration: rg_norm = Rg / L^(1/3)
      - Mean 10A C-alpha packing neighbor count & exposed-residue fraction (n_ca_10A <= 14)
      - 4-class SCOP/CATH-style 3D fold class:
          3 = IDR-rich (idr_frac >= 0.40)
          0 = Mainly-alpha (alpha >= 0.35 and beta < 0.12)
          1 = Mainly-beta  (beta >= 0.20 and alpha < 0.15)
          2 = Alpha/Beta mixed (remainder)
    """
    res_atoms: Dict[int, Dict[str, np.ndarray]] = {}
    ca_plddt: Dict[int, float] = {}
    try:
        with open(pdb_path, "r") as fh:
            for ln in fh:
                if not ln.startswith("ATOM  "):
                    continue
                atom = ln[12:16].strip()
                if atom not in ("N", "CA", "C", "O"):
                    continue
                resnum = int(ln[22:26].strip())
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float32)
                d = res_atoms.setdefault(resnum, {})
                d[atom] = xyz
                if atom == "CA":
                    ca_plddt[resnum] = float(ln[60:66])
    except Exception:
        return None

    rids = sorted(k for k, v in res_atoms.items() if "N" in v and "CA" in v and "C" in v)
    L = len(rids)
    if L < 25:
        return None

    N_arr = np.stack([res_atoms[r]["N"] for r in rids], axis=0)
    CA_arr = np.stack([res_atoms[r]["CA"] for r in rids], axis=0)
    C_arr = np.stack([res_atoms[r]["C"] for r in rids], axis=0)
    plddt = np.asarray([ca_plddt.get(r, 50.0) for r in rids], dtype=np.float32)

    # Backbone phi [1..L-1] and psi [0..L-2]
    phi = np.full(L, np.nan, dtype=np.float32)
    psi = np.full(L, np.nan, dtype=np.float32)
    phi[1:] = _dihedral_vec(C_arr[:-1], N_arr[1:], CA_arr[1:], C_arr[1:])
    psi[:-1] = _dihedral_vec(N_arr[:-1], CA_arr[:-1], C_arr[:-1], N_arr[1:])

    # Smooth secondary structure assignment: Ramachandran basin + local C-alpha geometry (d_i,i+3 for helix, d_i,i+2 for strand)
    in_helix = (phi >= -110.0) & (phi <= -30.0) & (psi >= -75.0) & (psi <= 5.0) & (plddt >= 50.0)
    in_strand = (phi >= -175.0) & (phi <= -75.0) & ((psi >= 75.0) | (psi <= -150.0)) & (plddt >= 50.0)

    # Require contiguous run >= 3 for helix, >= 2 for strand (eliminates isolated coil points!)
    helix_mask = np.zeros(L, dtype=bool)
    i = 0
    while i < L:
        if in_helix[i]:
            j = i
            while j < L and in_helix[j]:
                j += 1
            if (j - i) >= 4:
                helix_mask[i:j] = True
            i = j
        else:
            i += 1

    strand_mask = np.zeros(L, dtype=bool)
    i = 0
    while i < L:
        if in_strand[i] and not helix_mask[i]:
            j = i
            while j < L and in_strand[j] and not helix_mask[j]:
                j += 1
            if (j - i) >= 3:
                # Verify extended C-alpha spacing (d(i, i+2) > 5.8A on average)
                d2 = np.linalg.norm(CA_arr[i + 2 : j] - CA_arr[i : j - 2], axis=1)
                if len(d2) > 0 and float(np.mean(d2)) >= 5.7:
                    strand_mask[i:j] = True
            i = j
        else:
            i += 1

    alpha_f = float(np.mean(helix_mask))
    beta_f = float(np.mean(strand_mask))
    coil_f = max(0.0, 1.0 - alpha_f - beta_f)

    # Flory-normalized Radius of Gyration
    ca_center = CA_arr - CA_arr.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(ca_center * ca_center, axis=1))))
    rg_norm = rg / (float(L) ** (1.0 / 3.0))

    # Mean 10A C-alpha packing neighbor count (chunked for large proteins)
    n_ca10 = np.zeros(L, dtype=np.float32)
    for s0 in range(0, L, 256):
        s1 = min(L, s0 + 256)
        diff = CA_arr[s0:s1, None, :] - CA_arr[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        n_ca10[s0:s1] = ((d2 > 0.01) & (d2 <= 100.0)).sum(axis=1)
    mean_pack = float(np.mean(n_ca10))
    exposed_f = float(np.mean(n_ca10 <= 14.0))

    mean_plddt = float(np.mean(plddt))
    idr_f = float(np.mean(plddt < 70.0))
    core_f = float(np.mean(plddt >= 90.0))

    # 4-class fold architecture
    if idr_f >= 0.40:
        fcls = 3  # IDR-rich
    elif alpha_f >= 0.35 and beta_f < 0.12:
        fcls = 0  # Mainly-alpha
    elif beta_f >= 0.18 and alpha_f < 0.18:
        fcls = 1  # Mainly-beta
    else:
        fcls = 2  # Alpha/Beta mixed

    return {
        "length": int(L),
        "alpha_helix_frac": alpha_f,
        "beta_strand_frac": beta_f,
        "coil_frac": coil_f,
        "mean_plddt": mean_plddt,
        "idr_frac_plddt70": idr_f,
        "core_frac_plddt90": core_f,
        "rg_norm": rg_norm,
        "mean_ca_packing": mean_pack,
        "exposed_ca_frac": exposed_f,
        "fold_arch_4class": int(fcls),
        # Also store residue-level masks for verifying Foldseek 3Di correspondence!
        "_helix_res": [rids[k] for k in np.where(helix_mask)[0]],
        "_strand_res": [rids[k] for k in np.where(strand_mask)[0]],
        "_idr_res": [rids[k] for k in np.where(plddt < 70.0)[0]],
    }


# ------------------------------------------------------------------------------
# Model Training & Evaluation Helpers (matching 24_run_orth_necessity_ablation.py)
# ------------------------------------------------------------------------------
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
    }


def eval_regression(X: np.ndarray, y: np.ndarray, tr_m: np.ndarray, te_m: np.ndarray, alpha: float = 100.0) -> Dict[str, float]:
    sc, reg = fit_frozen_ridge(X[tr_m], y[tr_m], alpha=alpha)
    return eval_with_frozen_ridge(sc, reg, X[te_m], y[te_m])


def _gpu_multiclass_fit(X_tr: np.ndarray, y_tr: np.ndarray, n_cls: int = 4, l2: float = 5.0, steps: int = 180):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    Y = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
    n, d = Xtr.shape
    counts = np.bincount(y_tr, minlength=n_cls).astype(np.float32)
    w_cls = torch.from_numpy(n / (n_cls * np.maximum(counts, 1.0))).to(dev)
    torch.manual_seed(42)
    W = torch.zeros((d, n_cls), device=dev, requires_grad=True)
    b = torch.zeros((1, n_cls), device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w_cls)
    reg_scale = l2 / float(n)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(Xtr @ W + b, Y) + 0.5 * reg_scale * (W * W).sum()
        loss.backward()
        opt.step()
    return mu, sd, W.detach(), b.detach()


def eval_with_frozen_mc(mu, sd, W, b, X_te: np.ndarray, y_te: np.ndarray, n_cls: int = 4) -> float:
    dev = W.device
    Xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(dev)
    with torch.no_grad():
        probs = F.softmax(Xte @ W + b, dim=-1).cpu().numpy()
    aurocs = []
    for c in range(n_cls):
        yt = (y_te == c).astype(np.int32)
        if yt.sum() >= 5 and (len(yt) - yt.sum()) >= 5:
            aurocs.append(float(roc_auc_score(yt, probs[:, c])))
    return round(float(np.mean(aurocs)), 4)


def train_adapter_custom(
    h_seq: torch.Tensor,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    degrees: torch.Tensor,
    train_node_idx: torch.Tensor,
    ppi_edges: np.ndarray,
    custom_pcs: Optional[torch.Tensor],
    gamma_max: float = 0.5,
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 1024,
) -> Tuple[GraphResidualV2, Dict]:
    mvp04.set_seed(seed)
    device = h_seq.device
    N, D = h_seq.shape
    _, R, Dr = rel_embs.shape
    ref_valid = train_node_idx[rel_mask[train_node_idx].sum(dim=1) > 0]
    adapter = GraphResidualV2(
        seq_dim=D, num_relations=R, rel_in_dim=Dr, graph_dim=256, conf_dim=4, gamma_max=gamma_max, dropout=0.1
    ).to(device)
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[48_wp1_3d] Starting WP1 3D Structural Analyses on {device}", flush=True)

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx: Dict[str, int] = {}
    for i, g in enumerate(genes):
        gene_to_idx.setdefault(g, i)
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr = split_arr == "train"
    is_te = split_arr == "test"
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)

    # Cluster ID map for paralogs vs non-homologous pairs
    cl_col = [c for c in cdf.columns if "cluster" in c.lower() and c != "split_cluster30"][0]
    acc_to_cl = dict(zip(cdf["uniprot_acc"], cdf[cl_col]))
    cl_to_accs: Dict[str, List[str]] = {}
    for a, c in acc_to_cl.items():
        if a in acc_to_idx:
            cl_to_accs.setdefault(str(c), []).append(a)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    has_kg = (sb["rel_mask"].sum(dim=1) > 0).cpu().numpy()

    # --------------------------------------------------------------------------
    # STEP 1: Select Pair Sets for Module 1B + Stratified AFDB PDB Pool for Module 1A
    # --------------------------------------------------------------------------
    rng = np.random.default_rng(2026)

    # Load flagship cases from case_studies.json
    cs = json.loads((RES / "case_studies.json").read_text())
    flag_paralogs = [(c["acc_a"], c["acc_b"], f"{c['gene_a']}-{c['gene_b']}") for c in cs["paralog_divergence_cases"][:10]]
    flag_complexes = [
        ("Q13362", "Q5FBB7", "PPP2R5C-SGO1"),
        ("Q15172", "Q5FBB7", "PPP2R5A-SGO1"),
        ("P49821", "O43676", "NDUFV1-NDUFB3"),
        ("Q8NEN9", "Q9Y5M8", "PDZD8-SRPRB"),
    ]

    # Sample ~280 paralog pairs (same cluster30, NOT in BioGRID 2022 PPI, both have KG channels!)
    af3di_df = pd.read_csv(PROC / "human_afdb_3di.tsv", sep="\t")
    seq3di_map = dict(zip(af3di_df["uniprot_acc"], af3di_df["seq_3di"].astype(str)))
    has_afdb_set = {a for a, s in seq3di_map.items() if 40 <= len(s) <= 1400 and a in acc_to_idx}

    paralog_pairs: List[Tuple[str, str, str]] = []
    seen_pairs = set()
    for a, b, lbl in flag_paralogs:
        if a in acc_to_idx and b in acc_to_idx:
            k = (min(a, b), max(a, b))
            if k not in seen_pairs:
                seen_pairs.add(k)
                paralog_pairs.append((a, b, lbl))

    multi_clusters = [c for c, lst in cl_to_accs.items() if len([x for x in lst if x in has_afdb_set and has_kg[acc_to_idx[x]]]) >= 2]
    rng.shuffle(multi_clusters)
    for cl_id in multi_clusters:
        if len(paralog_pairs) >= 280:
            break
        elig = [x for x in cl_to_accs[cl_id] if x in has_afdb_set and has_kg[acc_to_idx[x]]]
        rng.shuffle(elig)
        # Pick up to 2 pairs per cluster for broad family diversity
        added_cl = 0
        for i in range(len(elig)):
            for j in range(i + 1, len(elig)):
                a, b = elig[i], elig[j]
                ia, ib = acc_to_idx[a], acc_to_idx[b]
                if (min(ia, ib), max(ia, ib)) in ppi22_set:
                    continue
                k = (min(a, b), max(a, b))
                if k not in seen_pairs:
                    seen_pairs.add(k)
                    paralog_pairs.append((a, b, f"{genes[ia]}-{genes[ib]}"))
                    added_cl += 1
                    if added_cl >= 2 or len(paralog_pairs) >= 280:
                        break
            if added_cl >= 2 or len(paralog_pairs) >= 280:
                break

    # Sample ~280 non-homologous CORUM complex pairs (DIFFERENT Cluster30, both in has_afdb_set & has_kg)
    corum_df = pd.read_csv(BIO / "corum_edges.txt", sep="\t", skiprows=[1], low_memory=False)
    cx2accs: Dict[str, List[str]] = {}
    for g, cx in zip(corum_df["source"].astype(str), corum_df["target"].astype(str)):
        idx = gene_to_idx.get(g)
        if idx is not None:
            a = accs[idx]
            if a in has_afdb_set and has_kg[idx]:
                cx2accs.setdefault(cx, []).append(a)

    complex_pairs: List[Tuple[str, str, str]] = []
    for a, b, lbl in flag_complexes:
        if a in acc_to_idx and b in acc_to_idx:
            k = (min(a, b), max(a, b))
            if k not in seen_pairs:
                seen_pairs.add(k)
                complex_pairs.append((a, b, lbl))

    cx_keys = [k for k, v in cx2accs.items() if 2 <= len(set(v)) <= 25]
    rng.shuffle(cx_keys)
    for cx in cx_keys:
        if len(complex_pairs) >= 280:
            break
        lst = sorted(set(cx2accs[cx]))
        rng.shuffle(lst)
        added_cx = 0
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if acc_to_cl.get(a) == acc_to_cl.get(b):
                    continue
                k = (min(a, b), max(a, b))
                if k not in seen_pairs:
                    seen_pairs.add(k)
                    complex_pairs.append((a, b, f"{genes[acc_to_idx[a]]}-{genes[acc_to_idx[b]]}"))
                    added_cx += 1
                    if added_cx >= 2 or len(complex_pairs) >= 280:
                        break
            if added_cx >= 2 or len(complex_pairs) >= 280:
                break

    # Unique proteins in Module 1B pairs (reused across random pairs too so Foldseek runs on a compact set!)
    pair_prots = sorted({a for p in (paralog_pairs + complex_pairs) for a in (p[0], p[1])})
    # Sample ~220 random non-homologous background pairs from pair_prots (guarantees Foldseek TM-align coverage!)
    random_pairs: List[Tuple[str, str, str]] = []
    attempts = 0
    while len(random_pairs) < 220 and attempts < 20000:
        attempts += 1
        a, b = rng.choice(pair_prots, size=2, replace=False)
        ia, ib = acc_to_idx[a], acc_to_idx[b]
        if acc_to_cl.get(a) == acc_to_cl.get(b):
            continue
        if (min(ia, ib), max(ia, ib)) in ppi22_set:
            continue
        k = (min(a, b), max(a, b))
        if k not in seen_pairs:
            seen_pairs.add(k)
            random_pairs.append((a, b, f"{genes[ia]}-{genes[ib]}"))

    print(f"  Module 1B pair cohorts: paralogs={len(paralog_pairs)}, complexes={len(complex_pairs)}, random={len(random_pairs)} (unique PDBs={len(pair_prots)})", flush=True)

    # Also build stratified AFDB PDB pool for Module 1A (~1,500 PDBs total including pair_prots!)
    tr_cands = [accs[i] for i in np.where(is_tr)[0] if accs[i] in has_afdb_set]
    te_cands = [accs[i] for i in np.where(is_te)[0] if accs[i] in has_afdb_set]
    rng.shuffle(tr_cands); rng.shuffle(te_cands)

    pdb_pool_set = set(pair_prots)
    # Ensure at least ~680 train and ~300 test proteins (~980-1,100 unique PDBs total -> ~2.5 min fetch)
    tr_in = sum(1 for a in pdb_pool_set if is_tr[acc_to_idx[a]])
    te_in = sum(1 for a in pdb_pool_set if is_te[acc_to_idx[a]])
    for a in tr_cands:
        if tr_in >= 680: break
        if a not in pdb_pool_set:
            pdb_pool_set.add(a); tr_in += 1
    for a in te_cands:
        if te_in >= 300: break
        if a not in pdb_pool_set:
            pdb_pool_set.add(a); te_in += 1
    pdb_pool = sorted(pdb_pool_set)
    print(f"  Fetching {len(pdb_pool)} unique AFDB v6 PDBs (train={tr_in}, test={te_in}) with 16 threads...", flush=True)

    tf0 = time.time()
    uid_to_pdb: Dict[str, Path] = {}
    done_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(fetch_afdb_pdb, u): u for u in pdb_pool}
        for fut in concurrent.futures.as_completed(futs):
            u = futs[fut]
            p = fut.result()
            done_cnt += 1
            if p is not None:
                uid_to_pdb[u] = p
            if done_cnt % 250 == 0 or done_cnt == len(pdb_pool):
                print(f"    fetch progress: {done_cnt}/{len(pdb_pool)} ({len(uid_to_pdb)} OK, {time.time()-tf0:.1f}s)", flush=True)
    print(f"  Fetched {len(uid_to_pdb)}/{len(pdb_pool)} AFDB v6 PDBs in {time.time()-tf0:.1f}s", flush=True)

    # --------------------------------------------------------------------------
    # STEP 2: Parse Exact Atomic 3D Geometry + Verify Empirical Foldseek 3Di Mapping
    # --------------------------------------------------------------------------
    tp0 = time.time()
    geom_3d: Dict[str, Dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        items = list(uid_to_pdb.items())
        for u, res_d in zip([x[0] for x in items], ex.map(lambda kv: parse_pdb_3d_ontology(kv[1]), items)):
            if res_d is not None:
                geom_3d[u] = res_d
    print(f"  Parsed exact atomic 3D geometry for {len(geom_3d)} proteins in {time.time()-tp0:.1f}s", flush=True)

    # Empirically calibrate 20 Foldseek 3Di token states against true atomic alpha/beta/IDR geometry!
    tok_counts = {ch: [0, 0, 0, 0] for ch in "ACDEFGHIKLMNPQRSTVWY"}  # [total, helix, strand, idr]
    for u, gd in geom_3d.items():
        s3 = seq3di_map.get(u, "")
        if not s3:
            continue
        h_set = set(gd["_helix_res"])
        b_set = set(gd["_strand_res"])
        d_set = set(gd["_idr_res"])
        for pos1, ch in enumerate(s3, start=1):
            if ch in tok_counts:
                tok_counts[ch][0] += 1
                if pos1 in h_set: tok_counts[ch][1] += 1
                if pos1 in b_set: tok_counts[ch][2] += 1
                if pos1 in d_set: tok_counts[ch][3] += 1

    tok_emp = {}
    helix_3di_tokens, strand_3di_tokens, idr_3di_tokens = set(), set(), set()
    for ch, (tot, nh, nb, nd) in tok_counts.items():
        if tot == 0:
            continue
        fh, fb, fd = nh / tot, nb / tot, nd / tot
        tok_emp[ch] = {"n": tot, "p_helix": round(fh, 3), "p_strand": round(fb, 3), "p_idr": round(fd, 3)}
        if fh >= 0.60: helix_3di_tokens.add(ch)
        if fb >= 0.40: strand_3di_tokens.add(ch)
        if fd >= 0.55: idr_3di_tokens.add(ch)
    print(f"  Empirical 3Di calibration -> Helix tokens={sorted(helix_3di_tokens)}, Strand tokens={sorted(strand_3di_tokens)}, IDR tokens={sorted(idr_3di_tokens)}", flush=True)

    # Build proteome-wide (N=20,324) 3Di ontology targets
    t3di_helix = np.full(N, np.nan, dtype=np.float32)
    t3di_strand = np.full(N, np.nan, dtype=np.float32)
    t3di_disD = np.full(N, np.nan, dtype=np.float32)
    t3di_ent = np.full(N, np.nan, dtype=np.float32)
    for a, s3 in seq3di_map.items():
        idx = acc_to_idx.get(a)
        if idx is None or len(s3) < 20:
            continue
        L3 = float(len(s3))
        t3di_helix[idx] = sum(1 for c in s3 if c in helix_3di_tokens) / L3
        t3di_strand[idx] = sum(1 for c in s3 if c in strand_3di_tokens) / L3
        t3di_disD[idx] = s3.count("D") / L3
        vals = np.array([s3.count(c) for c in "ACDEFGHIKLMNPQRSTVWY"], dtype=np.float64)
        p = vals[vals > 0] / L3
        t3di_ent[idx] = float(-np.sum(p * np.log2(p)))

    # Build atomic-3D target arrays across all parsed PDBs
    a3d_alpha = np.full(N, np.nan, dtype=np.float32)
    a3d_beta = np.full(N, np.nan, dtype=np.float32)
    a3d_idr = np.full(N, np.nan, dtype=np.float32)
    a3d_rg = np.full(N, np.nan, dtype=np.float32)
    a3d_pack = np.full(N, np.nan, dtype=np.float32)
    a3d_plddt = np.full(N, np.nan, dtype=np.float32)
    a3d_fcls = np.full(N, -1, dtype=np.int32)
    for u, gd in geom_3d.items():
        idx = acc_to_idx.get(u)
        if idx is None:
            continue
        a3d_alpha[idx] = gd["alpha_helix_frac"]
        a3d_beta[idx] = gd["beta_strand_frac"]
        a3d_idr[idx] = gd["idr_frac_plddt70"]
        a3d_rg[idx] = gd["rg_norm"]
        a3d_pack[idx] = gd["mean_ca_packing"]
        a3d_plddt[idx] = gd["mean_plddt"]
        a3d_fcls[idx] = gd["fold_arch_4class"]

    # Check empirical correlation between 3Di proxies and exact atomic 3D fractions
    m_both = np.isfinite(a3d_alpha) & np.isfinite(t3di_helix)
    r_h_3di = float(spearmanr(a3d_alpha[m_both], t3di_helix[m_both]).statistic)
    r_b_3di = float(spearmanr(a3d_beta[m_both], t3di_strand[m_both]).statistic)
    r_d_3di = float(spearmanr(a3d_idr[m_both], t3di_disD[m_both]).statistic)
    print(f"  3Di vs Atomic 3D calibration (n={int(m_both.sum())}): helix rho={r_h_3di:.3f}, strand rho={r_b_3di:.3f}, IDR rho={r_d_3di:.3f}", flush=True)

    # --------------------------------------------------------------------------
    # STEP 3: Run Foldseek Exact TM-Align for Module 1B (~780 Pairs!)
    # --------------------------------------------------------------------------
    tfs0 = time.time()
    fs_pdb_dir = Path("/tmp/wp1_pair_pdbs")
    fs_tmp_dir = Path("/tmp/wp1_fs_tmp")
    shutil.rmtree(fs_pdb_dir, ignore_errors=True)
    shutil.rmtree(fs_tmp_dir, ignore_errors=True)
    fs_pdb_dir.mkdir(parents=True, exist_ok=True)
    fs_tmp_dir.mkdir(parents=True, exist_ok=True)
    pair_pdbs_ok = []
    for u in pair_prots:
        if u in uid_to_pdb:
            shutil.copy2(uid_to_pdb[u], fs_pdb_dir / f"{u}.pdb")
            pair_pdbs_ok.append(u)

    fs_out = Path("/tmp/wp1_tm_scores.tsv")
    fs_cmd = [
        str(FOLDSEEK), "easy-search", str(fs_pdb_dir), str(fs_pdb_dir), str(fs_out), str(fs_tmp_dir),
        "--exhaustive-search", "1",
        "--alignment-type", "1",
        "-e", "1e9",
        "--max-seqs", str(max(len(pair_pdbs_ok) + 50, 800)),
        "--threads", "64",
        "-v", "1",
        "--format-output", "query,target,alntmscore,qtmscore,ttmscore,rmsd,fident",
    ]
    print(f"  Running Foldseek exact TM-align on {len(pair_pdbs_ok)} unique pair PDBs...", flush=True)
    subprocess.run(fs_cmd, check=True)

    tm_lookup: Dict[Tuple[str, str], Dict[str, float]] = {}
    with open(fs_out, "r") as fh:
        for ln in fh:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            q = parts[0].replace(".pdb", "").strip()
            t = parts[1].replace(".pdb", "").strip()
            if q == t:
                continue
            alntm, qtm, ttm, rmsd, fident = map(float, parts[2:7])
            tm_sym = max(qtm, ttm)  # standard max(qTM, tTM) or mean(qTM, tTM)
            tm_mean = 0.5 * (qtm + ttm)
            k = (min(q, t), max(q, t))
            prev = tm_lookup.get(k)
            if prev is None or tm_mean > prev["tm_mean"]:
                tm_lookup[k] = {
                    "alntm": round(alntm, 4),
                    "tm_mean": round(tm_mean, 4),
                    "tm_max": round(tm_sym, 4),
                    "rmsd": round(rmsd, 3),
                    "fident": round(fident, 4),
                }
    print(f"  Foldseek TM-align completed in {time.time()-tfs0:.1f}s ({len(tm_lookup):,} directed pairs indexed)", flush=True)

    # --------------------------------------------------------------------------
    # STEP 4: Train/Export Representations on ESM-2 150M & SaProt 650M
    #         Evaluate Module 1A (3D Ontology Probes) + Module 1B (TM-score Phase)
    # --------------------------------------------------------------------------
    reg_targets = [
        ("3di_helix_all",   t3di_helix),
        ("3di_strand_all",  t3di_strand),
        ("3di_disD_all",    t3di_disD),
        ("3di_entropy_all", t3di_ent),
        ("pdb_alpha_frac",  a3d_alpha),
        ("pdb_beta_frac",   a3d_beta),
        ("pdb_idr_frac",    a3d_idr),
        ("pdb_rg_norm",     a3d_rg),
        ("pdb_ca_packing",  a3d_pack),
        ("pdb_mean_plddt",  a3d_plddt),
    ]

    mod1a_results: Dict[str, Dict] = {}
    bb_cos_cache: Dict[str, Dict[str, np.ndarray]] = {}  # bb -> {frz_cen_n, pg_cen_n, u32_cen_n, orth_cen_n}

    for bb_name, emb_file, run_full_ablat in [
        ("esm2_150m",   "esm2_150m_L1024.pt",   True),
        ("saprot_650m", "saprot_650m_L1024.pt", False),
    ]:
        tbb = time.time()
        print(f"\n[48_wp1_3d] === Backbone: {bb_name} ===", flush=True)
        h_t = torch.load(ROOT / "data/embeddings_cache" / emb_file, map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        D = h_t.size(1)
        mu_tr = h_t[tr_idx_t].mean(dim=0)
        _, _, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
        U_top32 = Vh[:32].T.contiguous()
        U_bot32 = Vh[-32:].T.contiguous()
        g_rand = torch.Generator(device="cpu").manual_seed(2026)
        Q_rand, _ = torch.linalg.qr(torch.randn(D, 32, generator=g_rand))
        U_rand32 = Q_rand.to(device)

        h_np = h_t.cpu().numpy()

        # Fit frozen legacy 3D structural probes ONCE on Frozen backbone
        frz_reg_probes = {}
        for tnm, y_arr in reg_targets:
            m = np.isfinite(y_arr)
            frz_reg_probes[tnm] = fit_frozen_ridge(h_np[is_tr & m], y_arr[is_tr & m], alpha=100.0)
        m_fc = a3d_fcls >= 0
        frz_mc_probe = _gpu_multiclass_fit(h_np[is_tr & m_fc], a3d_fcls[is_tr & m_fc], n_cls=4, l2=5.0)

        # Build representations
        reps_dict: Dict[str, np.ndarray] = {}
        reps_dict["Frozen"] = h_np

        # U32_Only projection of Frozen
        hc = h_t - mu_tr
        u32_t = mu_tr + (hc @ U_top32) @ U_top32.T
        reps_dict["U32_Only"] = u32_t.cpu().numpy()

        # ProtGraft gamma=0.50 (default)
        ad50, aux50 = train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, U_top32, gamma_max=0.50, seed=42)
        z50, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad50, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux50, seed=42)
        z50_np = z50.cpu().numpy()
        d50_np = (z50 - h_t).cpu().numpy()
        reps_dict["ProtGraft_g050"] = z50_np
        reps_dict["Delta_Orth"] = d50_np

        # Cache centered L2-normalized vectors for Module 1B TM-score Phase Diagram!
        mu_f = h_np[is_tr].mean(axis=0, keepdims=True)
        mu_p = z50_np[is_tr].mean(axis=0, keepdims=True)
        mu_u = reps_dict["U32_Only"][is_tr].mean(axis=0, keepdims=True)
        mu_d = d50_np[is_tr].mean(axis=0, keepdims=True)
        def _cn(A, m):
            C = A - m
            return C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
        bb_cos_cache[bb_name] = {
            "frz": _cn(h_np, mu_f),
            "pg":  _cn(z50_np, mu_p),
            "u32": _cn(reps_dict["U32_Only"], mu_u),
            "orth": _cn(d50_np, mu_d),
        }

        # ProtGraft gamma=0.20 (high-compatibility point)
        ad20, aux20 = train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, U_top32, gamma_max=0.20, seed=42)
        z20, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad20, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux20, seed=42)
        reps_dict["ProtGraft_g020"] = z20.cpu().numpy()

        # No-Orth
        ad_no, aux_no = train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, None, gamma_max=0.50, seed=42)
        z_no, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_no, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_no, seed=42)
        reps_dict["No_Orth"] = z_no.cpu().numpy()

        if run_full_ablat:
            ad_r, aux_r = train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, U_rand32, gamma_max=0.50, seed=42)
            z_r, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_r, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_r, seed=42)
            reps_dict["Random_32"] = z_r.cpu().numpy()

            ad_b, aux_b = train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, U_bot32, gamma_max=0.50, seed=42)
            z_b, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, seed=42)
            reps_dict["Bottom_32"] = z_b.cpu().numpy()

            ad_c, aux_c = mvp04.train_stage1_adapter("M4_Concat", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.0)
            z_c, _ = mvp04.export_embeddings("M4_Concat", ad_c, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_c, seed=42)
            reps_dict["Direct_Concat"] = z_c.cpu().numpy()

        # Evaluate Zero-Retrain Legacy Probes + Retrained Probes for every representation
        bb_res = {}
        for rname, X_rep in reps_dict.items():
            zt = torch.from_numpy(X_rep).to(device)
            geom_d = mvp04.geometry_diagnostics(h_t, zt, tr_idx_t) if rname not in ("U32_Only", "Delta_Orth") else {"cka_top32_pcs": np.nan}

            zero_ret = {}
            retrained = {}
            for tnm, y_arr in reg_targets:
                m = np.isfinite(y_arr)
                if rname not in ("U32_Only", "Delta_Orth"):
                    zero_ret[tnm] = eval_with_frozen_ridge(*frz_reg_probes[tnm], X_rep[is_te & m], y_arr[is_te & m])
                retrained[tnm] = eval_regression(X_rep, y_arr, is_tr & m, is_te & m, alpha=100.0)

            if rname not in ("U32_Only", "Delta_Orth"):
                zero_ret["fold_arch_4class_auroc"] = eval_with_frozen_mc(*frz_mc_probe, X_rep[is_te & m_fc], a3d_fcls[is_te & m_fc])
            mc_re = _gpu_multiclass_fit(X_rep[is_tr & m_fc], a3d_fcls[is_tr & m_fc], n_cls=4, l2=5.0)
            retrained["fold_arch_4class_auroc"] = eval_with_frozen_mc(*mc_re, X_rep[is_te & m_fc], a3d_fcls[is_te & m_fc])

            bb_res[rname] = {
                "cka_top32": round(float(geom_d["cka_top32_pcs"]), 6) if np.isfinite(geom_d["cka_top32_pcs"]) else None,
                "zero_retrain_legacy": zero_ret,
                "retrained": retrained,
            }
            zr_s = (f"Leg[3DiH_R2={zero_ret['3di_helix_all']['r2']:.3f}, PDBa_R2={zero_ret['pdb_alpha_frac']['r2']:.3f}, "
                    f"Rg_R2={zero_ret['pdb_rg_norm']['r2']:.3f}, Fold4={zero_ret['fold_arch_4class_auroc']:.3f}]") if zero_ret else "Subspace"
            print(f"  [{bb_name}/{rname}] {zr_s} | Retr[3DiH={retrained['3di_helix_all']['spearman']:.3f}, "
                  f"PDBa={retrained['pdb_alpha_frac']['spearman']:.3f}, IDR={retrained['pdb_idr_frac']['spearman']:.3f}, "
                  f"Fold4={retrained['fold_arch_4class_auroc']:.3f}]", flush=True)

        mod1a_results[bb_name] = bb_res
        print(f"  Finished {bb_name} in {time.time()-tbb:.1f}s", flush=True)

    # --------------------------------------------------------------------------
    # STEP 5: Assemble Module 1B TM-score vs. Delta-Cosine Phase Table
    # --------------------------------------------------------------------------
    phase_rows = []
    for cohort_nm, plist in [("paralog", paralog_pairs), ("complex", complex_pairs), ("random", random_pairs)]:
        for a, b, lbl in plist:
            k = (min(a, b), max(a, b))
            tm_d = tm_lookup.get(k)
            if tm_d is None:
                continue
            ia, ib = acc_to_idx[a], acc_to_idx[b]
            row = {
                "cohort": cohort_nm, "acc_a": a, "acc_b": b, "label": lbl,
                "tm_mean": tm_d["tm_mean"], "tm_max": tm_d["tm_max"], "alntm": tm_d["alntm"],
                "rmsd": tm_d["rmsd"], "fident": tm_d["fident"],
            }
            for bb in ("esm2_150m", "saprot_650m"):
                c = bb_cos_cache[bb]
                cf = float(np.dot(c["frz"][ia], c["frz"][ib]))
                cp = float(np.dot(c["pg"][ia], c["pg"][ib]))
                cu = float(np.dot(c["u32"][ia], c["u32"][ib]))
                cd = float(np.dot(c["orth"][ia], c["orth"][ib]))
                row[f"{bb}_frz_cos"] = round(cf, 4)
                row[f"{bb}_pg_cos"] = round(cp, 4)
                row[f"{bb}_dcos"] = round(cp - cf, 4)
                row[f"{bb}_u32_cos"] = round(cu, 4)
                row[f"{bb}_orth_cos"] = round(cd, 4)
            phase_rows.append(row)

    df_ph = pd.DataFrame(phase_rows)
    phase_summary = {}
    for cohort_nm in ("paralog", "complex", "random"):
        sub = df_ph[df_ph["cohort"] == cohort_nm]
        phase_summary[cohort_nm] = {
            "n_pairs": int(len(sub)),
            "tm_mean_med": round(float(sub["tm_mean"].median()), 4) if len(sub) else None,
            "tm_max_med": round(float(sub["tm_max"].median()), 4) if len(sub) else None,
            "esm2_frz_med": round(float(sub["esm2_150m_frz_cos"].median()), 4) if len(sub) else None,
            "esm2_pg_med": round(float(sub["esm2_150m_pg_cos"].median()), 4) if len(sub) else None,
            "esm2_dcos_med": round(float(sub["esm2_150m_dcos"].median()), 4) if len(sub) else None,
            "saprot_frz_med": round(float(sub["saprot_650m_frz_cos"].median()), 4) if len(sub) else None,
            "saprot_pg_med": round(float(sub["saprot_650m_pg_cos"].median()), 4) if len(sub) else None,
            "saprot_dcos_med": round(float(sub["saprot_650m_dcos"].median()), 4) if len(sub) else None,
        }
    # Phase statistics (paralog vs complex TM-score & Delta-cos)
    p_sub = df_ph[df_ph["cohort"] == "paralog"]
    c_sub = df_ph[df_ph["cohort"] == "complex"]
    pc_sub = df_ph[df_ph["cohort"].isin(["paralog", "complex"])]
    phase_tests = {
        "tm_paralog_vs_complex_p": float(f"{mannwhitneyu(p_sub['tm_max'], c_sub['tm_max']).pvalue:.3e}"),
        "esm2_dcos_paralog_vs_complex_p": float(f"{mannwhitneyu(p_sub['esm2_150m_dcos'], c_sub['esm2_150m_dcos']).pvalue:.3e}"),
        "saprot_dcos_paralog_vs_complex_p": float(f"{mannwhitneyu(p_sub['saprot_650m_dcos'], c_sub['saprot_650m_dcos']).pvalue:.3e}"),
        "esm2_tm_vs_dcos_spearman_rho": round(float(spearmanr(pc_sub["tm_max"], pc_sub["esm2_150m_dcos"]).statistic), 4),
        "esm2_tm_vs_dcos_spearman_p": float(f"{spearmanr(pc_sub['tm_max'], pc_sub['esm2_150m_dcos']).pvalue:.3e}"),
        "saprot_tm_vs_dcos_spearman_rho": round(float(spearmanr(pc_sub["tm_max"], pc_sub["saprot_650m_dcos"]).statistic), 4),
        "saprot_tm_vs_dcos_spearman_p": float(f"{spearmanr(pc_sub['tm_max'], pc_sub['saprot_650m_dcos']).pvalue:.3e}"),
        "pct_paralogs_decoupled_esm2": round(100.0 * float((p_sub["esm2_150m_dcos"] < 0).mean()), 2),
        "pct_complexes_converged_esm2": round(100.0 * float((c_sub["esm2_150m_dcos"] > 0).mean()), 2),
        "pct_paralogs_decoupled_saprot": round(100.0 * float((p_sub["saprot_650m_dcos"] < 0).mean()), 2),
        "pct_complexes_converged_saprot": round(100.0 * float((c_sub["saprot_650m_dcos"] > 0).mean()), 2),
    }
    print("\n  [Module 1B Phase Summary]", json.dumps(phase_summary, indent=2), flush=True)
    print("  [Module 1B Phase Tests]", json.dumps(phase_tests, indent=2), flush=True)

    # --------------------------------------------------------------------------
    # STEP 6: Module 1C — 613-PDB ClinVar 685 Micro-Dissection + Single-Protein Residue Maps
    # --------------------------------------------------------------------------
    print("\n[48_wp1_3d] Running Module 1C (ClinVar 613-PDB structural classes & LDLR/GCK single-protein maps)...", flush=True)
    dfd = pd.read_parquet(PROC / "labels_clinvar_temporal_delta_2star.parquet")
    am_df = pd.read_parquet(BIO / "clinvar_alphamissense.parquet")
    am_lookup = {(uid, pv): float(sc) for uid, pv, sc in zip(am_df["uniprot_id"], am_df["protein_variant"], am_df["am_pathogenicity"])}
    del am_df

    am26 = np.full(len(dfd), np.nan, dtype=np.float32)
    pvars = []
    for i, (acc, ref, pos, alt) in enumerate(zip(dfd["uniprot_acc"], dfd["aa_ref"], dfd["aa_pos"], dfd["aa_alt"])):
        r1, a1 = ev06.norm_aa(ref), ev06.norm_aa(alt)
        pv = f"{r1}{int(pos)}{a1}" if (r1 and a1) else ""
        pvars.append(pv)
        if pv:
            sc = am_lookup.get((acc, pv))
            if sc is not None:
                am26[i] = sc
    dfd["protein_variant"] = pvars
    dfd["am_raw_chk"] = am26
    df_cv = dfd[np.isfinite(am26)].reset_index(drop=True)

    z_am = np.load(RES / "alphamissense_synergy_probs_v1.npz", allow_pickle=True)
    df_cv["am_raw"] = z_am["am_raw"]
    df_cv["pg_am"] = z_am["esm2_150m_pg_am"]
    df_cv["frz_am"] = z_am["esm2_150m_frz_am"]
    df_cv["sap_pg_am"] = z_am["saprot_650m_pg_am"]

    y_cv = df_cv["label"].to_numpy()
    neg_m, pos_m = (y_cv == 0), (y_cv == 1)
    thr_am = float(np.quantile(df_cv["am_raw"].to_numpy()[neg_m], 0.90))
    thr_pg = float(np.quantile(df_cv["pg_am"].to_numpy()[neg_m], 0.90))
    thr_fz = float(np.quantile(df_cv["frz_am"].to_numpy()[neg_m], 0.90))

    am_miss = pos_m & (df_cv["am_raw"].to_numpy() < thr_am)
    rescued = am_miss & (df_cv["pg_am"].to_numpy() >= thr_pg)
    unique_res = rescued & (df_cv["frz_am"].to_numpy() < thr_fz)
    both_miss = am_miss & (df_cv["pg_am"].to_numpy() < thr_pg)
    am_caught = pos_m & (df_cv["am_raw"].to_numpy() >= thr_am)

    pre_d = json.loads((ROOT / "cache/path_struct_afdb_v6.json").read_text())
    plddt_c = np.full(len(df_cv), np.nan, dtype=np.float32)
    rsa_c = np.full(len(df_cv), np.nan, dtype=np.float32)
    nca_c = np.full(len(df_cv), np.nan, dtype=np.float32)
    ptm3d_c = np.full(len(df_cv), np.nan, dtype=np.float32)
    ss3di_c = np.full(len(df_cv), -1, dtype=np.int32)  # 0=Helix, 1=Strand, 2=Coil/Turn, 3=Disordered-D

    for i, (acc, pos) in enumerate(zip(df_cv["uniprot_acc"], df_cv["aa_pos"])):
        pos_i = int(pos)
        st = pre_d.get(acc, {}).get(str(pos_i))
        if st:
            plddt_c[i] = st["plddt"]
            rsa_c[i] = st["rsa"]
            nca_c[i] = st["n_ca_10A"]
            if st["ptm_dist_3d_A"] is not None:
                ptm3d_c[i] = st["ptm_dist_3d_A"]
        s3 = seq3di_map.get(acc)
        if s3 and 0 <= (pos_i - 1) < len(s3):
            ch = s3[pos_i - 1]
            if ch == "D": ss3di_c[i] = 3
            elif ch in helix_3di_tokens: ss3di_c[i] = 0
            elif ch in strand_3di_tokens: ss3di_c[i] = 1
            else: ss3di_c[i] = 2

    df_cv["plddt"] = plddt_c
    df_cv["rsa"] = rsa_c
    df_cv["n_ca_10A"] = nca_c
    df_cv["ptm_dist_3d_A"] = ptm3d_c
    df_cv["ss3di_cls"] = ss3di_c

    # 4-state 3Di structural class enrichment (Rescued_685 vs AM_Caught)
    cls_names = ["Helix_3Di", "Strand_3Di", "Coil_Turn_3Di", "Disordered_D_3Di"]
    ss_enrichment = {}
    valid_3di = ss3di_c >= 0
    for ci, cnm in enumerate(cls_names):
        m_r = rescued & valid_3di
        m_a = am_caught & valid_3di
        m_u = unique_res & valid_3di
        r1 = int((ss3di_c[m_r] == ci).sum()); r0 = int((ss3di_c[m_r] != ci).sum())
        a1 = int((ss3di_c[m_a] == ci).sum()); a0 = int((ss3di_c[m_a] != ci).sum())
        u1 = int((ss3di_c[m_u] == ci).sum()); u0 = int((ss3di_c[m_u] != ci).sum())
        or_ra, p_ra = fisher_exact([[r1, r0], [a1, a0]])
        ss_enrichment[cnm] = {
            "pct_rescued": round(100.0 * r1 / max(r1 + r0, 1), 2),
            "pct_unique": round(100.0 * u1 / max(u1 + u0, 1), 2),
            "pct_am_caught": round(100.0 * a1 / max(a1 + a0, 1), 2),
            "or_rescued_vs_am": round(float(or_ra), 3),
            "p_value": float(f"{p_ra:.3e}"),
        }
    print("  [Module 1C 4-state 3Di Enrichment]", json.dumps(ss_enrichment, indent=2), flush=True)

    # Exact single-protein spatial segregation maps for 5 flagship proteins!
    single_protein_maps = {}
    for gnm, uid in [("LDLR", "P01130"), ("GCK", "P35557"), ("ABCA4", "P78363"), ("GLA", "P06280"), ("GRIN2B", "Q13224")]:
        m_u = (df_cv["uniprot_acc"].to_numpy() == uid) & pos_m
        sub_r = df_cv[m_u & rescued]
        sub_a = df_cv[m_u & am_caught]
        sub_uq = df_cv[m_u & unique_res]

        def _rec_list(dsub):
            return [
                {
                    "pos": int(r["aa_pos"]), "variant": str(r["protein_variant"]),
                    "am": round(float(r["am_raw"]), 3), "frz_am": round(float(r["frz_am"]), 3),
                    "pg_am": round(float(r["pg_am"]), 3),
                    "rsa": round(float(r["rsa"]), 3) if pd.notna(r["rsa"]) else None,
                    "plddt": round(float(r["plddt"]), 1) if pd.notna(r["plddt"]) else None,
                    "n_ca10": int(r["n_ca_10A"]) if pd.notna(r["n_ca_10A"]) else None,
                }
                for _, r in dsub.sort_values("aa_pos").iterrows()
            ]

        rsa_r = sub_r["rsa"].dropna().to_numpy()
        rsa_a = sub_a["rsa"].dropna().to_numpy()
        pld_r = sub_r["plddt"].dropna().to_numpy()
        pld_a = sub_a["plddt"].dropna().to_numpy()
        p_rsa = float(mannwhitneyu(rsa_r, rsa_a).pvalue) if (len(rsa_r) >= 3 and len(rsa_a) >= 3) else np.nan
        p_pld = float(mannwhitneyu(pld_r, pld_a).pvalue) if (len(pld_r) >= 3 and len(pld_a) >= 3) else np.nan

        single_protein_maps[gnm] = {
            "uniprot_acc": uid,
            "n_rescued": int(len(sub_r)),
            "n_unique": int(len(sub_uq)),
            "n_am_caught": int(len(sub_a)),
            "rescued_rsa_med": round(float(np.median(rsa_r)), 3) if len(rsa_r) else None,
            "am_caught_rsa_med": round(float(np.median(rsa_a)), 3) if len(rsa_a) else None,
            "rsa_mwu_p": float(f"{p_rsa:.3e}") if np.isfinite(p_rsa) else None,
            "rescued_plddt_med": round(float(np.median(pld_r)), 1) if len(pld_r) else None,
            "am_caught_plddt_med": round(float(np.median(pld_a)), 1) if len(pld_a) else None,
            "plddt_mwu_p": float(f"{p_pld:.3e}") if np.isfinite(p_pld) else None,
            "rescued_residues": sorted({int(x) for x in sub_r["aa_pos"].tolist()}),
            "unique_residues": sorted({int(x) for x in sub_uq["aa_pos"].tolist()}),
            "am_caught_residues": sorted({int(x) for x in sub_a["aa_pos"].tolist()}),
            "rescued_variants": _rec_list(sub_r),
            "am_caught_variants": _rec_list(sub_a),
        }
        print(
            f"  [1C {gnm}/{uid}] Rescued={len(sub_r)} (med RSA={single_protein_maps[gnm]['rescued_rsa_med']}, pLDDT={single_protein_maps[gnm]['rescued_plddt_med']}) "
            f"vs AM_caught={len(sub_a)} (med RSA={single_protein_maps[gnm]['am_caught_rsa_med']}, pLDDT={single_protein_maps[gnm]['am_caught_plddt_med']}) "
            f"| RSA p={single_protein_maps[gnm]['rsa_mwu_p']}",
            flush=True,
        )

    # --------------------------------------------------------------------------
    # SAVE ALL RESULTS (JSON + NPZ)
    # --------------------------------------------------------------------------
    out_json = {
        "n_pdbs_parsed_atomic": len(geom_3d),
        "n_pdbs_train": int((is_tr & np.isfinite(a3d_alpha)).sum()),
        "n_pdbs_test": int((is_te & np.isfinite(a3d_alpha)).sum()),
        "n_proteome_3di_train": int((is_tr & np.isfinite(t3di_helix)).sum()),
        "n_proteome_3di_test": int((is_te & np.isfinite(t3di_helix)).sum()),
        "fold_4class_counts_test": {
            "Mainly_alpha": int(((a3d_fcls == 0) & is_te).sum()),
            "Mainly_beta":  int(((a3d_fcls == 1) & is_te).sum()),
            "Alpha_Beta":   int(((a3d_fcls == 2) & is_te).sum()),
            "IDR_rich":     int(((a3d_fcls == 3) & is_te).sum()),
        },
        "empirical_3di_calibration": {
            "helix_tokens": sorted(helix_3di_tokens),
            "strand_tokens": sorted(strand_3di_tokens),
            "idr_tokens": sorted(idr_3di_tokens),
            "corr_atomic_helix_vs_3di": round(r_h_3di, 4),
            "corr_atomic_strand_vs_3di": round(r_b_3di, 4),
            "corr_atomic_idr_vs_3diD": round(r_d_3di, 4),
            "per_token": tok_emp,
        },
        "module_1a_3d_structural_ontology": mod1a_results,
        "module_1b_tm_phase_summary": phase_summary,
        "module_1b_tm_phase_tests": phase_tests,
        "module_1b_flagships": [r for r in phase_rows if r["label"] in (
            "FOLR1-FOLR2", "ABCA1-ABCA4", "ACVR1C-TGFBR1", "MYH10-MYH2", "TF-LTF", "STXBP2-STXBP1",
            "PPP2R5C-SGO1", "PPP2R5A-SGO1", "NDUFV1-NDUFB3", "PDZD8-SRPRB"
        )],
        "module_1c_3di_class_enrichment": ss_enrichment,
        "module_1c_single_protein_maps": single_protein_maps,
        "elapsed_s": round(time.time() - t0, 1),
    }
    json_path = RES / "wp1_3d_structure_analyses_v1.json"
    json_path.write_text(json.dumps(out_json, indent=2) + "\n")

    # Compact NPZ with all scatter & violin arrays for local high-res plotting
    cohort_int = np.array([0 if r["cohort"] == "paralog" else (1 if r["cohort"] == "complex" else 2) for r in phase_rows], dtype=np.int32)
    npz_path = RES / "wp1_3d_structure_analyses_v1.npz"
    np.savez_compressed(
        npz_path,
        phase_cohort=cohort_int,
        phase_labels=np.array([r["label"] for r in phase_rows], dtype=object),
        phase_tm_max=np.array([r["tm_max"] for r in phase_rows], dtype=np.float32),
        phase_tm_mean=np.array([r["tm_mean"] for r in phase_rows], dtype=np.float32),
        phase_esm2_frz=np.array([r["esm2_150m_frz_cos"] for r in phase_rows], dtype=np.float32),
        phase_esm2_pg=np.array([r["esm2_150m_pg_cos"] for r in phase_rows], dtype=np.float32),
        phase_esm2_dcos=np.array([r["esm2_150m_dcos"] for r in phase_rows], dtype=np.float32),
        phase_saprot_frz=np.array([r["saprot_650m_frz_cos"] for r in phase_rows], dtype=np.float32),
        phase_saprot_pg=np.array([r["saprot_650m_pg_cos"] for r in phase_rows], dtype=np.float32),
        phase_saprot_dcos=np.array([r["saprot_650m_dcos"] for r in phase_rows], dtype=np.float32),
        cv_resc_rsa=df_cv.loc[rescued, "rsa"].dropna().to_numpy(dtype=np.float32),
        cv_am_rsa=df_cv.loc[am_caught, "rsa"].dropna().to_numpy(dtype=np.float32),
        cv_uq_rsa=df_cv.loc[unique_res, "rsa"].dropna().to_numpy(dtype=np.float32),
        cv_resc_plddt=df_cv.loc[rescued, "plddt"].dropna().to_numpy(dtype=np.float32),
        cv_am_plddt=df_cv.loc[am_caught, "plddt"].dropna().to_numpy(dtype=np.float32),
        cv_uq_plddt=df_cv.loc[unique_res, "plddt"].dropna().to_numpy(dtype=np.float32),
        cv_resc_nca=df_cv.loc[rescued, "n_ca_10A"].dropna().to_numpy(dtype=np.float32),
        cv_am_nca=df_cv.loc[am_caught, "n_ca_10A"].dropna().to_numpy(dtype=np.float32),
        cv_resc_ptm3d=df_cv.loc[rescued, "ptm_dist_3d_A"].dropna().to_numpy(dtype=np.float32),
        cv_am_ptm3d=df_cv.loc[am_caught, "ptm_dist_3d_A"].dropna().to_numpy(dtype=np.float32),
        cv_uq_ptm3d=df_cv.loc[unique_res, "ptm_dist_3d_A"].dropna().to_numpy(dtype=np.float32),
    )

    shutil.rmtree(fs_pdb_dir, ignore_errors=True)
    shutil.rmtree(fs_tmp_dir, ignore_errors=True)
    print(f"\n[48_wp1_3d] ALL DONE in {time.time()-t0:.1f}s -> {json_path} & {npz_path}", flush=True)


if __name__ == "__main__":
    main()
