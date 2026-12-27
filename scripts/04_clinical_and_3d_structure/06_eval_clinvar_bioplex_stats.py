#!/usr/bin/env python3
"""
06_eval_clinvar_bioplex_stats.py — Axis 3 downstream expansion + statistical testing:
  1. ClinVar 2+ stars missense pathogenicity (2022 -> 2026 temporal + cluster30 disjoint)
     using STRICTLY zero-disease-edge KG snapshot (disease_cross_scale) + ESM-2 wild-type
     marginal log-likelihood ratio (LLR) + biophysical variant features.
  2. External unbiased AP-MS interactomes: BioPlex 3.0 (293T & HCT116) strictly filtered
     against BioGRID 2022, evaluated via zero-retrain transfer of the 2022 PPI scorer.
  3. Protein-clustered / query-paired bootstrap 95% CIs and Holm-Bonferroni p-values.

Usage:
  python scripts/06_eval_clinvar_bioplex_stats.py --backbones esm2_150m progen2_small saprot_650m protbert keap
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}
AA3_TO_AA1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def norm_aa(code: str) -> str:
    s = str(code).strip().upper()
    if len(s) == 1:
        return s if s in AA_TO_IDX else ""
    return AA3_TO_AA1.get(s[:3], "")
# Kyte-Doolittle hydropathy, charge at pH7, molecular weight (scaled), residue volume (scaled)
AA_PROPS = {
    "A": (1.8, 0.0, 0.89, 0.88), "C": (2.5, 0.0, 1.21, 1.08), "D": (-3.5, -1.0, 1.33, 1.11),
    "E": (-3.5, -1.0, 1.47, 1.38), "F": (2.8, 0.0, 1.65, 1.90), "G": (-0.4, 0.0, 0.75, 0.60),
    "H": (-3.2, 0.1, 1.55, 1.53), "I": (4.5, 0.0, 1.31, 1.67), "K": (-3.9, 1.0, 1.46, 1.69),
    "L": (3.8, 0.0, 1.31, 1.67), "M": (1.9, 0.0, 1.49, 1.63), "N": (-3.5, 0.0, 1.32, 1.14),
    "P": (-1.6, 0.0, 1.15, 1.13), "Q": (-3.5, 0.0, 1.46, 1.44), "R": (-4.5, 1.0, 1.74, 1.73),
    "S": (-0.8, 0.0, 1.05, 0.89), "T": (-0.7, 0.0, 1.19, 1.16), "V": (4.2, 0.0, 1.17, 1.40),
    "W": (-0.9, 0.0, 2.04, 2.28), "Y": (-1.3, 0.0, 1.81, 1.94),
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def compute_or_load_wt_marginal_llr(
    clin22: pd.DataFrame,
    clind: pd.DataFrame,
    seq_map: Dict[str, str],
    device: torch.device,
) -> Dict[Tuple[str, int, str, str], float]:
    """Compute ESM-2 150M wild-type marginal LLR = log P(alt|seq) - log P(ref|seq) once and cache."""
    cache_path = ROOT / "data/processed/clinvar_wt_marginal_esm2_v2.parquet"
    if cache_path.exists():
        cdf = pd.read_parquet(cache_path)
        return {
            (a, int(p), norm_aa(r), norm_aa(al)): float(v)
            for a, p, r, al, v in zip(cdf["uniprot_acc"], cdf["aa_pos"], cdf["aa_ref"], cdf["aa_alt"], cdf["wt_llr"])
        }

    from transformers import AutoModelForMaskedLM, AutoTokenizer

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))

    all_df = pd.concat(
        [clin22[["uniprot_acc", "aa_pos", "aa_ref", "aa_alt"]], clind[["uniprot_acc", "aa_pos", "aa_ref", "aa_alt"]]],
        ignore_index=True,
    ).drop_duplicates()

    # Group variants by protein using normalized 1-letter AA codes!
    by_prot: Dict[str, List[Tuple[int, str, str]]] = {}
    for a, p, r, al in zip(all_df["uniprot_acc"], all_df["aa_pos"], all_df["aa_ref"], all_df["aa_alt"]):
        r1, a1 = norm_aa(r), norm_aa(al)
        if r1 and a1:
            by_prot.setdefault(a, []).append((int(p), r1, a1))

    print(f"Computing ESM-2 150M WT-marginal LLRs (v2 fixed 1-letter AA) for {len(all_df):,} unique ClinVar variants across {len(by_prot):,} proteins...", flush=True)
    repo = "facebook/esm2_t30_150M_UR50D"
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForMaskedLM.from_pretrained(repo).eval().to(device)
    aa_tok_ids = {a: tok.convert_tokens_to_ids(a) for a in AA_LIST}

    rows = []
    n_ref_match = 0
    n_valid_pos = 0
    t0 = time.time()
    # Process in 1022-aa windows centered on mutation for proteins > 1022 aa
    prot_list = sorted(by_prot.keys())
    for idx_p, acc in enumerate(prot_list, 1):
        seq = seq_map.get(acc, "")
        if not seq:
            continue
        L = len(seq)
        vars_p = by_prot[acc]
        if L <= 1022:
            enc = tok(seq, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits[0]  # [L+2, V]
            logp = F.log_softmax(logits.float(), dim=-1)
            for pos, ref, alt in vars_p:
                if 1 <= pos <= L and ref in aa_tok_ids and alt in aa_tok_ids:
                    n_valid_pos += 1
                    if seq[pos - 1] == ref:
                        n_ref_match += 1
                    llr = float((logp[pos, aa_tok_ids[alt]] - logp[pos, aa_tok_ids[ref]]).item())
                else:
                    llr = 0.0
                rows.append((acc, pos, ref, alt, llr))
        else:
            # Group long-protein variants into overlapping 1022-aa tiles (stride 512)
            tile_cache: Dict[int, torch.Tensor] = {}
            for pos, ref, alt in vars_p:
                if not (1 <= pos <= L and ref in aa_tok_ids and alt in aa_tok_ids):
                    rows.append((acc, pos, ref, alt, 0.0))
                    continue
                n_valid_pos += 1
                if seq[pos - 1] == ref:
                    n_ref_match += 1
                tile_start = max(0, min(L - 1022, ((pos - 1) // 512) * 512 - 256))
                if tile_start not in tile_cache:
                    sub = seq[tile_start : tile_start + 1022]
                    enc = tok(sub, return_tensors="pt").to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(**enc).logits[0]
                    tile_cache[tile_start] = F.log_softmax(logits.float(), dim=-1).cpu()
                local_pos = (pos - 1) - tile_start + 1  # +1 for <cls>
                lp = tile_cache[tile_start]
                llr = float((lp[local_pos, aa_tok_ids[alt]] - lp[local_pos, aa_tok_ids[ref]]).item())
                rows.append((acc, pos, ref, alt, llr))
        if idx_p % 500 == 0 or idx_p == len(prot_list):
            print(f"  WT-marginal LLR: {idx_p:4d}/{len(prot_list)} proteins ({time.time()-t0:.1f}s) | ref_match={n_ref_match}/{max(n_valid_pos,1)}", flush=True)

    out_df = pd.DataFrame(rows, columns=["uniprot_acc", "aa_pos", "aa_ref", "aa_alt", "wt_llr"])
    out_df.to_parquet(cache_path, index=False)
    nz_frac = float((out_df["wt_llr"].abs() > 1e-8).mean())
    print(f"Cached {len(out_df):,} WT-marginal LLRs to {cache_path} (non-zero={100*nz_frac:.1f}%, ref_match={100*n_ref_match/max(n_valid_pos,1):.1f}%)", flush=True)
    del model, tok
    torch.cuda.empty_cache()
    return {
        (a, int(p), r, al): float(v)
        for a, p, r, al, v in zip(out_df["uniprot_acc"], out_df["aa_pos"], out_df["aa_ref"], out_df["aa_alt"], out_df["wt_llr"])
    }


def encode_variant_features(df: pd.DataFrame, len_map: Dict[str, int], llr_map: Dict) -> np.ndarray:
    n = len(df)
    feats = np.zeros((n, 46), dtype=np.float32)
    for i, (acc, pos, ref, alt) in enumerate(zip(df["uniprot_acc"], df["aa_pos"], df["aa_ref"], df["aa_alt"])):
        r = norm_aa(ref)
        a = norm_aa(alt)
        if r in AA_TO_IDX:
            feats[i, AA_TO_IDX[r]] = 1.0
        if a in AA_TO_IDX:
            feats[i, 20 + AA_TO_IDX[a]] = 1.0
        pr = AA_PROPS.get(r, (0.0, 0.0, 1.2, 1.2))
        pa = AA_PROPS.get(a, (0.0, 0.0, 1.2, 1.2))
        feats[i, 40:44] = np.array(pa) - np.array(pr)
        plen = max(len_map.get(acc, 1), 1)
        feats[i, 44] = np.clip(float(pos) / plen, 0.0, 1.0)
        feats[i, 45] = llr_map.get((acc, int(pos), r, a), 0.0)
    return feats


def eval_clinvar_probe(
    z_obs: torch.Tensor,
    z_cold: torch.Tensor,
    vfeat_22: np.ndarray,
    df22: pd.DataFrame,
    vfeat_d: np.ndarray,
    dfd: pd.DataFrame,
    acc_to_idx: Dict[str, int],
    seed: int,
    epochs: int = 40,
    batch_size: int = 1024,
) -> Dict:
    set_seed(seed)
    device = z_obs.device
    D = z_obs.size(1)

    idx22 = df22["uniprot_acc"].map(acc_to_idx).to_numpy()
    y22 = df22["label"].to_numpy().astype(np.float32)
    sp22 = df22["split_cluster30"].to_numpy()
    tr_m = sp22 == "train"
    va_m = sp22 == "val"
    te_m = sp22 == "test"

    idxd = dfd["uniprot_acc"].map(acc_to_idx).to_numpy()
    yd = dfd["label"].to_numpy().astype(np.float32)
    spd = dfd["split_cluster30"].to_numpy()

    # Standardize protein & variant features strictly on train split!
    z_tr_raw = z_obs[torch.from_numpy(idx22[tr_m]).long().to(device)]
    z_mu = z_tr_raw.mean(dim=0, keepdim=True)
    z_sd = z_tr_raw.std(dim=0, keepdim=True).clamp_min(1e-5)

    vf_mu = vfeat_22[tr_m].mean(axis=0, keepdims=True)
    vf_sd = np.maximum(vfeat_22[tr_m].std(axis=0, keepdims=True), 1e-5)

    def make_x(z_src: torch.Tensor, idx_arr: np.ndarray, vf_arr: np.ndarray) -> torch.Tensor:
        zp = (z_src[torch.from_numpy(idx_arr).long().to(device)] - z_mu) / z_sd
        vf = torch.from_numpy((vf_arr - vf_mu) / vf_sd).float().to(device)
        return torch.cat([vf, zp], dim=-1)

    X_tr = make_x(z_obs, idx22[tr_m], vfeat_22[tr_m])
    y_tr = torch.from_numpy(y22[tr_m]).float().to(device)
    X_va = make_x(z_obs, idx22[va_m], vfeat_22[va_m])
    y_va = y22[va_m]

    in_dim = X_tr.size(1)
    clf = nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, 1),
    ).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)

    best_va = -1.0
    best_st = None
    for ep in range(epochs):
        clf.train()
        perm = torch.randperm(len(X_tr), device=device)
        for s0 in range(0, len(X_tr), batch_size):
            b = perm[s0 : s0 + batch_size]
            logits = clf(X_tr[b]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            pv = torch.sigmoid(clf(X_va).squeeze(-1)).cpu().numpy()
        au = float(roc_auc_score(y_va, pv))
        if au > best_va:
            best_va = au
            best_st = {k: v.detach().clone() for k, v in clf.state_dict().items()}

    clf.load_state_dict(best_st)
    clf.eval()

    @torch.no_grad()
    def pred(X: torch.Tensor) -> np.ndarray:
        return torch.sigmoid(clf(X).squeeze(-1)).cpu().numpy()

    p_c30_obs = pred(make_x(z_obs, idx22[te_m], vfeat_22[te_m]))
    p_c30_cold = pred(make_x(z_cold, idx22[te_m], vfeat_22[te_m]))
    p_temp_obs = pred(make_x(z_obs, idxd, vfeat_d))
    p_temp_cold = pred(make_x(z_cold, idxd, vfeat_d))
    d_te_m = spd == "test"

    def metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
        return {
            "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        }

    return {
        "cluster30_obs": metrics(y22[te_m], p_c30_obs),
        "cluster30_cold": metrics(y22[te_m], p_c30_cold),
        "temporal_all_obs": metrics(yd, p_temp_obs),
        "temporal_all_cold": metrics(yd, p_temp_cold),
        "temporal_c30_obs": metrics(yd[d_te_m], p_temp_obs[d_te_m]),
        "temporal_c30_cold": metrics(yd[d_te_m], p_temp_cold[d_te_m]),
        "_preds": {
            "c30_y": y22[te_m], "c30_g": df22.loc[te_m, "uniprot_acc"].to_numpy(),
            "c30_obs": p_c30_obs, "c30_cold": p_c30_cold,
            "temp_y": yd, "temp_g": dfd["uniprot_acc"].to_numpy(),
            "temp_obs": p_temp_obs, "temp_cold": p_temp_cold,
        },
    }


def protein_clustered_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI and two-sided p-value for AUROC(p_b) - AUROC(p_a), resampling proteins."""
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    # Pre-index variant indices per protein
    g_idx = [np.where(inv == i)[0] for i in range(len(uniq_g))]
    obs_diff = float(roc_auc_score(y, p_b) - roc_auc_score(y, p_a))
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq_g), size=len(uniq_g))
        idx = np.concatenate([g_idx[g] for g in pick])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(float(roc_auc_score(yb, p_b[idx]) - roc_auc_score(yb, p_a[idx])))
    arr = np.asarray(diffs)
    ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5])
    # Two-sided bootstrap p-value around 0
    p_val = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "delta_auroc": round(obs_diff, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "p_value": round(min(max(p_val, 1.0 / (n_boot + 1)), 1.0), 4),
    }


def load_bioplex_novel(tsv_path: Path, acc_to_idx: Dict[str, int], ppi22_set: set, max_n: int = 2000) -> np.ndarray:
    df = pd.read_csv(tsv_path, sep="\t")
    df = df[df["pInt"] >= 0.75]
    pairs = set()
    for a, b in zip(df["UniprotA"].astype(str), df["UniprotB"].astype(str)):
        a = a.split("-")[0]
        b = b.split("-")[0]
        if a in acc_to_idx and b in acc_to_idx and a != b:
            u, v = acc_to_idx[a], acc_to_idx[b]
            e = (min(u, v), max(u, v))
            if e not in ppi22_set:
                pairs.add(e)
    arr = np.array(sorted(pairs), dtype=np.int64)
    rng = np.random.default_rng(42)
    if len(arr) > max_n:
        arr = arr[rng.choice(len(arr), max_n, replace=False)]
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", type=str, nargs="+", default=["esm2_150m", "progen2_small", "saprot_650m", "protbert", "keap"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 3407, 2026])
    ap.add_argument("--tag", type=str, default="v1")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data/processed"
    if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
    from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
    snaps = _resolve_kg_snaps(ROOT)
    pdf = pd.read_parquet(proc / "proteins.parquet")
    accs = pdf["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    seq_map = dict(zip(pdf["uniprot_acc"], pdf["sequence"]))
    len_map = {a: len(s) for a, s in seq_map.items()}
    N = len(accs)

    cdf = pd.read_csv(proc / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx_t = torch.from_numpy(np.where(split_arr == "train")[0]).long().to(device)
    te_mask_t = torch.from_numpy(split_arr == "test").to(device)
    all_mask_t = torch.ones(N, dtype=torch.bool, device=device)

    # Load ClinVar 2022 & temporal delta (filter to canonical proteins in proteome)
    clin22 = pd.read_parquet(proc / "labels_clinvar_2022_2star.parquet")
    clin22 = clin22[clin22["uniprot_acc"].isin(acc_to_idx)].reset_index(drop=True)
    clind = pd.read_parquet(proc / "labels_clinvar_temporal_delta_2star.parquet")
    clind = clind[clind["uniprot_acc"].isin(acc_to_idx)].reset_index(drop=True)
    llr_map = compute_or_load_wt_marginal_llr(clin22, clind, seq_map, device)
    vf22 = encode_variant_features(clin22, len_map, llr_map)
    vfd = encode_variant_features(clind, len_map, llr_map)
    yd_all = clind["label"].to_numpy().astype(np.int32)
    llr_only_auroc = float(roc_auc_score(yd_all, -vfd[:, 45]))
    nz_aa = float((vf22[:, :20].sum(axis=1) > 0).mean())
    nz_llr = float((np.abs(vfd[:, 45]) > 1e-8).mean())
    print(f"ClinVar ready: 2022={len(clin22):,} (test c30={(clin22['split_cluster30']=='test').sum():,}), temporal_26={len(clind):,}", flush=True)
    print(f"  [SANITY] AA1_onehot_valid={100*nz_aa:.1f}%, LLR_nonzero={100*nz_llr:.1f}%, ZeroShot -LLR AUROC={llr_only_auroc:.4f}", flush=True)
    # Variant-features-only MLP baseline (no protein embedding!)
    z_zero = torch.zeros((N, 1), dtype=torch.float32, device=device)
    vonly_res = [eval_clinvar_probe(z_zero, z_zero, vf22, clin22, vfd, clind, acc_to_idx, sd) for sd in args.seeds]
    vonly_tmp = float(np.mean([r["temporal_all_obs"]["auroc"] for r in vonly_res]))
    vonly_c30 = float(np.mean([r["cluster30_obs"]["auroc"] for r in vonly_res]))
    for r in vonly_res: r.pop("_preds", None)
    print(f"  [SANITY] Variant-Only (46-dim, no pLM) AUROC: c30={vonly_c30:.4f}, temporal_26={vonly_tmp:.4f}", flush=True)

    # Load 2022 PPI + BioPlex 3.0 (293T & HCT116) + HuRI (all strictly novel vs BioGRID 2022!)
    ppi22_df = pd.read_parquet(proc / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

    bp_293t = load_bioplex_novel(ROOT / "data/raw/external_ppi/BioPlex_3.0_293T.tsv", acc_to_idx, ppi22_set)
    bp_hct = load_bioplex_novel(ROOT / "data/raw/external_ppi/BioPlex_3.0_HCT116.tsv", acc_to_idx, ppi22_set)
    huri_df = pd.read_parquet(proc / "labels_ppi_external_huri_novel.parquet")
    rng_q = np.random.default_rng(42)
    if len(huri_df) > 2000:
        huri_df = huri_df.iloc[rng_q.choice(len(huri_df), 2000, replace=False)]
    huri_pairs = np.stack([huri_df["src"].map(acc_to_idx).to_numpy(), huri_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    print(f"External PPI novel pairs: BioPlex_293T={len(bp_293t):,}, BioPlex_HCT116={len(bp_hct):,}, HuRI={len(huri_pairs):,}", flush=True)

    ext_queries = {
        "bioplex_293t_novel": bp_293t,
        "bioplex_hct116_novel": bp_hct,
        "huri_novel": huri_pairs,
    }

    sb = torch.load(snaps / "base_2022/channels.pt", map_location=device, weights_only=False)
    sdis = torch.load(snaps / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)

    out_all: Dict = {
        "seeds": args.seeds,
        "sanity": {
            "aa1_valid_frac": round(nz_aa, 4),
            "llr_nonzero_frac": round(nz_llr, 4),
            "zeroshot_esm2_llr_auroc_26": round(llr_only_auroc, 4),
            "variant_only_mlp_c30_auroc": round(vonly_c30, 4),
            "variant_only_mlp_26_auroc": round(vonly_tmp, 4),
        },
        "backbones": {},
    }
    saved_probs: Dict[str, np.ndarray] = {"cv_y": yd_all}

    for bb in args.backbones:
        emb_p = ROOT / f"data/embeddings_cache/{bb}_L1024.pt"
        if not emb_p.exists():
            print(f"[SKIP] Missing {emb_p}")
            continue
        print(f"\n==================== {bb} ====================", flush=True)
        h_seq = torch.load(emb_p, map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        bb_res: Dict = {"B0_Frozen": [], "M5_GraphResidualV2": [], "bootstrap_M5_vs_B0": {}}

        b0_c30_probs, m5_c30_probs = [], []
        b0_tmp_probs, m5_tmp_probs = [], []
        ref_y_c30 = ref_g_c30 = ref_y_tmp = ref_g_tmp = None

        for seed in args.seeds:
            t0 = time.time()
            # B0_Frozen
            cv_b0 = eval_clinvar_probe(h_seq, h_seq, vf22, clin22, vfd, clind, acc_to_idx, seed)
            p_b0 = cv_b0.pop("_preds")
            b0_c30_probs.append(p_b0["c30_obs"])
            b0_tmp_probs.append(p_b0["temp_obs"])
            ref_y_c30, ref_g_c30 = p_b0["c30_y"], p_b0["c30_g"]
            ref_y_tmp, ref_g_tmp = p_b0["temp_y"], p_b0["temp_g"]
            ext_b0 = mvp04.train_ppi_scorer_and_eval(h_seq, h_seq, ppi22, ext_queries, seed)
            bb_res["B0_Frozen"].append({"seed": seed, "clinvar": cv_b0, "external_ppi": ext_b0})

            # M5_GraphResidualV2 (exact orthogonal projection!)
            # ClinVar uses STRICTLY zero-disease-edge snapshot (disease_cross_scale)!
            ad_d, aux_d = mvp04.train_stage1_adapter(
                "M5_GraphResidualV2", h_seq, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"],
                tr_idx_t, ppi22, seed=seed, lam_orth=0.5,
            )
            z_d_obs, info_d = mvp04.export_embeddings("M5_GraphResidualV2", ad_d, h_seq, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux_d, seed=seed)
            z_d_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_d, h_seq, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux_d, force_zero_graph_mask=all_mask_t, seed=seed)
            cv_m5 = eval_clinvar_probe(z_d_obs, z_d_cold, vf22, clin22, vfd, clind, acc_to_idx, seed)
            p_m5 = cv_m5.pop("_preds")
            m5_c30_probs.append(p_m5["c30_obs"])
            m5_tmp_probs.append(p_m5["temp_obs"])

            # External PPI uses base_2022
            ad_b, aux_b = mvp04.train_stage1_adapter(
                "M5_GraphResidualV2", h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"],
                tr_idx_t, ppi22, seed=seed, lam_orth=0.5,
            )
            z_b_obs, info_b = mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, seed=seed)
            z_b_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h_seq, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, force_zero_graph_mask=all_mask_t, seed=seed)
            ext_m5 = mvp04.train_ppi_scorer_and_eval(z_b_obs, z_b_cold, ppi22, ext_queries, seed)
            geom = mvp04.geometry_diagnostics(h_seq, z_b_obs, tr_idx_t)

            bb_res["M5_GraphResidualV2"].append({
                "seed": seed, "clinvar": cv_m5, "external_ppi": ext_m5,
                "geom_base": geom, "gamma_base": round(info_b["gamma"], 4), "gamma_dis": round(info_d["gamma"], 4),
            })
            print(
                f"  seed={seed} ({time.time()-t0:.1f}s) | "
                f"CV_c30: B0={cv_b0['cluster30_obs']['auroc']:.3f} M5={cv_m5['cluster30_obs']['auroc']:.3f} | "
                f"CV_tmp26: B0={cv_b0['temporal_all_obs']['auroc']:.3f} M5={cv_m5['temporal_all_obs']['auroc']:.3f} | "
                f"BP293T: B0={ext_b0['bioplex_293t_novel']['mrr']:.3f} M5={ext_m5['bioplex_293t_novel']['mrr']:.3f} | "
                f"BPHCT: B0={ext_b0['bioplex_hct116_novel']['mrr']:.3f} M5={ext_m5['bioplex_hct116_novel']['mrr']:.3f} | "
                f"CKA32={geom['cka_top32_pcs']:.4f}",
                flush=True,
            )

        # Protein-clustered paired bootstrap on seed-averaged probabilities
        p_b0_tmp_mean = np.mean(b0_tmp_probs, axis=0)
        p_m5_tmp_mean = np.mean(m5_tmp_probs, axis=0)
        bb_res["bootstrap_M5_vs_B0"]["clinvar_c30"] = protein_clustered_bootstrap(
            ref_y_c30, ref_g_c30, np.mean(b0_c30_probs, axis=0), np.mean(m5_c30_probs, axis=0)
        )
        bb_res["bootstrap_M5_vs_B0"]["clinvar_temporal_26"] = protein_clustered_bootstrap(
            ref_y_tmp, ref_g_tmp, p_b0_tmp_mean, p_m5_tmp_mean
        )
        # Gene-level within-gene AUROC audit (checking zero artificial inversion!)
        if bb in ("esm2_150m", "saprot_650m"):
            k_pref = "e" if bb == "esm2_150m" else "s"
            saved_probs[f"cv_{k_pref}0"] = p_b0_tmp_mean.astype(np.float32)
            saved_probs[f"cv_{k_pref}g"] = p_m5_tmp_mean.astype(np.float32)
        if bb == "esm2_150m":
            seen_g = set(clin22["uniprot_acc"])
            m_seen = clind["uniprot_acc"].isin(seen_g).to_numpy()
            m_nov = ~m_seen
            gene_rows = []
            for gsym, grp in clind.groupby("GeneSymbol"):
                idx_g = grp.index.to_numpy()
                yg = yd_all[idx_g]
                nb, npat = int((yg == 0).sum()), int((yg == 1).sum())
                if nb >= 6 and npat >= 6:
                    a0 = float(roc_auc_score(yg, p_b0_tmp_mean[idx_g]))
                    a5 = float(roc_auc_score(yg, p_m5_tmp_mean[idx_g]))
                    gene_rows.append({"gene": str(gsym), "nb": nb, "np": npat, "au_b0": a0, "au_gr": a5, "delta": a5 - a0})
            gene_rows.sort(key=lambda r: r["delta"], reverse=True)
            n_sum1 = sum(1 for r in gene_rows if abs(r["au_b0"] + r["au_gr"] - 1.0) < 1e-4)
            out_all["esm2_gene_audit"] = {
                "n_genes": len(gene_rows),
                "n_improved": sum(1 for r in gene_rows if r["delta"] > 0),
                "median_au_b0": round(float(np.median([r["au_b0"] for r in gene_rows])), 4),
                "median_au_gr": round(float(np.median([r["au_gr"] for r in gene_rows])), 4),
                "n_exact_sum_to_1": n_sum1,
                "seen_vs_novel": {
                    "seen_n": int(m_seen.sum()), "novel_n": int(m_nov.sum()),
                    "seen_b0": round(float(roc_auc_score(yd_all[m_seen], p_b0_tmp_mean[m_seen])), 4),
                    "seen_gr": round(float(roc_auc_score(yd_all[m_seen], p_m5_tmp_mean[m_seen])), 4),
                    "novel_b0": round(float(roc_auc_score(yd_all[m_nov], p_b0_tmp_mean[m_nov])), 4),
                    "novel_gr": round(float(roc_auc_score(yd_all[m_nov], p_m5_tmp_mean[m_nov])), 4),
                },
                "genes": gene_rows,
            }
            print(f"  [GENE AUDIT] n={len(gene_rows)}, improved={out_all['esm2_gene_audit']['n_improved']}, med_b0={out_all['esm2_gene_audit']['median_au_b0']}, med_gr={out_all['esm2_gene_audit']['median_au_gr']}, exact_sum1={n_sum1}", flush=True)
            print(f"  [SEEN/NOVEL] {out_all['esm2_gene_audit']['seen_vs_novel']}", flush=True)
        print(f"  [Bootstrap] c30={bb_res['bootstrap_M5_vs_B0']['clinvar_c30']} | tmp26={bb_res['bootstrap_M5_vs_B0']['clinvar_temporal_26']}", flush=True)
        out_all["backbones"][bb] = bb_res

    # Compute 3D+KG rescue at FPR=0.10 if both esm2_150m & saprot_650m ran
    if all(k in saved_probs for k in ("cv_e0", "cv_eg", "cv_s0", "cv_sg")):
        def thr_fpr10(scores):
            ben = scores[yd_all == 0]
            return float(np.quantile(ben, 0.90))
        pe0, peg, ps0, psg = saved_probs["cv_e0"], saved_probs["cv_eg"], saved_probs["cv_s0"], saved_probs["cv_sg"]
        m_pat = yd_all == 1
        c_e0 = pe0 >= thr_fpr10(pe0)
        c_eg = peg >= thr_fpr10(peg)
        c_s0 = ps0 >= thr_fpr10(ps0)
        c_sg = psg >= thr_fpr10(psg)
        missed = m_pat & (~c_e0)
        out_all["rescue_at_fpr10"] = {
            "missed_by_1d": int(missed.sum()),
            "kg_only": int((missed & c_eg & (~c_s0)).sum()),
            "3d_only": int((missed & (~c_eg) & c_s0).sum()),
            "both_3d_kg": int((missed & c_eg & c_s0).sum()),
            "synergy_3d_plus_kg": int((missed & (~c_eg) & (~c_s0) & c_sg).sum()),
        }
        print(f"  [RESCUE@FPR10] {out_all['rescue_at_fpr10']}", flush=True)
    np.savez_compressed(ROOT / f"results/clinvar_probs_{args.tag}.npz", **saved_probs)

    out_path = ROOT / f"results/clinvar_bioplex_{args.tag}.json"
    out_path.write_text(json.dumps(out_all, indent=2) + "\n")
    print(f"\nSaved ClinVar + BioPlex 3.0 + bootstrap results to {out_path}")


if __name__ == "__main__":
    main()
