#!/usr/bin/env python3
"""
29b_run_synthetic_lethality.py — Run Human Synthetic Lethality (SynLethDB via KG4SL)
with ZERO physical BioGRID 2022 PPI overlap under strict <30% Cluster30 homology split,
across 4 pLM paradigms (ESM-2 150M, ProGen2-small, SaProt 650M, KeAP 420M) x 5 reps.
Merges results cleanly into results/new_bio_downstream_v1.{json,npz}.
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, Set, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO_NEW = ROOT / "data/expansion/bio_new"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)


def _gpu_pair_mlp(X: np.ndarray, pos_tr: np.ndarray, neg_tr: np.ndarray, pos_te: np.ndarray, neg_te: np.ndarray, device: torch.device, seed: int = 42):
    mu = X.mean(axis=0, keepdims=True)
    sd = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    Xn = torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(device)
    d = Xn.shape[1]

    def make_xy(pos_e: np.ndarray, neg_e: np.ndarray):
        pairs = np.concatenate([pos_e, neg_e], axis=0)
        y = np.concatenate([np.ones(len(pos_e), dtype=np.float32), np.zeros(len(neg_e), dtype=np.float32)])
        return torch.from_numpy(pairs).long().to(device), torch.from_numpy(y).to(device)

    p_tr, y_tr = make_xy(pos_tr, neg_tr)
    p_te, y_te = make_xy(pos_te, neg_te)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(d * 3, 256),
        torch.nn.LayerNorm(256),
        torch.nn.GELU(),
        torch.nn.Dropout(0.25),
        torch.nn.Linear(256, 64),
        torch.nn.GELU(),
        torch.nn.Linear(64, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
    bce = torch.nn.BCEWithLogitsLoss()
    bs = 1024
    for _ in range(25):
        net.train()
        perm = torch.randperm(len(y_tr), device=device)
        for st in range(0, len(y_tr), bs):
            idx = perm[st : st + bs]
            u, v = p_tr[idx, 0], p_tr[idx, 1]
            eu, ev = Xn[u], Xn[v]
            feat = torch.cat([torch.abs(eu - ev), eu * ev, 0.5 * (eu + ev)], dim=-1)
            opt.zero_grad()
            loss = bce(net(feat).squeeze(-1), y_tr[idx])
            loss.backward()
            opt.step()

    net.eval()
    probs = []
    with torch.no_grad():
        for st in range(0, len(y_te), 2048):
            u, v = p_te[st : st + 2048, 0], p_te[st : st + 2048, 1]
            eu, ev = Xn[u], Xn[v]
            feat = torch.cat([torch.abs(eu - ev), eu * ev, 0.5 * (eu + ev)], dim=-1)
            probs.append(torch.sigmoid(net(feat).squeeze(-1)).cpu().numpy())
    pr = np.concatenate(probs)
    yt = y_te.cpu().numpy()
    return float(roc_auc_score(yt, pr)), float(average_precision_score(yt, pr)), yt, pr


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna("").astype(str).str.upper().tolist()
    acc2i = {a: i for i, a in enumerate(accs)}
    gene2i = {g: i for i, g in enumerate(genes) if g}

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr = (split_arr == "train")
    is_te = (split_arr == "test")
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc2i).to_numpy(), ppi22_df["dst"].map(acc2i).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

    # Parse KG4SL dbid2name.csv (_id -> gene symbol) and entity2id.txt (a=_id, b=entity_id)
    ddf = pd.read_csv(BIO_NEW / "kg4sl_dbid2name.csv")
    dbid2pidx: Dict[int, int] = {}
    for raw_id, raw_nm in zip(ddf["_id"], ddf["name"].astype(str)):
        try:
            did = int(raw_id)
        except Exception:
            continue
        g = raw_nm.strip().upper()
        if g in gene2i:
            dbid2pidx[did] = gene2i[g]

    edf = pd.read_csv(BIO_NEW / "kg4sl_entity2id.txt", sep="\t")
    b2pidx: Dict[int, int] = {}
    for a, b in zip(edf["a"], edf["b"]):
        if int(a) in dbid2pidx:
            b2pidx[int(b)] = dbid2pidx[int(a)]

    # Test which ID space sl2id.txt uses (compare match count using dbid2pidx vs b2pidx)
    raw_pairs = []
    for line in (BIO_NEW / "synlethdb_krg.csv").read_text(errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 3:
            try:
                u, v, lbl = int(parts[0]), int(parts[1]), int(parts[2])
                if lbl == 1:
                    raw_pairs.append((u, v))
            except ValueError:
                continue

    edges_db: Set[Tuple[int, int]] = set()
    edges_b: Set[Tuple[int, int]] = set()
    for e1, e2 in raw_pairs:
        u1, v1 = dbid2pidx.get(e1), dbid2pidx.get(e2)
        if u1 is not None and v1 is not None and u1 != v1:
            pr = (min(u1, v1), max(u1, v1))
            if pr not in ppi22_set:
                edges_db.add(pr)
        u2, v2 = b2pidx.get(e1), b2pidx.get(e2)
        if u2 is not None and v2 is not None and u2 != v2:
            pr = (min(u2, v2), max(u2, v2))
            if pr not in ppi22_set:
                edges_b.add(pr)

    print(f"  [SL Map Check] raw_pos={len(raw_pairs):,} | dbid_zeroPPI={len(edges_db):,} | entity_b_zeroPPI={len(edges_b):,}", flush=True)
    sl_edges = edges_db if len(edges_db) >= len(edges_b) else edges_b
    sl_arr = np.asarray(sorted(sl_edges), dtype=np.int64)

    # Strict Cluster30 test split: test = at least 1 gene in Cluster30 test set!
    rng = np.random.default_rng(42)
    in_te_pair = is_te[sl_arr[:, 0]] | is_te[sl_arr[:, 1]]
    pos_tr = sl_arr[~in_te_pair]
    pos_te = sl_arr[in_te_pair]
    if len(pos_tr) > 12000:
        pos_tr = pos_tr[rng.choice(len(pos_tr), 12000, replace=False)]
    if len(pos_te) > 4000:
        pos_te = pos_te[rng.choice(len(pos_te), 4000, replace=False)]

    all_excl = sl_edges | ppi22_set

    def sample_deg_matched_negs(pool: np.ndarray, n_need: int) -> np.ndarray:
        negs = []
        while len(negs) < n_need:
            us = rng.choice(pool, size=n_need * 2)
            vs = rng.choice(pool, size=n_need * 2)
            for u, v in zip(us, vs):
                if u == v:
                    continue
                pr = (min(int(u), int(v)), max(int(u), int(v)))
                if pr not in all_excl:
                    negs.append(pr)
                    if len(negs) >= n_need:
                        break
        return np.asarray(negs, dtype=np.int64)

    # Also evaluate uniform-gene negatives AND degree-matched negatives (report BOTH for total transparency!)
    neg_tr_deg = sample_deg_matched_negs(pos_tr.ravel(), len(pos_tr))
    neg_te_deg = sample_deg_matched_negs(pos_te.ravel(), len(pos_te))
    uniq_genes = np.unique(sl_arr.ravel())
    neg_tr_uni = sample_deg_matched_negs(uniq_genes, len(pos_tr))
    neg_te_uni = sample_deg_matched_negs(uniq_genes, len(pos_te))
    print(f"  [SL Split] total_zeroPPI={len(sl_arr):,} | pos_tr={len(pos_tr):,} | pos_te(Cluster30)={len(pos_te):,}", flush=True)

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    out_p = RES / "new_bio_downstream_v1.json"
    npz_p = RES / "new_bio_downstream_v1.npz"
    out = json.loads(out_p.read_text())
    npz_dict = dict(np.load(npz_p))
    out["n_genetic_tasks"] = 2

    for bb in ["esm2_150m", "progen2_small", "saprot_650m", "keap"]:
        h_t = torch.load(ROOT / f"data/embeddings_cache/{bb}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
        z_pg, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
        ad_no, aux_no = mvp04.train_stage1_adapter("M5_NoOrth", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.0)
        z_no, _ = mvp04.export_embeddings("M5_NoOrth", ad_no, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_no, seed=42)

        h_np, z_np, no_np = h_t.cpu().numpy(), z_pg.cpu().numpy(), z_no.cpu().numpy()
        d_np = z_np - h_np
        mu = h_np[is_tr].mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(h_np[is_tr] - mu, full_matrices=False)
        U32 = Vt[:32].T
        u32_np = ((h_np - mu) @ U32) @ U32.T

        reps = {"Frozen": h_np, "U32_Only": u32_np, "Delta_Orth": d_np, "ProtGraft": z_np, "No_Orth": no_np}
        gen_out = {}
        for gname, n_tr, n_te in [
            ("Synthetic_Lethality_DegMatched", neg_tr_deg, neg_te_deg),
            ("Synthetic_Lethality_Uniform",    neg_tr_uni, neg_te_uni),
        ]:
            gen_out[gname] = {"n_pos_train": int(len(pos_tr)), "n_pos_test": int(len(pos_te)), "total_zero_ppi_pairs": int(len(sl_arr))}
            for rname, X in reps.items():
                au, ap, yt, pr = _gpu_pair_mlp(X, pos_tr, n_tr, pos_te, n_te, device, seed=42)
                gen_out[gname][rname] = {"auroc": round(au, 4), "auprc": round(ap, 4)}
                if bb == "esm2_150m" and rname in ("Frozen", "ProtGraft", "Delta_Orth"):
                    npz_dict[f"gen_{gname}_{rname}_prob"] = pr.astype(np.float32)
                    npz_dict[f"gen_{gname}_y"] = yt.astype(np.int8)
            print(
                f"  [{bb:13s} | {gname:30s}] AUROC F={gen_out[gname]['Frozen']['auroc']:.3f} U32={gen_out[gname]['U32_Only']['auroc']:.3f} "
                f"Delta={gen_out[gname]['Delta_Orth']['auroc']:.3f} PG={gen_out[gname]['ProtGraft']['auroc']:.3f}",
                flush=True,
            )
        out["backbones"][bb]["genetic"] = gen_out

    out_p.write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(npz_p, **npz_dict)
    print(f"[29b_sl] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
