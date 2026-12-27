#!/usr/bin/env python3
"""
29_run_new_bio_downstream.py — Module 3: 3 Strong Cellular-Context Human Benchmarks
  1. Liquid-Liquid Phase Separation (LLPS) & Membraneless Organelle (MLO) Condensates
     (PhaSePro / PhaSepDB / UniProt reviewed human MLO atlas + per-condensate breakdown)
  2. In Vivo Protein Half-Life / Turnover Across Primary Human Cell Types
     (Mathieson et al., Nature Communications 2018 — B cells, NK cells, Hepatocytes, Monocytes)
  3. Genetic & Synthetic Lethality Interactions (ZERO physical PPI overlap!)
     (BioGRID Human Synthetic Lethality / Negative Genetic + SynLethDB, strictly excluding
     all BioGRID 2022 physical PPI edges and evaluated under <30% Cluster30 homology split!)

Evaluated across 4 pLM paradigms (ESM-2 150M, ProGen2-small, SaProt 650M, KeAP 420M)
x 5 representations (Frozen, U32-Only, Delta-Orth, ProtGraft, No-Orth) with 30% Cluster30 split.
Outputs:
  results/new_bio_downstream_v1.json
  results/new_bio_downstream_v1.npz
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO_NEW = ROOT / "data/expansion/bio_new"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)


def _gpu_logreg_probs(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, l2: float = 5.0, steps: int = 180) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    Xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(dev)
    Y = torch.from_numpy(Y_tr.astype(np.float32)).to(dev)
    if Y.ndim == 1:
        Y = Y.unsqueeze(1)
    n, d = Xtr.shape
    c = Y.shape[1]
    pos = Y.sum(dim=0).clamp(min=1.0)
    neg = (n - pos).clamp(min=1.0)
    pos_w = (neg / pos).clamp(max=40.0)
    torch.manual_seed(42)
    W = torch.zeros((d, c), device=dev, requires_grad=True)
    b = torch.zeros((1, c), device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    reg = l2 / float(n)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(Xtr @ W + b, Y) + 0.5 * reg * (W * W).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.sigmoid(Xte @ W + b).cpu().numpy()


def _gpu_pair_mlp(X: np.ndarray, pos_tr: np.ndarray, neg_tr: np.ndarray, pos_te: np.ndarray, neg_te: np.ndarray, device: torch.device, seed: int = 42) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Symmetric pair MLP: [|e_u - e_v|, e_u * e_v, (e_u + e_v)/2] for genetic / synthetic lethality."""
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


def parse_llps_labels(N: int, acc2i: Dict[str, int], gene2i: Dict[str, int]) -> Dict[str, np.ndarray]:
    """Build multi-source LLPS & Membraneless Organelle binary label vectors."""
    labels: Dict[str, np.ndarray] = {}
    exp_set: Set[int] = set()

    # 1. PhaSePro
    psp = BIO_NEW / "phasepro_full.tsv"
    if psp.exists():
        try:
            df = pd.read_csv(psp, sep="\t", low_memory=False)
            for col in df.columns:
                if "acc" in col.lower() or "uniprot" in col.lower():
                    for val in df[col].dropna().astype(str):
                        u = val.strip().split("-")[0]
                        if u in acc2i:
                            exp_set.add(acc2i[u])
        except Exception as e:
            print(f"  [warn] PhaSePro parse: {e}", flush=True)

    # 2. PhaSepDB xlsx
    psdb = BIO_NEW / "phasepdb_v2_1.xlsx"
    if psdb.exists():
        try:
            xls = pd.ExcelFile(psdb)
            for sh in xls.sheet_names:
                df = pd.read_excel(psdb, sheet_name=sh)
                for col in df.columns:
                    if "uniprot" in str(col).lower() or "entry" in str(col).lower() or "acc" in str(col).lower():
                        for val in df[col].dropna().astype(str):
                            u = val.strip().split("-")[0]
                            if u in acc2i:
                                exp_set.add(acc2i[u])
        except Exception as e:
            print(f"  [warn] PhaSepDB parse: {e}", flush=True)

    # 3. PhaSePred / GitHub human LLPS lists
    for fn in ("phasepred_saps.txt", "phasepred_pdps.txt", "github_llps.csv"):
        p = BIO_NEW / fn
        if p.exists():
            try:
                txt = p.read_text(errors="ignore")
                for line in txt.splitlines():
                    for tok in line.replace(",", " ").replace("\t", " ").split():
                        u = tok.strip().split("-")[0]
                        if u in acc2i:
                            exp_set.add(acc2i[u])
                        elif u.upper() in gene2i:
                            exp_set.add(gene2i[u.upper()])
            except Exception:
                pass

    if len(exp_set) >= 60:
        y = np.zeros(N, dtype=np.int32)
        y[list(exp_set)] = 1
        labels["LLPS_Experimental"] = y
        print(f"  [LLPS] Experimental LLPS drivers/scaffolds matched: {len(exp_set)} proteins", flush=True)

    # 4. UniProt reviewed human membraneless organelle (MLO) & condensate atlas
    up_mlo = BIO_NEW / "uniprot_human_llps_mlo.tsv"
    if up_mlo.exists():
        df = pd.read_csv(up_mlo, sep="\t")
        y_any = np.zeros(N, dtype=np.int32)
        condensates = {
            "Condensate_StressGranule": "stress granule",
            "Condensate_NuclearSpeckle": "nuclear speckle",
            "Condensate_PMLBody": "pml body",
            "Condensate_PBody": "p-body",
            "Condensate_CajalParaspeckle": ("cajal body", "paraspeckle"),
        }
        y_sub = {k: np.zeros(N, dtype=np.int32) for k in condensates}
        for acc, loc in zip(df["Entry"].astype(str), df.get("Subcellular location [CC]", pd.Series([""]*len(df))).fillna("").astype(str)):
            idx = acc2i.get(acc.strip())
            if idx is None:
                continue
            y_any[idx] = 1
            ll = loc.lower()
            for cname, pat in condensates.items():
                if isinstance(pat, tuple):
                    if any(p in ll for p in pat):
                        y_sub[cname][idx] = 1
                elif pat in ll:
                    y_sub[cname][idx] = 1
        if y_any.sum() >= 100:
            labels["LLPS_MLO_Atlas"] = y_any
        for cname, arr in y_sub.items():
            if arr.sum() >= 40:
                labels[cname] = arr
        print("  [LLPS] UniProt MLO counts:", {k: int(v.sum()) for k, v in labels.items()}, flush=True)
    return labels


def parse_mathieson_turnover(N: int, acc2i: Dict[str, int], gene2i: Dict[str, int]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Parse Mathieson et al. (Nature Communications 2018) primary human cell-type protein half-lives (log2 hours)."""
    xlsx = BIO_NEW / "mathieson2018_41467_2018_3106_MOESM5_ESM.xlsx"
    if not xlsx.exists():
        xlsx = BIO_NEW / "mathieson2018_turnover.xlsx"
    if not xlsx.exists():
        print("  [warn] mathieson2018 xlsx missing!", flush=True)
        return {}
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    try:
        xls = pd.ExcelFile(xlsx)
        sh = "protein half lives high qual" if "protein half lives high qual" in xls.sheet_names else xls.sheet_names[0]
        df = pd.read_excel(xlsx, sheet_name=sh)
        cols = [str(c) for c in df.columns]
        g_col = next((c for c in cols if "gene_name" in c.lower() or "gene" in c.lower()), cols[0])
        hl_cols = [c for c in cols if "half_life" in c.lower() or "half-life" in c.lower()]
        print(f"  [Turnover] Sheet '{sh}' ({len(df)} rows), half_life cols={hl_cols}", flush=True)

        row_idxs_arr = np.array([gene2i.get(str(g).strip().upper(), -1) for g in df[g_col]], dtype=np.int64)
        cell_groups = {
            "Bcells":      [c for c in hl_cols if "bcell" in c.lower()],
            "NKcells":     [c for c in hl_cols if "nk" in c.lower()],
            "Hepatocytes": [c for c in hl_cols if "hep" in c.lower()],
            "Monocytes":   [c for c in hl_cols if "mono" in c.lower()],
        }
        for ct, c_list in cell_groups.items():
            if not c_list:
                continue
            vals = df[c_list].apply(pd.to_numeric, errors="coerce").median(axis=1).to_numpy(dtype=np.float64)
            valid = (row_idxs_arr >= 0) & np.isfinite(vals) & (vals > 0)
            if valid.sum() >= 500:
                tmp = pd.DataFrame({"i": row_idxs_arr[valid], "v": np.log2(vals[valid])}).groupby("i")["v"].median()
                out[f"Turnover_{ct}"] = (tmp.index.to_numpy(dtype=np.int64), tmp.to_numpy(dtype=np.float32))
        if len(out) >= 2:
            pan_df = pd.concat([pd.Series(vals, index=idxs, name=k) for k, (idxs, vals) in out.items()], axis=1)
            pan_med = pan_df.median(axis=1).dropna()
            if len(pan_med) >= 500:
                out["Turnover_PanCell_Median"] = (pan_med.index.to_numpy(dtype=np.int64), pan_med.to_numpy(dtype=np.float32))
        print("  [Turnover] Matched primary human cell types:", {k: len(v[0]) for k, v in out.items()}, flush=True)
    except Exception as e:
        print(f"  [warn] Mathieson parse error: {e}", flush=True)
    return out


def parse_genetic_sl_pairs(acc2i: Dict[str, int], gene2i: Dict[str, int], ppi22_set: Set[Tuple[int, int]]) -> Dict[str, np.ndarray]:
    """Extract Human Synthetic Lethality pairs (SynLethDB via KG4SL) strictly excluding ALL physical BioGRID 2022 PPIs."""
    sl_edges: Set[Tuple[int, int]] = set()
    e2i_p = BIO_NEW / "kg4sl_entity2id.txt"
    sl_p = BIO_NEW / "synlethdb_krg.csv"
    db_p = BIO_NEW / "kg4sl_dbid2name.csv"
    if e2i_p.exists() and sl_p.exists():
        # Map entity integer ID -> gene symbol (handle both direct gene symbol in entity2id or dbid2name indirection)
        db2name: Dict[str, str] = {}
        if db_p.exists() and db_p.stat().st_size > 100:
            try:
                ddf = pd.read_csv(db_p)
                c0, c1 = ddf.columns[0], ddf.columns[1]
                for k, v in zip(ddf[c0].astype(str), ddf[c1].astype(str)):
                    db2name[k.strip()] = v.strip().upper()
            except Exception:
                pass
        id2pidx: Dict[int, int] = {}
        for line in e2i_p.read_text(errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            ent, eid_s = parts[0].strip(), parts[1].strip()
            try:
                eid = int(eid_s)
            except ValueError:
                continue
            g = ent.upper()
            if g in gene2i:
                id2pidx[eid] = gene2i[g]
            elif ent in db2name and db2name[ent] in gene2i:
                id2pidx[eid] = gene2i[db2name[ent]]
            elif "::" in ent:
                tail = ent.split("::")[-1].strip().upper()
                if tail in gene2i:
                    id2pidx[eid] = gene2i[tail]
        print(f"  [Genetic/SL] Mapped {len(id2pidx):,} KG4SL gene entities to human Swiss-Prot", flush=True)
        for line in sl_p.read_text(errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                e1, e2 = int(parts[0]), int(parts[1])
                lbl = int(parts[2]) if len(parts) >= 3 else 1
            except ValueError:
                continue
            if lbl != 1:
                continue
            u, v = id2pidx.get(e1), id2pidx.get(e2)
            if u is not None and v is not None and u != v:
                pair = (min(u, v), max(u, v))
                if pair not in ppi22_set:
                    sl_edges.add(pair)

    out = {}
    if len(sl_edges) >= 200:
        out["Synthetic_Lethality_ZeroPPI"] = np.asarray(sorted(sl_edges), dtype=np.int64)
    print(f"  [Genetic/SL] Zero-PPI-overlap Human SL pairs: {len(sl_edges):,}", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[29_new_bio] Running 3 Strong Cellular-Context Human Benchmarks on {device}", flush=True)

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna("").astype(str).str.upper().tolist()
    acc2i = {a: i for i, a in enumerate(accs)}
    gene2i = {g: i for i, g in enumerate(genes) if g}
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr = (split_arr == "train")
    is_te = (split_arr == "test")
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc2i).to_numpy(), ppi22_df["dst"].map(acc2i).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)

    llps_labels = parse_llps_labels(N, acc2i, gene2i)
    turnover_tasks = parse_mathieson_turnover(N, acc2i, gene2i)
    genetic_tasks = parse_genetic_sl_pairs(acc2i, gene2i, ppi22_set)

    # Prepare strict Cluster30 train/test split for Genetic/SL pairs (test = at least 1 gene in Cluster30 test set!)
    rng = np.random.default_rng(42)
    gen_splits = {}
    for gname, pairs in genetic_tasks.items():
        in_te_pair = is_te[pairs[:, 0]] | is_te[pairs[:, 1]]
        pos_tr = pairs[~in_te_pair]
        pos_te = pairs[in_te_pair]
        if len(pos_tr) > 12000:
            pos_tr = pos_tr[rng.choice(len(pos_tr), 12000, replace=False)]
        if len(pos_te) > 4000:
            pos_te = pos_te[rng.choice(len(pos_te), 4000, replace=False)]
        # Degree-matched negative sampling (sample nodes from same pool proportional to gene frequency!)
        tr_nodes = pos_tr.ravel()
        te_nodes = pos_te.ravel()
        pair_set = {(int(u), int(v)) for u, v in pairs} | ppi22_set
        def sample_negs(pool: np.ndarray, n_need: int) -> np.ndarray:
            negs = []
            while len(negs) < n_need:
                us = rng.choice(pool, size=n_need * 2)
                vs = rng.choice(pool, size=n_need * 2)
                for u, v in zip(us, vs):
                    if u == v:
                        continue
                    pr = (min(int(u), int(v)), max(int(u), int(v)))
                    if pr not in pair_set:
                        negs.append(pr)
                        if len(negs) >= n_need:
                            break
            return np.asarray(negs, dtype=np.int64)
        neg_tr = sample_negs(tr_nodes, len(pos_tr))
        neg_te = sample_negs(te_nodes, len(pos_te))
        gen_splits[gname] = (pos_tr, neg_tr, pos_te, neg_te)
        print(f"  [Genetic split {gname}] pos_tr={len(pos_tr):,}, pos_te(Cluster30)={len(pos_te):,}", flush=True)

    backbones = ["esm2_150m", "progen2_small", "saprot_650m", "keap"]
    out: Dict[str, object] = {
        "n_llps_tasks": len(llps_labels),
        "n_turnover_tasks": len(turnover_tasks),
        "n_genetic_tasks": len(gen_splits),
        "backbones": {},
    }
    npz_out: Dict[str, np.ndarray] = {}

    for bb in backbones:
        print(f"\n================ Backbone: {bb} ================", flush=True)
        h_t = torch.load(ROOT / f"data/embeddings_cache/{bb}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
        z_pg, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
        ad_no, aux_no = mvp04.train_stage1_adapter("M5_NoOrth", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.0)
        z_no, _ = mvp04.export_embeddings("M5_NoOrth", ad_no, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_no, seed=42)

        h_np = h_t.cpu().numpy()
        z_np = z_pg.cpu().numpy()
        no_np = z_no.cpu().numpy()
        d_np = z_np - h_np
        mu = h_np[is_tr].mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(h_np[is_tr] - mu, full_matrices=False)
        U32 = Vt[:32].T
        u32_np = ((h_np - mu) @ U32) @ U32.T

        reps = {
            "Frozen": h_np,
            "U32_Only": u32_np,
            "Delta_Orth": d_np,
            "ProtGraft": z_np,
            "No_Orth": no_np,
        }

        bb_out = {"llps": {}, "turnover": {}, "genetic": {}}

        # 1. LLPS & Condensates (<30% Cluster30 split)
        for lname, y in llps_labels.items():
            bb_out["llps"][lname] = {"n_pos_total": int(y.sum()), "n_pos_test": int(y[is_te].sum())}
            for rname, X in reps.items():
                probs = _gpu_logreg_probs(X[is_tr], y[is_tr], X[is_te], l2=5.0)[:, 0]
                au = float(roc_auc_score(y[is_te], probs))
                ap = float(average_precision_score(y[is_te], probs))
                bb_out["llps"][lname][rname] = {"auroc": round(au, 4), "auprc": round(ap, 4)}
                if bb == "esm2_150m" and rname in ("Frozen", "ProtGraft"):
                    npz_out[f"llps_{lname}_{rname}_prob"] = probs.astype(np.float32)
                    npz_out[f"llps_{lname}_y"] = y[is_te].astype(np.int8)
            print(
                f"  [LLPS {lname:26s}] AUROC F={bb_out['llps'][lname]['Frozen']['auroc']:.3f} U32={bb_out['llps'][lname]['U32_Only']['auroc']:.3f} "
                f"Delta={bb_out['llps'][lname]['Delta_Orth']['auroc']:.3f} PG={bb_out['llps'][lname]['ProtGraft']['auroc']:.3f} | "
                f"AUPRC F={bb_out['llps'][lname]['Frozen']['auprc']:.3f}->PG={bb_out['llps'][lname]['ProtGraft']['auprc']:.3f}",
                flush=True,
            )

        # 2. Protein Half-Life / Turnover (<30% Cluster30 split)
        for tname, (idxs, y_val) in turnover_tasks.items():
            tr_m = is_tr[idxs]
            te_m = is_te[idxs]
            if tr_m.sum() < 200 or te_m.sum() < 100:
                continue
            bb_out["turnover"][tname] = {"n_train": int(tr_m.sum()), "n_test": int(te_m.sum())}
            for rname, X in reps.items():
                sc = StandardScaler()
                Xtr = sc.fit_transform(X[idxs[tr_m]])
                Xte = sc.transform(X[idxs[te_m]])
                rg = Ridge(alpha=300.0).fit(Xtr, y_val[tr_m])
                pred = rg.predict(Xte)
                rho = float(spearmanr(y_val[te_m], pred).statistic)
                r2 = float(r2_score(y_val[te_m], pred))
                bb_out["turnover"][tname][rname] = {"spearman": round(rho, 4), "r2": round(r2, 4)}
                if bb == "esm2_150m" and rname in ("Frozen", "ProtGraft", "Delta_Orth"):
                    npz_out[f"turn_{tname}_{rname}_pred"] = pred.astype(np.float32)
                    npz_out[f"turn_{tname}_y"] = y_val[te_m].astype(np.float32)
            print(
                f"  [Turnover {tname:24s}] Spearman F={bb_out['turnover'][tname]['Frozen']['spearman']:.3f} "
                f"U32={bb_out['turnover'][tname]['U32_Only']['spearman']:.3f} Delta={bb_out['turnover'][tname]['Delta_Orth']['spearman']:.3f} "
                f"PG={bb_out['turnover'][tname]['ProtGraft']['spearman']:.3f}",
                flush=True,
            )

        # 3. Genetic & Synthetic Lethality Interactions (Zero Physical PPI overlap, Cluster30 split)
        for gname, (pos_tr, neg_tr, pos_te, neg_te) in gen_splits.items():
            bb_out["genetic"][gname] = {"n_pos_train": int(len(pos_tr)), "n_pos_test": int(len(pos_te))}
            for rname, X in reps.items():
                au, ap, yt, pr = _gpu_pair_mlp(X, pos_tr, neg_tr, pos_te, neg_te, device, seed=42)
                bb_out["genetic"][gname][rname] = {"auroc": round(au, 4), "auprc": round(ap, 4)}
                if bb == "esm2_150m" and rname in ("Frozen", "ProtGraft"):
                    npz_out[f"gen_{gname}_{rname}_prob"] = pr.astype(np.float32)
                    npz_out[f"gen_{gname}_y"] = yt.astype(np.int8)
            print(
                f"  [Genetic {gname:22s}] AUROC F={bb_out['genetic'][gname]['Frozen']['auroc']:.3f} "
                f"U32={bb_out['genetic'][gname]['U32_Only']['auroc']:.3f} Delta={bb_out['genetic'][gname]['Delta_Orth']['auroc']:.3f} "
                f"PG={bb_out['genetic'][gname]['ProtGraft']['auroc']:.3f}",
                flush=True,
            )

        out["backbones"][bb] = bb_out

    (RES / "new_bio_downstream_v1.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(RES / "new_bio_downstream_v1.npz", **npz_out)
    print(f"\n[29_new_bio] DONE in {time.time()-t0:.1f}s -> {RES / 'new_bio_downstream_v1.json'}", flush=True)


if __name__ == "__main__":
    main()
