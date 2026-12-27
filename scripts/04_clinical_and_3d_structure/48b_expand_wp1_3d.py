#!/usr/bin/env python3
"""
48b_expand_wp1_3d.py — High-Yield Expansion of WP1 Module 1A (~380-420 real atomic AFDB v6 PDBs)
& Module 1B (~650-750 authentic Foldseek exact 3D TM-align pairs: ~260 paralogs, ~260 non-homologous complexes, ~200 random).
Uses polite rate-limit-safe AFDB fetching (5 threads + backoff + reuse of existing cache/af_pdbs_v6/)
and merges cleanly into results/wp1_3d_structure_analyses_v1.{json,npz}.
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, spearmanr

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
sys.path.insert(0, str(ROOT))

# Reuse exact helper functions from 48_run_wp1_3d_structure_analyses.py
_spec48 = importlib.util.spec_from_file_location("wp1_48", str(ROOT / "scripts/04_clinical_and_3d_structure/48_run_wp1_3d_structure_analyses.py"))
wp1 = importlib.util.module_from_spec(_spec48)
_spec48.loader.exec_module(wp1)


def fetch_afdb_polite(uid: str) -> Optional[Path]:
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
    urls = [
        f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v6.pdb",
        f"https://storage.googleapis.com/public-datasets-deepmind-alphafold-v4/AF-{uid}-F1-model_v4.pdb",
    ]
    for attempt in range(3):
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                if len(data) > 2000 and (b"\nATOM  " in data or data.startswith(b"ATOM  ")):
                    dst.write_bytes(data)
                    time.sleep(0.10)
                    return dst
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(2.5 * (attempt + 1))
                elif e.code == 404:
                    continue
                else:
                    time.sleep(0.8)
            except Exception:
                time.sleep(1.0 * (attempt + 1))
    return None


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[48b_expand] Expanding WP1 Module 1A & 1B on {device}", flush=True)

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
    is_tr, is_te = (split_arr == "train"), (split_arr == "test")
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)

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

    af3di_df = pd.read_csv(PROC / "human_afdb_3di.tsv", sep="\t")
    seq3di_map = dict(zip(af3di_df["uniprot_acc"], af3di_df["seq_3di"].astype(str)))
    # Restrict to <= 1,100 aa so AFDB single-fragment F1-model_v6.pdb always exists!
    has_afdb_set = {a for a, s in seq3di_map.items() if 50 <= len(s) <= 1100 and a in acc_to_idx}

    rng = np.random.default_rng(2026)

    # 1. Build COMPACT, HIGH-YIELD pair cohorts (~280 unique PDBs -> ~750 exact pairs!)
    cs = json.loads((RES / "case_studies.json").read_text())
    flag_paralogs = [(c["acc_a"], c["acc_b"], f"{c['gene_a']}-{c['gene_b']}") for c in cs["paralog_divergence_cases"][:10]
                     if c["acc_a"] in acc_to_idx and c["acc_b"] in acc_to_idx]
    flag_complexes = [
        ("Q13362", "Q5FBB7", "PPP2R5C-SGO1"),
        ("Q15172", "Q5FBB7", "PPP2R5A-SGO1"),
        ("P49821", "O43676", "NDUFV1-NDUFB3"),
        ("Q8NEN9", "Q9Y5M8", "PDZD8-SRPRB"),
    ]

    paralog_pairs: List[Tuple[str, str, str]] = []
    seen_pairs = set()
    par_prots = set()
    for a, b, lbl in flag_paralogs:
        k = (min(a, b), max(a, b))
        if k not in seen_pairs:
            seen_pairs.add(k); paralog_pairs.append((a, b, lbl)); par_prots.update([a, b])

    # Multi-member paralog families (4-6 members/family -> 6-15 pairs per family, huge yield per PDB!)
    rich_clusters = [c for c, lst in cl_to_accs.items() if len([x for x in lst if x in has_afdb_set and has_kg[acc_to_idx[x]]]) >= 4]
    rng.shuffle(rich_clusters)
    for cl_id in rich_clusters:
        if len(paralog_pairs) >= 280 or len(par_prots) >= 150:
            break
        elig = [x for x in cl_to_accs[cl_id] if x in has_afdb_set and has_kg[acc_to_idx[x]]]
        rng.shuffle(elig)
        sub = elig[:5]  # up to 5 paralogs -> up to 10 pairs from just 5 PDBs!
        added_any = False
        for i in range(len(sub)):
            for j in range(i + 1, len(sub)):
                a, b = sub[i], sub[j]
                ia, ib = acc_to_idx[a], acc_to_idx[b]
                if (min(ia, ib), max(ia, ib)) in ppi22_set:
                    continue
                k = (min(a, b), max(a, b))
                if k not in seen_pairs:
                    seen_pairs.add(k)
                    paralog_pairs.append((a, b, f"{genes[ia]}-{genes[ib]}"))
                    par_prots.update([a, b])
                    added_any = True
        if not added_any:
            continue

    # Multi-subunit CORUM complexes (5-6 non-homologous subunits/complex -> 10-15 pairs per complex!)
    corum_df = pd.read_csv(BIO / "corum_edges.txt", sep="\t", skiprows=[1], low_memory=False)
    cx2accs: Dict[str, List[str]] = {}
    for g, cx in zip(corum_df["source"].astype(str), corum_df["target"].astype(str)):
        idx = gene_to_idx.get(g)
        if idx is not None and accs[idx] in has_afdb_set and has_kg[idx]:
            cx2accs.setdefault(cx, []).append(accs[idx])

    complex_pairs: List[Tuple[str, str, str]] = []
    cpx_prots = set()
    for a, b, lbl in flag_complexes:
        k = (min(a, b), max(a, b))
        if k not in seen_pairs:
            seen_pairs.add(k); complex_pairs.append((a, b, lbl)); cpx_prots.update([a, b])

    cx_keys = [k for k, v in cx2accs.items() if 5 <= len(set(v)) <= 22]
    rng.shuffle(cx_keys)
    for cx in cx_keys:
        if len(complex_pairs) >= 290 or len(cpx_prots) >= 155:
            break
        lst = sorted(set(cx2accs[cx]))
        rng.shuffle(lst)
        # Keep subunits from distinct MMseqs2 30% clusters
        picked = []
        seen_cl = set()
        for a in lst:
            cl = acc_to_cl.get(a)
            if cl not in seen_cl:
                seen_cl.add(cl); picked.append(a)
            if len(picked) >= 5:
                break
        if len(picked) < 4:
            continue
        for i in range(len(picked)):
            for j in range(i + 1, len(picked)):
                a, b = picked[i], picked[j]
                k = (min(a, b), max(a, b))
                if k not in seen_pairs:
                    seen_pairs.add(k)
                    complex_pairs.append((a, b, f"{genes[acc_to_idx[a]]}-{genes[acc_to_idx[b]]}"))
                    cpx_prots.update([a, b])

    pair_prots = sorted(par_prots | cpx_prots)
    cached_existing = {p.stem for p in PDB_DIR.glob("*.pdb") if p.stat().st_size > 2000}
    need_fetch = [u for u in pair_prots if u not in cached_existing]
    print(f"  High-yield cohorts: paralogs={len(paralog_pairs)}, complexes={len(complex_pairs)} | "
          f"unique pair PDBs={len(pair_prots)} ({len(pair_prots)-len(need_fetch)} already cached, {len(need_fetch)} to fetch)", flush=True)

    # Polite fetch of missing pair PDBs (5 threads + backoff + GCS fallback!)
    tf0 = time.time()
    fetched_new = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(fetch_afdb_polite, u): u for u in need_fetch}
        for i_d, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            if fut.result() is not None:
                fetched_new += 1
            if i_d % 50 == 0 or i_d == len(need_fetch):
                print(f"    polite fetch: {i_d}/{len(need_fetch)} ({fetched_new} OK, {time.time()-tf0:.1f}s)", flush=True)

    # Collect ALL cached AFDB v6 PDBs on disk (both existing 124 + all newly fetched pair PDBs!)
    uid_to_pdb: Dict[str, Path] = {}
    for p in PDB_DIR.glob("*.pdb"):
        if p.stat().st_size > 2000 and p.stem in acc_to_idx:
            uid_to_pdb[p.stem] = p
    pair_pdbs_ok = [u for u in pair_prots if u in uid_to_pdb]
    print(f"  Total cached valid PDBs={len(uid_to_pdb)} | Pair PDBs available={len(pair_pdbs_ok)}/{len(pair_prots)}", flush=True)

    # Build ~220 random pairs strictly from pair_pdbs_ok
    random_pairs: List[Tuple[str, str, str]] = []
    attempts = 0
    while len(random_pairs) < 220 and attempts < 20000 and len(pair_pdbs_ok) >= 20:
        attempts += 1
        a, b = rng.choice(pair_pdbs_ok, size=2, replace=False)
        ia, ib = acc_to_idx[a], acc_to_idx[b]
        if acc_to_cl.get(a) == acc_to_cl.get(b):
            continue
        if (min(ia, ib), max(ia, ib)) in ppi22_set:
            continue
        k = (min(a, b), max(a, b))
        if k not in seen_pairs:
            seen_pairs.add(k)
            random_pairs.append((a, b, f"{genes[ia]}-{genes[ib]}"))

    # 2. Parse exact atomic 3D geometry across ALL cached PDBs
    tp0 = time.time()
    geom_3d: Dict[str, Dict] = {}
    items = list(uid_to_pdb.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for u, res_d in zip([x[0] for x in items], ex.map(lambda kv: wp1.parse_pdb_3d_ontology(kv[1]), items)):
            if res_d is not None:
                geom_3d[u] = res_d
    n_tr_pdb = sum(1 for u in geom_3d if is_tr[acc_to_idx[u]])
    n_te_pdb = sum(1 for u in geom_3d if is_te[acc_to_idx[u]])
    print(f"  Parsed exact atomic 3D geometry for {len(geom_3d)} PDBs (train={n_tr_pdb}, test={n_te_pdb}) in {time.time()-tp0:.1f}s", flush=True)

    # 3. Run Foldseek exact TM-align on ALL pair_pdbs_ok
    tfs0 = time.time()
    fs_pdb_dir = Path("/tmp/wp1b_pair_pdbs")
    fs_tmp_dir = Path("/tmp/wp1b_fs_tmp")
    shutil.rmtree(fs_pdb_dir, ignore_errors=True)
    shutil.rmtree(fs_tmp_dir, ignore_errors=True)
    fs_pdb_dir.mkdir(parents=True, exist_ok=True)
    fs_tmp_dir.mkdir(parents=True, exist_ok=True)
    for u in pair_pdbs_ok:
        shutil.copy2(uid_to_pdb[u], fs_pdb_dir / f"{u}.pdb")

    fs_out = Path("/tmp/wp1b_tm_scores.tsv")
    fs_cmd = [
        str(FOLDSEEK), "easy-search", str(fs_pdb_dir), str(fs_pdb_dir), str(fs_out), str(fs_tmp_dir),
        "--exhaustive-search", "1",
        "--alignment-type", "1",
        "-e", "1e9",
        "--max-seqs", str(max(len(pair_pdbs_ok) + 50, 600)),
        "--threads", "64",
        "-v", "1",
        "--format-output", "query,target,alntmscore,qtmscore,ttmscore,rmsd,fident",
    ]
    print(f"  Running Foldseek exact TM-align on {len(pair_pdbs_ok)} PDBs across 64 threads...", flush=True)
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
            tm_mean = 0.5 * (qtm + ttm)
            k = (min(q, t), max(q, t))
            prev = tm_lookup.get(k)
            if prev is None or tm_mean > prev["tm_mean"]:
                tm_lookup[k] = {
                    "alntm": round(alntm, 4),
                    "tm_mean": round(tm_mean, 4),
                    "tm_max": round(max(qtm, ttm), 4),
                    "rmsd": round(rmsd, 3),
                    "fident": round(fident, 4),
                }
    print(f"  Foldseek TM-align finished in {time.time()-tfs0:.1f}s ({len(tm_lookup):,} pairs indexed)", flush=True)

    # 4. Build atomic 3D target arrays & empirical 3Di calibration across all ~350-400 PDBs
    a3d_alpha = np.full(N, np.nan, dtype=np.float32)
    a3d_beta = np.full(N, np.nan, dtype=np.float32)
    a3d_idr = np.full(N, np.nan, dtype=np.float32)
    a3d_rg = np.full(N, np.nan, dtype=np.float32)
    a3d_pack = np.full(N, np.nan, dtype=np.float32)
    a3d_plddt = np.full(N, np.nan, dtype=np.float32)
    a3d_fcls = np.full(N, -1, dtype=np.int32)
    for u, gd in geom_3d.items():
        idx = acc_to_idx[u]
        a3d_alpha[idx] = gd["alpha_helix_frac"]
        a3d_beta[idx] = gd["beta_strand_frac"]
        a3d_idr[idx] = gd["idr_frac_plddt70"]
        a3d_rg[idx] = gd["rg_norm"]
        a3d_pack[idx] = gd["mean_ca_packing"]
        a3d_plddt[idx] = gd["mean_plddt"]
        a3d_fcls[idx] = gd["fold_arch_4class"]

    prev_json = json.loads((RES / "wp1_3d_structure_analyses_v1.json").read_text())
    helix_toks = set(prev_json["empirical_3di_calibration"]["helix_tokens"])
    strand_toks = set(prev_json["empirical_3di_calibration"]["strand_tokens"])
    t3di_h = np.full(N, np.nan, dtype=np.float32)
    t3di_b = np.full(N, np.nan, dtype=np.float32)
    t3di_d = np.full(N, np.nan, dtype=np.float32)
    for a, s3 in seq3di_map.items():
        idx = acc_to_idx.get(a)
        if idx is not None and len(s3) >= 20:
            L3 = float(len(s3))
            t3di_h[idx] = sum(1 for c in s3 if c in helix_toks) / L3
            t3di_b[idx] = sum(1 for c in s3 if c in strand_toks) / L3
            t3di_d[idx] = s3.count("D") / L3
    m_b = np.isfinite(a3d_alpha) & np.isfinite(t3di_h)
    r_h = round(float(spearmanr(a3d_alpha[m_b], t3di_h[m_b]).statistic), 4)
    r_b = round(float(spearmanr(a3d_beta[m_b], t3di_b[m_b]).statistic), 4)
    r_d = round(float(spearmanr(a3d_idr[m_b], t3di_d[m_b]).statistic), 4)
    print(f"  Expanded 3Di vs Atomic calibration (n={int(m_b.sum())}): helix={r_h}, strand={r_b}, IDR={r_d}", flush=True)

    # 5. Evaluate Atomic PDB probes + Cache Cosine Matrices on ESM-2 150M & SaProt 650M
    pdb_targets = [
        ("pdb_alpha_frac", a3d_alpha),
        ("pdb_beta_frac",  a3d_beta),
        ("pdb_idr_frac",   a3d_idr),
        ("pdb_rg_norm",    a3d_rg),
        ("pdb_ca_packing", a3d_pack),
        ("pdb_mean_plddt", a3d_plddt),
    ]
    m_fc = a3d_fcls >= 0
    bb_cos_cache: Dict[str, Dict[str, np.ndarray]] = {}

    for bb_name, emb_file, run_full_ablat in [
        ("esm2_150m",   "esm2_150m_L1024.pt",   True),
        ("saprot_650m", "saprot_650m_L1024.pt", False),
    ]:
        tbb = time.time()
        h_t = torch.load(ROOT / "data/embeddings_cache" / emb_file, map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        D = h_t.size(1)
        mu_tr = h_t[tr_idx_t].mean(dim=0)
        _, _, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
        U_top32 = Vh[:32].T.contiguous()
        U_bot32 = Vh[-32:].T.contiguous()
        Q_rand, _ = torch.linalg.qr(torch.randn(D, 32, generator=torch.Generator(device="cpu").manual_seed(2026)))
        U_rand32 = Q_rand.to(device)
        h_np = h_t.cpu().numpy()

        frz_p = {tnm: wp1.fit_frozen_ridge(h_np[is_tr & np.isfinite(y)], y[is_tr & np.isfinite(y)], alpha=100.0) for tnm, y in pdb_targets}
        frz_mc = wp1._gpu_multiclass_fit(h_np[is_tr & m_fc], a3d_fcls[is_tr & m_fc], n_cls=4, l2=5.0)

        reps: Dict[str, np.ndarray] = {"Frozen": h_np}
        u32_t = mu_tr + ((h_t - mu_tr) @ U_top32) @ U_top32.T
        reps["U32_Only"] = u32_t.cpu().numpy()

        ad50, aux50 = wp1.train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, U_top32, gamma_max=0.50, seed=42)
        z50, _ = wp1.mvp04.export_embeddings("M5_GraphResidualV2", ad50, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux50, seed=42)
        z50_np = z50.cpu().numpy(); d50_np = (z50 - h_t).cpu().numpy()
        reps["ProtGraft_g050"] = z50_np; reps["Delta_Orth"] = d50_np

        def _cn(A):
            C = A - A[is_tr].mean(axis=0, keepdims=True)
            return C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
        bb_cos_cache[bb_name] = {"frz": _cn(h_np), "pg": _cn(z50_np), "u32": _cn(reps["U32_Only"]), "orth": _cn(d50_np)}

        ad20, aux20 = wp1.train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, U_top32, gamma_max=0.20, seed=42)
        z20, _ = wp1.mvp04.export_embeddings("M5_GraphResidualV2", ad20, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux20, seed=42)
        reps["ProtGraft_g020"] = z20.cpu().numpy()

        ad_no, aux_no = wp1.train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, None, gamma_max=0.50, seed=42)
        z_no, _ = wp1.mvp04.export_embeddings("M5_GraphResidualV2", ad_no, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_no, seed=42)
        reps["No_Orth"] = z_no.cpu().numpy()

        if run_full_ablat:
            ad_r, aux_r = wp1.train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, U_rand32, gamma_max=0.50, seed=42)
            reps["Random_32"] = wp1.mvp04.export_embeddings("M5_GraphResidualV2", ad_r, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_r, seed=42)[0].cpu().numpy()
            ad_b, aux_b = wp1.train_adapter_custom(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, U_bot32, gamma_max=0.50, seed=42)
            reps["Bottom_32"] = wp1.mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, seed=42)[0].cpu().numpy()
            ad_c, aux_c = wp1.mvp04.train_stage1_adapter("M4_Concat", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.0)
            reps["Direct_Concat"] = wp1.mvp04.export_embeddings("M4_Concat", ad_c, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_c, seed=42)[0].cpu().numpy()

        for rname, X_rep in reps.items():
            dst_r = prev_json["module_1a_3d_structural_ontology"][bb_name][rname]
            for tnm, y_arr in pdb_targets:
                m = np.isfinite(y_arr)
                if rname not in ("U32_Only", "Delta_Orth"):
                    dst_r["zero_retrain_legacy"][tnm] = wp1.eval_with_frozen_ridge(*frz_p[tnm], X_rep[is_te & m], y_arr[is_te & m])
                dst_r["retrained"][tnm] = wp1.eval_regression(X_rep, y_arr, is_tr & m, is_te & m, alpha=100.0)
            if rname not in ("U32_Only", "Delta_Orth"):
                dst_r["zero_retrain_legacy"]["fold_arch_4class_auroc"] = wp1.eval_with_frozen_mc(*frz_mc, X_rep[is_te & m_fc], a3d_fcls[is_te & m_fc])
            mc_re = wp1._gpu_multiclass_fit(X_rep[is_tr & m_fc], a3d_fcls[is_tr & m_fc], n_cls=4, l2=5.0)
            dst_r["retrained"]["fold_arch_4class_auroc"] = wp1.eval_with_frozen_mc(*mc_re, X_rep[is_te & m_fc], a3d_fcls[is_te & m_fc])
            zr = dst_r["zero_retrain_legacy"]
            rt = dst_r["retrained"]
            print(f"  [{bb_name}/{rname}] PDB_Leg[a={zr.get('pdb_alpha_frac',{}).get('r2')}, Rg={zr.get('pdb_rg_norm',{}).get('r2')}, Fold4={zr.get('fold_arch_4class_auroc')}] | "
                  f"Retr[a={rt['pdb_alpha_frac']['spearman']}, b={rt['pdb_beta_frac']['spearman']}, IDR={rt['pdb_idr_frac']['spearman']}, Fold4={rt['fold_arch_4class_auroc']}]", flush=True)
        print(f"  Updated {bb_name} atomic probes in {time.time()-tbb:.1f}s", flush=True)

    # 6. Assemble Expanded Module 1B Phase Table
    phase_rows = []
    for cohort_nm, plist in [("paralog", paralog_pairs), ("complex", complex_pairs), ("random", random_pairs)]:
        for a, b, lbl in plist:
            tm_d = tm_lookup.get((min(a, b), max(a, b)))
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
                row[f"{bb}_frz_cos"] = round(cf, 4)
                row[f"{bb}_pg_cos"] = round(cp, 4)
                row[f"{bb}_dcos"] = round(cp - cf, 4)
                row[f"{bb}_u32_cos"] = round(float(np.dot(c["u32"][ia], c["u32"][ib])), 4)
                row[f"{bb}_orth_cos"] = round(float(np.dot(c["orth"][ia], c["orth"][ib])), 4)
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
    print("\n  [Expanded 1B Phase Summary]", json.dumps(phase_summary, indent=2), flush=True)
    print("  [Expanded 1B Phase Tests]", json.dumps(phase_tests, indent=2), flush=True)

    # Merge into wp1_3d_structure_analyses_v1.{json,npz}
    prev_json["n_pdbs_parsed_atomic"] = len(geom_3d)
    prev_json["n_pdbs_train"] = int(n_tr_pdb)
    prev_json["n_pdbs_test"] = int(n_te_pdb)
    prev_json["fold_4class_counts_test"] = {
        "Mainly_alpha": int(((a3d_fcls == 0) & is_te).sum()),
        "Mainly_beta":  int(((a3d_fcls == 1) & is_te).sum()),
        "Alpha_Beta":   int(((a3d_fcls == 2) & is_te).sum()),
        "IDR_rich":     int(((a3d_fcls == 3) & is_te).sum()),
    }
    prev_json["empirical_3di_calibration"]["corr_atomic_helix_vs_3di"] = r_h
    prev_json["empirical_3di_calibration"]["corr_atomic_strand_vs_3di"] = r_b
    prev_json["empirical_3di_calibration"]["corr_atomic_idr_vs_3diD"] = r_d
    prev_json["module_1b_tm_phase_summary"] = phase_summary
    prev_json["module_1b_tm_phase_tests"] = phase_tests
    prev_json["module_1b_flagships"] = [r for r in phase_rows if r["label"] in (
        "FOLR1-FOLR2", "ABCA1-ABCA4", "ACVR1C-TGFBR1", "MYH10-MYH2", "TF-LTF", "STXBP2-STXBP1",
        "PPP2R5C-SGO1", "PPP2R5A-SGO1", "NDUFV1-NDUFB3", "PDZD8-SRPRB"
    )]
    prev_json["elapsed_s"] = round(time.time() - t0, 1)
    (RES / "wp1_3d_structure_analyses_v1.json").write_text(json.dumps(prev_json, indent=2) + "\n")

    old_npz = dict(np.load(RES / "wp1_3d_structure_analyses_v1.npz", allow_pickle=True))
    old_npz.update(
        phase_cohort=np.array([0 if r["cohort"] == "paralog" else (1 if r["cohort"] == "complex" else 2) for r in phase_rows], dtype=np.int32),
        phase_labels=np.array([r["label"] for r in phase_rows], dtype=object),
        phase_tm_max=np.array([r["tm_max"] for r in phase_rows], dtype=np.float32),
        phase_tm_mean=np.array([r["tm_mean"] for r in phase_rows], dtype=np.float32),
        phase_esm2_frz=np.array([r["esm2_150m_frz_cos"] for r in phase_rows], dtype=np.float32),
        phase_esm2_pg=np.array([r["esm2_150m_pg_cos"] for r in phase_rows], dtype=np.float32),
        phase_esm2_dcos=np.array([r["esm2_150m_dcos"] for r in phase_rows], dtype=np.float32),
        phase_saprot_frz=np.array([r["saprot_650m_frz_cos"] for r in phase_rows], dtype=np.float32),
        phase_saprot_pg=np.array([r["saprot_650m_pg_cos"] for r in phase_rows], dtype=np.float32),
        phase_saprot_dcos=np.array([r["saprot_650m_dcos"] for r in phase_rows], dtype=np.float32),
    )
    np.savez_compressed(RES / "wp1_3d_structure_analyses_v1.npz", **old_npz)
    shutil.rmtree(fs_pdb_dir, ignore_errors=True)
    shutil.rmtree(fs_tmp_dir, ignore_errors=True)
    print(f"\n[48b_expand] ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
