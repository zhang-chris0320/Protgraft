#!/usr/bin/env python3
"""20a_1_prep.py — Pure pandas/numpy annotation & pair prep (NO PyTorch, <300 MB RAM, ~6s)."""
from __future__ import annotations
import os

import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
BIO = ROOT / "data/bio_external"
RAW_EXT = ROOT / "data/raw/external_ppi"
CACHE = ROOT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    out_p = CACHE / "prep_masks_v1.npz"
    if out_p.exists():
        print(f"[20a_1] Already cached: {out_p}", flush=True)
        return

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    tr_idx = np.where(cdf["split_cluster30"].to_numpy() == "train")[0].astype(np.int64)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1).astype(np.int64)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

    hpa = pd.read_csv(BIO / "proteinatlas.tsv", sep="\t", usecols=["Gene", "Uniprot"])
    hpa_g2i: Dict[str, int] = {}
    for g_raw, u_raw in zip(hpa["Gene"].fillna("").astype(str), hpa["Uniprot"].fillna("").astype(str)):
        idx = None
        for u in u_raw.split(","):
            u = u.strip()
            if u in acc_to_idx:
                idx = acc_to_idx[u]
                break
        if idx is None and g_raw in gene_to_idx:
            idx = gene_to_idx[g_raw]
        if idx is not None and g_raw:
            hpa_g2i[g_raw] = idx

    rng = np.random.default_rng(42)
    rand_pairs = np.stack([rng.integers(0, N, 6000), rng.integers(0, N, 6000)], axis=1)
    rand_pairs = rand_pairs[rand_pairs[:, 0] != rand_pairs[:, 1]][:5000].astype(np.int64)
    ppi_sub = ppi22[rng.choice(len(ppi22), min(6000, len(ppi22)), replace=False)]

    bp_edges = set()
    for fn in ["BioPlex_3.0_293T.tsv", "BioPlex_3.0_HCT116.tsv"]:
        df = pd.read_csv(RAW_EXT / fn, sep="\t", usecols=["UniprotA", "UniprotB", "pInt"])
        df = df[df["pInt"] >= 0.75]
        for a, b in zip(df["UniprotA"].astype(str), df["UniprotB"].astype(str)):
            a, b = a.split("-")[0], b.split("-")[0]
            if a in acc_to_idx and b in acc_to_idx and a != b:
                e = (min(acc_to_idx[a], acc_to_idx[b]), max(acc_to_idx[a], acc_to_idx[b]))
                if e not in ppi22_set:
                    bp_edges.add(e)
    bp_pairs = np.asarray(sorted(bp_edges), dtype=np.int64)

    corum_df = pd.read_csv(BIO / "corum_edges.txt", sep="\t", skiprows=[1], usecols=["source", "target"])
    cx_to_prots: Dict[str, List[int]] = {}
    for g, cx in zip(corum_df["source"].astype(str), corum_df["target"].astype(str)):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None:
            cx_to_prots.setdefault(cx, []).append(idx)
    corum_edges = set()
    for lst in cx_to_prots.values():
        lst = sorted(set(lst))
        if 2 <= len(lst) <= 60:
            for a_i in range(len(lst)):
                for b_i in range(a_i + 1, len(lst)):
                    e = (lst[a_i], lst[b_i])
                    if e not in ppi22_set:
                        corum_edges.add(e)
    corum_pairs = np.asarray(sorted(corum_edges), dtype=np.int64)

    oc_ppi_df = pd.read_csv(BIO / "opencell_interactions.csv", usecols=["target_gene_name", "interactor_gene_name"])
    oc_edges = set()
    for a, b in zip(oc_ppi_df["target_gene_name"].astype(str), oc_ppi_df["interactor_gene_name"].astype(str)):
        u, v = hpa_g2i.get(a, gene_to_idx.get(a)), hpa_g2i.get(b, gene_to_idx.get(b))
        if u is not None and v is not None and u != v:
            e = (min(u, v), max(u, v))
            if e not in ppi22_set:
                oc_edges.add(e)
    oc_pairs = np.asarray(sorted(oc_edges), dtype=np.int64)

    cl_groups: Dict[str, List[int]] = {}
    for i, c in enumerate(cdf["cluster_rep"].tolist()):
        cl_groups.setdefault(c, []).append(i)
    par_list = []
    for members in cl_groups.values():
        if 2 <= len(members) <= 20:
            for a_i in range(len(members)):
                for b_i in range(a_i + 1, len(members)):
                    par_list.append((members[a_i], members[b_i]))
    par_pairs = np.asarray(par_list, dtype=np.int64)
    if len(par_pairs) > 6000:
        par_pairs = par_pairs[rng.choice(len(par_pairs), 6000, replace=False)]

    pw_df = pd.read_parquet(PROC / "channel_reactome.parquet")
    pw_df["idx"] = pw_df["uniprot_acc"].map(acc_to_idx)
    pw_df = pw_df.dropna(subset=["idx"])
    pw_df["idx"] = pw_df["idx"].astype(int)
    copw_list = []
    for _, grp in pw_df.groupby("pathway_id"):
        ms = grp["idx"].unique()
        if 10 <= len(ms) <= 150:
            sel = rng.choice(ms, min(18, len(ms)), replace=False)
            for a_i in range(len(sel)):
                for b_i in range(a_i + 1, len(sel)):
                    copw_list.append((int(sel[a_i]), int(sel[b_i])))
    copw_pairs = np.asarray(copw_list, dtype=np.int64)
    if len(copw_pairs) > 6000:
        copw_pairs = copw_pairs[rng.choice(len(copw_pairs), 6000, replace=False)]

    pw_ids_4 = ["R-HSA-6798695", "R-HSA-9752946", "R-HSA-212436", "R-HSA-983168"]
    pw_masks = np.zeros((4, N), dtype=bool)
    for pi, pid in enumerate(pw_ids_4):
        pw_masks[pi, pw_df.loc[pw_df["pathway_id"] == pid, "idx"].to_numpy()] = True

    sub_df = pd.read_csv(BIO / "subcellular_location.tsv", sep="\t", usecols=["Gene name", "Main location", "Additional location"])
    loc_sets: Dict[int, set] = {}
    for g, ml, al in zip(sub_df["Gene name"].astype(str), sub_df["Main location"].fillna(""), sub_df["Additional location"].fillna("")):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None:
            loc_sets[idx] = {x.strip() for x in (str(ml) + ";" + str(al)).split(";") if x.strip()}
    hpa_names = ["Mitochondria", "Nucleoplasm", "Plasma membrane", "Golgi apparatus"]
    hpa_masks = np.stack([np.array([nm in loc_sets.get(i, set()) and len(loc_sets.get(i, set())) <= 2 for i in range(N)]) for nm in hpa_names], axis=0)

    oc_df = pd.read_csv(BIO / "opencell_localization.csv", usecols=["target_name", "annotations_grade_3", "annotations_grade_2"])
    oc_loc_m = np.zeros(N, dtype=bool)
    oc_mito_nucl = np.zeros(N, dtype=bool)
    for g, a3, a2 in zip(oc_df["target_name"].astype(str), oc_df["annotations_grade_3"].fillna(""), oc_df["annotations_grade_2"].fillna("")):
        idx = hpa_g2i.get(g.strip(), gene_to_idx.get(g.strip()))
        if idx is not None:
            raw = (str(a3) + ";" + str(a2)).lower()
            if raw.strip(";"):
                oc_loc_m[idx] = True
                if "nucleoplasm" in raw or "mitochondria" in raw:
                    oc_mito_nucl[idx] = True

    gtex = pd.read_csv(BIO / "rna_tissue_gtex.tsv", sep="\t", usecols=["Gene name", "Tissue", "nTPM"])
    tissues = sorted(gtex["Tissue"].unique())
    t_to_c = {t: i for i, t in enumerate(tissues)}
    gtex_mat = np.zeros((N, len(tissues)), dtype=np.float32)
    for g, t, val in zip(gtex["Gene name"].astype(str), gtex["Tissue"].astype(str), gtex["nTPM"].astype(float)):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None:
            gtex_mat[idx, t_to_c[t]] = max(gtex_mat[idx, t_to_c[t]], val)
    med_all = np.median(gtex_mat, axis=1) + 0.5
    def organ_mask(kws: List[str]) -> np.ndarray:
        cols = [t_to_c[t] for t in tissues if any(k in t.lower() for k in kws)]
        expr = gtex_mat[:, cols].max(axis=1)
        return (expr >= 20.0) & (expr / med_all >= 4.0)
    organ_masks = np.stack([
        organ_mask(["brain", "cerebral", "cerebellum", "hippocampus"]),
        organ_mask(["liver"]),
        organ_mask(["heart", "skeletal muscle"]),
        organ_mask(["spleen", "bone marrow", "lymphoid"]),
        organ_mask(["retina"]),
    ], axis=0)

    cg_hi = np.zeros(N, dtype=bool)
    cg_ar = np.zeros(N, dtype=bool)
    with open(BIO / "clingen_dosage.tsv", "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5:
                idx = hpa_g2i.get(parts[0].strip(), gene_to_idx.get(parts[0].strip()))
                if idx is not None:
                    if parts[4].strip() == "3":
                        cg_hi[idx] = True
                    elif parts[4].strip() == "30":
                        cg_ar[idx] = True

    flag_names = ["MYH10", "MYH2", "ABCA1", "ABCA4", "NDUFB3", "NDUFV1", "PPP2R5A", "SGO1", "BRCA1", "BARD1", "MRPL53", "MRPS18A", "PDZD8", "SRPRB"]
    flag_idx = np.array([gene_to_idx.get(g, -1) for g in flag_names], dtype=np.int64)
    corum_sub40 = corum_pairs[rng.choice(len(corum_pairs), 40, replace=False)]

    np.savez_compressed(
        out_p,
        N=np.int64(N), tr_idx=tr_idx, ppi22=ppi22,
        rand_pairs=rand_pairs, ppi_sub=ppi_sub, bp_pairs=bp_pairs[:6000],
        corum_pairs=corum_pairs[:6000], oc_pairs=oc_pairs[:6000],
        copw_pairs=copw_pairs[:6000], par_pairs=par_pairs[:6000],
        pw_masks=pw_masks, hpa_masks=hpa_masks, oc_loc_m=oc_loc_m, oc_mito_nucl=oc_mito_nucl,
        organ_masks=organ_masks, cg_hi=cg_hi, cg_ar=cg_ar,
        flag_idx=flag_idx, corum_sub40=corum_sub40,
    )
    print(f"[20a_1] Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
