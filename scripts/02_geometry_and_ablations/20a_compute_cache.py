#!/usr/bin/env python3
"""
20a_compute_cache.py — Ultra-low-RAM (<900 MB) computation of all data needed for
upgraded 9-panel Main Fig. 2 and 6-3D + 3-Quant Main Fig. 3.
NO matplotlib imported; streams 1 backbone at a time with chunked covariance & malloc_trim!
"""

from __future__ import annotations
import os

import ctypes
import gc
import importlib.util
import resource
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score

torch.set_num_threads(2)

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RAW_BG = ROOT / "data/raw/biogrid"
RAW_EXT = ROOT / "data/raw/external_ppi"
CACHE = ROOT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

# Low-memory exact SVD patch (chunked covariance D x D eigh -> <10 MB instead of 3 GB!)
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
    y = np.concatenate([np.ones(int(pm.sum())), np.zeros(int(nm.sum()))])
    s = np.concatenate([vals[pm], vals[nm]])
    if len(np.unique(y)) < 2:
        return 0.5
    au = float(roc_auc_score(y, s))
    return max(au, 1.0 - au)


def load_biogrid_taxid_edges(zip_path: Path, taxid: str, sym2i: Dict[str, int], acc2i: Dict[str, int]) -> set:
    edges = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        name = [n for n in zf.namelist() if n.endswith(".txt")][0]
        with zf.open(name) as fh:
            hdr = fh.readline().decode("utf-8", errors="ignore").rstrip("\n").split("\t")
            col = {h: i for i, h in enumerate(hdr)}
            i_ta = col.get("Organism ID Interactor A", col.get("Organism Interactor A"))
            i_tb = col.get("Organism ID Interactor B", col.get("Organism Interactor B"))
            i_sa = col.get("Official Symbol Interactor A")
            i_sb = col.get("Official Symbol Interactor B")
            i_ua = col.get("SWISS-PROT Accessions Interactor A")
            i_ub = col.get("SWISS-PROT Accessions Interactor B")
            for raw in fh:
                parts = raw.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                if len(parts) <= max(i_ta, i_tb, i_sa, i_sb):
                    continue
                if parts[i_ta] != taxid or parts[i_tb] != taxid:
                    continue
                u = None
                if i_ua is not None and i_ua < len(parts):
                    for tok in parts[i_ua].split("|"):
                        if tok in acc2i:
                            u = acc2i[tok]
                            break
                if u is None:
                    u = sym2i.get(parts[i_sa].upper())
                v = None
                if i_ub is not None and i_ub < len(parts):
                    for tok in parts[i_ub].split("|"):
                        if tok in acc2i:
                            v = acc2i[tok]
                            break
                if v is None:
                    v = sym2i.get(parts[i_sb].upper())
                if u is not None and v is not None and u != v:
                    edges.add((min(u, v), max(u, v)))
    return edges


def build_ppmi_svd(N: int, edges: np.ndarray, d_ch: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.concatenate([edges[:, 0], edges[:, 1]])
    v = np.concatenate([edges[:, 1], edges[:, 0]])
    A = coo_matrix((np.ones(len(u), dtype=np.float32), (u, v)), shape=(N, N)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    total = float(deg.sum())
    A_coo = A.tocoo()
    denom = np.maximum(deg[A_coo.row] * deg[A_coo.col], 1.0)
    ppmi = np.maximum(np.log(np.maximum((A_coo.data * total) / denom, 1e-12)), 0.0).astype(np.float32)
    M = coo_matrix((ppmi, (A_coo.row, A_coo.col)), shape=(N, N)).tocsr()
    k = min(d_ch, min(N - 2, 64))
    U, S, _ = svds(M, k=k, random_state=42)
    order = np.argsort(-S)
    U, S = U[:, order], S[order]
    E = (U * np.sqrt(np.maximum(S, 0.0))[None, :]).astype(np.float32)
    if E.shape[1] < d_ch:
        E = np.pad(E, ((0, 0), (0, d_ch - E.shape[1])))
    return E, (deg > 0).astype(np.float32), np.log1p(deg).astype(np.float32)


def main() -> None:
    t0 = time.time()
    out_npz = CACHE / "dense_fig2_fig3_all_v1.npz"
    if out_npz.exists():
        print(f"[20a] Cache already exists: {out_npz}", flush=True)
        return

    _spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
    assert _spec is not None and _spec.loader is not None
    mvp04 = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(mvp04)

    device = torch.device("cpu")
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    N = len(accs)
    del meta

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    tr_idx = np.where(cdf["split_cluster30"].to_numpy() == "train")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long()

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}
    del ppi22_df

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location="cpu", weights_only=False)

    # Lightweight HPA map (2 columns only!)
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
    del hpa

    rng = np.random.default_rng(42)
    rand_pairs = np.stack([rng.integers(0, N, 6000), rng.integers(0, N, 6000)], axis=1)
    rand_pairs = rand_pairs[rand_pairs[:, 0] != rand_pairs[:, 1]][:5000]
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
    del bp_edges

    corum_df = pd.read_csv(BIO / "corum_edges.txt", sep="\t", skiprows=[1], usecols=["source", "target"])
    cx_to_prots: Dict[str, List[int]] = {}
    for g, cx in zip(corum_df["source"].astype(str), corum_df["target"].astype(str)):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None:
            cx_to_prots.setdefault(cx, []).append(idx)
    del corum_df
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
    del corum_edges, cx_to_prots

    oc_ppi_df = pd.read_csv(BIO / "opencell_interactions.csv", usecols=["target_gene_name", "interactor_gene_name"])
    oc_edges = set()
    for a, b in zip(oc_ppi_df["target_gene_name"].astype(str), oc_ppi_df["interactor_gene_name"].astype(str)):
        u, v = hpa_g2i.get(a, gene_to_idx.get(a)), hpa_g2i.get(b, gene_to_idx.get(b))
        if u is not None and v is not None and u != v:
            e = (min(u, v), max(u, v))
            if e not in ppi22_set:
                oc_edges.add(e)
    oc_pairs = np.asarray(sorted(oc_edges), dtype=np.int64)
    del oc_ppi_df, oc_edges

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
    del cdf, cl_groups, par_list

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

    # Build biological masks needed for Panel H & Fig 3
    pw_ids_4 = ["R-HSA-6798695", "R-HSA-9752946", "R-HSA-212436", "R-HSA-983168"]
    pw_masks = np.zeros((4, N), dtype=bool)
    for pi, pid in enumerate(pw_ids_4):
        pw_masks[pi, pw_df.loc[pw_df["pathway_id"] == pid, "idx"].to_numpy()] = True
    del pw_df

    sub_df = pd.read_csv(BIO / "subcellular_location.tsv", sep="\t", usecols=["Gene name", "Main location", "Additional location"])
    loc_sets: Dict[int, set] = {}
    for g, ml, al in zip(sub_df["Gene name"].astype(str), sub_df["Main location"].fillna(""), sub_df["Additional location"].fillna("")):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None:
            loc_sets[idx] = {x.strip() for x in (str(ml) + ";" + str(al)).split(";") if x.strip()}
    del sub_df
    hpa_names = ["Mitochondria", "Nucleoplasm", "Plasma membrane", "Golgi apparatus"]
    hpa_masks = np.zeros((4, N), dtype=bool)
    for hi, oname in enumerate(hpa_names):
        hpa_masks[hi] = np.array([oname in loc_sets.get(i, set()) and len(loc_sets.get(i, set())) <= 2 for i in range(N)])
    del loc_sets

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
    del oc_df

    gtex = pd.read_csv(BIO / "rna_tissue_gtex.tsv", sep="\t", usecols=["Gene name", "Tissue", "nTPM"])
    tissues = sorted(gtex["Tissue"].unique())
    t_to_c = {t: i for i, t in enumerate(tissues)}
    gtex_mat = np.zeros((N, len(tissues)), dtype=np.float32)
    for g, t, val in zip(gtex["Gene name"].astype(str), gtex["Tissue"].astype(str), gtex["nTPM"].astype(float)):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None:
            gtex_mat[idx, t_to_c[t]] = max(gtex_mat[idx, t_to_c[t]], val)
    del gtex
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
    del gtex_mat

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

    corum_nodes = np.zeros(N, dtype=bool)
    corum_nodes[corum_pairs[:, 0]] = True
    corum_nodes[corum_pairs[:, 1]] = True
    plat6 = [
        (pw_masks[0], ~pw_masks[0]),
        (hpa_masks[0], hpa_masks[1]),
        (oc_mito_nucl, oc_loc_m & (~oc_mito_nucl)),
        (organ_masks[0], organ_masks[1]),
        (corum_nodes, ~corum_nodes),
        (cg_hi, cg_ar),
    ]
    print(f"[20a] Loaded all annotations & pairs (maxRSS={trim_mem():.0f} MB, {time.time()-t0:.1f}s)", flush=True)

    # Stream ALL 7 backbones ONE AT A TIME (single pass computes Fig. 2 AND Fig. 3 stats!)
    bbs_ord = ["saprot_650m", "saprot_35m", "protbert", "keap", "esm2_650m", "esm2_150m", "progen2_small"]
    bbs4 = ["esm2_150m", "progen2_small", "saprot_650m", "keap"]
    pair6 = [rand_pairs, ppi_sub, bp_pairs[:6000], corum_pairs[:6000], oc_pairs[:6000], par_pairs[:6000]]

    mat_b = np.zeros((7, 6), dtype=np.float32)
    cum_var_7 = np.zeros((7, 128), dtype=np.float32)
    pc64_energy_7 = np.zeros((7, 64), dtype=np.float32)
    esm_rem_mat = np.zeros((4, 7, 3), dtype=np.float32)
    mat_h_z = np.zeros((4, 6), dtype=np.float32)
    mat_h_gain = np.zeros((4, 6), dtype=np.float32)

    floor_s = d_pcs_s = saprot_gates = None
    saprot_leak_pg = saprot_leak_no = saprot_leak_ln = None
    saprot_scat = {}
    human_esm_adapter = None
    human_esm_scale = float(np.median(np.linalg.norm(sb["rel_embs"][:, 0, :].numpy()[sb["rel_mask"][:, 0].numpy() > 0], axis=1)))

    # Flagship indices
    flag_names = ["MYH10", "MYH2", "ABCA1", "ABCA4", "NDUFB3", "NDUFV1", "PPP2R5A", "SGO1", "BRCA1", "BARD1", "MRPL53", "MRPS18A", "PDZD8", "SRPRB"]
    flag_idx = np.array([gene_to_idx.get(g, -1) for g in flag_names], dtype=np.int64)

    def chunked_export(ad_m, h_seq_t, re_t, rm_t, dg_t, aux_d, chunk: int = 1024):
        N_tot, D_tot = h_seq_t.shape
        obs_m = rm_t > 0
        miss_m = ~obs_m
        in_g = (obs_m.sum(dim=1, keepdim=True) > 0).float()
        re_in = torch.where(miss_m.unsqueeze(-1), aux_d["pseudo_e"], re_t)
        rm_in = torch.where(miss_m, aux_d["pseudo_m"], rm_t)
        eff_sim = torch.where(obs_m.all(dim=1, keepdim=True), torch.ones((N_tot, 1)), aux_d["pseudo_sim"])
        cf_in = mvp04.compute_conf(obs_m.float(), dg_t * obs_m.float(), in_g, eff_sim)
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

    for bi, bk in enumerate(bbs_ord):
        h_t = torch.load(ROOT / f"data/embeddings_cache/{bk}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float()
        h_np = h_t.numpy()  # zero-copy view!
        mu = h_np[tr_idx].mean(axis=0, keepdims=True)
        for pi, pr in enumerate(pair6):
            mat_b[bi, pi] = float(np.median(cosine_pairs(h_np, pr, mu)))
        eigvals, eigvecs = chunked_cov_eigh(h_np[tr_idx], mu)
        cum = np.cumsum(eigvals) / max(float(np.sum(eigvals)), 1e-12)
        cum_var_7[bi, :min(128, len(cum))] = cum[:128]
        if len(cum) < 128:
            cum_var_7[bi, len(cum):] = 1.0
        V64 = eigvecs[:, :64].copy()
        del eigvals, eigvecs

        # Train ProtGraft with low-RAM batch_size=512 + chunked export!
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, batch_size=512, lam_orth=0.5)
        z_np, gates_np = chunked_export(ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, chunk=1024)
        d_np = z_np - h_np
        U32 = ad.top_pcs.numpy().copy()
        V64[:, :32] = U32
        proj = d_np @ V64
        e_pc = np.mean(proj ** 2, axis=0)
        e_tot = float(np.mean(np.sum(d_np ** 2, axis=1)))
        pc64_energy_7[bi] = (e_pc / max(e_tot, 1e-12)) * 100.0
        del proj

        if bk in bbs4:
            b4_i = bbs4.index(bk)
            fl_b = (h_np - mu) @ U32[:, :2]
            _, Vd = chunked_cov_eigh(d_np, d_np.mean(axis=0, keepdims=True))
            dp_b = (d_np - d_np.mean(axis=0, keepdims=True)) @ Vd[:, :4]
            del Vd
            for pi, (pm, nm) in enumerate(plat6):
                au_fl = max(z_auroc(fl_b[:, k], pm, nm) for k in range(2))
                aus_z = [z_auroc(dp_b[:, k], pm, nm) for k in range(4)]
                best_k = int(np.argmax(aus_z))
                X3 = np.column_stack([fl_b, dp_b[:, best_k]])
                X3 = (X3 - X3.mean(axis=0)) / np.maximum(X3.std(axis=0), 1e-6)
                w3 = X3[pm].mean(axis=0) - X3[nm].mean(axis=0)
                mat_h_z[b4_i, pi] = max(aus_z[best_k], z_auroc(X3 @ w3, pm, nm))
                mat_h_gain[b4_i, pi] = mat_h_z[b4_i, pi] - au_fl

            if bk == "saprot_650m":
                floor_s = ((fl_b - fl_b.mean(axis=0)) / np.maximum(fl_b.std(axis=0), 1e-6)).astype(np.float32)
                d_pcs_s = ((dp_b - dp_b.mean(axis=0)) / np.maximum(dp_b.std(axis=0), 1e-6)).astype(np.float32)
                saprot_gates = gates_np.astype(np.float32)
                # Scatter pair cosines for Fig 3g
                mu_zs = z_np[tr_idx].mean(axis=0, keepdims=True)
                for sk, spr in [
                    ("rand", rand_pairs[:1200]),
                    ("bp", bp_pairs[rng.choice(len(bp_pairs), min(1500, len(bp_pairs)), replace=False)]),
                    ("corum", corum_pairs[rng.choice(len(corum_pairs), min(1500, len(corum_pairs)), replace=False)]),
                    ("oc", oc_pairs[rng.choice(len(oc_pairs), min(1200, len(oc_pairs)), replace=False)]),
                    ("par", par_pairs[rng.choice(len(par_pairs), min(1500, len(par_pairs)), replace=False)]),
                ]:
                    saprot_scat[f"scat_{sk}_f"] = cosine_pairs(h_np, spr, mu)
                    saprot_scat[f"scat_{sk}_p"] = cosine_pairs(z_np, spr, mu_zs)
                fpairs = np.array([[gene_to_idx["ABCA1"], gene_to_idx["ABCA4"]],
                                   [gene_to_idx["MYH10"], gene_to_idx["MYH2"]],
                                   [gene_to_idx["NDUFB3"], gene_to_idx["NDUFV1"]]])
                saprot_scat["flag_f"] = cosine_pairs(h_np, fpairs, mu)
                saprot_scat["flag_p"] = cosine_pairs(z_np, fpairs, mu_zs)
                # U32 fold perturbation audit
                saprot_leak_pg = np.max(np.abs(d_np @ U32), axis=1).astype(np.float32)
                h_ln = (h_np - h_np.mean(axis=1, keepdims=True)) / np.maximum(h_np.std(axis=1, keepdims=True), 1e-6)
                h_ln *= np.linalg.norm(h_np, axis=1, keepdims=True) / np.maximum(np.linalg.norm(h_ln, axis=1, keepdims=True), 1e-6)
                saprot_leak_ln = np.max(np.abs((h_ln - h_np) @ U32), axis=1).astype(np.float32)
                del h_ln
                ad_no, aux_no = mvp04.train_stage1_adapter("M5_NoOrth", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, batch_size=512, lam_orth=0.0)
                z_no, _ = chunked_export(ad_no, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_no, chunk=1024)
                saprot_leak_no = np.max(np.abs((z_no - h_np) @ U32), axis=1).astype(np.float32)
                del ad_no, aux_no, z_no
            del fl_b, dp_b

        if bk == "esm2_150m":
            human_esm_adapter = ad
            rem7 = [rand_pairs, ppi_sub, bp_pairs[:6000], corum_pairs[:6000], oc_pairs[:6000], copw_pairs[:6000], par_pairs[:6000]]
            for pi, pr in enumerate(rem7):
                arr = cosine_pairs(h_np, pr, mu)
                esm_rem_mat[0, pi] = [np.median(arr), np.percentile(arr, 25), np.percentile(arr, 75)]
            h_ln = (h_np - h_np.mean(axis=1, keepdims=True)) / np.maximum(h_np.std(axis=1, keepdims=True), 1e-6)
            mu_ln = h_ln[tr_idx].mean(axis=0, keepdims=True)
            for pi, pr in enumerate(rem7):
                arr = cosine_pairs(h_ln, pr, mu_ln)
                esm_rem_mat[1, pi] = [np.median(arr), np.percentile(arr, 25), np.percentile(arr, 75)]
            del h_ln
            rel_flat = sb["rel_embs"].numpy().reshape(N, -1)
            h_cat = np.concatenate([h_np / max(np.std(h_np), 1e-6), rel_flat / max(np.std(rel_flat), 1e-6)], axis=1)
            mu_cat = h_cat[tr_idx].mean(axis=0, keepdims=True)
            for pi, pr in enumerate(rem7):
                arr = cosine_pairs(h_cat, pr, mu_cat)
                esm_rem_mat[2, pi] = [np.median(arr), np.percentile(arr, 25), np.percentile(arr, 75)]
            del h_cat, rel_flat
            mu_z = z_np[tr_idx].mean(axis=0, keepdims=True)
            for pi, pr in enumerate(rem7):
                arr = cosine_pairs(z_np, pr, mu_z)
                esm_rem_mat[3, pi] = [np.median(arr), np.percentile(arr, 25), np.percentile(arr, 75)]

        del h_t, z_np, d_np, aux, gates_np
        if bk != "esm2_150m":
            del ad
        print(f"  [{bi+1}/7 {bk}] PC1-32={pc64_energy_7[bi,:32].sum():.5f}%, PC33-64={pc64_energy_7[bi,32:].sum():.2f}% | maxRSS={trim_mem():.0f} MB ({time.time()-t0:.1f}s)", flush=True)

    # Zero-Retrain Cross-Species Yeast 3D Coordinates!
    ydf = pd.read_csv(BIO / "yeast_swissprot.tsv", sep="\t", usecols=["Entry", "Gene Names (primary)", "Sequence", "Gene Ontology (cellular component)"])
    ydf = ydf[ydf["Sequence"].notna() & (ydf["Sequence"].str.len() >= 20)].reset_index(drop=True)
    y_accs = ydf["Entry"].astype(str).tolist()
    y_syms = ydf["Gene Names (primary)"].fillna(ydf["Entry"]).astype(str).str.upper().tolist()
    Ny = len(y_accs)
    y_acc2i = {a: i for i, a in enumerate(y_accs)}
    y_sym2i = {}
    for i, s in enumerate(y_syms):
        for tok in s.split():
            y_sym2i.setdefault(tok, i)
    h_y = torch.load(BIO / "yeast_esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float()
    y_ppi22 = np.asarray(sorted(load_biogrid_taxid_edges(RAW_BG / "BIOGRID-MV-Physical-4.4.216.tab3.zip", "559292", y_sym2i, y_acc2i)), dtype=np.int64)
    d_ch = int(sb["rel_embs"].shape[-1])
    E_y0, m_y0, deg_y0 = build_ppmi_svd(Ny, y_ppi22, d_ch=d_ch)
    y_norm0 = float(np.median(np.linalg.norm(E_y0[m_y0 > 0], axis=1))) if (m_y0 > 0).any() else 1.0
    E_y0 = (E_y0 * (human_esm_scale / max(y_norm0, 1e-6))).astype(np.float32)
    rel_e_y = torch.zeros((Ny, 4, d_ch), dtype=torch.float32)
    rel_m_y = torch.zeros((Ny, 4), dtype=torch.float32)
    deg_y = torch.zeros((Ny, 4), dtype=torch.float32)
    rel_e_y[:, 0, :] = torch.from_numpy(E_y0)
    rel_m_y[:, 0] = torch.from_numpy(m_y0)
    deg_y[:, 0] = torch.from_numpy(deg_y0)
    hy_np = h_y.numpy()
    mu_y = hy_np.mean(axis=0, keepdims=True)
    _, Vy = chunked_cov_eigh(hy_np, mu_y)
    U32_y_np = Vy[:, :32].copy()
    U32_y = torch.from_numpy(U32_y_np)
    obs_y = rel_m_y > 0
    cf_y = mvp04.compute_conf(obs_y.float(), deg_y * obs_y.float(), (obs_y.sum(dim=1, keepdim=True) > 0).float(), torch.ones((Ny, 1)))
    dy_orth = np.empty_like(hy_np)
    human_esm_adapter.eval()
    with torch.no_grad():
        for s0 in range(0, Ny, 1024):
            s1 = min(Ny, s0 + 1024)
            out_y = human_esm_adapter(h_y[s0:s1], rel_e_y[s0:s1], rel_m_y[s0:s1], cf_y[s0:s1])
            dy_raw = out_y["h_final"] - h_y[s0:s1]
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

    ch_cnt = (sb["rel_mask"].numpy() > 0).sum(axis=1).astype(np.int8)
    corum_sub40 = corum_pairs[rng.choice(len(corum_pairs), 40, replace=False)]

    np.savez_compressed(
        out_npz,
        mat_b=mat_b, cum_var_7=cum_var_7, pc64_energy_7=pc64_energy_7, esm_rem_mat=esm_rem_mat,
        mat_h_z=mat_h_z, mat_h_gain=mat_h_gain,
        floor_s=floor_s, d_pcs_s=d_pcs_s, saprot_gates=saprot_gates, ch_cnt=ch_cnt,
        saprot_leak_pg=saprot_leak_pg, saprot_leak_no=saprot_leak_no, saprot_leak_ln=saprot_leak_ln,
        pw_masks=pw_masks, hpa_masks=hpa_masks, organ_masks=organ_masks, cg_hi=cg_hi, cg_ar=cg_ar,
        y_floor=y_floor, y_z=y_z, y_masks=y_masks,
        flag_idx=flag_idx, corum_sub40=corum_sub40,
        **saprot_scat,
    )
    print(f"[20a] SUCCESS! Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB) | peakRSS={trim_mem():.0f} MB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
