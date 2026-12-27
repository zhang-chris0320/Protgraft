#!/usr/bin/env python3
"""
46_run_reactome_v83_strict_temporal.py — Item 1 (P0):
Strict temporal cutoff rebuild using official Reactome v83 (released 2022-11-30;
last-modified 2022-12-09), paired with BioGRID v4.4.216 (2022) and dbPTM 2021,
with ZERO disease edges for clinical evaluation.

Produces:
  - data/processed/channel_reactome_v83.parquet
  - data/kg_snapshots_v83/{base_2022_v83, disease_cross_scale_v83, pathway_subtree_masked_v83}/channels.pt
  - results/reactome_v83_strict_temporal_v1.json:
      * Exact provenance & edge diff vs current snapshot
      * ClinVar 2026 (n=22,173, 0-Disease, 3 seeds + protein-clustered bootstrap B=1000) across all 9 backbones
      * Open Targets 2026 (20 traits, 0-Disease, 3 seeds) across all 9 backbones
      * AlphaMissense synergy (n=20,454 matched, 0-Disease, 3 seeds + bootstrap + FPR=0.10 rescues) on ESM-2 150M, SaProt 650M, ESM-2 3B
      * BioGRID '26 PPI (both_seen MRR@500) on ESM-2 150M, SaProt 650M, ESM-2 3B
"""
from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
RAW_V83 = ROOT / "data/raw/reactome_v83"
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
SNAPS_V83 = ROOT / "data/kg_snapshots_v83"
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ch03 = _load_mod("ch03", ROOT / "scripts/01_train/03_build_kg_channels.py")
ev06 = _load_mod("ev06", ROOT / "scripts/04_clinical_and_3d_structure/06_eval_clinvar_bioplex_stats.py")
orth24 = _load_mod("orth24", ROOT / "scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py")
mvp04 = orth24.mvp04


def parse_reactome_v83(valid_accs: Set[str]):
    u2r_path = RAW_V83 / "UniProt2Reactome_v83.txt"
    rel_path = RAW_V83 / "ReactomePathwaysRelation_v83.txt"
    df = pd.read_csv(
        u2r_path,
        sep="\t",
        header=None,
        names=["uniprot_acc", "pathway_id", "url", "pathway_name", "evidence", "species"],
        dtype=str,
        low_memory=False,
    )
    df = df[df["species"].str.contains("Homo sapiens", na=False)]
    df["uniprot_acc"] = df["uniprot_acc"].str.split("-").str[0].str.strip()
    df = df[df["uniprot_acc"].isin(valid_accs)]
    df = df[df["pathway_id"].str.startswith("R-HSA-", na=False)]
    edges = df[["uniprot_acc", "pathway_id", "pathway_name", "evidence"]].drop_duplicates().reset_index(drop=True)

    parents: Dict[str, Set[str]] = defaultdict(set)
    children: Dict[str, Set[str]] = defaultdict(set)
    rdf = pd.read_csv(rel_path, sep="\t", header=None, names=["parent", "child"], dtype=str)
    for p, c in zip(rdf["parent"], rdf["child"]):
        if str(p).startswith("R-HSA-") and str(c).startswith("R-HSA-"):
            children[p].add(c)
            parents[c].add(p)
    return edges, parents, children


def get_subtree_excised(target_ids: Set[str], parents: Dict[str, Set[str]], children: Dict[str, Set[str]]) -> Set[str]:
    excised = set(target_ids)
    # Ancestors
    q = deque(target_ids)
    while q:
        cur = q.popleft()
        for pa in parents.get(cur, ()):
            if pa not in excised:
                excised.add(pa); q.append(pa)
    # Descendants
    q = deque(target_ids)
    while q:
        cur = q.popleft()
        for ch in children.get(cur, ()):
            if ch not in excised:
                excised.add(ch); q.append(ch)
    return excised


def build_v83_snapshots(meta: pd.DataFrame, acc_to_idx: Dict[str, int]):
    N = len(meta)
    valid_accs = set(acc_to_idx.keys())
    edges_v83, parents_v83, children_v83 = parse_reactome_v83(valid_accs)
    edges_v83.to_parquet(PROC / "channel_reactome_v83.parquet", index=False)

    # Compare with existing current snapshot
    edges_cur = pd.read_parquet(PROC / "channel_reactome.parquet")
    cur_pairs = set(zip(edges_cur["uniprot_acc"], edges_cur["pathway_id"]))
    v83_pairs = set(zip(edges_v83["uniprot_acc"], edges_v83["pathway_id"]))
    overlap = len(cur_pairs & v83_pairs)
    print(
        f"[Reactome v83 (2022-11-30)] edges={len(edges_v83):,}, pathways={edges_v83['pathway_id'].nunique():,}, "
        f"proteins={edges_v83['uniprot_acc'].nunique():,} | vs current ({len(edges_cur):,} edges): "
        f"overlap={overlap:,}, removed_post2022={len(cur_pairs - v83_pairs):,}",
        flush=True,
    )

    # Build 64d PPMI-SVD Reactome v83 channel (full)
    r_idx = edges_v83["uniprot_acc"].map(acc_to_idx).to_numpy()
    mat_r_full = ch03.build_bipartite(r_idx, edges_v83["pathway_id"].tolist(), N, min_col_deg=3)
    e_r_full, m_r_full, d_r_full = ch03.ppmi_svd(mat_r_full, ch03.DIM)

    # Also build subtree-masked Reactome v83 for the same 19 target pathways
    pw_lbl = pd.read_parquet(SNAPS / "pathway_subtree_masked/target_labels.parquet")
    target_ids = set(pw_lbl["pathway_id"].unique())
    excised_v83 = get_subtree_excised(target_ids, parents_v83, children_v83)
    edges_v83_mask = edges_v83[~edges_v83["pathway_id"].isin(excised_v83)].reset_index(drop=True)
    rm_idx = edges_v83_mask["uniprot_acc"].map(acc_to_idx).to_numpy()
    mat_r_mask = ch03.build_bipartite(rm_idx, edges_v83_mask["pathway_id"].tolist(), N, min_col_deg=3)
    e_r_mask, m_r_mask, d_r_mask = ch03.ppmi_svd(mat_r_mask, ch03.DIM)

    # Reuse exact identical pre-2022 PPI (BioGRID v4.4.216), PTM (dbPTM 2021), Disease (OT 22.11) channels
    sb_base = torch.load(SNAPS / "base_2022/channels.pt", map_location="cpu", weights_only=False)
    sb_nd = torch.load(SNAPS / "disease_cross_scale/channels.pt", map_location="cpu", weights_only=False)

    SNAPS_V83.mkdir(parents=True, exist_ok=True)
    for name, src_sb, er, mr, dr in [
        ("base_2022_v83", sb_base, e_r_full, m_r_full, d_r_full),
        ("disease_cross_scale_v83", sb_nd, e_r_full, m_r_full, d_r_full),
        ("pathway_subtree_masked_v83", sb_base, e_r_mask, m_r_mask, d_r_mask),
    ]:
        out_dir = SNAPS_V83 / name
        out_dir.mkdir(parents=True, exist_ok=True)
        re = src_sb["rel_embs"].clone()
        rm = src_sb["rel_mask"].clone()
        dg = src_sb["degrees"].clone()
        re[:, 1] = torch.from_numpy(er).float()
        rm[:, 1] = torch.from_numpy(mr).float()
        dg[:, 1] = torch.from_numpy(dr).float()
        torch.save({"rel_embs": re, "rel_mask": rm, "degrees": dg}, out_dir / "channels.pt")

    prov = {
        "reactome_release": "v83 (2022-11-30; archive timestamp 2022-12-09)",
        "v83_edges": int(len(edges_v83)),
        "v83_pathways": int(edges_v83["pathway_id"].nunique()),
        "v83_proteins": int(edges_v83["uniprot_acc"].nunique()),
        "v83_kept_svd_cols": int(mat_r_full.shape[1]),
        "v83_subtree_excised_pathways": int(len(excised_v83)),
        "v83_subtree_masked_edges": int(len(edges_v83_mask)),
        "current_snapshot_edges": int(len(edges_cur)),
        "overlap_edges": int(overlap),
        "post2022_edges_removed": int(len(cur_pairs - v83_pairs)),
        "v83_only_edges": int(len(v83_pairs - cur_pairs)),
    }
    return prov


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[46_v83] Running on {device}", flush=True)

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N = len(accs)

    prov = build_v83_snapshots(meta, acc_to_idx)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx = np.where(split_arr == "train")[0]
    va_idx = np.where(split_arr == "val")[0]
    te_idx = np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)
    te_mask_t = torch.from_numpy(split_arr == "test").bool().to(device)
    all_mask_t = torch.ones(N, dtype=torch.bool, device=device)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    ppid_df = pd.read_parquet(PROC / "labels_ppi_temporal_delta.parquet")
    rng_q = np.random.default_rng(42)
    b_df = ppid_df[ppid_df["regime"] == "both_seen"]
    if len(b_df) > 2000:
        b_df = b_df.iloc[rng_q.choice(len(b_df), 2000, replace=False)]
    u_df = ppid_df[ppid_df["regime"] == "one_unseen"]
    one_u = np.where(u_df["src_in_2022"].to_numpy() == 0, u_df["src"].map(acc_to_idx).to_numpy(), u_df["dst"].map(acc_to_idx).to_numpy())
    one_v = np.where(u_df["src_in_2022"].to_numpy() == 0, u_df["dst"].map(acc_to_idx).to_numpy(), u_df["src"].map(acc_to_idx).to_numpy())
    ppi_queries = {
        "biogrid_both_seen": np.stack([b_df["src"].map(acc_to_idx).to_numpy(), b_df["dst"].map(acc_to_idx).to_numpy()], axis=1),
        "biogrid_one_unseen": np.stack([one_u, one_v], axis=1),
    }

    # ClinVar 2022 & 2026 features
    pdf = pd.read_parquet(PROC / "proteins.parquet")
    seq_map = dict(zip(pdf["uniprot_acc"], pdf["sequence"]))
    len_map = {a: len(s) for a, s in seq_map.items()}
    clin22 = pd.read_parquet(PROC / "labels_clinvar_2022_2star.parquet")
    clin22 = clin22[clin22["uniprot_acc"].isin(acc_to_idx)].reset_index(drop=True)
    clind = pd.read_parquet(PROC / "labels_clinvar_temporal_delta_2star.parquet")
    clind = clind[clind["uniprot_acc"].isin(acc_to_idx)].reset_index(drop=True)
    llr_map = ev06.compute_or_load_wt_marginal_llr(clin22, clind, seq_map, device)
    vf22 = ev06.encode_variant_features(clin22, len_map, llr_map)
    vfd = ev06.encode_variant_features(clind, len_map, llr_map)
    yd_all = clind["label"].to_numpy().astype(np.int32)
    gd_all = clind["uniprot_acc"].to_numpy()

    # AlphaMissense matched subset
    am_df = pd.read_parquet(BIO / "clinvar_alphamissense.parquet")
    am_lookup = {(uid, pv): float(sc) for uid, pv, sc in zip(am_df["uniprot_id"], am_df["protein_variant"], am_df["am_pathogenicity"])}
    del am_df
    def lookup_am(df):
        vals = np.full(len(df), np.nan, dtype=np.float32)
        for i, (acc, ref, pos, alt) in enumerate(zip(df["uniprot_acc"], df["aa_ref"], df["aa_pos"], df["aa_alt"])):
            r1, a1 = ev06.norm_aa(ref), ev06.norm_aa(alt)
            if r1 and a1:
                sc = am_lookup.get((acc, f"{r1}{int(pos)}{a1}"))
                if sc is not None: vals[i] = sc
        return vals
    am22 = lookup_am(clin22); am26 = lookup_am(clind)
    m22 = np.isfinite(am22); m26 = np.isfinite(am26)
    clin22_m = clin22[m22].reset_index(drop=True)
    clind_m = clind[m26].reset_index(drop=True)
    am22_m, am26_m = am22[m22].astype(np.float32), am26[m26].astype(np.float32)
    vf22_am = np.concatenate([vf22[m22], am22_m[:, None]], axis=1)
    vfd_am = np.concatenate([vfd[m26], am26_m[:, None]], axis=1)
    y26_m = clind_m["label"].to_numpy().astype(np.int32)
    g26_m = clind_m["uniprot_acc"].to_numpy()

    # Open Targets 2022 -> 2026 (identical 20 shared diseases, score >= 0.5)
    ot22 = pd.read_parquet(PROC / "channel_disease_ot_22.11.parquet")
    ot22_s = ot22[ot22["max_score"] >= 0.5]
    otd = pd.read_parquet(PROC / "labels_disease_ot_temporal_delta.parquet")
    otd_s = otd[otd["max_score"] >= 0.5]
    shared_dis = set(ot22_s["diseaseId"]) & set(otd_s["diseaseId"])
    top_dis = ot22_s[ot22_s["diseaseId"].isin(shared_dis)]["diseaseId"].value_counts().head(20).index.tolist()
    dis_to_c = {d: i for i, d in enumerate(top_dis)}
    Y_ot22 = np.zeros((N, 20), dtype=np.float32)
    s22 = ot22_s[ot22_s["diseaseId"].isin(dis_to_c)]
    Y_ot22[s22["uniprot_acc"].map(acc_to_idx).to_numpy(), s22["diseaseId"].map(dis_to_c).to_numpy()] = 1.0
    Y_ot26 = np.zeros((N, 20), dtype=np.float32)
    sd26 = otd_s[otd_s["diseaseId"].isin(dis_to_c)]
    Y_ot26[sd26["uniprot_acc"].map(acc_to_idx).to_numpy(), sd26["diseaseId"].map(dis_to_c).to_numpy()] = 1.0

    def eval_ot26(z_emb: torch.Tensor, seed: int) -> List[float]:
        mvp04.set_seed(seed)
        mu = z_emb[tr_idx].mean(dim=0, keepdim=True)
        sd = z_emb[tr_idx].std(dim=0, keepdim=True).clamp_min(1e-5)
        X_tr = (z_emb[tr_idx] - mu) / sd
        X_va = (z_emb[va_idx] - mu) / sd
        X_all = (z_emb - mu) / sd
        y_tr = torch.from_numpy(Y_ot22[tr_idx]).float().to(device)
        y_va = Y_ot22[va_idx]
        pos_c = y_tr.sum(dim=0).clamp_min(1.0)
        pos_w = ((len(tr_idx) - pos_c) / pos_c).clamp(1.0, 25.0)
        clf = torch.nn.Linear(X_tr.size(1), 20).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
        best_v, best_st = -1.0, None
        for ep in range(120):
            clf.train()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(clf(X_tr), y_tr, pos_weight=pos_w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if (ep + 1) % 10 == 0:
                clf.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(clf(X_va)).cpu().numpy()
                m = float(np.mean([average_precision_score(y_va[:, c], pv[:, c]) for c in range(20) if y_va[:, c].sum() > 0]))
                if m > best_v:
                    best_v = m; best_st = {k: v.detach().clone() for k, v in clf.state_dict().items()}
        clf.load_state_dict(best_st); clf.eval()
        with torch.no_grad():
            pa = torch.sigmoid(clf(X_all)).cpu().numpy()
        return [float(average_precision_score(Y_ot26[Y_ot22[:, c] < 0.5, c], pa[Y_ot22[:, c] < 0.5, c])) for c in range(20)]

    sb_nd_v83 = torch.load(SNAPS_V83 / "disease_cross_scale_v83/channels.pt", map_location=device, weights_only=False)
    sb_base_v83 = torch.load(SNAPS_V83 / "base_2022_v83/channels.pt", map_location=device, weights_only=False)
    assert float(sb_nd_v83["rel_mask"][:, 3].sum()) == 0.0, "Disease channel must be zero!"

    backbones = [
        ("saprot_35m", "saprot_35m_L1024.pt"),
        ("esm2_150m", "esm2_150m_L1024.pt"),
        ("progen2_small", "progen2_small_L1024.pt"),
        ("protbert", "protbert_L1024.pt"),
        ("keap", "keap_L1024.pt"),
        ("esm2_650m", "esm2_650m_L1024.pt"),
        ("saprot_650m", "saprot_650m_L1024.pt"),
        ("prott5_xl", "prott5_xl_L1024.pt"),
        ("esm2_3b", "esm2_3b_L1024.pt"),
    ]
    am_bbs = {"esm2_150m", "saprot_650m", "esm2_3b"}
    seeds = [42, 3407, 2026]

    bb_results = {}
    am_v83_results = {}

    for bb, emb_file in backbones:
        raw_obj = torch.load(ROOT / "data/embeddings_cache" / emb_file, map_location="cpu", weights_only=False)
        h = (raw_obj["embeddings"] if isinstance(raw_obj, dict) else raw_obj).float().to(device)
        mu_tr = h[tr_idx_t].mean(dim=0)
        _, _, Vh = torch.linalg.svd((h[tr_idx_t] - mu_tr).float(), full_matrices=False)
        U32 = Vh[:32].T.contiguous()

        b0_cv_au, pg_cv_au, b0_cv_ps, pg_cv_ps = [], [], [], []
        b0_ot_aps, pg_ot_aps = [], []
        b0_ppi_l, pg_ppi_l = [], []
        frz_am_ps, pg_am_ps = [], []

        for sd in seeds:
            # Frozen clinical baselines
            r_b0 = ev06.eval_clinvar_probe(h, h, vf22, clin22, vfd, clind, acc_to_idx, seed=sd)
            b0_cv_au.append(r_b0["temporal_all_obs"]["auroc"])
            b0_cv_ps.append(r_b0["_preds"]["temp_obs"])
            b0_ot_aps.append(eval_ot26(h, sd))

            # ProtGraft on strictly pre-2022-12 0-Disease + Reactome v83 KG
            ad, aux = orth24.train_with_custom_basis(
                h, sb_nd_v83["rel_embs"], sb_nd_v83["rel_mask"], sb_nd_v83["degrees"],
                tr_idx_t, ppi22, custom_pcs=U32, seed=sd, epochs=30,
            )
            z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h, sb_nd_v83["rel_embs"], sb_nd_v83["rel_mask"], sb_nd_v83["degrees"], aux, seed=sd)
            z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h, sb_nd_v83["rel_embs"], sb_nd_v83["rel_mask"], sb_nd_v83["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=sd)

            r_pg = ev06.eval_clinvar_probe(z_obs, z_cold, vf22, clin22, vfd, clind, acc_to_idx, seed=sd)
            pg_cv_au.append(r_pg["temporal_all_obs"]["auroc"])
            pg_cv_ps.append(r_pg["_preds"]["temp_obs"])
            pg_ot_aps.append(eval_ot26(z_obs, sd))

            if bb in am_bbs:
                r_fam = ev06.eval_clinvar_probe(h, h, vf22_am, clin22_m, vfd_am, clind_m, acc_to_idx, seed=sd)
                r_pam = ev06.eval_clinvar_probe(z_obs, z_cold, vf22_am, clin22_m, vfd_am, clind_m, acc_to_idx, seed=sd)
                frz_am_ps.append(r_fam["_preds"]["temp_obs"])
                pg_am_ps.append(r_pam["_preds"]["temp_obs"])

                # Also verify BioGRID '26 PPI with Reactome v83 base_2022_v83
                ad_b, aux_b = orth24.train_with_custom_basis(
                    h, sb_base_v83["rel_embs"], sb_base_v83["rel_mask"], sb_base_v83["degrees"],
                    tr_idx_t, ppi22, custom_pcs=U32, seed=sd, epochs=30,
                )
                zb_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h, sb_base_v83["rel_embs"], sb_base_v83["rel_mask"], sb_base_v83["degrees"], aux_b, seed=sd)
                zb_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h, sb_base_v83["rel_embs"], sb_base_v83["rel_mask"], sb_base_v83["degrees"], aux_b, force_zero_graph_mask=all_mask_t, seed=sd)
                pr_b0 = mvp04.train_ppi_scorer_and_eval(h, h, ppi22, ppi_queries, sd)
                pr_pg = mvp04.train_ppi_scorer_and_eval(zb_obs, zb_cold, ppi22, ppi_queries, sd)
                b0_ppi_l.append(pr_b0["biogrid_both_seen"]["mrr"])
                pg_ppi_l.append(pr_pg["biogrid_both_seen"]["mrr"])

        boot_cv = ev06.protein_clustered_bootstrap(yd_all, gd_all, np.mean(b0_cv_ps, axis=0), np.mean(pg_cv_ps, axis=0), n_boot=1000, seed=42)
        ot_b0_m = np.mean(b0_ot_aps, axis=0)
        ot_pg_m = np.mean(pg_ot_aps, axis=0)
        bb_results[bb] = {
            "clinvar26_frozen_mean": round(float(np.mean(b0_cv_au)), 4),
            "clinvar26_frozen_sd": round(float(np.std(b0_cv_au)), 4),
            "clinvar26_v83_mean": round(float(np.mean(pg_cv_au)), 4),
            "clinvar26_v83_sd": round(float(np.std(pg_cv_au)), 4),
            "clinvar26_v83_bootstrap": boot_cv,
            "ot26_frozen_macro_auprc": round(float(np.mean(ot_b0_m)), 4),
            "ot26_v83_macro_auprc": round(float(np.mean(ot_pg_m)), 4),
            "ot26_traits_improved": int((ot_pg_m > ot_b0_m).sum()),
            "ot26_per_trait_frozen": [round(float(x), 4) for x in ot_b0_m],
            "ot26_per_trait_v83": [round(float(x), 4) for x in ot_pg_m],
        }
        if b0_ppi_l:
            bb_results[bb]["ppi26_both_frozen"] = round(float(np.mean(b0_ppi_l)), 4)
            bb_results[bb]["ppi26_both_v83"] = round(float(np.mean(pg_ppi_l)), 4)

        print(
            f"  [v83 {bb:13s}] ClinVar26: {bb_results[bb]['clinvar26_frozen_mean']:.4f} -> {bb_results[bb]['clinvar26_v83_mean']:.4f} "
            f"(boot Δ={boot_cv['delta_auroc']:+.4f}, p={boot_cv['p_value']:.4f}) | "
            f"OT26: {bb_results[bb]['ot26_frozen_macro_auprc']:.4f} -> {bb_results[bb]['ot26_v83_macro_auprc']:.4f} "
            f"({bb_results[bb]['ot26_traits_improved']}/20 up)"
            + (f" | PPI26: {bb_results[bb]['ppi26_both_frozen']:.4f}->{bb_results[bb]['ppi26_both_v83']:.4f}" if b0_ppi_l else ""),
            flush=True,
        )

        if bb in am_bbs:
            p_fam = np.mean(frz_am_ps, axis=0)
            p_pam = np.mean(pg_am_ps, axis=0)
            boot_am = ev06.protein_clustered_bootstrap(y26_m, g26_m, p_fam, p_pam, n_boot=1000, seed=42)
            boot_vs_solo = ev06.protein_clustered_bootstrap(y26_m, g26_m, am26_m, p_pam, n_boot=1000, seed=42)
            neg_m, pos_m = (y26_m == 0), (y26_m == 1)
            thr_am = float(np.quantile(am26_m[neg_m], 0.90))
            thr_pam = float(np.quantile(p_pam[neg_m], 0.90))
            thr_fam = float(np.quantile(p_fam[neg_m], 0.90))
            am_miss = pos_m & (am26_m < thr_am)
            am_v83_results[bb] = {
                "frz_am_auroc": round(float(roc_auc_score(y26_m, p_fam)), 4),
                "pg_v83_am_auroc": round(float(roc_auc_score(y26_m, p_pam)), 4),
                "pg_v83_am_auprc": round(float(average_precision_score(y26_m, p_pam)), 4),
                "boot_vs_frz_am": boot_am,
                "boot_vs_am_solo": boot_vs_solo,
                "am_miss_n_at_fpr10": int(am_miss.sum()),
                "rescued_by_frz_am": int((am_miss & (p_fam >= thr_fam)).sum()),
                "rescued_by_pg_v83_am": int((am_miss & (p_pam >= thr_pam)).sum()),
            }
            print(
                f"    [v83 AM+PG {bb}] AM+Frz={am_v83_results[bb]['frz_am_auroc']:.4f} -> AM+PG_v83={am_v83_results[bb]['pg_v83_am_auroc']:.4f} "
                f"(p={boot_am['p_value']:.4f}; vs AM solo Δ={boot_vs_solo['delta_auroc']:+.4f}, p={boot_vs_solo['p_value']:.4f}) | "
                f"Rescued {am_v83_results[bb]['rescued_by_pg_v83_am']}/{am_v83_results[bb]['am_miss_n_at_fpr10']}",
                flush=True,
            )

    out = {
        "provenance": prov,
        "seeds": seeds,
        "top20_ot_diseases": top_dis,
        "backbones": bb_results,
        "alphamissense_v83_synergy": am_v83_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = RES / "reactome_v83_strict_temporal_v1.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[46_v83] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
