#!/usr/bin/env python3
"""
46b_ot26_cluster30_v83.py — Exact Table 1 / mvp04 Cluster30 Open Targets 2026 (0-Disease + Reactome v83)
and Reactome-19 subtree-masked (v83) evaluation across key backbones (3 seeds).
"""
from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
SNAPS_V83 = ROOT / "data/kg_snapshots_v83"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

spec24 = importlib.util.spec_from_file_location("orth24", str(ROOT / "scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py"))
orth24 = importlib.util.module_from_spec(spec24); spec24.loader.exec_module(orth24)
mvp04 = orth24.mvp04


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx = np.where(split_arr == "train")[0]
    va_idx = np.where(split_arr == "val")[0]
    te_idx = np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    # Exact Table 1 / 08_gnn_baselines Open Targets 2026 Cluster30 target matrices
    ot22 = pd.read_parquet(PROC / "channel_disease_ot_22.11.parquet")
    ot22_s = ot22[ot22["max_score"] >= 0.5]
    otd_s = pd.read_parquet(PROC / "labels_disease_ot_temporal_delta.parquet")
    otd_s = otd_s[otd_s["max_score"] >= 0.5]
    shared_dis = set(ot22_s["diseaseId"]) & set(otd_s["diseaseId"])
    top_dis = ot22_s[ot22_s["diseaseId"].isin(shared_dis)]["diseaseId"].value_counts().head(20).index.tolist()
    dis_to_c = {d: i for i, d in enumerate(top_dis)}
    Y_ot22 = np.zeros((N, 20), dtype=np.float32)
    s22 = ot22_s[ot22_s["diseaseId"].isin(dis_to_c)]
    Y_ot22[s22["uniprot_acc"].map(acc_to_idx).to_numpy(), s22["diseaseId"].map(dis_to_c).to_numpy()] = 1.0
    Y_ot26_new = np.zeros((N, 20), dtype=np.float32)
    sd26 = otd_s[otd_s["diseaseId"].isin(dis_to_c)]
    Y_ot26_new[sd26["uniprot_acc"].map(acc_to_idx).to_numpy(), sd26["diseaseId"].map(dis_to_c).to_numpy()] = 1.0
    Y_ot_comb = np.where(np.isin(np.arange(N), te_idx)[:, None], Y_ot26_new, Y_ot22)

    # Exact Reactome-19 target labels
    pw_df = pd.read_parquet(SNAPS / "pathway_subtree_masked/target_labels.parquet")
    pw_ids = sorted(pw_df["pathway_id"].unique().tolist())
    pw_to_c = {p: i for i, p in enumerate(pw_ids)}
    Y_pw = np.zeros((N, len(pw_ids)), dtype=np.float32)
    pw_f = pw_df[pw_df["uniprot_acc"].isin(acc_to_idx)]
    Y_pw[pw_f["uniprot_acc"].map(acc_to_idx).to_numpy(), pw_f["pathway_id"].map(pw_to_c).to_numpy()] = 1.0

    sb_nd_v83 = torch.load(SNAPS_V83 / "disease_cross_scale_v83/channels.pt", map_location=device, weights_only=False)
    sb_pw_v83 = torch.load(SNAPS_V83 / "pathway_subtree_masked_v83/channels.pt", map_location=device, weights_only=False)

    out = {"seeds": [42, 3407, 2026], "backbones": {}}
    for bb, emb_file in [
        ("saprot_35m", "saprot_35m_L1024.pt"),
        ("esm2_150m", "esm2_150m_L1024.pt"),
        ("progen2_small", "progen2_small_L1024.pt"),
        ("protbert", "protbert_L1024.pt"),
        ("keap", "keap_L1024.pt"),
        ("esm2_650m", "esm2_650m_L1024.pt"),
        ("saprot_650m", "saprot_650m_L1024.pt"),
        ("prott5_xl", "prott5_xl_L1024.pt"),
        ("esm2_3b", "esm2_3b_L1024.pt"),
    ]:
        raw_obj = torch.load(ROOT / "data/embeddings_cache" / emb_file, map_location="cpu", weights_only=False)
        h = (raw_obj["embeddings"] if isinstance(raw_obj, dict) else raw_obj).float().to(device)
        mu_tr = h[tr_idx_t].mean(dim=0)
        _, _, Vh = torch.linalg.svd((h[tr_idx_t] - mu_tr).float(), full_matrices=False)
        U32 = Vh[:32].T.contiguous()

        ot_frz, ot_pg, pw_frz, pw_pg = [], [], [], []
        for sd in [42, 3407, 2026]:
            ot_frz.append(mvp04.eval_multilabel_probe(h, Y_ot_comb, tr_idx, va_idx, te_idx, sd)["macro_auprc"])
            ad_d, aux_d = orth24.train_with_custom_basis(
                h, sb_nd_v83["rel_embs"], sb_nd_v83["rel_mask"], sb_nd_v83["degrees"],
                tr_idx_t, ppi22, custom_pcs=U32, seed=sd, epochs=30,
            )
            zd, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_d, h, sb_nd_v83["rel_embs"], sb_nd_v83["rel_mask"], sb_nd_v83["degrees"], aux_d, seed=sd)
            ot_pg.append(mvp04.eval_multilabel_probe(zd, Y_ot_comb, tr_idx, va_idx, te_idx, sd)["macro_auprc"])

            pw_frz.append(mvp04.eval_multilabel_probe(h, Y_pw, tr_idx, va_idx, te_idx, sd)["macro_auprc"])
            ad_p, aux_p = orth24.train_with_custom_basis(
                h, sb_pw_v83["rel_embs"], sb_pw_v83["rel_mask"], sb_pw_v83["degrees"],
                tr_idx_t, ppi22, custom_pcs=U32, seed=sd, epochs=30,
            )
            zp, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_p, h, sb_pw_v83["rel_embs"], sb_pw_v83["rel_mask"], sb_pw_v83["degrees"], aux_p, seed=sd)
            pw_pg.append(mvp04.eval_multilabel_probe(zp, Y_pw, tr_idx, va_idx, te_idx, sd)["macro_auprc"])

        out["backbones"][bb] = {
            "ot26_c30_frozen": round(float(np.mean(ot_frz)), 4),
            "ot26_c30_v83": round(float(np.mean(ot_pg)), 4),
            "react19_frozen": round(float(np.mean(pw_frz)), 4),
            "react19_v83": round(float(np.mean(pw_pg)), 4),
        }
        print(
            f"  [v83 C30 {bb:13s}] OT26: {out['backbones'][bb]['ot26_c30_frozen']:.4f} -> {out['backbones'][bb]['ot26_c30_v83']:.4f} | "
            f"React19: {out['backbones'][bb]['react19_frozen']:.4f} -> {out['backbones'][bb]['react19_v83']:.4f}",
            flush=True,
        )

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_p = RES / "reactome_v83_ot_react19_c30_v1.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[46b_v83_c30] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
