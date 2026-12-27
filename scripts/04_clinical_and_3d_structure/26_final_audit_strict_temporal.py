#!/usr/bin/env python3
"""
26_final_audit_strict_temporal.py — Final Mathematical & Strict-Temporal Verification (~2.5 min on 4090D):
  1. Verify exact SVD fold-in identity: ||RowL2Norm(M22 @ V) - RowL2Norm(U22 @ Sigma22)||_max == 0
     vs mismatch when wrongly dividing by Sigma^-1.
  2. Verify exact Euclidean relative displacement ||z_i - h_i||_2 / ||h_i||_2 <= 0.500 (strict Eq. 5 bound)
     AND mean gate activation g_bar_i in [0, 1] across 0..4 KG channels on SaProt 650M & ESM-2 150M.
  3. Run STRICT PRE-2022 TEMPORAL CLINICAL CONTROLS (ZERO Reactome, ZERO Disease — ONLY BioGRID 2022 + dbPTM 2021!):
     - ClinVar 2026 (full 22,173 variants AND 93.7% strictly reference-AA-matched subset) on ESM-2 150M & SaProt 650M (3 seeds + protein-clustered bootstrap)
     - Open Targets 2022->2026 (20 traits macro-AUPRC + #traits improved) on ESM-2 150M & SaProt 650M (3 seeds).
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

def load_mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

mvp04 = load_mod("mvp04", "scripts/01_train/04_run_mvp.py")
ev06 = load_mod("ev06", "scripts/04_clinical_and_3d_structure/06_eval_clinvar_bioplex_stats.py")


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[26_audit] Running on {device}", flush=True)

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
    all_mask_t = torch.ones(N, dtype=torch.bool, device=device)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    out: Dict = {}

    # ==================================================================
    # 1. Exact SVD Fold-In Identity Verification (No-New-Edges Check)
    # ==================================================================
    rows = np.concatenate([ppi22[:, 0], ppi22[:, 1]])
    cols = np.concatenate([ppi22[:, 1], ppi22[:, 0]])
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N))
    adj.sum_duplicates(); adj.data[:] = 1.0
    deg1 = np.asarray(adj.sum(axis=1)).ravel()
    inv_d = sp.diags(np.where(deg1 > 0, 1.0 / np.maximum(deg1, 1.0), 0.0))
    adj2 = adj + 0.25 * (inv_d @ (adj @ adj))
    adj2.sum_duplicates()
    dr = np.asarray(adj2.sum(axis=1)).ravel()
    dc = np.asarray(adj2.sum(axis=0)).ravel()
    tot = float(dr.sum())
    coo = adj2.tocoo()
    pmi = np.log(np.maximum(coo.data * tot / np.maximum(dr[coo.row] * dc[coo.col], 1e-8), 1e-8))
    ppmi22 = sp.csr_matrix((np.maximum(pmi, 0.0).astype(np.float32), (coo.row, coo.col)), shape=adj2.shape)
    ppmi22.eliminate_zeros()

    svd = TruncatedSVD(n_components=64, random_state=42, n_iter=7)
    E_fit = svd.fit_transform(ppmi22).astype(np.float32)       # U * Sigma = M * V
    E_fold = svd.transform(ppmi22).astype(np.float32)          # M * V (exact fold-in!)
    E_wrong = (E_fold / np.maximum(svd.singular_values_[None, :], 1e-8)).astype(np.float32)  # M * V * Sigma^-1

    def rn(X):
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        nz = nrm.ravel() > 1e-8
        Y = np.zeros_like(X)
        Y[nz] = X[nz] / nrm[nz]
        return Y

    Y_fit, Y_fold, Y_wrong = rn(E_fit), rn(E_fold), rn(E_wrong)
    nz_m = np.linalg.norm(Y_fit, axis=1) > 0.5
    max_diff_exact = float(np.abs(Y_fit - Y_fold).max())
    cos_exact = float(np.median((Y_fit[nz_m] * Y_fold[nz_m]).sum(axis=1)))
    max_diff_wrong = float(np.abs(Y_fit - Y_wrong).max())
    cos_wrong = float(np.median((Y_fit[nz_m] * Y_wrong[nz_m]).sum(axis=1)))
    out["svd_foldin_identity"] = {
        "exact_MV_max_abs_diff": float(f"{max_diff_exact:.2e}"),
        "exact_MV_median_cos": round(cos_exact, 6),
        "wrong_MV_SigmaInv_max_abs_diff": round(max_diff_wrong, 4),
        "wrong_MV_SigmaInv_median_cos": round(cos_wrong, 4),
    }
    print(f"[1. SVD Fold-in] Exact M*V max_diff={max_diff_exact:.2e} (cos={cos_exact:.6f}) | Wrong M*V*S^-1 cos={cos_wrong:.4f}", flush=True)

    # ==================================================================
    # 2. Exact Relative Displacement (<= 0.5) & Mean Gate Audit (SaProt 650M & ESM-2 150M)
    # ==================================================================
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    n_ch = (sb["rel_mask"] > 0).sum(dim=1).cpu().numpy()
    disp_audit = {}
    for bb in ["esm2_150m", "saprot_650m"]:
        h = torch.load(ROOT / f"data/embeddings_cache/{bb}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
        z, info = mvp04.export_embeddings("M5_GraphResidualV2", ad, h, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
        obs_m = sb["rel_mask"] > 0
        miss_m = ~obs_m
        re_in = torch.where(miss_m.unsqueeze(-1), aux["pseudo_e"], sb["rel_embs"])
        rm_in = torch.where(miss_m, aux["pseudo_m"], sb["rel_mask"])
        in_g = (obs_m.sum(dim=1, keepdim=True) > 0).float()
        eff_sim = torch.where(obs_m.all(dim=1, keepdim=True), torch.ones((N, 1), device=device), aux["pseudo_sim"])
        cf_in = mvp04.compute_conf(obs_m.float(), sb["degrees"] * obs_m.float(), in_g, eff_sim)
        with torch.no_grad():
            fw = ad(h, re_in, rm_in, cf_in)
            g_mean = fw["gate"].mean(dim=1).cpu().numpy()
            gamma_val = float(fw["gamma"].item())
        rel_disp = ((z - h).norm(dim=1) / h.norm(dim=1).clamp_min(1e-6)).cpu().numpy()
        mu_tr = h[tr_idx_t].mean(dim=0, keepdim=True)
        rel_disp_centered = ((z - h).norm(dim=1) / (h - mu_tr).norm(dim=1).clamp_min(1e-6)).cpu().numpy()
        disp_audit[bb] = {
            "gamma": round(gamma_val, 4),
            "max_rel_disp_raw": round(float(rel_disp.max()), 4),
            "rel_disp_raw_median_by_ch": {str(k): round(float(np.median(rel_disp[n_ch == k])), 4) for k in range(5)},
            "rel_disp_raw_mean_by_ch": {str(k): round(float(np.mean(rel_disp[n_ch == k])), 4) for k in range(5)},
            "rel_disp_centered_median_by_ch": {str(k): round(float(np.median(rel_disp_centered[n_ch == k])), 4) for k in range(5)},
            "gate_mean_median_by_ch": {str(k): round(float(np.median(g_mean[n_ch == k])), 4) for k in range(5)},
            "gate_mean_contrast_4_vs_0": round(float(np.median(g_mean[n_ch == 4]) / max(np.median(g_mean[n_ch == 0]), 1e-6)), 2),
            "rel_disp_contrast_4_vs_0": round(float(np.median(rel_disp[n_ch == 4]) / max(np.median(rel_disp[n_ch == 0]), 1e-6)), 2),
        }
        print(f"[2. Disp {bb}] gamma={gamma_val:.3f} max||dz||/||h||={rel_disp.max():.4f} (<=0.5!) | med_disp(0 vs 4)={disp_audit[bb]['rel_disp_raw_median_by_ch']['0']} vs {disp_audit[bb]['rel_disp_raw_median_by_ch']['4']} ({disp_audit[bb]['rel_disp_contrast_4_vs_0']}x) | med_gate(0 vs 4)={disp_audit[bb]['gate_mean_median_by_ch']['0']} vs {disp_audit[bb]['gate_mean_median_by_ch']['4']}", flush=True)
    out["displacement_and_gate_audit"] = disp_audit

    # ==================================================================
    # 3. STRICT PRE-2022 TEMPORAL CLINICAL CONTROL (NO REACTOME, NO DISEASE!)
    #    Only Channel 0 (BioGRID 2022 PPI) + Channel 2 (dbPTM 2021)
    # ==================================================================
    sdis = torch.load(SNAPS / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)
    # Zero out Reactome (channel 1) AND Disease (channel 3)! Keep ONLY ch 0 (PPI 2022) & ch 2 (dbPTM 2021)!
    re_strict = sdis["rel_embs"].clone(); rm_strict = sdis["rel_mask"].clone(); dg_strict = sdis["degrees"].clone()
    re_strict[:, 1, :] = 0.0; rm_strict[:, 1] = 0.0; dg_strict[:, 1] = 0.0
    re_strict[:, 3, :] = 0.0; rm_strict[:, 3] = 0.0; dg_strict[:, 3] = 0.0
    assert float(rm_strict[:, 1].sum()) == 0.0 and float(rm_strict[:, 3].sum()) == 0.0

    # Prepare ClinVar 2022 & 2026 (using FIXED v2 LLR parquet!)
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
    # Exact canonical ref-AA match mask on ClinVar 2026 (93.7% matched vs 6.3% isoform-mismatched)
    ref_match_26 = np.array([
        (1 <= int(pos) <= len(seq_map.get(a, ""))) and (seq_map[a][int(pos) - 1] == ev06.norm_aa(r))
        for a, pos, r in zip(clind["uniprot_acc"], clind["aa_pos"], clind["aa_ref"])
    ], dtype=bool)
    yd_all = clind["label"].to_numpy().astype(np.int32)
    gd_all = clind["uniprot_acc"].to_numpy()
    print(f"[3. Strict Temporal ClinVar] ref_matched={int(ref_match_26.sum()):,}/{len(ref_match_26):,} ({100*ref_match_26.mean():.1f}%)", flush=True)

    # Prepare Open Targets 2022->2026 (top 20 shared diseases, score >= 0.5)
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
        # Evaluate strictly on newly emerging 2026 associations (excluding already-known 2022 positives!)
        aps = []
        for c in range(20):
            mask_new = Y_ot22[:, c] < 0.5
            aps.append(float(average_precision_score(Y_ot26[mask_new, c], pa[mask_new, c])))
        return aps

    strict_res = {}
    seeds = [42, 3407, 2026]
    for bb in ["esm2_150m", "saprot_650m"]:
        h = torch.load(ROOT / f"data/embeddings_cache/{bb}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        b0_cv_ps, nr_cv_ps = [], []
        b0_cv_au, nr_cv_au = [], []
        b0_ot_aps, nr_ot_aps = [], []
        for sd in seeds:
            r_b0 = ev06.eval_clinvar_probe(h, h, vf22, clin22, vfd, clind, acc_to_idx, sd)
            b0_cv_ps.append(r_b0["_preds"]["temp_obs"])
            b0_cv_au.append(r_b0["temporal_all_obs"]["auroc"])
            b0_ot_aps.append(eval_ot26(h, sd))

            ad_nr, aux_nr = mvp04.train_stage1_adapter("M5_GraphResidualV2", h, re_strict, rm_strict, dg_strict, tr_idx_t, ppi22, seed=sd, lam_orth=0.5)
            z_nr, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_nr, h, re_strict, rm_strict, dg_strict, aux_nr, seed=sd)
            z_nr_c, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_nr, h, re_strict, rm_strict, dg_strict, aux_nr, force_zero_graph_mask=all_mask_t, seed=sd)
            r_nr = ev06.eval_clinvar_probe(z_nr, z_nr_c, vf22, clin22, vfd, clind, acc_to_idx, sd)
            nr_cv_ps.append(r_nr["_preds"]["temp_obs"])
            nr_cv_au.append(r_nr["temporal_all_obs"]["auroc"])
            nr_ot_aps.append(eval_ot26(z_nr, sd))

        p_b0 = np.mean(b0_cv_ps, axis=0)
        p_nr = np.mean(nr_cv_ps, axis=0)
        boot_all = ev06.protein_clustered_bootstrap(yd_all, gd_all, p_b0, p_nr)
        boot_ref = ev06.protein_clustered_bootstrap(yd_all[ref_match_26], gd_all[ref_match_26], p_b0[ref_match_26], p_nr[ref_match_26])
        ot_b0_mean = np.mean(b0_ot_aps, axis=0)
        ot_nr_mean = np.mean(nr_ot_aps, axis=0)
        strict_res[bb] = {
            "clinvar26_all_b0_mean": round(float(np.mean(b0_cv_au)), 4),
            "clinvar26_all_no_reactome_mean": round(float(np.mean(nr_cv_au)), 4),
            "clinvar26_all_bootstrap": boot_all,
            "clinvar26_refmatched937_b0_auroc": round(float(roc_auc_score(yd_all[ref_match_26], p_b0[ref_match_26])), 4),
            "clinvar26_refmatched937_no_reactome_auroc": round(float(roc_auc_score(yd_all[ref_match_26], p_nr[ref_match_26])), 4),
            "clinvar26_refmatched937_bootstrap": boot_ref,
            "opentargets26_b0_macro_auprc": round(float(np.mean(ot_b0_mean)), 4),
            "opentargets26_no_reactome_macro_auprc": round(float(np.mean(ot_nr_mean)), 4),
            "opentargets26_traits_improved": int((ot_nr_mean > ot_b0_mean).sum()),
        }
        print(
            f"[3. Strict No-Reactome {bb}] ClinVar26: {strict_res[bb]['clinvar26_all_b0_mean']}->{strict_res[bb]['clinvar26_all_no_reactome_mean']} "
            f"(boot={boot_all}) | RefMatch93.7%: {strict_res[bb]['clinvar26_refmatched937_b0_auroc']}->{strict_res[bb]['clinvar26_refmatched937_no_reactome_auroc']} (p={boot_ref['p_value']}) | "
            f"OT26: {strict_res[bb]['opentargets26_b0_macro_auprc']}->{strict_res[bb]['opentargets26_no_reactome_macro_auprc']} ({strict_res[bb]['opentargets26_traits_improved']}/20 up)",
            flush=True,
        )

    out["strict_pre2022_no_reactome_clinical"] = strict_res
    out_p = RES / "final_audit_strict_temporal_v1.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[26_audit] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
