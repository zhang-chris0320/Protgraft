#!/usr/bin/env python3
"""
40_run_sota_ontoprotein_am_saprot35m.py — External SOTA Comparisons & Missing Table 1 Cell:
  1. 3-way Matched-420M Pair B: ProtBERT (No KG) vs KeAP (+KG) vs OntoProtein (zjunlp/OntoProtein, +GO KG)
     vs ProtBERT+ProtGraft vs OntoProtein+ProtGraft across <30% Cluster30 biology, PPI '26, CKA32, & ClinVar '26.
  2. AlphaMissense vs ProtGraft Synergy on ClinVar 2026 (n=22,173, 2+ Star, 0-Disease KG):
     Standalone AlphaMissense, AM+Frozen, AM+ProtGraft (ESM-2 150M & 3D SaProt 650M),
     protein-clustered bootstrap p-values, FPR=0.10 false-negative rescue, and 53-gene audit.
  3. SaProt 35M ClinVar 2026 (3 seeds + bootstrap) to complete 9/9 Table 1 cells.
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
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

_spec04 = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
mvp04 = importlib.util.module_from_spec(_spec04); _spec04.loader.exec_module(mvp04)

_spec06 = importlib.util.spec_from_file_location("ev06", str(ROOT / "scripts/04_clinical_and_3d_structure/06_eval_clinvar_bioplex_stats.py"))
ev06 = importlib.util.module_from_spec(_spec06); _spec06.loader.exec_module(ev06)

_spec24 = importlib.util.spec_from_file_location("orth24", str(ROOT / "scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py"))
orth24 = importlib.util.module_from_spec(_spec24); _spec24.loader.exec_module(orth24)

_spec38b = importlib.util.spec_from_file_location("ab38b", str(ROOT / "scripts/02_geometry_and_ablations/38b_run_cross_bb_orth_ablation.py"))
ab38b = importlib.util.module_from_spec(_spec38b); _spec38b.loader.exec_module(ab38b)


def load_emb(fn: str, device: torch.device) -> torch.Tensor:
    obj = torch.load(ROOT / "data/embeddings_cache" / fn, map_location="cpu", weights_only=False)
    t = obj["embeddings"] if isinstance(obj, dict) else obj
    return t.float().to(device)


def run_420m_sota_pair_b(ds: Dict, sb: Dict, df22, dfd, vf22, vfd, acc_to_idx: Dict[str, int], device: torch.device) -> Dict:
    print("\n[40_Part1] Running 3-way Matched-420M Pair B (ProtBERT vs KeAP vs OntoProtein vs +ProtGraft)...", flush=True)
    is_tr, is_te = ds["is_tr"], ds["is_te"]
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)
    te_mask_t = torch.from_numpy(is_te).bool().to(device)
    m_tm, m_gr, m_cg = np.isfinite(ds["meltome_tm"]), np.isfinite(ds["gravy"]), (ds["cg_hi_vs_ar"] >= 0)
    Y_gomf, gomf_mask = ds["Y_gomf"], ds["gomf_mask"]

    models = [
        ("ProtBERT_420M", "protbert_L1024.pt"),
        ("KeAP_420M", "keap_L1024.pt"),
        ("OntoProtein_420M", "ontoprotein_L1024.pt"),
    ]
    sb_nodis = torch.load(SNAPS / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)
    out = {}
    for mname, fn in models:
        h_t = load_emb(fn, device)
        h_np = h_t.cpu().numpy()
        mu_tr = h_t[tr_idx_t].mean(dim=0)
        _, _, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
        U32 = Vh[:32].T.contiguous()
        fp_tm_p = orth24.fit_frozen_ridge(h_np[is_tr & m_tm], ds["meltome_tm"][is_tr & m_tm])
        fp_gr_p = orth24.fit_frozen_ridge(h_np[is_tr & m_gr], ds["gravy"][is_tr & m_gr])

        # Train ProtGraft on base_2022 (for biology/PPI) and 0-disease (for ClinVar '26)
        ad, aux = orth24.train_with_custom_basis(h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ds["ppi22"], custom_pcs=U32, seed=42, epochs=30)
        z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
        z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=42)

        ad_nd, aux_nd = orth24.train_with_custom_basis(h_t, sb_nodis["rel_embs"], sb_nodis["rel_mask"], sb_nodis["degrees"], tr_idx_t, ds["ppi22"], custom_pcs=U32, seed=42, epochs=30)
        z_cv_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_nd, h_t, sb_nodis["rel_embs"], sb_nodis["rel_mask"], sb_nodis["degrees"], aux_nd, seed=42)
        z_cv_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_nd, h_t, sb_nodis["rel_embs"], sb_nodis["rel_mask"], sb_nodis["degrees"], aux_nd, force_zero_graph_mask=te_mask_t, seed=42)

        for tag, zo, zc, zcv_o, zcv_c in [
            (f"{mname}_Frozen", h_t, h_t, h_t, h_t),
            (f"{mname}+ProtGraft", z_obs, z_cold, z_cv_obs, z_cv_cold),
        ]:
            geom = mvp04.geometry_diagnostics(h_t, zo, tr_idx_t)
            zn = zo.cpu().numpy(); zcn = zc.cpu().numpy()
            mu_z = zn[is_tr].mean(axis=0)
            go_obs = orth24.eval_multilabel(zn, Y_gomf, is_tr & gomf_mask, is_te & gomf_mask)["macro_auprc"]
            mu_g, sd_g, W_g, b_g = orth24._gpu_logreg_fit(zn[is_tr & gomf_mask], Y_gomf[is_tr & gomf_mask], l2=5.0)
            p_gc = orth24._gpu_logreg_pred(mu_g, sd_g, W_g, b_g, zcn[is_te & gomf_mask])
            go_cold = round(float(np.mean([
                average_precision_score(Y_gomf[is_te & gomf_mask, c], p_gc[:, c])
                for c in range(50) if Y_gomf[is_tr & gomf_mask, c].sum() >= 10 and Y_gomf[is_te & gomf_mask, c].sum() >= 5
            ])), 4)
            oc = orth24.eval_multilabel(zn, ds["Y_oc_sub"], is_tr & ds["oc_sub_m"], is_te & ds["oc_sub_m"])["macro_auprc"]
            cg = orth24.eval_binary(zn, ds["cg_hi_vs_ar"], is_tr & m_cg, is_te & m_cg)["auroc"]
            cor = orth24.eval_pair_auroc(zn, mu_z, ds["corum_sample"], ds["neg_pairs"])
            gtau = orth24.eval_regression(zn, ds["gtex_tau"], is_tr & np.isfinite(ds["gtex_tau"]), is_te & np.isfinite(ds["gtex_tau"]))["spearman"]
            ppi = orth24.eval_mrr500(zn, mu_z, ds["ppi26_edges"])
            tm_r2 = orth24.eval_with_frozen_ridge(*fp_tm_p, zn[is_te & m_tm], ds["meltome_tm"][is_te & m_tm])["r2"]
            gr_r2 = orth24.eval_with_frozen_ridge(*fp_gr_p, zn[is_te & m_gr], ds["gravy"][is_te & m_gr])["r2"]
            cv_res = ev06.eval_clinvar_probe(zcv_o, zcv_c, vf22, df22, vfd, dfd, acc_to_idx, seed=42)
            out[tag] = {
                "cka_top32": round(float(geom["cka_top32_pcs"]), 4),
                "centered_self_cos": round(float(geom["centered_self_cos_med"]), 4),
                "legacy_tm_r2": tm_r2, "legacy_gravy_r2": gr_r2,
                "gomf_obs": go_obs, "gomf_cold": go_cold, "ppi26_mrr": ppi,
                "opencell_auprc": oc, "clingen_auroc": cg, "corum_auroc": cor, "gtex_tau": gtau,
                "clinvar26_auroc": cv_res["temporal_all_obs"]["auroc"],
            }
            print(f"  {tag:28s}: CKA={out[tag]['cka_top32']:.3f} TmR2={tm_r2:.2f} GO={go_obs:.3f} Cold={go_cold:.3f} PPI={ppi:.3f} OC={oc:.3f} CG={cg:.3f} CV26={out[tag]['clinvar26_auroc']:.3f}", flush=True)
    return out


def run_alphamissense_and_saprot35m(df22, dfd, vf22, vfd, acc_to_idx: Dict[str, int], device: torch.device) -> Dict:
    print("\n[40_Part2] Matching AlphaMissense onto ClinVar '22 + '26 + running SaProt 35M ClinVar '26...", flush=True)
    am_df = pd.read_parquet(BIO / "clinvar_alphamissense.parquet")
    am_lookup = {
        (uid, pv): float(sc)
        for uid, pv, sc in zip(am_df["uniprot_id"], am_df["protein_variant"], am_df["am_pathogenicity"])
    }
    del am_df

    def lookup_am(df: pd.DataFrame):
        vals = np.full(len(df), np.nan, dtype=np.float32)
        for i, (acc, ref, pos, alt) in enumerate(zip(df["uniprot_acc"], df["aa_ref"], df["aa_pos"], df["aa_alt"])):
            r1 = ev06.norm_aa(ref); a1 = ev06.norm_aa(alt)
            if r1 and a1:
                sc = am_lookup.get((acc, f"{r1}{int(pos)}{a1}"))
                if sc is not None:
                    vals[i] = sc
        return vals

    am22 = lookup_am(df22)
    am26 = lookup_am(dfd)
    m22 = np.isfinite(am22)
    m26 = np.isfinite(am26)
    print(f"  AlphaMissense coverage: ClinVar '22 = {m22.sum():,}/{len(df22):,} ({100*m22.mean():.1f}%), ClinVar '26 = {m26.sum():,}/{len(dfd):,} ({100*m26.mean():.1f}%)", flush=True)

    # Filter to exact matched subset for apples-to-apples AlphaMissense vs ProtGraft vs AM+ProtGraft!
    df22_m = df22[m22].reset_index(drop=True)
    dfd_m = dfd[m26].reset_index(drop=True)
    am22_m = am22[m22].astype(np.float32)
    am26_m = am26[m26].astype(np.float32)
    # Add AlphaMissense score as 1 extra column (47-d) vs baseline (46-d)!
    vf22_base = vf22[m22]
    vfd_base = vfd[m26]
    vf22_am = np.concatenate([vf22_base, am22_m[:, None]], axis=1)
    vfd_am = np.concatenate([vfd_base, am26_m[:, None]], axis=1)
    # Also standalone AM + 1D trivial constant feature for calibration
    vf22_am_only = am22_m[:, None]
    vfd_am_only = am26_m[:, None]

    y26 = dfd_m["label"].to_numpy().astype(np.int32)
    g26 = dfd_m["uniprot_acc"].to_numpy()

    am_solo_auroc = float(roc_auc_score(y26, am26_m))
    am_solo_auprc = float(average_precision_score(y26, am26_m))
    fpr_am, tpr_am, _ = roc_curve(y26, am26_m)
    am_tpr_at_10 = float(np.interp(0.10, fpr_am, tpr_am))
    print(f"  AlphaMissense standalone (n={len(y26):,}): AUROC={am_solo_auroc:.4f}, AUPRC={am_solo_auprc:.4f}, TPR@FPR=0.10={am_tpr_at_10:.4f}", flush=True)

    sb_nd = torch.load(SNAPS / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)
    is_tr = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")["split_cluster30"].to_numpy() == "train"
    is_te = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")["split_cluster30"].to_numpy() == "test"
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)
    te_mask_t = torch.from_numpy(is_te).bool().to(device)
    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    # Evaluate AM + Frozen vs AM + ProtGraft on ESM-2 150M & SaProt 650M across 3 seeds
    seeds = [42, 3407, 2026]
    am_synergy = {
        "n_total_26": int(len(dfd)), "n_am_matched_26": int(len(dfd_m)),
        "match_pct_26": round(float(100 * m26.mean()), 2),
        "am_standalone": {"auroc": round(am_solo_auroc, 4), "auprc": round(am_solo_auprc, 4), "tpr_fpr10": round(am_tpr_at_10, 4)},
        "backbones": {},
    }

    preds_cache = {"y26": y26, "g26": g26, "am_raw": am26_m}
    for bk, fn in [("esm2_150m", "esm2_150m_L1024.pt"), ("saprot_650m", "saprot_650m_L1024.pt"), ("esm2_3b", "esm2_3b_L1024.pt")]:
        h_t = load_emb(fn, device)
        mu_tr = h_t[tr_idx_t].mean(dim=0)
        _, _, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
        U32 = Vh[:32].T.contiguous()

        seed_probs = {"frz_noam": [], "pg_noam": [], "frz_am": [], "pg_am": []}
        for sd in seeds:
            ad, aux = orth24.train_with_custom_basis(h_t, sb_nd["rel_embs"], sb_nd["rel_mask"], sb_nd["degrees"], tr_idx_t, ppi22, custom_pcs=U32, seed=sd, epochs=30)
            z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb_nd["rel_embs"], sb_nd["rel_mask"], sb_nd["degrees"], aux, seed=sd)
            z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb_nd["rel_embs"], sb_nd["rel_mask"], sb_nd["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=sd)

            for lbl, zo, zc, v2, vd in [
                ("frz_noam", h_t, h_t, vf22_base, vfd_base),
                ("pg_noam",  z_obs, z_cold, vf22_base, vfd_base),
                ("frz_am",   h_t, h_t, vf22_am, vfd_am),
                ("pg_am",    z_obs, z_cold, vf22_am, vfd_am),
            ]:
                r = ev06.eval_clinvar_probe(zo, zc, v2, df22_m, vd, dfd_m, acc_to_idx, seed=sd)
                seed_probs[lbl].append(r["_preds"]["temp_obs"])

        ens = {k: np.mean(v, axis=0) for k, v in seed_probs.items()}
        boot_noam = ev06.protein_clustered_bootstrap(y26, g26, ens["frz_noam"], ens["pg_noam"], n_boot=1000, seed=42)
        boot_am = ev06.protein_clustered_bootstrap(y26, g26, ens["frz_am"], ens["pg_am"], n_boot=1000, seed=42)
        boot_pg_vs_am = ev06.protein_clustered_bootstrap(y26, g26, am26_m, ens["pg_am"], n_boot=1000, seed=42)

        # FPR=0.10 rescue analysis: variants missed by standalone AlphaMissense vs rescued by AM+ProtGraft!
        neg_m = (y26 == 0); pos_m = (y26 == 1)
        thr_am = float(np.quantile(am26_m[neg_m], 0.90))
        thr_pg_am = float(np.quantile(ens["pg_am"][neg_m], 0.90))
        thr_fr_am = float(np.quantile(ens["frz_am"][neg_m], 0.90))
        am_miss = pos_m & (am26_m < thr_am)
        resc_by_fr_am = int((am_miss & (ens["frz_am"] >= thr_fr_am)).sum())
        resc_by_pg_am = int((am_miss & (ens["pg_am"] >= thr_pg_am)).sum())
        resc_by_pg_only = int((am_miss & (ens["pg_noam"] >= float(np.quantile(ens["pg_noam"][neg_m], 0.90)))).sum())
        preds_cache[f"{bk}_pg_am"] = ens["pg_am"]
        preds_cache[f"{bk}_frz_am"] = ens["frz_am"]
        preds_cache[f"{bk}_pg_noam"] = ens["pg_noam"]

        am_synergy["backbones"][bk] = {
            "frz_noam_auroc": round(float(roc_auc_score(y26, ens["frz_noam"])), 4),
            "pg_noam_auroc": round(float(roc_auc_score(y26, ens["pg_noam"])), 4),
            "frz_am_auroc": round(float(roc_auc_score(y26, ens["frz_am"])), 4),
            "pg_am_auroc": round(float(roc_auc_score(y26, ens["pg_am"])), 4),
            "pg_am_auprc": round(float(average_precision_score(y26, ens["pg_am"])), 4),
            "boot_noam": boot_noam,
            "boot_am": boot_am,
            "boot_pgam_vs_amsolo": boot_pg_vs_am,
            "am_miss_n_at_fpr10": int(am_miss.sum()),
            "rescued_by_frz_am": resc_by_fr_am,
            "rescued_by_pg_am": resc_by_pg_am,
            "rescued_by_pg_noam": resc_by_pg_only,
        }
        print(
            f"  [{bk}] Frz={am_synergy['backbones'][bk]['frz_noam_auroc']:.4f} PG={am_synergy['backbones'][bk]['pg_noam_auroc']:.4f} | "
            f"AM+Frz={am_synergy['backbones'][bk]['frz_am_auroc']:.4f} -> AM+PG={am_synergy['backbones'][bk]['pg_am_auroc']:.4f} "
            f"(p={boot_am['p_value']:.4f}, +PG vs AMsolo Δ={boot_pg_vs_am['delta_auroc']:+.4f} p={boot_pg_vs_am['p_value']:.4f}) | "
            f"AM_miss={int(am_miss.sum())} -> Rescued AM+PG={resc_by_pg_am}",
            flush=True,
        )

    # Also complete SaProt 35M ClinVar 2026 on FULL 22,173 dataset for Table 1 (zero '---'!)
    print("\n[40_Part3] Completing SaProt 35M ClinVar 2026 (full n=22,173, 3 seeds + bootstrap)...", flush=True)
    h35 = load_emb("saprot_35m_L1024.pt", device)
    mu35 = h35[tr_idx_t].mean(dim=0)
    _, _, Vh35 = torch.linalg.svd((h35[tr_idx_t] - mu35).float(), full_matrices=False)
    U32_35 = Vh35[:32].T.contiguous()
    s35_f_aurocs, s35_p_aurocs, p35_f, p35_p = [], [], [], []
    for sd in seeds:
        ad, aux = orth24.train_with_custom_basis(h35, sb_nd["rel_embs"], sb_nd["rel_mask"], sb_nd["degrees"], tr_idx_t, ppi22, custom_pcs=U32_35, seed=sd, epochs=30)
        z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h35, sb_nd["rel_embs"], sb_nd["rel_mask"], sb_nd["degrees"], aux, seed=sd)
        z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h35, sb_nd["rel_embs"], sb_nd["rel_mask"], sb_nd["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=sd)
        rf = ev06.eval_clinvar_probe(h35, h35, vf22, df22, vfd, dfd, acc_to_idx, seed=sd)
        rp = ev06.eval_clinvar_probe(z_obs, z_cold, vf22, df22, vfd, dfd, acc_to_idx, seed=sd)
        s35_f_aurocs.append(rf["temporal_all_obs"]["auroc"]); s35_p_aurocs.append(rp["temporal_all_obs"]["auroc"])
        p35_f.append(rf["_preds"]["temp_obs"]); p35_p.append(rp["_preds"]["temp_obs"])
    boot35 = ev06.protein_clustered_bootstrap(
        dfd["label"].to_numpy().astype(np.int32), dfd["uniprot_acc"].to_numpy(),
        np.mean(p35_f, axis=0), np.mean(p35_p, axis=0), n_boot=1000, seed=42,
    )
    saprot35_full = {
        "frozen_mean": round(float(np.mean(s35_f_aurocs)), 4),
        "frozen_sd": round(float(np.std(s35_f_aurocs)), 4),
        "protgraft_mean": round(float(np.mean(s35_p_aurocs)), 4),
        "protgraft_sd": round(float(np.std(s35_p_aurocs)), 4),
        "bootstrap": boot35,
    }
    print(f"  [SaProt 35M full] {saprot35_full['frozen_mean']:.3f} -> {saprot35_full['protgraft_mean']:.3f} (boot Δ={boot35['delta_auroc']:+.4f}, p={boot35['p_value']:.4f})", flush=True)

    np.savez_compressed(RES / "alphamissense_synergy_probs_v1.npz", **preds_cache)
    return am_synergy, saprot35_full


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    len_map = {a: int(l) for a, l in zip(meta["uniprot_acc"], meta["length"])}
    seqs = orth24.load_fasta(PROC / "proteins_clean.fasta")

    df22 = pd.read_parquet(PROC / "labels_clinvar_2022_2star.parquet")
    dfd = pd.read_parquet(PROC / "labels_clinvar_temporal_delta_2star.parquet")
    llr_map = ev06.compute_or_load_wt_marginal_llr(df22, dfd, seqs, device)
    vf22 = ev06.encode_variant_features(df22, len_map, llr_map)
    vfd = ev06.encode_variant_features(dfd, len_map, llr_map)

    ds = ab38b.load_shared_datasets()
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)

    pair_b_3way = run_420m_sota_pair_b(ds, sb, df22, dfd, vf22, vfd, acc_to_idx, device)
    am_syn, sap35 = run_alphamissense_and_saprot35m(df22, dfd, vf22, vfd, acc_to_idx, device)

    out = {"pair_b_3way_ontoprotein": pair_b_3way, "alphamissense_synergy": am_syn, "saprot_35m_clinvar26": sap35, "elapsed_s": round(time.time() - t0, 1)}
    out_p = RES / "sota_ontoprotein_am_saprot35m_v1.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[40_SOTA] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
