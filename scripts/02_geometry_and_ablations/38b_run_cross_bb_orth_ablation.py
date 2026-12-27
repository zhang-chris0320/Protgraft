#!/usr/bin/env python3
"""
38b_run_cross_bb_orth_ablation.py — Cross-Backbone Subspace-Identity & Rank-Sensitivity Audit
Tests whether the k=32 optimum and superiority over No-Orth / Random-32 / Bottom-32 / EqualNorm-RandDir
generalize across a 4x embedding-dimension span and three distinct pLM paradigms:
  - ESM-2 150M  (MLM 1D,   d = 640)   [re-verified / loaded from orth_necessity_ablation_v1.json]
  - SaProt 650M (3D AF2,   d = 1,280)
  - ESM-2 3B    (MLM 3.0B, d = 2,560)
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
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

_spec24 = importlib.util.spec_from_file_location("orth24", str(ROOT / "scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py"))
assert _spec24 is not None and _spec24.loader is not None
orth24 = importlib.util.module_from_spec(_spec24)
_spec24.loader.exec_module(orth24)
mvp04 = orth24.mvp04


def load_shared_datasets():
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx = {}
    for i, g in enumerate(genes):
        gene_to_idx.setdefault(g, i)
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr, is_te = (split_arr == "train"), (split_arr == "test")

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}

    ppi26_df = pd.read_parquet(PROC / "labels_ppi_temporal_delta.parquet")
    ppi26_both = ppi26_df[ppi26_df["regime"] == "both_seen"]
    ppi26_edges = np.stack([ppi26_both["src"].map(acc_to_idx).to_numpy(), ppi26_both["dst"].map(acc_to_idx).to_numpy()], axis=1)

    go_df = pd.read_parquet(PROC / "labels_go_experimental.parquet")
    go_df = go_df[go_df["aspect"] == "F"]
    top50_go = go_df["go_id"].value_counts().head(50).index.tolist()
    go2c = {g: i for i, g in enumerate(top50_go)}
    Y_gomf = np.zeros((N, 50), dtype=np.int32)
    go_f = go_df[go_df["go_id"].isin(go2c) & go_df["uniprot_acc"].isin(acc_to_idx)]
    Y_gomf[go_f["uniprot_acc"].map(acc_to_idx).to_numpy(), go_f["go_id"].map(go2c).to_numpy()] = 1
    gomf_mask = Y_gomf.sum(axis=1) > 0

    seqs = orth24.load_fasta(PROC / "proteins_clean.fasta")
    seq_to_idx = {s: acc_to_idx[a] for a, s in seqs.items() if a in acc_to_idx}
    gravy = np.full(N, np.nan, dtype=np.float32)
    for a, s in seqs.items():
        if a in acc_to_idx and len(s) > 0:
            gravy[acc_to_idx[a]] = float(np.mean([orth24.KD.get(ch, 0.0) for ch in s]))

    tm_vals: Dict[int, List[float]] = {}
    for fn in ["meltome_human.csv", "meltome_human_cell.csv"]:
        fp = BIO / fn
        if fp.exists() and fp.stat().st_size > 1000:
            mdf = pd.read_csv(fp)
            if "sequence" in mdf.columns and "target" in mdf.columns:
                for sq, val in zip(mdf["sequence"].astype(str), mdf["target"]):
                    if sq in seq_to_idx and pd.notna(val):
                        tm_vals.setdefault(seq_to_idx[sq], []).append(float(val))
    meltome_tm = np.array([float(np.mean(tm_vals[i])) if i in tm_vals else np.nan for i in range(N)], dtype=np.float32)

    hpa = pd.read_csv(BIO / "proteinatlas.tsv", sep="\t", low_memory=False)
    is_membrane = np.full(N, -1, dtype=np.int32)
    hpa_g2i: Dict[str, int] = {}
    for _, row in hpa.iterrows():
        idx = None
        for u in str(row.get("Uniprot", "")).split(","):
            u = u.strip()
            if u in acc_to_idx:
                idx = acc_to_idx[u]; break
        g_raw = str(row.get("Gene", ""))
        if idx is None and g_raw in gene_to_idx:
            idx = gene_to_idx[g_raw]
        if idx is None: continue
        if g_raw: hpa_g2i[g_raw] = idx
        pc = str(row.get("Protein class", ""))
        if "Predicted membrane proteins" in pc: is_membrane[idx] = 1
        elif "Predicted intracellular proteins" in pc or "Predicted secreted proteins" in pc: is_membrane[idx] = 0

    oc_loc = pd.read_csv(BIO / "opencell_localization.csv")
    oc_cnt: Dict[str, int] = {}; oc_plocs: Dict[int, List[str]] = {}
    for _, row in oc_loc.iterrows():
        idx = hpa_g2i.get(str(row["target_name"]).strip(), gene_to_idx.get(str(row["target_name"]).strip()))
        if idx is None: continue
        raw = ";".join([str(row.get(c, "")) for c in ["annotations_grade_3", "annotations_grade_2"] if pd.notna(row.get(c))])
        locs = [x.strip().lower() for x in raw.split(";") if x.strip()]
        if locs:
            oc_plocs[idx] = list(set(locs))
            for l in oc_plocs[idx]: oc_cnt[l] = oc_cnt.get(l, 0) + 1
    top8 = [k for k, _ in sorted(oc_cnt.items(), key=lambda x: -x[1])[:8]]
    o2c = {l: i for i, l in enumerate(top8)}
    Y_oc_sub = np.zeros((N, len(top8)), dtype=np.int32); oc_sub_m = np.zeros(N, dtype=bool)
    for idx, locs in oc_plocs.items():
        oc_sub_m[idx] = True
        for l in locs:
            if l in o2c: Y_oc_sub[idx, o2c[l]] = 1

    gn = pd.read_csv(BIO / "gnomad_v4.1_constraint.tsv", sep="\t", low_memory=False)
    gn_c = gn[gn["mane_select"].astype(str).str.lower() == "true"] if "mane_select" in gn.columns else gn
    if len(gn_c) < 10000 and "canonical" in gn.columns:
        gn_c = gn[gn["canonical"].astype(str).str.lower() == "true"]
    gn_loeuf = np.full(N, np.nan, dtype=np.float32)
    lc = "lof.oe_ci.upper" if "lof.oe_ci.upper" in gn_c.columns else "lof.oe"
    for _, row in gn_c.iterrows():
        idx = hpa_g2i.get(str(row["gene"]).strip(), gene_to_idx.get(str(row["gene"]).strip()))
        if idx is not None and pd.notna(row.get(lc)):
            gn_loeuf[idx] = float(row[lc])

    gtex = pd.read_csv(BIO / "rna_tissue_gtex.tsv", sep="\t")
    tissues = sorted(gtex["Tissue"].unique()); t2c = {t: i for i, t in enumerate(tissues)}
    gtex_mat = np.zeros((N, len(tissues)), dtype=np.float32); gtex_seen = np.zeros(N, dtype=bool)
    for g, t, v in zip(gtex["Gene name"].astype(str), gtex["Tissue"], gtex["nTPM"]):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None and pd.notna(v):
            gtex_mat[idx, t2c[t]] = float(v); gtex_seen[idx] = True
    gtex_tau = orth24.compute_tau(gtex_mat); gtex_tau[~gtex_seen] = np.nan

    corum = pd.read_csv(BIO / "corum_edges.txt", sep="\t", skiprows=[1], low_memory=False)
    cx2p: Dict[str, List[int]] = {}
    for g, cx in zip(corum["source"].astype(str), corum["target"].astype(str)):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is not None: cx2p.setdefault(cx, []).append(idx)
    corum_set = set()
    for lst in cx2p.values():
        lst = sorted(set(lst))
        if 2 <= len(lst) <= 40:
            for a_i in range(len(lst)):
                for b_i in range(a_i + 1, len(lst)):
                    if (lst[a_i], lst[b_i]) not in ppi22_set:
                        corum_set.add((lst[a_i], lst[b_i]))
    rng = np.random.default_rng(42)
    corum_novel = np.asarray(sorted(corum_set), dtype=np.int64)
    corum_sample = corum_novel[rng.choice(len(corum_novel), min(5000, len(corum_novel)), replace=False)]
    neg_pairs = rng.integers(0, N, size=(6000, 2))
    neg_pairs = neg_pairs[neg_pairs[:, 0] != neg_pairs[:, 1]][:5000]

    cg_hi_vs_ar = np.full(N, -1, dtype=np.int32)
    with open(BIO / "clingen_dosage.tsv", "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip(): continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5: continue
            idx = hpa_g2i.get(parts[0].strip(), gene_to_idx.get(parts[0].strip()))
            if idx is None: continue
            if parts[4].strip() == "3": cg_hi_vs_ar[idx] = 1
            elif parts[4].strip() == "30": cg_hi_vs_ar[idx] = 0

    return {
        "N": N, "is_tr": is_tr, "is_te": is_te, "ppi22": ppi22, "ppi26_edges": ppi26_edges,
        "Y_gomf": Y_gomf, "gomf_mask": gomf_mask, "gravy": gravy, "meltome_tm": meltome_tm,
        "is_membrane": is_membrane, "Y_oc_sub": Y_oc_sub, "oc_sub_m": oc_sub_m,
        "gn_loeuf": gn_loeuf, "gtex_tau": gtex_tau, "corum_sample": corum_sample,
        "neg_pairs": neg_pairs, "cg_hi_vs_ar": cg_hi_vs_ar,
    }


def run_backbone(bb_key: str, emb_file: str, ds: Dict, sb: Dict, device: torch.device) -> Dict:
    t0 = time.time()
    raw_obj = torch.load(ROOT / "data/embeddings_cache" / emb_file, map_location="cpu", weights_only=False)
    h_t = (raw_obj["embeddings"] if isinstance(raw_obj, dict) else raw_obj).float().to(device)
    D = h_t.size(1)
    is_tr, is_te = ds["is_tr"], ds["is_te"]
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)
    te_mask_t = torch.from_numpy(is_te).bool().to(device)

    mu_tr = h_t[tr_idx_t].mean(dim=0)
    _, S_val, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
    eig = (S_val ** 2).cpu().numpy()
    cum_var = np.cumsum(eig) / np.sum(eig)
    U_top32 = Vh[:32].T.contiguous()
    U_bot32 = Vh[-32:].T.contiguous()
    g_rand = torch.Generator(device="cpu").manual_seed(2026)
    Q_rand, _ = torch.linalg.qr(torch.randn(D, 32, generator=g_rand))
    U_rand32 = Q_rand.to(device)

    h_np = h_t.cpu().numpy()
    m_tm = np.isfinite(ds["meltome_tm"])
    m_gr = np.isfinite(ds["gravy"])
    m_mem = (ds["is_membrane"] >= 0)
    m_loe = np.isfinite(ds["gn_loeuf"])
    m_gtau = np.isfinite(ds["gtex_tau"])
    m_cg = (ds["cg_hi_vs_ar"] >= 0)
    Y_gomf, gomf_mask = ds["Y_gomf"], ds["gomf_mask"]

    frozen_probes = {
        "meltome_tm": orth24.fit_frozen_ridge(h_np[is_tr & m_tm], ds["meltome_tm"][is_tr & m_tm]),
        "gravy": orth24.fit_frozen_ridge(h_np[is_tr & m_gr], ds["gravy"][is_tr & m_gr]),
        "gnomad_loeuf": orth24.fit_frozen_ridge(h_np[is_tr & m_loe], ds["gn_loeuf"][is_tr & m_loe]),
        "hpa_membrane": orth24._gpu_logreg_fit(h_np[is_tr & m_mem], ds["is_membrane"][is_tr & m_mem], l2=5.0),
        "gomf_top50": orth24._gpu_logreg_fit(h_np[is_tr & gomf_mask], Y_gomf[is_tr & gomf_mask], l2=5.0),
    }

    conditions = [
        ("Frozen", "frozen", None),
        ("No_Orth", "custom", None),
        ("Random_32", "custom", U_rand32),
        ("Bottom_32", "custom", U_bot32),
        ("ProtGraft_k8", "custom", Vh[:8].T.contiguous()),
        ("ProtGraft_k16", "custom", Vh[:16].T.contiguous()),
        ("ProtGraft_k32", "custom", U_top32),
        ("ProtGraft_k64", "custom", Vh[:64].T.contiguous()),
        ("ProtGraft_k128", "custom", Vh[:128].T.contiguous()),
        ("EqualNorm_RandDir", "eqnorm_rand", U_top32),
    ]

    cond_res = {}
    z_k32_cache = None
    for cname, mode, basis in conditions:
        tc = time.time()
        print(f"  [{bb_key} d={D}] === {cname} ===", flush=True)
        if mode == "frozen":
            z_obs = h_t.clone(); z_cold = h_t.clone()
        elif mode == "eqnorm_rand":
            delta_ref = z_k32_cache - h_t
            ref_norms = delta_ref.norm(p=2, dim=-1, keepdim=True)
            g_dir = torch.Generator(device=device).manual_seed(777)
            r_dir = torch.randn(h_t.shape, device=device, generator=g_dir)
            r_dir = r_dir - (r_dir @ U_top32) @ U_top32.T
            r_dir = F.normalize(r_dir, p=2, dim=-1, eps=1e-6)
            z_obs = h_t + ref_norms * r_dir; z_cold = z_obs.clone()
        else:
            ad, aux = orth24.train_with_custom_basis(
                h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ds["ppi22"],
                custom_pcs=basis, seed=42, epochs=30,
            )
            z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
            z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=42)
            if cname == "ProtGraft_k32":
                z_k32_cache = z_obs.clone()

        geom = mvp04.geometry_diagnostics(h_t, z_obs, tr_idx_t)
        delta_t = z_obs - h_t
        tot_e = float(delta_t.pow(2).sum().item())
        pc32_e = float(((delta_t @ U_top32).pow(2).sum()).item())
        pc32_pct = round(100.0 * pc32_e / max(tot_e, 1e-12), 4) if tot_e > 1e-8 else 0.0
        max_du32 = float(((z_obs - mu_tr) @ U_top32 - (h_t - mu_tr) @ U_top32).abs().max().item())

        z_np = z_obs.cpu().numpy(); zc_np = z_cold.cpu().numpy(); d_np = delta_t.cpu().numpy()
        mu_z = z_np[is_tr].mean(axis=0)

        fp_tm = orth24.eval_with_frozen_ridge(*frozen_probes["meltome_tm"], z_np[is_te & m_tm], ds["meltome_tm"][is_te & m_tm])
        fp_gr = orth24.eval_with_frozen_ridge(*frozen_probes["gravy"], z_np[is_te & m_gr], ds["gravy"][is_te & m_gr])
        fp_loe = orth24.eval_with_frozen_ridge(*frozen_probes["gnomad_loeuf"], z_np[is_te & m_loe], ds["gn_loeuf"][is_te & m_loe])
        p_mem_f = orth24._gpu_logreg_pred(*frozen_probes["hpa_membrane"], z_np[is_te & m_mem])[:, 0]
        from sklearn.metrics import roc_auc_score
        fp_mem = round(float(roc_auc_score(ds["is_membrane"][is_te & m_mem], p_mem_f)), 4)
        p_go_f = orth24._gpu_logreg_pred(*frozen_probes["gomf_top50"], z_np[is_te & gomf_mask])
        fp_go = round(float(np.mean([
            average_precision_score(Y_gomf[is_te & gomf_mask, c], p_go_f[:, c])
            for c in range(50) if Y_gomf[is_tr & gomf_mask, c].sum() >= 10 and Y_gomf[is_te & gomf_mask, c].sum() >= 5
        ])), 4)

        re_tm = orth24.eval_regression(z_np, ds["meltome_tm"], is_tr & m_tm, is_te & m_tm)["spearman"]
        re_gr = orth24.eval_regression(z_np, ds["gravy"], is_tr & m_gr, is_te & m_gr)["spearman"]
        re_oc = orth24.eval_multilabel(z_np, ds["Y_oc_sub"], is_tr & ds["oc_sub_m"], is_te & ds["oc_sub_m"])["macro_auprc"]
        re_gtau = orth24.eval_regression(z_np, ds["gtex_tau"], is_tr & m_gtau, is_te & m_gtau)["spearman"]
        re_corum = orth24.eval_pair_auroc(z_np, mu_z, ds["corum_sample"], ds["neg_pairs"])
        re_clingen = orth24.eval_binary(z_np, ds["cg_hi_vs_ar"], is_tr & m_cg, is_te & m_cg)["auroc"]
        re_gomf_obs = orth24.eval_multilabel(z_np, Y_gomf, is_tr & gomf_mask, is_te & gomf_mask)["macro_auprc"]
        mu_g, sd_g, W_g, b_g = orth24._gpu_logreg_fit(z_np[is_tr & gomf_mask], Y_gomf[is_tr & gomf_mask], l2=5.0)
        p_gc = orth24._gpu_logreg_pred(mu_g, sd_g, W_g, b_g, zc_np[is_te & gomf_mask])
        re_gomf_cold = round(float(np.mean([
            average_precision_score(Y_gomf[is_te & gomf_mask, c], p_gc[:, c])
            for c in range(50) if Y_gomf[is_tr & gomf_mask, c].sum() >= 10 and Y_gomf[is_te & gomf_mask, c].sum() >= 5
        ])), 4)
        re_ppi26 = orth24.eval_mrr500(z_np, mu_z, ds["ppi26_edges"])

        d_gr = orth24.eval_regression(d_np, ds["gravy"], is_tr & m_gr, is_te & m_gr)["spearman"] if tot_e > 1e-8 else 0.0
        d_cg = orth24.eval_binary(d_np, ds["cg_hi_vs_ar"], is_tr & m_cg, is_te & m_cg)["auroc"] if tot_e > 1e-8 else 0.0

        cond_res[cname] = {
            "geometry": {
                "cka_top32": round(float(geom["cka_top32_pcs"]), 6),
                "cka_full": round(float(geom["cka_all_centered"]), 4),
                "centered_self_cos": round(float(geom["centered_self_cos_med"]), 4),
                "pc1_32_energy_pct": pc32_pct,
                "max_abs_delta_u32": float(f"{max_du32:.2e}"),
            },
            "frozen_probe_zero_retrain": {
                "meltome_tm_r2": fp_tm["r2"], "gravy_r2": fp_gr["r2"],
                "hpa_membrane_auroc": fp_mem, "gnomad_loeuf_rho": fp_loe["spearman"],
                "gomf_top50_auprc": fp_go,
            },
            "retrained_bio": {
                "meltome_tm": re_tm, "gravy": re_gr, "opencell_loc": re_oc,
                "gtex_tau": re_gtau, "corum_auroc": re_corum, "clingen_hi_ar": re_clingen,
                "gomf_obs": re_gomf_obs, "gomf_cold": re_gomf_cold, "biogrid26_mrr": re_ppi26,
            },
            "delta_isolated": {"delta_gravy": d_gr, "delta_clingen": d_cg},
        }
        print(f"    ({time.time()-tc:.1f}s) CKA32={geom['cka_top32_pcs']:.4f} PC32%={pc32_pct:.1f}% TmR2={fp_tm['r2']:.3f} GR2={fp_gr['r2']:.3f} CG={re_clingen:.3f} PPI26={re_ppi26:.3f}", flush=True)

    return {
        "dim": D,
        "cum_var_pct": {str(k): round(float(cum_var[k - 1] * 100), 2) for k in [8, 16, 32, 64, 128] if k <= len(cum_var)},
        "conditions": cond_res,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_shared_datasets()
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)

    # Also summarize ESM-2 150M cum_var alongside running SaProt 650M & ESM-2 3B
    out = {}
    h150 = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float()
    tr_idx = np.where(ds["is_tr"])[0]
    mu150 = h150[tr_idx].mean(dim=0)
    _, s150, _ = torch.linalg.svd(h150[tr_idx] - mu150, full_matrices=False)
    cv150 = np.cumsum((s150 ** 2).numpy()) / np.sum((s150 ** 2).numpy())
    orth150 = json.loads((RES / "orth_necessity_ablation_v1.json").read_text())
    out["esm2_150m"] = {
        "dim": int(h150.size(1)),
        "cum_var_pct": {str(k): round(float(cv150[k - 1] * 100), 2) for k in [8, 16, 32, 64, 128]},
        "conditions": orth150,
    }
    for bb_k, fn in [("saprot_650m", "saprot_650m_L1024.pt"), ("esm2_3b", "esm2_3b_L1024.pt")]:
        print(f"\n[38b] Running cross-backbone k-sweep on {bb_k}...", flush=True)
        out[bb_k] = run_backbone(bb_k, fn, ds, sb, device)

    out_p = RES / "cross_bb_orth_ablation_v1.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[38b] DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
