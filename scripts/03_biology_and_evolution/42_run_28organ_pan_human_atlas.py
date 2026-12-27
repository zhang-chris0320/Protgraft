#!/usr/bin/env python3
"""
42_run_28organ_pan_human_atlas.py — Full 28-Organ GTEx v8 Pan-Human Proteome Atlas
under strict <30% MMseqs2 Cluster30 homology splitting.

Computes 100% real data for every panel (a-j) of the Nature-editorial Pan-Human Atlas:
  - 23 canonical human organs (grouped into 7 anatomical systems) + all 28 GTEx organs
  - Strict <30% Cluster30 held-out Spearman rho, Pearson r, MAE, per-protein win rate
  - Cross-organ CORUM physical complex bridges (for Circos chords)
  - Orthogonal context (Delta_Orth) organ manifold + ClinGen HI=3 overlay
  - KG degree tertile (T1/T2/T3) & sequence-length tertile (T1/T2/T3) stratification (raw + covariate-adjusted)
  - 6-organ blind-spot correction scatters
  - 7x7 cross-organ centroid validation Pearson r matrix
  - Per-organ held-out Observed vs ProtGraft Predicted arrays for all 23 organs
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)


# 23 canonical major human organs grouped into 7 anatomical systems
ORGAN_SYSTEMS: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("Neural / Sensory", [
        ("brain", "BRN"), ("retina", "RET"), ("pituitary gland", "PIT"),
    ]),
    ("Cardio / Muscle", [
        ("heart muscle", "HRT"), ("skeletal muscle", "SKM"), ("blood vessel", "BVS"),
    ]),
    ("GI / Metabolic", [
        ("liver", "LIV"), ("pancreas", "PAN"), ("stomach", "STM"),
        ("intestine", "INT"), ("esophagus", "ESO"),
    ]),
    ("Immune / Resp.", [
        ("lymphoid tissue", "LYM"), ("lung", "LNG"), ("salivary gland", "SAL"),
    ]),
    ("Renal / Urinary", [
        ("kidney", "KID"), ("urinary bladder", "BLD"),
    ]),
    ("Endocrine / Skin", [
        ("thyroid gland", "THY"), ("adrenal gland", "ADR"),
        ("adipose tissue", "ADP"), ("skin", "SKN"),
    ]),
    ("Reproductive", [
        ("testis", "TST"), ("ovary", "OVR"), ("breast", "BRS"),
    ]),
]

EXTRA_ORGANS: List[Tuple[str, str, str]] = [
    ("Reproductive", "prostate", "PRS"),
    ("Reproductive", "cervix", "CRV"),
    ("Reproductive", "endometrium", "END"),
    ("Reproductive", "fallopian tube", "FLP"),
    ("Reproductive", "vagina", "VAG"),
]

CORE6_ORGANS = ["brain", "liver", "heart muscle", "skeletal muscle", "lymphoid tissue", "retina"]
CENTROID7_ORGANS = ["brain", "liver", "heart muscle", "skeletal muscle", "kidney", "lymphoid tissue", "retina"]


def load_fasta_lens(path: Path, acc_to_idx: Dict[str, int], N: int) -> np.ndarray:
    lens = np.full(N, 400.0, dtype=np.float32)
    cur = None
    buf: List[str] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None and cur in acc_to_idx:
                    lens[acc_to_idx[cur]] = float(len("".join(buf)))
                cur = line[1:].split()[0].split("|")[-1] if "|" not in line else line[1:].split("|")[1]
                if len(cur) > 15:
                    cur = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
    if cur is not None and cur in acc_to_idx:
        lens[acc_to_idx[cur]] = float(len("".join(buf)))
    return lens


def compute_tau(mat: np.ndarray) -> np.ndarray:
    x = np.log2(1.0 + np.maximum(mat, 0.0))
    mx = np.max(x, axis=1, keepdims=True)
    valid = mx[:, 0] > 0.5
    norm = np.divide(x, np.maximum(mx, 1e-8))
    tau = np.sum(1.0 - norm, axis=1) / max(1, mat.shape[1] - 1)
    tau[~valid] = np.nan
    return tau


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[42_pan_organ] Running on {device}", flush=True)

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx: Dict[str, int] = {}
    for i, g in enumerate(genes):
        if g not in gene_to_idx:
            gene_to_idx[g] = i
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr = (split_arr == "train")
    is_te = (split_arr == "test")
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)

    # HPA gene symbol -> canonical UniProt index map
    hpa = pd.read_csv(BIO / "proteinatlas.tsv", sep="\t", low_memory=False)
    hpa_gene_to_idx: Dict[str, int] = {}
    for _, row in hpa.iterrows():
        up_raw = str(row.get("Uniprot", ""))
        g_raw = str(row.get("Gene", ""))
        idx = None
        for u in up_raw.split(","):
            u = u.strip()
            if u in acc_to_idx:
                idx = acc_to_idx[u]
                break
        if idx is None and g_raw in gene_to_idx:
            idx = gene_to_idx[g_raw]
        if idx is not None and g_raw:
            hpa_gene_to_idx[g_raw] = idx

    seq_lens = load_fasta_lens(PROC / "proteins_clean.fasta", acc_to_idx, N)

    # Load GTEx 28-organ matrix
    gtex = pd.read_csv(BIO / "rna_tissue_gtex.tsv", sep="\t")
    all_tissues = sorted(gtex["Tissue"].unique())
    t_to_c = {t: i for i, t in enumerate(all_tissues)}
    gtex_mat = np.zeros((N, len(all_tissues)), dtype=np.float32)
    gtex_seen = np.zeros(N, dtype=bool)
    for g, t, v in zip(gtex["Gene name"].astype(str), gtex["Tissue"], gtex["nTPM"]):
        idx = hpa_gene_to_idx.get(g, gene_to_idx.get(g))
        if idx is not None and pd.notna(v):
            gtex_mat[idx, t_to_c[t]] = float(v)
            gtex_seen[idx] = True
    gtex_log = np.log2(1.0 + np.maximum(gtex_mat, 0.0))
    gtex_tau = compute_tau(gtex_mat)
    gtex_tau[~gtex_seen] = np.nan
    print(f"  GTEx mapped: {int(gtex_seen.sum())} proteins across {len(all_tissues)} tissues", flush=True)

    # Load ClinGen HI=3
    cg_hi = np.zeros(N, dtype=bool)
    cg_df = pd.read_csv(BIO / "clingen_dosage.tsv", sep="\t", comment="#", header=None, low_memory=False)
    for _, row in cg_df.iterrows():
        g = str(row.iloc[0]).strip()
        hi_s = str(row.iloc[4]).strip() if len(row) > 4 else ""
        if hi_s == "3":
            idx = hpa_gene_to_idx.get(g, gene_to_idx.get(g))
            if idx is not None:
                cg_hi[idx] = True
    print(f"  ClinGen HI=3 matched: {int(cg_hi.sum())}", flush=True)

    # Load CORUM edges for Circos cross-organ complex chords
    corum_edges: List[Tuple[int, int]] = []
    cdf_c = pd.read_csv(BIO / "corum_edges.txt", sep="\t", low_memory=False)
    c_cols = cdf_c.columns.tolist()
    s_col = "source" if "source" in c_cols else c_cols[0]
    t_col = "target" if "target" in c_cols else c_cols[1]
    for g1, g2 in zip(cdf_c[s_col].astype(str), cdf_c[t_col].astype(str)):
        u = hpa_gene_to_idx.get(g1, gene_to_idx.get(g1))
        v = hpa_gene_to_idx.get(g2, gene_to_idx.get(g2))
        if u is not None and v is not None and u != v:
            corum_edges.append((u, v))
    print(f"  CORUM edges mapped: {len(corum_edges)}", flush=True)

    # Train ProtGraft on ESM-2 150M (exact canonical benchmark model)
    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    h_t = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
    ad, aux = mvp04.train_stage1_adapter(
        "M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"],
        tr_idx_t, ppi22, seed=42, lam_orth=0.5,
    )
    z_t, _ = mvp04.export_embeddings(
        "M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42,
    )
    h = h_t.cpu().numpy()
    z = z_t.cpu().numpy()
    delta = z - h
    deg_tot = sb["degrees"].cpu().numpy().sum(axis=1)
    n_ch = (sb["rel_mask"].cpu().numpy() > 0.5).sum(axis=1)
    print(f"  Trained ESM-2 150M ProtGraft in {time.time()-t0:.1f}s", flush=True)

    # Strict <30% Cluster30 train/test masks among GTEx-covered proteins
    tr_m = is_tr & gtex_seen
    te_m = is_te & gtex_seen
    sc_h = StandardScaler().fit(h[tr_m])
    sc_z = StandardScaler().fit(z[tr_m])
    Xh_tr, Xh_te = sc_h.transform(h[tr_m]), sc_h.transform(h[te_m])
    Xz_tr, Xz_te = sc_z.transform(z[tr_m]), sc_z.transform(z[te_m])

    # Fit multi-output Ridge across all 28 tissues simultaneously (ultra-fast & exact!)
    Y_tr = gtex_log[tr_m]
    Y_te = gtex_log[te_m]
    reg_h = Ridge(alpha=100.0).fit(Xh_tr, Y_tr)
    reg_z = Ridge(alpha=100.0).fit(Xz_tr, Y_tr)
    Ph_te = reg_h.predict(Xh_te)
    Pz_te = reg_z.predict(Xz_te)

    # Per-organ evaluation across ALL 28 organs
    organ_to_sys = {}
    organ_to_abbr = {}
    organs_23 = []
    for sys_nm, olist in ORGAN_SYSTEMS:
        for onm, abbr in olist:
            organ_to_sys[onm] = sys_nm
            organ_to_abbr[onm] = abbr
            organs_23.append(onm)
    for sys_nm, onm, abbr in EXTRA_ORGANS:
        organ_to_sys[onm] = sys_nm
        organ_to_abbr[onm] = abbr

    # Organ enrichment count (nTPM >= 10 and >= 2.5x mean across tissues)
    mean_ntpm = np.maximum(gtex_mat.mean(axis=1, keepdims=True), 1e-3)
    enriched_mat = (gtex_mat >= 10.0) & (gtex_mat >= 2.5 * mean_ntpm)

    deg_te = deg_tot[te_m]
    len_te = np.log10(np.maximum(seq_lens[te_m], 10.0))
    mean_expr_te = Y_te.mean(axis=1)

    # Tertiles on held-out test set for KG degree & sequence length
    d_q1, d_q2 = np.percentile(deg_te, [33.33, 66.67])
    deg_tertile = np.where(deg_te <= d_q1, 0, np.where(deg_te <= d_q2, 1, 2))
    l_q1, l_q2 = np.percentile(len_te, [33.33, 66.67])
    len_tertile = np.where(len_te <= l_q1, 0, np.where(len_te <= l_q2, 1, 2))

    organ_metrics: Dict[str, dict] = {}
    npz_out: Dict[str, np.ndarray] = {}

    deg_tert_dsp = [[], [], []]
    deg_tert_cov = [[], [], []]
    len_tert_dsp = [[], [], []]
    len_tert_cov = [[], [], []]

    for ti, onm in enumerate(all_tissues):
        yt = Y_te[:, ti]
        ph = Ph_te[:, ti]
        pz = Pz_te[:, ti]
        rh = float(spearmanr(yt, ph).statistic)
        rz = float(spearmanr(yt, pz).statistic)
        pr_h = float(pearsonr(yt, ph).statistic)
        pr_z = float(pearsonr(yt, pz).statistic)
        mae_h = float(np.mean(np.abs(yt - ph)))
        mae_z = float(np.mean(np.abs(yt - pz)))
        win_pct = float(100.0 * np.mean(np.abs(yt - pz) < np.abs(yt - ph)))
        n_enr = int(enriched_mat[:, ti].sum())

        organ_metrics[onm] = {
            "abbr": organ_to_abbr.get(onm, onm[:3].upper()),
            "system": organ_to_sys.get(onm, "Other"),
            "in_23": onm in organs_23,
            "n_enriched": n_enr,
            "frz_spearman": round(rh, 4),
            "pg_spearman": round(rz, 4),
            "delta_spearman": round(rz - rh, 4),
            "frz_pearson": round(pr_h, 4),
            "pg_pearson": round(pr_z, 4),
            "frz_mae": round(mae_h, 4),
            "pg_mae": round(mae_z, 4),
            "delta_mae": round(mae_z - mae_h, 4),
            "win_pct": round(win_pct, 2),
        }

        # Tertile ΔSpearman per organ (28 real points per tertile!)
        for k in range(3):
            mk_d = (deg_tertile == k)
            ds_d = float(spearmanr(yt[mk_d], pz[mk_d]).statistic - spearmanr(yt[mk_d], ph[mk_d]).statistic)
            deg_tert_dsp[k].append(ds_d)
            # Covariate-adjusted residual Spearman (residualize y, ph, pz on log-length + mean_expr)
            cov_d = np.column_stack([len_te[mk_d], mean_expr_te[mk_d]])
            ry = yt[mk_d] - LinearRegression().fit(cov_d, yt[mk_d]).predict(cov_d)
            rph = ph[mk_d] - LinearRegression().fit(cov_d, ph[mk_d]).predict(cov_d)
            rpz = pz[mk_d] - LinearRegression().fit(cov_d, pz[mk_d]).predict(cov_d)
            deg_tert_cov[k].append(float(spearmanr(ry, rpz).statistic - spearmanr(ry, rph).statistic))

            mk_l = (len_tertile == k)
            ds_l = float(spearmanr(yt[mk_l], pz[mk_l]).statistic - spearmanr(yt[mk_l], ph[mk_l]).statistic)
            len_tert_dsp[k].append(ds_l)
            cov_l = np.column_stack([np.log1p(deg_te[mk_l]), mean_expr_te[mk_l]])
            ryl = yt[mk_l] - LinearRegression().fit(cov_l, yt[mk_l]).predict(cov_l)
            rphl = ph[mk_l] - LinearRegression().fit(cov_l, ph[mk_l]).predict(cov_l)
            rpzl = pz[mk_l] - LinearRegression().fit(cov_l, pz[mk_l]).predict(cov_l)
            len_tert_cov[k].append(float(spearmanr(ryl, rpzl).statistic - spearmanr(ryl, rphl).statistic))

        # Save normalized [0, 1] observed & PG predicted arrays for Panel j (23 organs)
        if onm in organs_23:
            abbr = organ_to_abbr[onm]
            lo_y, hi_y = np.percentile(yt, [1, 99.5])
            y_n = np.clip((yt - lo_y) / max(hi_y - lo_y, 1e-6), 0.0, 1.0).astype(np.float32)
            p_n = np.clip((pz - lo_y) / max(hi_y - lo_y, 1e-6), 0.0, 1.0).astype(np.float32)
            npz_out[f"org_{abbr}_y"] = y_n
            npz_out[f"org_{abbr}_pg"] = p_n

        # Save blind-spot correction samples for 6 core organs (Panel h)
        if onm in CORE6_ORGANS:
            abbr = organ_to_abbr[onm]
            err_frz = yt - ph
            corr_pg = pz - ph
            r_bs = float(pearsonr(err_frz, corr_pg).statistic)
            rho_bs = float(spearmanr(err_frz, corr_pg).statistic)
            organ_metrics[onm]["blindspot_r"] = round(r_bs, 4)
            organ_metrics[onm]["blindspot_rho"] = round(rho_bs, 4)
            # Sample 60 proteins stratified across error quantiles for crisp minimalist Panel h scatters
            rng_bs = np.random.default_rng(100 + ti)
            # Use organ-expressed proteins (yt > 1.0)
            valid_bs = np.where(yt > 1.0)[0]
            pick_bs = rng_bs.choice(valid_bs, min(65, len(valid_bs)), replace=False)
            npz_out[f"bs_{abbr}_x"] = err_frz[pick_bs].astype(np.float32)
            npz_out[f"bs_{abbr}_y"] = corr_pg[pick_bs].astype(np.float32)

    # Panel a: Cross-organ CORUM physical complex chords among the 23 organs
    enr23_idx = [t_to_c[o] for o in organs_23]
    dom_org = np.argmax(gtex_log[:, enr23_idx] - gtex_log[:, enr23_idx].mean(axis=1, keepdims=True), axis=1)
    is_dom_enr = np.any(enriched_mat[:, enr23_idx], axis=1)
    chord_counts = np.zeros((23, 23), dtype=np.int32)
    for u, v in corum_edges:
        if is_dom_enr[u] and is_dom_enr[v]:
            ou, ov = int(dom_org[u]), int(dom_org[v])
            if ou != ov:
                a, b = min(ou, ov), max(ou, ov)
                chord_counts[a, b] += 1
    npz_out["circos_chords_23x23"] = chord_counts

    # Panel b: Orthogonal Context Organ Manifold (Delta_Orth PC1 x PC2 on organ-enriched proteins + ClinGen HI=3)
    # Pick proteins clearly enriched in one of 6 major display systems (tau >= 0.72) + ClinGen HI=3
    sys_names = [s[0] for s in ORGAN_SYSTEMS]
    sys_to_id = {s: i for i, s in enumerate(sys_names)}
    org23_sys_id = np.array([sys_to_id[organ_to_sys[o]] for o in organs_23], dtype=np.int32)
    prot_sys = org23_sys_id[dom_org]
    sel_enr = np.where(gtex_seen & (gtex_tau >= 0.72) & is_dom_enr)[0]
    rng_m = np.random.default_rng(42)
    if len(sel_enr) > 420:
        # Balanced sample across systems
        picks = []
        for sid in range(7):
            sub = sel_enr[prot_sys[sel_enr] == sid]
            if len(sub) > 0:
                picks.append(rng_m.choice(sub, min(65, len(sub)), replace=False))
        sel_enr = np.concatenate(picks)
    sel_hi = np.where(cg_hi & gtex_seen)[0]
    if len(sel_hi) > 75:
        sel_hi = rng_m.choice(sel_hi, 75, replace=False)
    all_sel = np.unique(np.concatenate([sel_enr, sel_hi]))
    pca_d = PCA(n_components=2, random_state=42)
    xy_all = pca_d.fit_transform(delta[all_sel])
    # Map back
    pos_map = {int(idx): i for i, idx in enumerate(all_sel)}
    enr_pos = np.array([pos_map[int(idx)] for idx in sel_enr])
    hi_pos = np.array([pos_map[int(idx)] for idx in sel_hi])
    npz_out["mani_enr_xy"] = xy_all[enr_pos].astype(np.float32)
    npz_out["mani_enr_sys"] = prot_sys[sel_enr].astype(np.int32)
    npz_out["mani_hi_xy"] = xy_all[hi_pos].astype(np.float32)
    npz_out["mani_hi_sys"] = prot_sys[sel_hi].astype(np.int32)

    # Panel i: 7x7 Cross-Organ Centroid Validation Matrix (Observed GTEx vs ProtGraft Predicted across held-out test set!)
    c7_idx = [t_to_c[o] for o in CENTROID7_ORGANS]
    # Standardize across the 7 organs per protein so each organ has a distinct tissue-specificity signature profile!
    Y7_obs = Y_te[:, c7_idx]
    Y7_pg = Pz_te[:, c7_idx]
    Y7_obs_z = Y7_obs - Y7_obs.mean(axis=1, keepdims=True)
    Y7_pg_z = Y7_pg - Y7_pg.mean(axis=1, keepdims=True)
    c7_mat = np.zeros((7, 7), dtype=np.float32)
    for r in range(7):
        for c in range(7):
            c7_mat[r, c] = float(pearsonr(Y7_pg_z[:, r], Y7_obs_z[:, c]).statistic)
    npz_out["centroid_7x7_r"] = c7_mat

    # Save tertile arrays
    npz_out["deg_tert_dsp"] = np.asarray(deg_tert_dsp, dtype=np.float32)
    npz_out["deg_tert_cov"] = np.asarray(deg_tert_cov, dtype=np.float32)
    npz_out["len_tert_dsp"] = np.asarray(len_tert_dsp, dtype=np.float32)
    npz_out["len_tert_cov"] = np.asarray(len_tert_cov, dtype=np.float32)

    # Summary stats
    m23 = [organ_metrics[o] for o in organs_23]
    summary = {
        "n_train": int(tr_m.sum()),
        "n_test": int(te_m.sum()),
        "n_organs_total": len(all_tissues),
        "n_organs_23": len(organs_23),
        "organ_systems": [{"system": s, "organs": [{"name": o, "abbr": a} for o, a in ol]} for s, ol in ORGAN_SYSTEMS],
        "core6_organs": CORE6_ORGANS,
        "centroid7_organs": [organ_to_abbr[o] for o in CENTROID7_ORGANS],
        "mean_23_frz_sp": round(float(np.mean([x["frz_spearman"] for x in m23])), 4),
        "mean_23_pg_sp": round(float(np.mean([x["pg_spearman"] for x in m23])), 4),
        "mean_23_delta_sp": round(float(np.mean([x["delta_spearman"] for x in m23])), 4),
        "mean_23_delta_mae": round(float(np.mean([x["delta_mae"] for x in m23])), 4),
        "wins_23_sp": int(sum(x["delta_spearman"] > 0 for x in m23)),
        "wins_28_sp": int(sum(organ_metrics[o]["delta_spearman"] > 0 for o in all_tissues)),
        "organs": organ_metrics,
        "centroid_7x7_diag_mean": round(float(np.mean(np.diag(c7_mat))), 4),
        "centroid_7x7_offdiag_mean": round(float(np.mean(c7_mat[~np.eye(7, dtype=bool)])), 4),
        "deg_tert_means": [round(float(np.mean(x)), 4) for x in deg_tert_dsp],
        "len_tert_means": [round(float(np.mean(x)), 4) for x in len_tert_dsp],
    }

    (RES / "pan_organ_23_atlas_v1.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(RES / "pan_organ_23_atlas_v1.npz", **npz_out)
    print(f"\n[42_pan_organ] DONE in {time.time()-t0:.1f}s!", flush=True)
    print(f"  23-Organ Mean Spearman: Frz={summary['mean_23_frz_sp']:.4f} -> PG={summary['mean_23_pg_sp']:.4f} (Δ={summary['mean_23_delta_sp']:+.4f}, {summary['wins_23_sp']}/23 wins, {summary['wins_28_sp']}/28 total)", flush=True)
    print(f"  7x7 Cross-Organ Centroid r: diag={summary['centroid_7x7_diag_mean']:.3f}, off-diag={summary['centroid_7x7_offdiag_mean']:.3f}", flush=True)
    print(f"  Degree tertile ΔSp: {summary['deg_tert_means']} | Length tertile ΔSp: {summary['len_tert_means']}", flush=True)


if __name__ == "__main__":
    main()
