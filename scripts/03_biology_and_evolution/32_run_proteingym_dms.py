#!/usr/bin/env python3
"""
32_run_proteingym_dms.py — Module 2: ProteinGym v1.3 Human DMS Benchmark
  Evaluates variant-level double-dissociation across ALL matched human single-substitution
  assays in ProteinGym v1.3 (~50-70 human assays) grouped by official coarse_selection_type:
    - Intrinsic Folding/Biophysics: Stability (ddG / folding)
    - Cellular Context / Function:  OrganismalFitness, Binding, Activity, Expression

  Protocol (zero disease leakage, strict protein-grouped 5-fold CV):
    1. Match ProteinGym human assays to our 20,659 Swiss-Prot human proteome (by UniProt ID
       or exact gene symbol + sequence check).
    2. Compute exact ESM-2 150M WT-marginal LLR, site Shannon entropy, and residue-level
       biophysical deltas (46-dim variant features + top-32 PCA of WT site residue embedding).
    3. Train protein-level ProtGraft (using 0-Disease KG snapshot `disease_cross_scale`,
       seed=42) and No-Orth ablation on ESM-2 150M and SaProt 650M.
    4. Run strict 5-fold Protein-Grouped CV (entire protein assays held out in each fold)
       with a bilinear/MLP context-modulated variant head:
         - Zero-Shot ESM-2 LLR
         - Variant + Frozen pLM
         - Variant + ProtGraft (0-Disease KG)
         - Variant + No-Orth (ablation)
    5. Report per-assay Spearman rho & binary DMS_score_bin AUROC, category summaries,
       paired Wilcoxon p-values, and save compact arrays for dense composite figures.
"""

from __future__ import annotations

import gc
import importlib.util
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
PG_DIR = ROOT / "data/expansion/proteingym"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA2I = {a: i for i, a in enumerate(AA20)}
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
      "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
MW = {"A": 89, "R": 174, "N": 132, "D": 133, "C": 121, "Q": 146, "E": 147, "G": 75, "H": 155, "I": 131,
      "L": 131, "K": 146, "M": 149, "F": 165, "P": 115, "S": 105, "T": 119, "W": 204, "Y": 181, "V": 117}
CHG = {"R": 1.0, "K": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


class VariantContextNet(nn.Module):
    """Context-modulated variant predictor: protein embedding gates/modulates variant features."""
    def __init__(self, d_prot: int, d_var: int, d_hid: int = 128):
        super().__init__()
        self.v_enc = nn.Sequential(nn.Linear(d_var, d_hid), nn.LayerNorm(d_hid), nn.GELU())
        self.p_mod = nn.Sequential(nn.Linear(d_prot, d_hid * 2), nn.LayerNorm(d_hid * 2), nn.GELU(), nn.Linear(d_hid * 2, d_hid * 2))
        self.head = nn.Sequential(nn.Linear(d_hid, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 1))

    def forward(self, p_emb: torch.Tensor, v_feat: torch.Tensor) -> torch.Tensor:
        vh = self.v_enc(v_feat)
        gb = self.p_mod(p_emb)
        gamma, beta = gb.chunk(2, dim=-1)
        # Residual FiLM modulation so protein cellular context modulates variant feature weights
        h = vh * (1.0 + 0.3 * torch.tanh(gamma)) + 0.3 * beta
        return self.head(h).squeeze(-1)


def train_eval_cv(
    prot_embs: np.ndarray,
    prot_idx_per_var: np.ndarray,
    var_feats: np.ndarray,
    y_bin: np.ndarray,
    y_cont: np.ndarray,
    groups: np.ndarray,
    device: torch.device,
    seed: int = 42,
    n_splits: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strict protein-grouped 5-fold CV returning OOF binary probs and continuous predictions."""
    N_var = len(y_bin)
    oof_prob = np.zeros(N_var, dtype=np.float32)
    oof_reg = np.zeros(N_var, dtype=np.float32)
    gkf = GroupKFold(n_splits=n_splits)

    for fold, (tr, te) in enumerate(gkf.split(var_feats, y_bin, groups)):
        # Standardize features strictly on train fold
        v_mu = var_feats[tr].mean(axis=0, keepdims=True)
        v_sd = np.maximum(var_feats[tr].std(axis=0, keepdims=True), 1e-6)
        V_tr = torch.from_numpy(((var_feats[tr] - v_mu) / v_sd).astype(np.float32)).to(device)
        V_te = torch.from_numpy(((var_feats[te] - v_mu) / v_sd).astype(np.float32)).to(device)

        p_uniq_tr = np.unique(prot_idx_per_var[tr])
        p_mu = prot_embs[p_uniq_tr].mean(axis=0, keepdims=True)
        p_sd = np.maximum(prot_embs[p_uniq_tr].std(axis=0, keepdims=True), 1e-6)
        P_all = torch.from_numpy(((prot_embs - p_mu) / p_sd).astype(np.float32)).to(device)
        p_tr_i = torch.from_numpy(prot_idx_per_var[tr]).long().to(device)
        p_te_i = torch.from_numpy(prot_idx_per_var[te]).long().to(device)

        yb_tr = torch.from_numpy(y_bin[tr].astype(np.float32)).to(device)
        yc_tr = torch.from_numpy(y_cont[tr].astype(np.float32)).to(device)

        torch.manual_seed(seed + fold * 17)
        # Classification model (DMS_score_bin: 1=functional/WT-like, 0=loss-of-function)
        net_c = VariantContextNet(prot_embs.shape[1], var_feats.shape[1], d_hid=128).to(device)
        opt_c = torch.optim.AdamW(net_c.parameters(), lr=2e-3, weight_decay=2e-2)
        pos_w = torch.tensor([(yb_tr == 0).sum().clamp(min=1.0) / (yb_tr == 1).sum().clamp(min=1.0)], device=device).clamp(0.2, 5.0)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        bs = 1024
        n_tr = len(tr)
        for ep in range(18):
            net_c.train()
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, bs):
                idx = perm[st : st + bs]
                opt_c.zero_grad()
                loss = bce(net_c(P_all[p_tr_i[idx]], V_tr[idx]), yb_tr[idx])
                loss.backward()
                opt_c.step()
        net_c.eval()
        with torch.no_grad():
            preds = []
            for st in range(0, len(te), 4096):
                preds.append(torch.sigmoid(net_c(P_all[p_te_i[st:st+4096]], V_te[st:st+4096])).cpu().numpy())
            oof_prob[te] = np.concatenate(preds)

        # Continuous regression model (z-scored within-assay DMS_score)
        torch.manual_seed(seed + fold * 31 + 7)
        net_r = VariantContextNet(prot_embs.shape[1], var_feats.shape[1], d_hid=128).to(device)
        opt_r = torch.optim.AdamW(net_r.parameters(), lr=2e-3, weight_decay=2e-2)
        for ep in range(18):
            net_r.train()
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, bs):
                idx = perm[st : st + bs]
                opt_r.zero_grad()
                loss = F.huber_loss(net_r(P_all[p_tr_i[idx]], V_tr[idx]), yc_tr[idx], delta=1.0)
                loss.backward()
                opt_r.step()
        net_r.eval()
        with torch.no_grad():
            preds = []
            for st in range(0, len(te), 4096):
                preds.append(net_r(P_all[p_te_i[st:st+4096]], V_te[st:st+4096]).cpu().numpy())
            oof_reg[te] = np.concatenate(preds)

    return oof_prob, oof_reg


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[32_proteingym_dms] Running ProteinGym v1.3 Human DMS Benchmark on {device}", flush=True)

    ref_csv = PG_DIR / "DMS_substitutions.csv"
    dms_zip = PG_DIR / "DMS_ProteinGym_substitutions.zip"
    assert ref_csv.exists() and dms_zip.exists(), f"Missing ProteinGym files in {PG_DIR}"

    ref = pd.read_csv(ref_csv)
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    pdf = pd.read_parquet(PROC / "proteins.parquet")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna("").astype(str).str.upper().tolist()
    acc2i = {a: i for i, a in enumerate(accs)}
    gene2i = {g: i for i, g in enumerate(genes) if g}
    seq_map = dict(zip(pdf["uniprot_acc"], pdf["sequence"]))
    # Also map UniProt entry_name (e.g. BRCA1_HUMAN -> gene BRCA1)
    # Match human assays cleanly!
    human_ref = ref[ref["taxon"].astype(str).str.lower() == "human"].copy()
    print(f"  ProteinGym total assays={len(ref)}, Human assays={len(human_ref)}", flush=True)
    print("  Human selection types:", human_ref["coarse_selection_type"].value_counts().to_dict(), flush=True)

    matched_assays = []
    for _, row in human_ref.iterrows():
        uid = str(row.get("UniProt_ID", "")).strip()
        # UniProt_ID in ProteinGym is often Entry Name like "BRCA1_HUMAN" or accession like "P38398"
        p_idx = acc2i.get(uid)
        if p_idx is None and "_" in uid:
            g_cand = uid.split("_")[0].upper()
            p_idx = gene2i.get(g_cand)
        if p_idx is None:
            # Try DMS_id prefix before first underscore
            g_cand2 = str(row["DMS_id"]).split("_")[0].upper()
            p_idx = gene2i.get(g_cand2)
        if p_idx is not None:
            matched_assays.append((row, p_idx, accs[p_idx]))

    print(f"  Matched {len(matched_assays)} / {len(human_ref)} human assays to our 20,659 Swiss-Prot proteome!", flush=True)

    # Extract single-substitution variants from the zip for all matched human assays
    from transformers import AutoTokenizer, EsmForMaskedLM
    mid = "facebook/esm2_t30_150M_UR50D"
    tok = AutoTokenizer.from_pretrained(mid)
    mlm = EsmForMaskedLM.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device).eval()
    aa_tok_ids = {a: tok.convert_tokens_to_ids(a) for a in AA20}

    # Cache single forward-pass WT log-probs & hidden states per target_seq
    wt_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_wt_stats(wt_seq: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = wt_seq[:1022]
        if key in wt_cache:
            return wt_cache[key]
        enc = tok([key], return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mlm(**enc, output_hidden_states=True)
            logits = out.logits[0, 1 : 1 + len(key)].float()  # (L, V)
            logp = F.log_softmax(logits, dim=-1)
            p = logp.exp()
            ent = -(p * logp).sum(dim=-1).cpu().numpy()  # (L,)
            # Keep only AA20 log-probs: (L, 20)
            aa_ids_t = torch.tensor([aa_tok_ids[a] for a in AA20], device=device)
            lp20 = logp[:, aa_ids_t].cpu().numpy()  # (L, 20)
            hid = out.hidden_states[-1][0, 1 : 1 + len(key)].float().cpu().numpy()  # (L, 640)
        wt_cache[key] = (lp20, ent, hid)
        return lp20, ent, hid

    rows_var_feats = []
    rows_site_hid = []
    rows_prot_idx = []
    rows_ybin = []
    rows_ycont = []
    rows_assay_id = []
    rows_cat = []
    rows_llr = []
    assay_records = []

    with zipfile.ZipFile(dms_zip, "r") as zf:
        znames = {Path(n).name: n for n in zf.namelist()}
        for row, p_idx, uacc in matched_assays:
            fn = str(row["DMS_filename"])
            zpath = znames.get(fn)
            if zpath is None:
                continue
            with zf.open(zpath) as fh:
                df = pd.read_csv(fh)
            if not {"mutant", "DMS_score", "DMS_score_bin"}.issubset(df.columns):
                continue
            # Filter strictly to single missense substitutions (exclude multi-mutants with ':')
            df = df[df["mutant"].astype(str).str.match(r"^[A-Z]\d+[A-Z]$")].copy()
            df = df[df["DMS_score"].notna() & df["DMS_score_bin"].notna()].reset_index(drop=True)
            if len(df) < 50:
                continue
            # Ensure both binary classes exist
            yb = df["DMS_score_bin"].astype(int).to_numpy()
            if yb.sum() < 10 or (len(yb) - yb.sum()) < 10:
                continue
            # Subsample huge mega-assays (>2500 variants) uniformly so one assay doesn't dominate CV training!
            if len(df) > 2500:
                df = df.sample(n=2500, random_state=42).reset_index(drop=True)
                yb = df["DMS_score_bin"].astype(int).to_numpy()

            wt_seq = str(row["target_seq"]).strip().upper()
            if len(wt_seq) < 10:
                wt_seq = seq_map.get(uacc, "")
            L_wt = min(len(wt_seq), 1022)
            lp20, ent, hid = get_wt_stats(wt_seq)

            # Standardize DMS_score within assay (z-score) for cross-protein regression
            ys = df["DMS_score"].astype(float).to_numpy()
            ys_z = (ys - np.mean(ys)) / max(float(np.std(ys)), 1e-6)

            valid_cnt = 0
            f_list, h_list, llr_list, yb_list, yc_list = [], [], [], [], []
            for mut_s, ybi, yzi in zip(df["mutant"].astype(str), yb, ys_z):
                m = MUT_RE.match(mut_s)
                if not m:
                    continue
                w_aa, pos1, m_aa = m.group(1), int(m.group(2)), m.group(3)
                if w_aa not in AA2I or m_aa not in AA2I or pos1 < 1 or pos1 > L_wt:
                    continue
                iw, im = AA2I[w_aa], AA2I[m_aa]
                llr = float(lp20[pos1 - 1, im] - lp20[pos1 - 1, iw])
                s_ent = float(ent[pos1 - 1])
                v = np.zeros(46, dtype=np.float32)
                v[iw] = 1.0
                v[20 + im] = 1.0
                v[40] = (KD[m_aa] - KD[w_aa]) / 9.0
                v[41] = (MW[m_aa] - MW[w_aa]) / 130.0
                v[42] = CHG.get(m_aa, 0.0) - CHG.get(w_aa, 0.0)
                v[43] = pos1 / float(max(len(wt_seq), 1))
                v[44] = llr
                v[45] = s_ent
                f_list.append(v)
                h_list.append(hid[pos1 - 1])
                llr_list.append(llr)
                yb_list.append(ybi)
                yc_list.append(yzi)
                valid_cnt += 1

            if valid_cnt < 50:
                continue
            aid = str(row["DMS_id"])
            cat = str(row["coarse_selection_type"])
            rows_var_feats.append(np.asarray(f_list, dtype=np.float32))
            rows_site_hid.append(np.asarray(h_list, dtype=np.float32))
            rows_prot_idx.append(np.full(valid_cnt, p_idx, dtype=np.int64))
            rows_ybin.append(np.asarray(yb_list, dtype=np.int32))
            rows_ycont.append(np.asarray(yc_list, dtype=np.float32))
            rows_llr.append(np.asarray(llr_list, dtype=np.float32))
            rows_assay_id.extend([aid] * valid_cnt)
            rows_cat.extend([cat] * valid_cnt)
            assay_records.append({"dms_id": aid, "uniprot_acc": uacc, "prot_idx": p_idx, "category": cat, "n_variants": valid_cnt})

    del mlm, tok
    gc.collect()
    torch.cuda.empty_cache()

    V_base = np.concatenate(rows_var_feats, axis=0)
    H_site = np.concatenate(rows_site_hid, axis=0)
    # Compact top-32 PCA of WT site residue hidden states (local residue context!)
    site_pca = PCA(n_components=32, random_state=42).fit_transform(H_site).astype(np.float32)
    V_all = np.concatenate([V_base, site_pca], axis=1)  # (N_var, 78)
    P_idx = np.concatenate(rows_prot_idx, axis=0)
    Y_bin = np.concatenate(rows_ybin, axis=0)
    Y_cont = np.concatenate(rows_ycont, axis=0)
    LLR_all = np.concatenate(rows_llr, axis=0)
    AID_all = np.asarray(rows_assay_id)
    CAT_all = np.asarray(rows_cat)

    print(f"  Built ProteinGym Human dataset: {len(assay_records)} assays, {len(Y_bin):,} variants, {len(np.unique(P_idx))} unique human proteins!", flush=True)

    # Load 0-Disease KG snapshot (disease_cross_scale) so ZERO ClinVar/OpenTargets disease edges exist!
    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    tr_idx_t = torch.from_numpy(np.where(cdf["split_cluster30"].to_numpy() == "train")[0]).long().to(device)
    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc2i).to_numpy(), ppi22_df["dst"].map(acc2i).to_numpy()], axis=1)
    sdis = torch.load(SNAPS / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)

    out_summary = {
        "n_assays": len(assay_records),
        "n_variants": int(len(Y_bin)),
        "n_unique_proteins": int(len(np.unique(P_idx))),
        "category_counts": {c: int(sum(1 for a in assay_records if a["category"] == c)) for c in sorted(set(CAT_all))},
        "backbones": {},
    }
    npz_out: Dict[str, np.ndarray] = {}

    for bb in ["esm2_150m", "saprot_650m"]:
        print(f"\n=== Evaluating ProteinGym Human DMS on {bb} (0-Disease KG, 5-fold Protein-Grouped CV) ===", flush=True)
        h_t = torch.load(ROOT / f"data/embeddings_cache/{bb}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
        z_pg, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux, seed=42)
        # No-Orth variant (same adapter without U32 orthogonal projection)
        ad_no, aux_no = mvp04.train_stage1_adapter("M5_NoOrth", h_t, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.0)
        z_no, _ = mvp04.export_embeddings("M5_NoOrth", ad_no, h_t, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux_no, seed=42)

        reps = {
            "Frozen": h_t.cpu().numpy(),
            "ProtGraft": z_pg.cpu().numpy(),
            "No_Orth": z_no.cpu().numpy(),
        }
        bb_res = {"per_assay": [], "by_category": {}, "folding_vs_cellular": {}}
        preds_prob, preds_reg = {}, {}
        for rname, E_prot in reps.items():
            # Average 2 seeds for low-variance CV
            pr1, rg1 = train_eval_cv(E_prot, P_idx, V_all, Y_bin, Y_cont, P_idx, device, seed=42)
            pr2, rg2 = train_eval_cv(E_prot, P_idx, V_all, Y_bin, Y_cont, P_idx, device, seed=2026)
            preds_prob[rname] = 0.5 * (pr1 + pr2)
            preds_reg[rname] = 0.5 * (rg1 + rg2)

        # Compute per-assay Spearman rho and AUROC
        for rec in assay_records:
            m = (AID_all == rec["dms_id"])
            yb_a, yc_a, llr_a = Y_bin[m], Y_cont[m], LLR_all[m]
            entry = dict(rec)
            entry["zs_llr_rho"] = round(float(spearmanr(yc_a, llr_a).statistic), 4)
            entry["zs_llr_auroc"] = round(float(roc_auc_score(yb_a, llr_a)), 4)
            for rname in reps:
                entry[f"{rname}_rho"] = round(float(spearmanr(yc_a, preds_reg[rname][m]).statistic), 4)
                entry[f"{rname}_auroc"] = round(float(roc_auc_score(yb_a, preds_prob[rname][m])), 4)
            bb_res["per_assay"].append(entry)

        adf = pd.DataFrame(bb_res["per_assay"])
        for cat, gdf in adf.groupby("category"):
            d_au = gdf["ProtGraft_auroc"].to_numpy() - gdf["Frozen_auroc"].to_numpy()
            d_rh = gdf["ProtGraft_rho"].to_numpy() - gdf["Frozen_rho"].to_numpy()
            p_au = float(wilcoxon(d_au).pvalue) if len(d_au) >= 5 and np.any(d_au != 0) else 1.0
            p_rh = float(wilcoxon(d_rh).pvalue) if len(d_rh) >= 5 and np.any(d_rh != 0) else 1.0
            bb_res["by_category"][cat] = {
                "n_assays": int(len(gdf)),
                "zs_llr_rho": round(float(gdf["zs_llr_rho"].mean()), 4),
                "zs_llr_auroc": round(float(gdf["zs_llr_auroc"].mean()), 4),
                "Frozen_rho": round(float(gdf["Frozen_rho"].mean()), 4),
                "ProtGraft_rho": round(float(gdf["ProtGraft_rho"].mean()), 4),
                "No_Orth_rho": round(float(gdf["No_Orth_rho"].mean()), 4),
                "Frozen_auroc": round(float(gdf["Frozen_auroc"].mean()), 4),
                "ProtGraft_auroc": round(float(gdf["ProtGraft_auroc"].mean()), 4),
                "No_Orth_auroc": round(float(gdf["No_Orth_auroc"].mean()), 4),
                "delta_auroc": round(float(d_au.mean()), 4),
                "delta_rho": round(float(d_rh.mean()), 4),
                "wilcoxon_p_auroc": float(f"{p_au:.3e}"),
                "wilcoxon_p_rho": float(f"{p_rh:.3e}"),
            }
            print(
                f"  [{bb} | {cat:18s} n={len(gdf):2d}] AUROC F={gdf['Frozen_auroc'].mean():.4f} -> PG={gdf['ProtGraft_auroc'].mean():.4f} (NoOrth={gdf['No_Orth_auroc'].mean():.4f}, p={p_au:.2e}) | "
                f"Rho F={gdf['Frozen_rho'].mean():.4f} -> PG={gdf['ProtGraft_rho'].mean():.4f}",
                flush=True,
            )

        # Folding Stability vs Cellular Context (OrganismalFitness + Binding + Activity) pooled summary
        for grp_name, cats in [("Folding_Stability", ["Stability"]), ("Cellular_Function", ["OrganismalFitness", "Binding", "Activity"]), ("All_Human", list(adf["category"].unique()))]:
            gdf = adf[adf["category"].isin(cats)]
            if len(gdf) == 0:
                continue
            d_au = gdf["ProtGraft_auroc"].to_numpy() - gdf["Frozen_auroc"].to_numpy()
            d_rh = gdf["ProtGraft_rho"].to_numpy() - gdf["Frozen_rho"].to_numpy()
            p_au = float(wilcoxon(d_au).pvalue) if len(d_au) >= 5 and np.any(d_au != 0) else 1.0
            # Pooled global AUROC across all variants in group
            m_g = np.isin(CAT_all, cats)
            bb_res["folding_vs_cellular"][grp_name] = {
                "n_assays": int(len(gdf)),
                "n_variants": int(m_g.sum()),
                "mean_assay_auroc_frozen": round(float(gdf["Frozen_auroc"].mean()), 4),
                "mean_assay_auroc_pg": round(float(gdf["ProtGraft_auroc"].mean()), 4),
                "mean_assay_auroc_noorth": round(float(gdf["No_Orth_auroc"].mean()), 4),
                "mean_assay_rho_frozen": round(float(gdf["Frozen_rho"].mean()), 4),
                "mean_assay_rho_pg": round(float(gdf["ProtGraft_rho"].mean()), 4),
                "mean_assay_rho_noorth": round(float(gdf["No_Orth_rho"].mean()), 4),
                "pooled_auroc_frozen": round(float(roc_auc_score(Y_bin[m_g], preds_prob["Frozen"][m_g])), 4),
                "pooled_auroc_pg": round(float(roc_auc_score(Y_bin[m_g], preds_prob["ProtGraft"][m_g])), 4),
                "pooled_auroc_noorth": round(float(roc_auc_score(Y_bin[m_g], preds_prob["No_Orth"][m_g])), 4),
                "wilcoxon_p_auroc": float(f"{p_au:.3e}"),
            }
            print(
                f"  >>> [{bb} | {grp_name:18s}] Assay AUROC {gdf['Frozen_auroc'].mean():.4f}->{gdf['ProtGraft_auroc'].mean():.4f} | "
                f"Pooled AUROC {bb_res['folding_vs_cellular'][grp_name]['pooled_auroc_frozen']:.4f}->{bb_res['folding_vs_cellular'][grp_name]['pooled_auroc_pg']:.4f}",
                flush=True,
            )

        out_summary["backbones"][bb] = bb_res
        npz_out[f"{bb}_assay_auroc_f"] = adf["Frozen_auroc"].to_numpy(dtype=np.float32)
        npz_out[f"{bb}_assay_auroc_pg"] = adf["ProtGraft_auroc"].to_numpy(dtype=np.float32)
        npz_out[f"{bb}_assay_rho_f"] = adf["Frozen_rho"].to_numpy(dtype=np.float32)
        npz_out[f"{bb}_assay_rho_pg"] = adf["ProtGraft_rho"].to_numpy(dtype=np.float32)

    (RES / "proteingym_dms_v1.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    np.savez_compressed(RES / "proteingym_dms_v1.npz", **npz_out)
    print(f"\n[32_proteingym_dms] DONE in {time.time()-t0:.1f}s -> {RES / 'proteingym_dms_v1.json'}", flush=True)


if __name__ == "__main__":
    main()
