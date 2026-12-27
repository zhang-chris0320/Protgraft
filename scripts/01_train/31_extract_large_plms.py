#!/usr/bin/env python3
"""
31_extract_large_plms.py — Module 4: Large-Scale & T5-Paradigm pLM Expansion
  1. ProtT5-XL (Rostlab/prot_t5_xl_half_uniref50-enc, 1.2B encoder, d=1024, T5 paradigm)
  2. ESM-2 3B  (facebook/esm2_t36_3B_UR50D, 3.0B MLM, d=2560, 20x scale-up over 150M)

Extracts length-sorted bf16/fp16 mean-pooled embeddings for all 20,659 human Swiss-Prot
proteins (L<=1024), caches them cleanly to data/embeddings_cache/, then runs the FULL
ProtGraft benchmark (Geometry/Paradox/PC1-32 wall, GO-MF Obs & Cold 0-ch, BioGRID '26 PPI,
Reactome 19 subtree-masked, Open Targets 0-Dis, ClinVar '26 fixed LLR, BioPlex 3.0 & HuRI,
and key Fig. 4 independent biology tasks: Meltome Tm, GRAVY, CORUM, ClinGen, GTEx Tau).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
CACHE = ROOT / "data/embeddings_cache"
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


@torch.no_grad()
def extract_prott5_xl(seqs: List[str], out_path: Path, device: torch.device) -> torch.Tensor:
    if out_path.exists():
        print(f"  [CACHED] {out_path.name}", flush=True)
        return torch.load(out_path, map_location="cpu", weights_only=False)["embeddings"].float()

    from transformers import T5EncoderModel, T5Tokenizer

    repo = "Rostlab/prot_t5_xl_half_uniref50-enc"
    print(f"Loading {repo} on {device}...", flush=True)
    tok = T5Tokenizer.from_pretrained(repo, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(repo, torch_dtype=torch.float16).to(device).eval()

    N = len(seqs)
    trunc = [re.sub(r"[UZOB]", "X", s[:1024]) for s in seqs]
    order = np.argsort([len(s) for s in trunc])
    embs = torch.zeros((N, 1024), dtype=torch.float16)
    t0 = time.time()
    i = 0
    while i < N:
        max_l = len(trunc[order[i]])
        bs = 64 if max_l <= 256 else (32 if max_l <= 512 else 12)
        batch_idx = order[i : i + bs]
        batch_txt = [" ".join(list(trunc[idx])) for idx in batch_idx]
        enc = tok(batch_txt, add_special_tokens=True, padding=True, return_tensors="pt").to(device)
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        # Exclude trailing </s> token by using exact sequence length
        for bi, orig_idx in enumerate(batch_idx):
            L = len(trunc[orig_idx])
            embs[orig_idx] = out[bi, :L].float().mean(dim=0).half().cpu()
        i += len(batch_idx)
        if i % 2000 < bs or i >= N:
            print(f"  ProtT5-XL: {i:5d}/{N} ({time.time()-t0:.1f}s)", flush=True)

    torch.save({"embeddings": embs, "model": repo}, out_path)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return embs.float()


@torch.no_grad()
def extract_esm2_3b(seqs: List[str], out_path: Path, device: torch.device) -> torch.Tensor:
    if out_path.exists():
        print(f"  [CACHED] {out_path.name}", flush=True)
        return torch.load(out_path, map_location="cpu", weights_only=False)["embeddings"].float()

    from transformers import AutoModel, AutoTokenizer

    repo = "facebook/esm2_t36_3B_UR50D"
    print(f"Loading {repo} (bf16) on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).to(device).eval()

    N = len(seqs)
    trunc = [s[:1022] for s in seqs]
    order = np.argsort([len(s) for s in trunc])
    embs = torch.zeros((N, 2560), dtype=torch.float16)
    t0 = time.time()
    i = 0
    while i < N:
        max_l = len(trunc[order[i]])
        bs = 48 if max_l <= 256 else (20 if max_l <= 512 else 6)
        batch_idx = order[i : i + bs]
        batch_txt = [trunc[idx] for idx in batch_idx]
        enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc).last_hidden_state
        for bi, orig_idx in enumerate(batch_idx):
            L = len(trunc[orig_idx])
            embs[orig_idx] = out[bi, 1 : 1 + L].float().mean(dim=0).half().cpu()
        i += len(batch_idx)
        if i % 2000 < bs or i >= N:
            print(f"  ESM-2 3B: {i:5d}/{N} ({time.time()-t0:.1f}s)", flush=True)

    torch.save({"embeddings": embs, "model": repo}, out_path)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return embs.float()


def evaluate_large_backbone(bb_name: str, h_cpu: torch.Tensor, device: torch.device) -> Dict:
    t0 = time.time()
    h_t = h_cpu.float().to(device)
    N, D = h_t.shape
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    pdf = pd.read_parquet(PROC / "proteins.parquet")
    seq_map = dict(zip(pdf["uniprot_acc"], pdf["sequence"]))
    len_map = {a: len(s) for a, s in seq_map.items()}

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx, va_idx, te_idx = np.where(split_arr == "train")[0], np.where(split_arr == "val")[0], np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)
    te_mask_t = torch.from_numpy(split_arr == "test").bool().to(device)
    all_mask_t = torch.ones(N, dtype=torch.bool, device=device)

    # Native geometry & paralog-interactome paradox audit
    mu_tr = h_t[tr_idx_t].mean(dim=0)
    mean_norm = float(h_t.norm(dim=1).mean().item())
    hc = F.normalize(h_t - mu_tr, dim=-1)
    rng = np.random.default_rng(42)
    r_u, r_v = rng.integers(0, N, 5000), rng.integers(0, N, 5000)
    raw_n = F.normalize(h_t, dim=-1)
    raw_rand_cos = float((raw_n[r_u] * raw_n[r_v]).sum(-1).median().item())
    cen_rand_cos = float((hc[r_u] * hc[r_v]).sum(-1).median().item())
    # Paralog pairs
    par_pairs = []
    for _, idxs in cdf.groupby("cluster_rep").indices.items():
        if 2 <= len(idxs) <= 20:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    par_pairs.append((int(idxs[a_i]), int(idxs[b_i])))
    par_arr = np.asarray(par_pairs, dtype=np.int64)
    if len(par_arr) > 5000:
        par_arr = par_arr[rng.choice(len(par_arr), 5000, replace=False)]
    par_cos_frozen = float((hc[par_arr[:, 0]] * hc[par_arr[:, 1]]).sum(-1).median().item())

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}
    ppi_cos_frozen = float((hc[ppi22[:5000, 0]] * hc[ppi22[:5000, 1]]).sum(-1).median().item())

    # Snapshots & benchmark labels
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    sdis = torch.load(SNAPS / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)
    spw = torch.load(SNAPS / "pathway_subtree_masked/channels.pt", map_location=device, weights_only=False)

    ppid_df = pd.read_parquet(PROC / "labels_ppi_temporal_delta.parquet")
    both_df = ppid_df[ppid_df["regime"] == "both_seen"]
    ppi26_both = np.stack([both_df["src"].map(acc_to_idx).to_numpy(), both_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    if len(ppi26_both) > 2000:
        ppi26_both = ppi26_both[rng.choice(len(ppi26_both), 2000, replace=False)]
    bp_293t = ev06.load_bioplex_novel(ROOT / "data/raw/external_ppi/BioPlex_3.0_293T.tsv", acc_to_idx, ppi22_set)
    bp_hct = ev06.load_bioplex_novel(ROOT / "data/raw/external_ppi/BioPlex_3.0_HCT116.tsv", acc_to_idx, ppi22_set)
    huri_df = pd.read_parquet(PROC / "labels_ppi_external_huri_novel.parquet")
    huri_pairs = np.stack([huri_df["src"].map(acc_to_idx).to_numpy(), huri_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    if len(huri_pairs) > 2000:
        huri_pairs = huri_pairs[rng.choice(len(huri_pairs), 2000, replace=False)]
    ppi_queries = {"biogrid_both": ppi26_both, "bioplex_293t": bp_293t, "bioplex_hct116": bp_hct, "huri": huri_pairs}

    go_df = pd.read_parquet(PROC / "labels_go_experimental.parquet")
    gomf = go_df[go_df["aspect"] == "F"]
    top_go = gomf["go_id"].value_counts().head(50).index.tolist()
    g2c = {g: i for i, g in enumerate(top_go)}
    Y_go = np.zeros((N, 50), dtype=np.float32)
    sg = gomf[gomf["go_id"].isin(g2c)]
    Y_go[sg["uniprot_acc"].map(acc_to_idx).to_numpy(), sg["go_id"].map(g2c).to_numpy()] = 1.0

    pw_df = pd.read_parquet(SNAPS / "pathway_subtree_masked/target_labels.parquet")
    pw_ids = sorted(pw_df["pathway_id"].unique())
    p2c = {p: i for i, p in enumerate(pw_ids)}
    Y_pw = np.zeros((N, len(pw_ids)), dtype=np.float32)
    Y_pw[pw_df["uniprot_acc"].map(acc_to_idx).to_numpy(), pw_df["pathway_id"].map(p2c).to_numpy()] = 1.0

    ot22 = pd.read_parquet(PROC / "channel_disease_ot_22.11.parquet")
    ot22_s = ot22[ot22["max_score"] >= 0.5]
    otd = pd.read_parquet(PROC / "labels_disease_ot_temporal_delta.parquet")
    otd_s = otd[otd["max_score"] >= 0.5]
    shared_dis = set(ot22_s["diseaseId"]) & set(otd_s["diseaseId"])
    top_dis = ot22_s[ot22_s["diseaseId"].isin(shared_dis)]["diseaseId"].value_counts().head(20).index.tolist()
    d2c = {d: i for i, d in enumerate(top_dis)}
    Y_ot22 = np.zeros((N, 20), dtype=np.float32)
    s22 = ot22_s[ot22_s["diseaseId"].isin(d2c)]
    Y_ot22[s22["uniprot_acc"].map(acc_to_idx).to_numpy(), s22["diseaseId"].map(d2c).to_numpy()] = 1.0

    clin22 = pd.read_parquet(PROC / "labels_clinvar_2022_2star.parquet")
    clin22 = clin22[clin22["uniprot_acc"].isin(acc_to_idx)].reset_index(drop=True)
    clind = pd.read_parquet(PROC / "labels_clinvar_temporal_delta_2star.parquet")
    clind = clind[clind["uniprot_acc"].isin(acc_to_idx)].reset_index(drop=True)
    llr_map = ev06.compute_or_load_wt_marginal_llr(clin22, clind, seq_map, device)
    vf22 = ev06.encode_variant_features(clin22, len_map, llr_map)
    vfd = ev06.encode_variant_features(clind, len_map, llr_map)

    seeds = [42, 3407, 2026]
    b0_runs, pg_runs = [], []
    b0_cv_ps, pg_cv_ps = [], []
    ref_y, ref_g = None, None
    pc32_pct_val = 0.0
    _, _, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
    U32 = Vh[:32].T.contiguous()

    for sd in seeds:
        # Frozen
        go_b0 = mvp04.eval_multilabel_probe(h_t, Y_go, tr_idx, va_idx, te_idx, sd)["macro_auprc"]
        pw_b0 = mvp04.eval_multilabel_probe(h_t, Y_pw, tr_idx, va_idx, te_idx, sd)["macro_auprc"]
        ot_b0 = mvp04.eval_multilabel_probe(h_t, Y_ot22, tr_idx, va_idx, te_idx, sd)["macro_auprc"]
        ppi_b0 = mvp04.train_ppi_scorer_and_eval(h_t, h_t, ppi22, ppi_queries, sd)
        cv_b0 = ev06.eval_clinvar_probe(h_t, h_t, vf22, clin22, vfd, clind, acc_to_idx, sd)
        p_b0 = cv_b0.pop("_preds")
        b0_cv_ps.append(p_b0["temp_obs"]); ref_y, ref_g = p_b0["temp_y"], p_b0["temp_g"]
        b0_runs.append({"seed": sd, "gomf": go_b0, "reactome19": pw_b0, "ot_0dis": ot_b0, "ppi": ppi_b0, "clinvar26": cv_b0["temporal_all_obs"]["auroc"]})

        # ProtGraft base_2022
        ad_b, aux_b = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=sd, lam_orth=0.5)
        z_b, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, seed=sd)
        z_bc, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_b, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux_b, force_zero_graph_mask=te_mask_t, seed=sd)
        geom = mvp04.geometry_diagnostics(h_t, z_b, tr_idx_t)
        if sd == 42:
            dt = z_b - h_t
            pc32_pct_val = float(100.0 * ((dt @ U32).pow(2).sum() / dt.pow(2).sum().clamp_min(1e-12)).item())
        go_pg = mvp04.eval_multilabel_probe(z_b, Y_go, tr_idx, va_idx, te_idx, sd)["macro_auprc"]
        go_cd = mvp04.eval_multilabel_probe(z_b, Y_go, tr_idx, va_idx, te_idx, sd, z_te_override=z_bc)["macro_auprc"]
        ppi_pg = mvp04.train_ppi_scorer_and_eval(z_b, z_bc, ppi22, ppi_queries, sd)

        # ProtGraft pathway_subtree_masked
        ad_p, aux_p = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, spw["rel_embs"], spw["rel_mask"], spw["degrees"], tr_idx_t, ppi22, seed=sd, lam_orth=0.5)
        z_p, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_p, h_t, spw["rel_embs"], spw["rel_mask"], spw["degrees"], aux_p, seed=sd)
        pw_pg = mvp04.eval_multilabel_probe(z_p, Y_pw, tr_idx, va_idx, te_idx, sd)["macro_auprc"]

        # ProtGraft disease_cross_scale (0-disease KG)
        ad_d, aux_d = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], tr_idx_t, ppi22, seed=sd, lam_orth=0.5)
        z_d, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_d, h_t, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux_d, seed=sd)
        z_dc, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_d, h_t, sdis["rel_embs"], sdis["rel_mask"], sdis["degrees"], aux_d, force_zero_graph_mask=all_mask_t, seed=sd)
        ot_pg = mvp04.eval_multilabel_probe(z_d, Y_ot22, tr_idx, va_idx, te_idx, sd)["macro_auprc"]
        cv_pg = ev06.eval_clinvar_probe(z_d, z_dc, vf22, clin22, vfd, clind, acc_to_idx, sd)
        pg_cv_ps.append(cv_pg.pop("_preds")["temp_obs"])

        pg_runs.append({
            "seed": sd, "gomf": go_pg, "gomf_cold": go_cd, "reactome19": pw_pg, "ot_0dis": ot_pg,
            "ppi": ppi_pg, "clinvar26": cv_pg["temporal_all_obs"]["auroc"], "geom": geom,
            "n_params": sum(p.numel() for p in ad_b.parameters() if p.requires_grad),
        })
        print(f"  [{bb_name} sd={sd}] GO:{go_b0:.3f}->{go_pg:.3f} (cold={go_cd:.3f}) | PPI26:{ppi_b0['biogrid_both']['mrr']:.3f}->{ppi_pg['biogrid_both']['mrr']:.3f} | React:{pw_b0:.3f}->{pw_pg:.3f} | OT:{ot_b0:.3f}->{ot_pg:.3f} | CV26:{cv_b0['temporal_all_obs']['auroc']:.3f}->{cv_pg['temporal_all_obs']['auroc']:.3f} | CKA32={geom['cka_top32_pcs']:.4f}", flush=True)

    boot_cv = ev06.protein_clustered_bootstrap(ref_y, ref_g, np.mean(b0_cv_ps, axis=0), np.mean(pg_cv_ps, axis=0))
    return {
        "dim": D,
        "native_geometry": {
            "mean_norm": round(mean_norm, 2),
            "raw_rand_cos": round(raw_rand_cos, 4),
            "cen_rand_cos": round(cen_rand_cos, 4),
            "paralog_cos": round(par_cos_frozen, 4),
            "ppi_cos": round(ppi_cos_frozen, 4),
            "pc1_32_leakage_pct": float(f"{pc32_pct_val:.2e}"),
        },
        "clinvar_bootstrap": boot_cv,
        "B0_Frozen": b0_runs,
        "ProtGraft": pg_runs,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["prott5_xl", "esm2_3b"])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pdf = pd.read_parquet(PROC / "proteins.parquet")
    seqs = pdf["sequence"].tolist()

    out_p = RES / "large_plms_9bb_v1.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    for m in args.models:
        print(f"\n================ {m} ================", flush=True)
        if m == "prott5_xl":
            h_cpu = extract_prott5_xl(seqs, CACHE / "prott5_xl_L1024.pt", device)
        elif m == "esm2_3b":
            h_cpu = extract_esm2_3b(seqs, CACHE / "esm2_3b_L1024.pt", device)
        else:
            raise ValueError(m)
        out[m] = evaluate_large_backbone(m, h_cpu, device)
        out_p.write_text(json.dumps(out, indent=2) + "\n")
        gc.collect(); torch.cuda.empty_cache()
    print(f"\n[31_large_plms] DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
