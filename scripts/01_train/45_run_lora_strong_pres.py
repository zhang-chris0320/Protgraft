#!/usr/bin/env python3
"""
45_run_lora_strong_pres.py — Item 2b (P0):
Table 2 stronger LoRA baseline:
  - KG LoRA (r=16) + strong L_centered-pres (lam_pres=2.0, 8x stronger than default 0.25)
  - Also evaluates exact Zero-Retrain Legacy Tm R2 & GRAVY R2 (previously '---' in Table 2!)
    for both lam_pres=0.25 (seed 42 audit) and lam_pres=2.0 (3 seeds: 42, 3407, 2026)
    under the exact scripts/05_train_weight_injection.py & mvp04 evaluation protocol.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))

def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

wi05 = _load_mod("wi05", ROOT / "scripts/01_train/05_train_weight_injection.py")
orth24 = _load_mod("orth24", ROOT / "scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py")
cross38 = _load_mod("cross38", ROOT / "scripts/02_geometry_and_ablations/38b_run_cross_bb_orth_ablation.py")
mvp04 = orth24.mvp04


def agg_seeds(rows: List[Dict]) -> Dict:
    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float))]
    return {k: {"mean": round(float(np.mean([r[k] for r in rows])), 4), "sd": round(float(np.std([r[k] for r in rows])), 4)} for k in keys}


def main() -> None:
    t0 = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[45_lora_pres] Running on {device}", flush=True)

    ds = cross38.load_shared_datasets()
    repo = "facebook/esm2_t30_150M_UR50D"
    max_len = 1024

    emb_data = torch.load(ROOT / f"data/embeddings_cache/esm2_150m_L{max_len}.pt", map_location="cpu", weights_only=False)
    h_seq = emb_data["embeddings"].float().to(device)
    accs = emb_data["uniprot_acc"]
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N, D = h_seq.shape

    pdf = pd.read_parquet(PROC / "proteins.parquet")
    seq_map = dict(zip(pdf["uniprot_acc"], pdf["sequence"]))
    trunc_seqs = [seq_map[a][:max_len] for a in accs]

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_idx = np.where(split_arr == "train")[0]
    va_idx = np.where(split_arr == "val")[0]
    te_idx = np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)

    mu_tr = h_seq[tr_idx_t].mean(dim=0)
    _, _, Vh = torch.linalg.svd((h_seq[tr_idx_t] - mu_tr).float(), full_matrices=False)
    U_top32 = Vh[:32].T.contiguous()

    # Zero-retrain frozen probes
    h_np = h_seq.cpu().numpy()
    is_tr, is_te = ds["is_tr"], ds["is_te"]
    m_tm, m_gr = np.isfinite(ds["meltome_tm"]), np.isfinite(ds["gravy"])
    fp_tm_fit = orth24.fit_frozen_ridge(h_np[is_tr & m_tm], ds["meltome_tm"][is_tr & m_tm])
    fp_gr_fit = orth24.fit_frozen_ridge(h_np[is_tr & m_gr], ds["gravy"][is_tr & m_gr])

    # Exact Table 2 GO-MF & PPI temporal eval arguments
    go_df = pd.read_parquet(PROC / "labels_go_experimental.parquet")
    go_df = go_df[go_df["aspect"] == "F"]
    top50_go = go_df["go_id"].value_counts().head(50).index.tolist()
    go2c = {g: i for i, g in enumerate(top50_go)}
    Y_go = np.zeros((N, 50), dtype=np.float32)
    gf = go_df[go_df["go_id"].isin(go2c) & go_df["uniprot_acc"].isin(acc_to_idx)]
    Y_go[gf["uniprot_acc"].map(acc_to_idx).to_numpy(), gf["go_id"].map(go2c).to_numpy()] = 1.0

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

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    rel_embs, rel_mask, degrees = sb["rel_embs"], sb["rel_mask"], sb["degrees"]

    out: Dict = {"backbone": "esm2_150m", "configs": {}}

    # Run strong L_centered-pres (lam_pres=2.0, 3 seeds; lam_pres=0.25 is already in Table 2 & kg_baselines_16m_v1.json!)
    out_p = RES / "table2_lora_strong_pres_v1.json"
    for cname, lam_p, seeds in [
        ("KG_LoRA_r16_lam2.0", 2.0, [42, 3407, 2026]),
    ]:
        print(f"\n=== {cname} (lam_pres={lam_p}, seeds={seeds}) ===", flush=True)
        rows = []
        n_params = 0
        for sd in seeds:
            res = wi05.train_and_extract_parametric(
                method="M2_KG_LoRA",
                repo=repo,
                trunc_seqs=trunc_seqs,
                h_seq=h_seq,
                rel_embs=rel_embs,
                rel_mask=rel_mask,
                degrees=degrees,
                rel_embs_26=rel_embs,
                rel_mask_26=rel_mask,
                degrees_26=degrees,
                tr_idx_t=tr_idx_t,
                ppi22=ds["ppi22"],
                seed=sd,
                steps=800,
                pairs_per_step=16,
                max_len=max_len,
                lam_pres=lam_p,
            )
            z_obs = res["z_obs"]
            z_cold = res["z_cold"]
            comp = res["compute"]
            n_params = int(comp["trainable_params"])
            geom = mvp04.geometry_diagnostics(h_seq, z_obs, tr_idx_t)
            delta_t = z_obs - h_seq
            tot_e = float(delta_t.pow(2).sum().item())
            pc32_e = float(((delta_t @ U_top32).pow(2).sum()).item())
            pc32_pct = round(100.0 * pc32_e / max(tot_e, 1e-12), 4) if tot_e > 1e-8 else 0.0

            z_np = z_obs.cpu().numpy()
            fp_tm = orth24.eval_with_frozen_ridge(*fp_tm_fit, z_np[is_te & m_tm], ds["meltome_tm"][is_te & m_tm])
            fp_gr = orth24.eval_with_frozen_ridge(*fp_gr_fit, z_np[is_te & m_gr], ds["gravy"][is_te & m_gr])

            go_o = mvp04.eval_multilabel_probe(z_obs, Y_go, tr_idx, va_idx, te_idx, sd)
            go_c = mvp04.eval_multilabel_probe(z_obs, Y_go, tr_idx, va_idx, te_idx, sd, z_te_override=z_cold)
            ppi_r = mvp04.train_ppi_scorer_and_eval(z_obs, z_cold, ds["ppi22"], ppi_queries, sd)

            rec = {
                "seed": sd,
                "train_time_s": round(float(comp["train_time_sec"]), 1),
                "inf_time_s": round(float(comp["extract_time_sec"]), 1),
                "peak_vram_gb": round(float(comp["peak_vram_gb"]), 2),
                "gomf_obs": round(float(go_o["macro_auprc"]), 4),
                "gomf_cold": round(float(go_c["macro_auprc"]), 4),
                "ppi26_both": round(float(ppi_r["biogrid_both_seen"]["mrr"]), 4),
                "ppi26_1un": round(float(ppi_r["biogrid_one_unseen"]["mrr"]), 4),
                "cka_top32": round(float(geom["cka_top32_pcs"]), 4),
                "cka_full": round(float(geom["cka_all_centered"]), 4),
                "centered_self_cos": round(float(geom["centered_self_cos_med"]), 4),
                "pc1_32_energy_pct": pc32_pct,
                "legacy_tm_r2": round(float(fp_tm["r2"]), 4),
                "legacy_gravy_r2": round(float(fp_gr["r2"]), 4),
            }
            rows.append(rec)
            print(
                f"  [{cname} sd={sd}] time={rec['train_time_s']:.1f}s vram={rec['peak_vram_gb']:.2f}GB "
                f"GO={rec['gomf_obs']:.4f} Cold={rec['gomf_cold']:.4f} PPI={rec['ppi26_both']:.4f} "
                f"CKA32={rec['cka_top32']:.4f} PC32leak={rec['pc1_32_energy_pct']:.1f}% "
                f"LegacyTmR2={rec['legacy_tm_r2']:+.4f} GRAVY_R2={rec['legacy_gravy_r2']:.4f}",
                flush=True,
            )
            out["configs"][cname] = {"lam_pres": lam_p, "trainable_params": n_params, "per_seed": rows, "summary": agg_seeds(rows)}
            out["elapsed_s"] = round(time.time() - t0, 1)
            out_p.write_text(json.dumps(out, indent=2) + "\n")
            del z_obs, z_cold, res
            torch.cuda.empty_cache()

    print(f"\n[45_lora_pres] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
