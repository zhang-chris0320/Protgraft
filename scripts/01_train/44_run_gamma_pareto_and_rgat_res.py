#!/usr/bin/env python3
"""
44_run_gamma_pareto_and_rgat_res.py
  - Item 3 (P0): Continuous gamma_max Pareto sweep in {0.0, 0.05, 0.1, 0.2, 0.5}
    measuring Legacy Tm R2 & GRAVY R2 vs. cellular-context gains on ESM-2 150M (3 seeds)
    and SaProt 650M (seed 42).
  - Item 2a (P0): Table 2 stronger GNN baselines on ESM-2 150M (3 seeds):
    RGAT + Frozen Residual (Direct & Norm-Bounded) with L_centered-pres (lam=0.25),
    matching scripts/08_gnn_baselines.py evaluation protocol exactly + Legacy Tm/GRAVY R2.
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

orth24 = _load_mod("orth24", ROOT / "scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py")
cross38 = _load_mod("cross38", ROOT / "scripts/02_geometry_and_ablations/38b_run_cross_bb_orth_ablation.py")
gnn08 = _load_mod("gnn08", ROOT / "scripts/01_train/08_gnn_baselines.py")
mvp04 = orth24.mvp04

from protgraft.model import GraphResidualV2, centered_pairwise_preservation_loss


def train_protgraft_gamma(
    h_seq: torch.Tensor,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    degrees: torch.Tensor,
    tr_idx_t: torch.Tensor,
    ppi_edges: np.ndarray,
    gamma_max: float,
    U_top32: torch.Tensor,
    seed: int = 42,
    epochs: int = 30,
) -> Tuple[GraphResidualV2, Dict, float, float]:
    device = h_seq.device
    torch.cuda.reset_peak_memory_stats(device)
    orig_cls = orth24.GraphResidualV2

    class _GammaGRV2(orig_cls):
        def __init__(self, *args, **kwargs):
            kwargs["gamma_max"] = gamma_max
            super().__init__(*args, **kwargs)

    orth24.GraphResidualV2 = _GammaGRV2
    t0 = time.time()
    try:
        adapter, aux = orth24.train_with_custom_basis(
            h_seq, rel_embs, rel_mask, degrees, tr_idx_t, ppi_edges,
            custom_pcs=U_top32, seed=seed, epochs=epochs,
        )
    finally:
        orth24.GraphResidualV2 = orig_cls
    tr_time = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return adapter, aux, tr_time, peak_gb


class RGATResidualModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, num_rels: int = 4, bounded: bool = False, gamma_max: float = 0.5) -> None:
        super().__init__()
        self.bounded = bounded
        self.gamma_max = gamma_max
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.l1 = gnn08.RGATLayer(hidden_dim, num_rels=num_rels, dropout=0.1)
        self.l2 = gnn08.RGATLayer(hidden_dim, num_rels=num_rels, dropout=0.1)
        self.out_proj = nn.Linear(hidden_dim, in_dim)
        if not bounded:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        else:
            self.alpha = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("seq_mean", torch.zeros(in_dim))
        self.register_buffer("seq_std", torch.ones(in_dim))

    def set_stats(self, tr_h: torch.Tensor) -> None:
        self.seq_mean.copy_(tr_h.mean(dim=0))
        self.seq_std.copy_(tr_h.std(dim=0).clamp_min(1e-5))

    def _delta(self, h_seq: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        raw = self.out_proj(h2)
        if not self.bounded:
            return raw
        h_norm = h_seq.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.gamma_max * torch.tanh(self.alpha) * h_norm * F.normalize(raw, p=2, dim=-1, eps=1e-6)

    def forward(self, h_seq: torch.Tensor, ops: List, mask_nodes: torch.Tensor | None = None) -> torch.Tensor:
        hn = (h_seq - self.seq_mean) / self.seq_std
        x = F.gelu(self.in_proj(hn))
        h1 = self.l1(x, ops)
        h2 = self.l2(h1, ops)
        z_obs = h_seq + self._delta(h_seq, h2)
        if mask_nodes is not None:
            empty_ops = [
                torch.sparse_coo_tensor(
                    torch.zeros((2, 0), dtype=torch.long, device=h_seq.device),
                    torch.zeros(0, device=h_seq.device),
                    (h_seq.size(0), h_seq.size(0)),
                    device=h_seq.device,
                ).coalesce()
                for _ in ops
            ]
            h2_cold = self.l2(self.l1(x, empty_ops), empty_ops)
            z_cold = h_seq + self._delta(h_seq, h2_cold)
            return torch.where(mask_nodes.unsqueeze(-1), z_cold, z_obs)
        return z_obs


def train_rgat_res(
    h_seq: torch.Tensor,
    ops: List,
    rel_embs: torch.Tensor,
    rel_mask: torch.Tensor,
    tr_idx_t: torch.Tensor,
    ppi_edges: np.ndarray,
    seed: int,
    bounded: bool = False,
    epochs: int = 80,
    lam_pres: float = 0.25,
) -> Tuple[RGATResidualModel, float, float]:
    mvp04.set_seed(seed)
    device = h_seq.device
    N, D = h_seq.shape
    _, R, Dr = rel_embs.shape
    seq_mean = h_seq[tr_idx_t].mean(dim=0)

    torch.cuda.reset_peak_memory_stats(device)
    model = RGATResidualModel(D, hidden_dim=256, num_rels=R, bounded=bounded).to(device)
    model.set_stats(h_seq[tr_idx_t])
    head = mvp04.DistMultHead(D, R, Dr).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    rng = np.random.default_rng(seed)
    ep = rng.permutation(len(ppi_edges))
    nv = max(1000, int(0.1 * len(ppi_edges)))
    val_e = torch.from_numpy(ppi_edges[ep[:nv]]).long().to(device)
    tr_e = torch.from_numpy(ppi_edges[ep[nv:]]).long().to(device)

    best_va = 1e9
    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    for ep_i in range(1, epochs + 1):
        model.train(); head.train()
        z = model(h_seq, ops)
        ei = torch.randint(0, len(tr_e), (8192,), device=device)
        eu, ev = tr_e[ei, 0], tr_e[ei, 1]
        eneg = torch.randint(0, N, (8192,), device=device)
        loss_ppi = F.softplus(-(head.ppi_score(z[eu], z[ev]) - head.ppi_score(z[eu], z[eneg]))).mean()
        ni = torch.randint(0, N, (2048,), device=device)
        loss_align = head.channel_align_loss(z[ni], rel_embs[ni], rel_mask[ni])
        loss_pres = centered_pairwise_preservation_loss(h_seq[ni], z[ni], seq_mean)
        loss = loss_ppi + loss_align + lam_pres * loss_pres

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        sched.step()

        if ep_i % 5 == 0 or ep_i == epochs:
            model.eval(); head.eval()
            with torch.no_grad():
                zv = model(h_seq, ops)
                vn = torch.randint(0, N, (len(val_e),), device=device, generator=torch.Generator(device=device).manual_seed(seed))
                v_ppi = F.softplus(-(head.ppi_score(zv[val_e[:, 0]], zv[val_e[:, 1]]) - head.ppi_score(zv[val_e[:, 0]], zv[vn]))).mean()
                v_al = head.channel_align_loss(zv[:2048], rel_embs[:2048], rel_mask[:2048])
                v_pr = centered_pairwise_preservation_loss(h_seq[:1024], zv[:1024], seq_mean)
                vt = float((v_ppi + 0.5 * v_al + lam_pres * v_pr).item())
                if ep_i >= 15 and vt < best_va:
                    best_va = vt
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    tr_time = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return model, tr_time, peak_gb


def eval_full_suite(
    h_t: torch.Tensor,
    z_obs: torch.Tensor,
    z_cold_te: torch.Tensor,
    z_cold_all: torch.Tensor,
    U_top32: torch.Tensor,
    mu_tr: torch.Tensor,
    tr_idx_t: torch.Tensor,
    ds: Dict,
    frozen_probes: Dict,
    gomf_args: Dict,
    ppi_eval_args: Dict,
    seed: int = 42,
) -> Dict:
    is_tr, is_te = ds["is_tr"], ds["is_te"]
    m_tm = np.isfinite(ds["meltome_tm"])
    m_gr = np.isfinite(ds["gravy"])
    m_mem = ds["is_membrane"] >= 0
    m_loe = np.isfinite(ds["gn_loeuf"])
    m_gtau = np.isfinite(ds["gtex_tau"])
    m_cg = ds["cg_hi_vs_ar"] >= 0

    geom = mvp04.geometry_diagnostics(h_t, z_obs, tr_idx_t)
    delta_t = z_obs - h_t
    tot_e = float(delta_t.pow(2).sum().item())
    pc32_e = float(((delta_t @ U_top32).pow(2).sum()).item())
    pc32_pct = round(100.0 * pc32_e / max(tot_e, 1e-12), 4) if tot_e > 1e-8 else 0.0
    rel_disp = (delta_t.norm(dim=-1) / h_t.norm(dim=-1).clamp_min(1e-8)).cpu().numpy()

    z_np = z_obs.cpu().numpy()
    mu_z = z_np[is_tr].mean(axis=0)

    # Zero-retrain legacy frozen probes
    fp_tm = orth24.eval_with_frozen_ridge(*frozen_probes["meltome_tm"], z_np[is_te & m_tm], ds["meltome_tm"][is_te & m_tm])
    fp_gr = orth24.eval_with_frozen_ridge(*frozen_probes["gravy"], z_np[is_te & m_gr], ds["gravy"][is_te & m_gr])
    fp_loe = orth24.eval_with_frozen_ridge(*frozen_probes["gnomad_loeuf"], z_np[is_te & m_loe], ds["gn_loeuf"][is_te & m_loe])
    p_mem_f = orth24._gpu_logreg_pred(*frozen_probes["hpa_membrane"], z_np[is_te & m_mem])[:, 0]
    fp_mem = round(float(roc_auc_score(ds["is_membrane"][is_te & m_mem], p_mem_f)), 4)

    # Exact Table 2 evaluators (mvp04 GO-MF Obs/Cold + BioGRID '26 PPI)
    go_o = mvp04.eval_multilabel_probe(
        z_obs, gomf_args["Y_go"], gomf_args["tr_idx"], gomf_args["va_idx"], gomf_args["te_idx"], seed
    )
    go_c = mvp04.eval_multilabel_probe(
        z_obs, gomf_args["Y_go"], gomf_args["tr_idx"], gomf_args["va_idx"], gomf_args["te_idx"], seed, z_te_override=z_cold_te
    )
    ppi_r = mvp04.train_ppi_scorer_and_eval(z_obs, z_cold_all, ppi_eval_args["ppi22"], ppi_eval_args["queries"], seed)

    # Retrained cellular/biophysical benchmarks
    re_tm = orth24.eval_regression(z_np, ds["meltome_tm"], is_tr & m_tm, is_te & m_tm)["spearman"]
    re_oc = orth24.eval_multilabel(z_np, ds["Y_oc_sub"], is_tr & ds["oc_sub_m"], is_te & ds["oc_sub_m"])["macro_auprc"]
    re_gtau = orth24.eval_regression(z_np, ds["gtex_tau"], is_tr & m_gtau, is_te & m_gtau)["spearman"]
    re_corum = orth24.eval_pair_auroc(z_np, mu_z, ds["corum_sample"], ds["neg_pairs"])
    re_clingen = orth24.eval_binary(z_np, ds["cg_hi_vs_ar"], is_tr & m_cg, is_te & m_cg)["auroc"]

    return {
        "cka_top32": round(float(geom["cka_top32_pcs"]), 6),
        "cka_full": round(float(geom["cka_all_centered"]), 4),
        "centered_self_cos": round(float(geom["centered_self_cos_med"]), 4),
        "pc1_32_energy_pct": pc32_pct,
        "rel_disp_median": round(float(np.median(rel_disp)), 4),
        "rel_disp_max": round(float(np.max(rel_disp)), 4),
        "legacy_tm_r2": round(float(fp_tm["r2"]), 4),
        "legacy_tm_rho": round(float(fp_tm["spearman"]), 4),
        "legacy_gravy_r2": round(float(fp_gr["r2"]), 4),
        "legacy_hpa_mem_auroc": fp_mem,
        "legacy_gnomad_loeuf_rho": round(float(fp_loe["spearman"]), 4),
        "gomf_obs": round(float(go_o["macro_auprc"]), 4),
        "gomf_cold": round(float(go_c["macro_auprc"]), 4),
        "ppi26_both": round(float(ppi_r["biogrid_both_seen"]["mrr"]), 4),
        "ppi26_1un": round(float(ppi_r["biogrid_one_unseen"]["mrr"]), 4),
        "opencell_auprc": round(float(re_oc), 4),
        "clingen_auroc": round(float(re_clingen), 4),
        "corum_auroc": round(float(re_corum), 4),
        "gtex_tau_rho": round(float(re_gtau), 4),
        "retrained_tm_rho": round(float(re_tm), 4),
    }


def agg_seeds(rows: List[Dict]) -> Dict:
    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float))]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals)), 4)}
    return out


def main() -> None:
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[44_run] Running on {device}", flush=True)

    ds = cross38.load_shared_datasets()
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
    te_mask_t = torch.from_numpy(split_arr == "test").bool().to(device)
    all_mask_t = torch.ones(N, dtype=torch.bool, device=device)

    # Exact mvp04 GO-MF & PPI temporal eval arguments (matching Table 2 & 08_gnn_baselines!)
    go_df = pd.read_parquet(PROC / "labels_go_experimental.parquet")
    go_df = go_df[go_df["aspect"] == "F"]
    top50_go = go_df["go_id"].value_counts().head(50).index.tolist()
    go2c = {g: i for i, g in enumerate(top50_go)}
    Y_go = np.zeros((N, 50), dtype=np.float32)
    gf = go_df[go_df["go_id"].isin(go2c) & go_df["uniprot_acc"].isin(acc_to_idx)]
    Y_go[gf["uniprot_acc"].map(acc_to_idx).to_numpy(), gf["go_id"].map(go2c).to_numpy()] = 1.0
    gomf_args = {"Y_go": Y_go, "tr_idx": tr_idx, "va_idx": va_idx, "te_idx": te_idx}

    ppid_df = pd.read_parquet(PROC / "labels_ppi_temporal_delta.parquet")
    rng_q = np.random.default_rng(42)
    b_df = ppid_df[ppid_df["regime"] == "both_seen"]
    if len(b_df) > 2000:
        b_df = b_df.iloc[rng_q.choice(len(b_df), 2000, replace=False)]
    u_df = ppid_df[ppid_df["regime"] == "one_unseen"]
    one_u = np.where(u_df["src_in_2022"].to_numpy() == 0, u_df["src"].map(acc_to_idx).to_numpy(), u_df["dst"].map(acc_to_idx).to_numpy())
    one_v = np.where(u_df["src_in_2022"].to_numpy() == 0, u_df["dst"].map(acc_to_idx).to_numpy(), u_df["src"].map(acc_to_idx).to_numpy())
    ppi26_both = np.stack([b_df["src"].map(acc_to_idx).to_numpy(), b_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi26_1un = np.stack([one_u, one_v], axis=1)
    ppi_eval_args = {
        "ppi22": ds["ppi22"],
        "queries": {
            "biogrid_both_seen": ppi26_both,
            "biogrid_one_unseen": ppi26_1un,
        },
    }

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    rel_embs, rel_mask, degrees = sb["rel_embs"], sb["rel_mask"], sb["degrees"]

    # =========================================================================
    # PART A (ITEM 3): gamma_max Pareto Sweep on ESM-2 150M (3 seeds) & SaProt 650M (seed 42)
    # =========================================================================
    gamma_out: Dict = {"esm2_150m": {"seeds": [42, 3407, 2026], "sweep": {}}, "saprot_650m": {"seeds": [42], "sweep": {}}}

    for bb_key, emb_file, seeds in [
        ("esm2_150m", "esm2_150m_L1024.pt", [42, 3407, 2026]),
        ("saprot_650m", "saprot_650m_L1024.pt", [42]),
    ]:
        print(f"\n=== PART A: gamma_max Pareto Sweep on {bb_key} (seeds={seeds}) ===", flush=True)
        raw_obj = torch.load(ROOT / "data/embeddings_cache" / emb_file, map_location="cpu", weights_only=False)
        h_t = (raw_obj["embeddings"] if isinstance(raw_obj, dict) else raw_obj).float().to(device)
        mu_tr = h_t[tr_idx_t].mean(dim=0)
        _, _, Vh = torch.linalg.svd((h_t[tr_idx_t] - mu_tr).float(), full_matrices=False)
        U_top32 = Vh[:32].T.contiguous()

        h_np = h_t.cpu().numpy()
        is_tr = ds["is_tr"]
        frozen_probes = {
            "meltome_tm": orth24.fit_frozen_ridge(h_np[is_tr & np.isfinite(ds["meltome_tm"])], ds["meltome_tm"][is_tr & np.isfinite(ds["meltome_tm"])]),
            "gravy": orth24.fit_frozen_ridge(h_np[is_tr & np.isfinite(ds["gravy"])], ds["gravy"][is_tr & np.isfinite(ds["gravy"])]),
            "gnomad_loeuf": orth24.fit_frozen_ridge(h_np[is_tr & np.isfinite(ds["gn_loeuf"])], ds["gn_loeuf"][is_tr & np.isfinite(ds["gn_loeuf"])]),
            "hpa_membrane": orth24._gpu_logreg_fit(h_np[is_tr & (ds["is_membrane"] >= 0)], ds["is_membrane"][is_tr & (ds["is_membrane"] >= 0)], l2=5.0),
        }

        for gm in [0.0, 0.05, 0.1, 0.2, 0.5]:
            key = f"gamma_{gm:.2f}"
            per_seed = []
            for sd in seeds:
                if gm == 0.0:
                    z_obs, z_cold_te, z_cold_all = h_t, h_t, h_t
                    tr_s, vram_gb = 0.0, 0.0
                else:
                    ad, aux, tr_s, vram_gb = train_protgraft_gamma(
                        h_t, rel_embs, rel_mask, degrees, tr_idx_t, ds["ppi22"],
                        gamma_max=gm, U_top32=U_top32, seed=sd, epochs=30,
                    )
                    z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, rel_embs, rel_mask, degrees, aux, seed=sd)
                    z_cold_te, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, rel_embs, rel_mask, degrees, aux, force_zero_graph_mask=te_mask_t, seed=sd)
                    z_cold_all, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, rel_embs, rel_mask, degrees, aux, force_zero_graph_mask=all_mask_t, seed=sd)
                ev = eval_full_suite(h_t, z_obs, z_cold_te, z_cold_all, U_top32, mu_tr, tr_idx_t, ds, frozen_probes, gomf_args, ppi_eval_args, seed=sd)
                ev["train_time_s"] = round(tr_s, 2)
                ev["peak_vram_gb"] = round(vram_gb, 3)
                per_seed.append(ev)
                print(
                    f"  [{bb_key} {key} sd={sd}] LegacyTmR2={ev['legacy_tm_r2']:+.4f} GRAVY_R2={ev['legacy_gravy_r2']:.4f} "
                    f"GO={ev['gomf_obs']:.4f} Cold={ev['gomf_cold']:.4f} PPI={ev['ppi26_both']:.4f} "
                    f"OC={ev['opencell_auprc']:.4f} CG={ev['clingen_auroc']:.4f} CORUM={ev['corum_auroc']:.4f} "
                    f"disp={ev['rel_disp_median']:.3f}(max {ev['rel_disp_max']:.3f}) CKA32={ev['cka_top32']:.4f}",
                    flush=True,
                )
            gamma_out[bb_key]["sweep"][key] = {"gamma_max": gm, "per_seed": per_seed, "summary": agg_seeds(per_seed)}

        if bb_key == "esm2_150m":
            h_esm_t, U_esm_32, mu_esm_tr, esm_frozen_probes = h_t, U_top32, mu_tr, frozen_probes

    (RES / "gamma_max_pareto_v1.json").write_text(json.dumps(gamma_out, indent=2))
    print(f"Saved {RES / 'gamma_max_pareto_v1.json'}", flush=True)

    # =========================================================================
    # PART B (ITEM 2a): RGAT + Frozen Residual (+ L_centered-pres) on ESM-2 150M (3 seeds)
    # =========================================================================
    print("\n=== PART B: Table 2 Stronger GNN Baselines (RGAT + Frozen Residual + L_centered-pres) ===", flush=True)
    # Build exact 4-relation sparse ops matching scripts/08_gnn_baselines.py
    adj_ppi = gnn08.build_normalized_adj(ds["ppi22"][:, 0], ds["ppi22"][:, 1], N, device)
    pw_df = pd.read_parquet(PROC / "channel_reactome.parquet")
    pw_df = pw_df[pw_df["uniprot_acc"].isin(acc_to_idx)]
    op_pw = gnn08.build_bipartite_sparse(pw_df["uniprot_acc"].map(acc_to_idx).to_numpy(), pw_df["pathway_id"].tolist(), N, device, min_deg=3, max_deg=400)
    ptm_df = pd.read_parquet(PROC / "channel_ptm.parquet")
    ptm_df = ptm_df[ptm_df["uniprot_acc"].isin(acc_to_idx)]
    p_idx = ptm_df["uniprot_acc"].map(acc_to_idx).to_numpy()
    rel_bin = np.clip((ptm_df["position"].to_numpy() / np.maximum(meta["length"].to_numpy()[p_idx], 1.0) * 10).astype(int), 0, 9)
    ptm_tok = [f"{t}_{r}_b{b}" for t, r, b in zip(ptm_df["ptm_type"], ptm_df["residue"], rel_bin)]
    op_ptm = gnn08.build_bipartite_sparse(p_idx, ptm_tok, N, device, max_deg=5000)
    dis_df = pd.read_parquet(PROC / "channel_disease_ot_22.11.parquet")
    dis_df = dis_df[dis_df["uniprot_acc"].isin(acc_to_idx)]
    op_dis = gnn08.build_bipartite_sparse(dis_df["uniprot_acc"].map(acc_to_idx).to_numpy(), dis_df["diseaseId"].tolist(), N, device)
    ops = [adj_ppi, op_pw, op_ptm, op_dis]

    rgat_out: Dict = {"backbone": "esm2_150m", "seeds": [42, 3407, 2026], "methods": {}}
    for mname, bounded in [
        ("RGAT_FrozenRes_Direct", False),
        ("RGAT_FrozenRes_Bounded", True),
    ]:
        per_seed = []
        n_params = 0
        for sd in [42, 3407, 2026]:
            model, tr_s, vram_gb = train_rgat_res(
                h_esm_t, ops, rel_embs, rel_mask, tr_idx_t, ds["ppi22"],
                seed=sd, bounded=bounded, epochs=80, lam_pres=0.25,
            )
            n_params = sum(p.numel() for p in model.parameters())
            with torch.no_grad():
                z_obs = model(h_esm_t, ops)
                z_cold_te = model(h_esm_t, ops, mask_nodes=te_mask_t)
                z_cold_all = model(h_esm_t, ops, mask_nodes=all_mask_t)
            ev = eval_full_suite(h_esm_t, z_obs, z_cold_te, z_cold_all, U_esm_32, mu_esm_tr, tr_idx_t, ds, esm_frozen_probes, gomf_args, ppi_eval_args, seed=sd)
            ev["train_time_s"] = round(tr_s, 2)
            ev["peak_vram_gb"] = round(vram_gb, 3)
            ev["trainable_params"] = n_params
            per_seed.append(ev)
            print(
                f"  [{mname} sd={sd}] time={tr_s:.1f}s vram={vram_gb:.2f}GB "
                f"GO={ev['gomf_obs']:.4f} Cold={ev['gomf_cold']:.4f} PPI={ev['ppi26_both']:.4f} "
                f"CKA32={ev['cka_top32']:.4f} PC32leak={ev['pc1_32_energy_pct']:.1f}% "
                f"LegacyTmR2={ev['legacy_tm_r2']:+.4f} GRAVY_R2={ev['legacy_gravy_r2']:.4f}",
                flush=True,
            )
        rgat_out["methods"][mname] = {"trainable_params": n_params, "per_seed": per_seed, "summary": agg_seeds(per_seed)}

    (RES / "table2_rgat_res_v1.json").write_text(json.dumps(rgat_out, indent=2))
    print(f"Saved {RES / 'table2_rgat_res_v1.json'} | Total elapsed: {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
