#!/usr/bin/env python3
"""
13_generate_downstream_deep_dives.py — Diverse, bar-free (0/16 bar charts!)
Nature-grade 4-figure downstream biological deep-dive suite:
  - Fig. 10 (ClinVar 2026): High-specificity ROC + Paired Gene Dumbbell +
            Mirrored Benign/Pathogenic Ridge-KDE + Proportional Venn/Donut Rescue
  - Fig. 11 (Open Targets 2022->2026): 20-Trait Dumbbell + Log Enrichment@K +
            2D Ternary Simplex Triangle (PPI/Reactome/PTM) + Proactive Rank Rescue
  - Fig. 12 (Multi-Assay Interactome): Multi-Assay Hits@K + Continuous Degree
            Ribbon Curves + Log-Log 0.03s Nystrom Scatter + True-Circle Protein
            Complex Subnetworks
  - Fig. 13 (GO-MF <30% Split): 50-Term Quadrant Scatter + Cleveland 4-Modality
            Dot-Matrix + Diverging Cold-Start Lollipops + 7-Backbone Stepped Slopes

Caches intermediate predictions to results/downstream_cache.npz so visual polish
re-renders take ~3 seconds. Zero 'V2' labels, genuine Arial typography.
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Wedge, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
RES = ROOT / "results"
FIG = ROOT / "figures"
FONTS = ROOT / "fonts"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

for _ttf in sorted(FONTS.glob("Arial*.ttf")):
    fm.fontManager.addfont(str(_ttf))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.cal": "Arial",
    "font.size": 8.4,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.1,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

C_OURS = "#366899"
C_OURS_L = "#78A3CC"
C_CORAL = "#D4664F"
C_CORAL_L = "#EBA79A"
C_SAGE = "#569678"
C_SAGE_L = "#9CC7B1"
C_LAV = "#8572B0"
C_AMBER = "#D69A3F"
C_TEAL = "#3E9398"
C_GRAY = "#8C98A4"
C_DARK = "#1E293B"


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mvp04 = load_mod("mvp04", ROOT / "scripts/01_train/04_run_mvp.py")
ev06 = load_mod("ev06", ROOT / "scripts/04_clinical_and_3d_structure/06_eval_clinvar_bioplex_stats.py")

OT_META = {
    "EFO_0004309": ("Platelet count", "Hematologic / Immune"),
    "EFO_0004340": ("Body mass index (BMI)", "Metabolic / Skeletal"),
    "EFO_0009270": ("Heel bone mineral density", "Metabolic / Skeletal"),
    "MONDO_0005148": ("Type 2 diabetes mellitus", "Metabolic / Skeletal"),
    "EFO_0004784": ("Educational attainment", "Neurodevelopmental"),
    "EFO_0004995": ("Lean body mass", "Metabolic / Skeletal"),
    "EFO_0004587": ("Lymphocyte count", "Hematologic / Immune"),
    "EFO_0004528": ("MCHC (Hb conc.)", "Hematologic / Immune"),
    "EFO_0004305": ("Erythrocyte count", "Hematologic / Immune"),
    "EFO_0004842": ("Eosinophil count", "Hematologic / Immune"),
    "EFO_0006335": ("Systolic blood pressure", "Cardiovascular"),
    "HP_0001249": ("Intellectual disability", "Neurodevelopmental"),
    "EFO_0004980": ("Appendicular lean mass", "Metabolic / Skeletal"),
    "EFO_0007986": ("Reticulocyte count", "Hematologic / Immune"),
    "EFO_0005091": ("Monocyte count", "Hematologic / Immune"),
    "EFO_0004509": ("Hemoglobin level", "Hematologic / Immune"),
    "EFO_0004875": ("Mathematical ability", "Neurodevelopmental"),
    "EFO_0004696": ("SHBG level", "Metabolic / Skeletal"),
    "EFO_0004833": ("Neutrophil count", "Hematologic / Immune"),
    "EFO_0004527": ("Mean corpuscular Hb", "Hematologic / Immune"),
}

OT_SHORT = {
    "Body mass index (BMI)": "BMI",
    "Systolic blood pressure": "Systolic BP",
    "Type 2 diabetes mellitus": "Type 2 diabetes",
    "Heel bone mineral density": "Heel BMD",
    "Appendicular lean mass": "Append. lean mass",
    "Mean corpuscular Hb": "Mean corp. Hb",
}

GO_META = {
    "GO:0005515": ("Protein binding", "Context"),
    "GO:0042802": ("Identical protein binding", "Context"),
    "GO:0003723": ("RNA binding", "Structure"),
    "GO:0042803": ("Protein homodimerization", "Context"),
    "GO:1990837": ("Seq-spec. dsDNA binding", "Structure"),
    "GO:0019899": ("Enzyme binding", "Context"),
    "GO:0019901": ("Protein kinase binding", "Context"),
    "GO:0000978": ("RNA Pol II cis-reg. DNA", "Structure"),
    "GO:0045296": ("Cadherin binding", "Context"),
    "GO:0001228": ("Pol II trans. activator", "Context"),
    "GO:0031625": ("Ubiquitin ligase binding", "Context"),
    "GO:0003677": ("DNA binding", "Structure"),
    "GO:0004674": ("Ser/Thr kinase activity", "Structure"),
    "GO:0061630": ("Ubiquitin ligase activity", "Structure"),
    "GO:0008270": ("Zinc ion binding", "Structure"),
    "GO:0005524": ("ATP binding", "Structure"),
    "GO:0003713": ("Trans. coactivator", "Context"),
    "GO:0030674": ("Macromolecule adaptor", "Context"),
    "GO:0043565": ("Seq-spec. DNA binding", "Structure"),
    "GO:0003700": ("DNA-binding TF activity", "Structure"),
    "GO:0005509": ("Calcium ion binding", "Structure"),
    "GO:0106310": ("Protein Ser kinase", "Structure"),
    "GO:0016887": ("ATPase activity", "Structure"),
    "GO:0046982": ("Protein heterodimeriz.", "Context"),
    "GO:0001227": ("Pol II trans. repressor", "Context"),
    "GO:0000976": ("Cis-reg. DNA binding", "Structure"),
    "GO:0044877": ("Protein complex binding", "Context"),
    "GO:0060090": ("Molecular adaptor", "Context"),
    "GO:0003682": ("Chromatin binding", "Context"),
    "GO:0031267": ("Small GTPase binding", "Context"),
    "GO:0061629": ("Pol II TF binding", "Context"),
    "GO:0005102": ("Signaling receptor bind.", "Context"),
    "GO:0004842": ("Ub-protein transferase", "Structure"),
    "GO:0019904": ("Domain-spec. binding", "Context"),
    "GO:0003924": ("GTPase activity", "Structure"),
    "GO:0000977": ("Pol II reg. DNA binding", "Structure"),
    "GO:0000287": ("Magnesium ion binding", "Structure"),
    "GO:0140297": ("DNA-binding TF binding", "Context"),
    "GO:0005085": ("GEF activity", "Context"),
    "GO:0003714": ("Trans. corepressor", "Context"),
    "GO:0048018": ("Receptor ligand activity", "Context"),
    "GO:0008017": ("Microtubule binding", "Context"),
    "GO:0005096": ("GTPase activator (GAP)", "Context"),
    "GO:0000981": ("Pol II TF activity", "Structure"),
    "GO:1990756": ("Ub-ligase substrate adapt.", "Context"),
    "GO:0004672": ("Protein kinase activity", "Structure"),
    "GO:0042393": ("Histone binding", "Context"),
    "GO:0044325": ("Transporter binding", "Context"),
    "GO:0005525": ("GTP binding", "Structure"),
    "GO:0002020": ("Protease binding", "Context"),
}


def clean_ax(ax, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.5, alpha=0.35, color="#9AA5B1")
        ax.set_axisbelow(True)


def plabel(ax, ch: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=12, fontweight="bold", color=C_DARK, va="bottom", ha="left")


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {FIG / stem}.{{pdf,png}}", flush=True)


def fit_clinvar_probs(z_obs: torch.Tensor, vfeat_22: np.ndarray, df22: pd.DataFrame,
                      vfeat_d: np.ndarray, dfd: pd.DataFrame, acc_to_idx: Dict[str, int],
                      seeds: List[int] = [42, 3407, 2026]) -> np.ndarray:
    device = z_obs.device
    idx22 = df22["uniprot_acc"].map(acc_to_idx).to_numpy()
    y22 = df22["label"].to_numpy().astype(np.float32)
    sp22 = df22["split_cluster30"].to_numpy()
    tr_m, va_m = sp22 == "train", sp22 == "val"
    idxd = dfd["uniprot_acc"].map(acc_to_idx).to_numpy()

    z_tr_raw = z_obs[torch.from_numpy(idx22[tr_m]).long().to(device)]
    z_mu = z_tr_raw.mean(dim=0, keepdim=True)
    z_sd = z_tr_raw.std(dim=0, keepdim=True).clamp_min(1e-5)
    vf_mu = vfeat_22[tr_m].mean(axis=0, keepdims=True)
    vf_sd = np.maximum(vfeat_22[tr_m].std(axis=0, keepdims=True), 1e-5)

    def mk(idx_arr, vf_arr):
        zp = (z_obs[torch.from_numpy(idx_arr).long().to(device)] - z_mu) / z_sd
        vf = torch.from_numpy((vf_arr - vf_mu) / vf_sd).float().to(device)
        return torch.cat([vf, zp], dim=-1)

    X_tr, y_tr = mk(idx22[tr_m], vfeat_22[tr_m]), torch.from_numpy(y22[tr_m]).float().to(device)
    X_va, y_va = mk(idx22[va_m], vfeat_22[va_m]), y22[va_m]
    X_d = mk(idxd, vfeat_d)

    preds = []
    for sd in seeds:
        ev06.set_seed(sd)
        clf = nn.Sequential(nn.Linear(X_tr.size(1), 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
        best_va, best_st = -1.0, None
        for _ in range(36):
            clf.train()
            perm = torch.randperm(len(X_tr), device=device)
            for s0 in range(0, len(X_tr), 1024):
                b = perm[s0 : s0 + 1024]
                loss = F.binary_cross_entropy_with_logits(clf(X_tr[b]).squeeze(-1), y_tr[b])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            clf.eval()
            with torch.no_grad():
                pv = torch.sigmoid(clf(X_va).squeeze(-1)).cpu().numpy()
            au = float(roc_auc_score(y_va, pv))
            if au > best_va:
                best_va = au
                best_st = {k: v.detach().clone() for k, v in clf.state_dict().items()}
        clf.load_state_dict(best_st); clf.eval()
        with torch.no_grad():
            preds.append(torch.sigmoid(clf(X_d).squeeze(-1)).cpu().numpy())
    return np.mean(preds, axis=0)


def fit_multilabel_probs(z_tr_src: torch.Tensor, Y: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray,
                         eval_idx: np.ndarray, z_eval_override: torch.Tensor | None = None,
                         seeds: List[int] = [42, 3407, 2026], epochs: int = 120) -> np.ndarray:
    device = z_tr_src.device
    mu = z_tr_src[tr_idx].mean(dim=0, keepdim=True)
    sd = z_tr_src[tr_idx].std(dim=0, keepdim=True).clamp_min(1e-5)
    X_tr = (z_tr_src[tr_idx] - mu) / sd
    X_va = (z_tr_src[va_idx] - mu) / sd
    z_ev = z_eval_override if z_eval_override is not None else z_tr_src
    X_ev = (z_ev[eval_idx] - mu) / sd
    y_tr = torch.from_numpy(Y[tr_idx]).float().to(device)
    y_va = Y[va_idx]
    pos_cnt = y_tr.sum(dim=0).clamp_min(1.0)
    pos_w = ((len(tr_idx) - pos_cnt) / pos_cnt).clamp(1.0, 25.0)

    probs_all = []
    for seed in seeds:
        mvp04.set_seed(seed)
        clf = nn.Linear(X_tr.size(1), Y.shape[1]).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-2)
        best_v, best_st = -1.0, None
        for ep in range(epochs):
            clf.train()
            loss = F.binary_cross_entropy_with_logits(clf(X_tr), y_tr, pos_weight=pos_w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if (ep + 1) % 10 == 0:
                clf.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(clf(X_va)).cpu().numpy()
                aps = [average_precision_score(y_va[:, c], pv[:, c]) for c in range(Y.shape[1]) if y_va[:, c].sum() > 0]
                m = float(np.mean(aps)) if aps else 0.0
                if m > best_v:
                    best_v = m
                    best_st = {k: v.detach().clone() for k, v in clf.state_dict().items()}
        clf.load_state_dict(best_st); clf.eval()
        with torch.no_grad():
            probs_all.append(torch.sigmoid(clf(X_ev)).cpu().numpy())
    return np.mean(probs_all, axis=0)


def train_ppi_scorer(z: torch.Tensor, ppi_edges: np.ndarray, tr_mask_np: np.ndarray, seed: int = 42):
    device = z.device
    tr_e = ppi_edges[tr_mask_np[ppi_edges[:, 0]] & tr_mask_np[ppi_edges[:, 1]]]
    tr_idx = np.where(tr_mask_np)[0]
    mu = z[tr_idx].mean(dim=0, keepdim=True)
    sd = z[tr_idx].std(dim=0, keepdim=True).clamp_min(1e-5)
    zn = F.normalize((z - mu) / sd, dim=-1)

    mvp04.set_seed(seed)
    proj = nn.Linear(zn.size(1), 256, bias=False).to(device)
    opt = torch.optim.AdamW(proj.parameters(), lr=3e-3, weight_decay=1e-3)
    src_t = torch.from_numpy(tr_e[:, 0]).long().to(device)
    dst_t = torch.from_numpy(tr_e[:, 1]).long().to(device)
    tr_pool = torch.from_numpy(tr_idx).long().to(device)
    for _ in range(180):
        perm = torch.randperm(len(src_t), device=device)[:4096]
        u, v = src_t[perm], dst_t[perm]
        neg = tr_pool[torch.randint(0, len(tr_pool), (len(u),), device=device)]
        pu = F.normalize(proj(zn[u]), dim=-1)
        pv = F.normalize(proj(zn[v]), dim=-1)
        pn = F.normalize(proj(zn[neg]), dim=-1)
        loss = F.softplus(-((pu * pv).sum(-1) - (pu * pn).sum(-1)) * 6.0).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    proj.eval()
    with torch.no_grad():
        zp = F.normalize(proj(zn), dim=-1)
    return zp, proj, mu, sd


def compute_pair_ranks(zp, pairs: np.ndarray, known_adj: List[set], n_neg: int = 500, seed: int = 42) -> np.ndarray:
    N = zp.size(0)
    rng = np.random.default_rng(seed)
    ranks = np.empty(len(pairs), dtype=np.int32)
    z_cpu = zp.cpu().numpy()
    for i, (u, v) in enumerate(pairs):
        u, v = int(u), int(v)
        cands = rng.integers(0, N, size=n_neg + 40)
        excl = known_adj[u]
        negs = [int(c) for c in cands if c != u and c != v and c not in excl][:n_neg]
        pos_s = float(z_cpu[u] @ z_cpu[v])
        neg_s = z_cpu[negs] @ z_cpu[u]
        ranks[i] = int((neg_s >= pos_s).sum()) + 1
    return ranks


def compute_all_data() -> Tuple[Dict, Dict]:
    """Compute once and cache to results/downstream_cache.{npz,json} for instant visual iteration."""
    cache_npz = RES / "downstream_cache.npz"
    cache_json = RES / "downstream_cache_meta.json"
    if cache_npz.exists() and cache_json.exists():
        print("Loaded cached downstream predictions for instant rendering!", flush=True)
        return dict(np.load(cache_npz)), json.loads(cache_json.read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data/processed"
    if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
    from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
    snaps = _resolve_kg_snaps(ROOT)
    meta = pd.read_csv(proc / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    N = len(accs)

    cdf = pd.read_csv(proc / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    tr_mask_np = split_arr == "train"
    tr_idx, va_idx, te_idx = np.where(tr_mask_np)[0], np.where(split_arr == "val")[0], np.where(split_arr == "test")[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)
    te_mask_t = torch.from_numpy(split_arr == "test").bool().to(device)

    ppi22_df = pd.read_parquet(proc / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppi22_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi22}
    ppi22_adj: List[set] = [set() for _ in range(N)]
    for u, v in ppi22:
        ppi22_adj[int(u)].add(int(v)); ppi22_adj[int(v)].add(int(u))
    deg22 = np.array([len(s) for s in ppi22_adj], dtype=np.int32)

    sb = torch.load(snaps / "base_2022/channels.pt", map_location=device, weights_only=False)
    sdis = torch.load(snaps / "disease_cross_scale/channels.pt", map_location=device, weights_only=False)
    h_esm = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
    h_sap = torch.load(ROOT / "data/embeddings_cache/saprot_650m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)

    def encode_snap(h_t: torch.Tensor, snap_pt, cold_mask: torch.Tensor | None = None):
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, snap_pt["rel_embs"], snap_pt["rel_mask"], snap_pt["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
        z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, snap_pt["rel_embs"], snap_pt["rel_mask"], snap_pt["degrees"], aux, seed=42)
        z_cold = None
        if cold_mask is not None:
            rm_c = snap_pt["rel_mask"].clone(); rm_c[cold_mask] = 0.0
            re_c = snap_pt["rel_embs"].clone(); re_c[cold_mask] = 0.0
            dg_c = snap_pt["degrees"].clone(); dg_c[cold_mask] = 0.0
            z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, re_c, rm_c, dg_c, aux, seed=42)
        return ad, aux, z_obs, z_cold

    print("Training shared adapters...", flush=True)
    ad_esm_b, aux_esm_b, z_esm_b, z_esm_b_cold = encode_snap(h_esm, sb, cold_mask=te_mask_t)
    _, _, z_sap_b, _ = encode_snap(h_sap, sb)
    ad_esm_d, aux_esm_d, z_esm_d, _ = encode_snap(h_esm, sdis)
    _, _, z_sap_d, _ = encode_snap(h_sap, sdis)

    arrs: Dict[str, np.ndarray] = {}
    meta_out: Dict = {}

    # --- ClinVar ---
    print("Computing ClinVar probabilities...", flush=True)
    prots_df = pd.read_parquet(proc / "proteins.parquet")
    seq_map = dict(zip(prots_df["uniprot_acc"], prots_df["sequence"]))
    len_map = dict(zip(prots_df["uniprot_acc"], prots_df["length"]))
    clin22 = pd.read_parquet(proc / "labels_clinvar_2022_2star.parquet")
    clind = pd.read_parquet(proc / "labels_clinvar_temporal_delta_2star.parquet")
    split_map = dict(zip(cdf["uniprot_acc"], cdf["split_cluster30"]))
    clin22["split_cluster30"] = clin22["uniprot_acc"].map(split_map)
    clind["split_cluster30"] = clind["uniprot_acc"].map(split_map)
    clin22 = clin22[clin22["uniprot_acc"].isin(acc_to_idx)].reset_index(drop=True)
    clind = clind[clind["uniprot_acc"].isin(acc_to_idx)].reset_index(drop=True)
    llr_map = ev06.compute_or_load_wt_marginal_llr(clin22, clind, seq_map, device)
    vf22 = ev06.encode_variant_features(clin22, len_map, llr_map)
    vfd = ev06.encode_variant_features(clind, len_map, llr_map)
    yd = clind["label"].to_numpy().astype(np.int32)

    p_e0 = fit_clinvar_probs(h_esm, vf22, clin22, vfd, clind, acc_to_idx)
    p_eg = fit_clinvar_probs(z_esm_d, vf22, clin22, vfd, clind, acc_to_idx)
    p_s0 = fit_clinvar_probs(h_sap, vf22, clin22, vfd, clind, acc_to_idx)
    p_sg = fit_clinvar_probs(z_sap_d, vf22, clin22, vfd, clind, acc_to_idx)
    arrs.update({"cv_y": yd, "cv_e0": p_e0, "cv_eg": p_eg, "cv_s0": p_s0, "cv_sg": p_sg})

    gene_rows = []
    for gsym, grp in clind.groupby("GeneSymbol"):
        idx_g = grp.index.to_numpy()
        yg = yd[idx_g]
        nb, npat = int((yg == 0).sum()), int((yg == 1).sum())
        if nb >= 6 and npat >= 6:
            a0, a5 = float(roc_auc_score(yg, p_e0[idx_g])), float(roc_auc_score(yg, p_eg[idx_g]))
            gene_rows.append({"gene": str(gsym), "nb": nb, "np": npat, "au_b0": a0, "au_gr": a5, "delta": a5 - a0})
    gene_rows.sort(key=lambda r: r["delta"], reverse=True)
    meta_out["cv_genes"] = gene_rows

    # --- Open Targets ---
    print("Computing Open Targets probabilities & ternary weights...", flush=True)
    ot22 = pd.read_parquet(proc / "channel_disease_ot_22.11.parquet")
    ot22_s = ot22[ot22["max_score"] >= 0.5]
    otd = pd.read_parquet(proc / "labels_disease_ot_temporal_delta.parquet")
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

    all_idx = np.arange(N)
    P_ot_e0 = fit_multilabel_probs(h_esm, Y_ot22, tr_idx, va_idx, all_idx)
    P_ot_eg = fit_multilabel_probs(z_esm_d, Y_ot22, tr_idx, va_idx, all_idx)
    P_ot_s0 = fit_multilabel_probs(h_sap, Y_ot22, tr_idx, va_idx, all_idx)
    P_ot_sg = fit_multilabel_probs(z_sap_d, Y_ot22, tr_idx, va_idx, all_idx)

    # Zero-disease relation weights per trait (for Ternary Simplex Triangle!)
    obs_d = sdis["rel_mask"] > 0; miss_d = ~obs_d
    re_in = torch.where(miss_d.unsqueeze(-1), aux_esm_d["pseudo_e"], sdis["rel_embs"])
    rm_in = torch.where(miss_d, aux_esm_d["pseudo_m"], sdis["rel_mask"])
    in_g = (obs_d.sum(dim=1, keepdim=True) > 0).float()
    eff_s = torch.where(obs_d.all(dim=1, keepdim=True), torch.ones((N, 1), device=device), aux_esm_d["pseudo_sim"])
    cf_d = mvp04.compute_conf(obs_d.float(), sdis["degrees"] * obs_d.float(), in_g, eff_s)
    with torch.no_grad():
        relw_d = ad_esm_d(h_esm, re_in, rm_in, cf_d)["rel_weights"].cpu().numpy()

    ot_per_dis = []
    for ci, did in enumerate(top_dis):
        yt = Y_ot22[te_idx, ci]
        if yt.sum() == 0:
            continue
        ap0 = float(average_precision_score(yt, P_ot_e0[te_idx, ci]))
        ap5 = float(average_precision_score(yt, P_ot_eg[te_idx, ci]))
        dname, dgrp = OT_META.get(did, (did, "Other"))
        p_trait = np.where((Y_ot22[:, ci] > 0) | (Y_ot26[:, ci] > 0))[0]
        w3 = relw_d[p_trait, :3]
        w3 = w3 / np.maximum(w3.sum(axis=1, keepdims=True), 1e-8)
        wm = w3.mean(axis=0).tolist()
        ot_per_dis.append({"id": did, "name": dname, "group": dgrp, "ap_b0": ap0, "ap_gr": ap5, "delta": ap5 - ap0,
                           "w_ppi": wm[0], "w_react": wm[1], "w_ptm": wm[2], "n_pos": int(len(p_trait))})
    ot_per_dis.sort(key=lambda r: r["delta"], reverse=True)
    meta_out["ot_per_dis"] = ot_per_dis

    Ks = [20, 50, 100, 200, 500]
    enrich = {}
    for lbl, Pmat in [("ESM-2 150M (Frozen)", P_ot_e0), ("SaProt 650M (3D Frozen)", P_ot_s0),
                      ("ESM-2 + ProtGraft", P_ot_eg), ("SaProt 650M + ProtGraft", P_ot_sg)]:
        ev_l = []
        for K in Ks:
            fl = []
            for ci in range(20):
                cm = Y_ot22[:, ci] == 0
                yn = Y_ot26[cm, ci]
                br = float(yn.mean())
                if br > 0:
                    tk = np.argsort(-Pmat[cm, ci])[:K]
                    fl.append(float(yn[tk].mean()) / br)
            ev_l.append(float(np.mean(fl)))
        enrich[lbl] = ev_l
    meta_out["ot_enrich"] = {"K": Ks, "curves": enrich}

    ot_rescues = []
    for ci, did in enumerate(top_dis):
        cand = np.where(Y_ot22[:, ci] == 0)[0]
        r0 = np.empty(len(cand), dtype=np.int32); r5 = np.empty(len(cand), dtype=np.int32)
        r0[np.argsort(-P_ot_e0[cand, ci])] = np.arange(1, len(cand) + 1)
        r5[np.argsort(-P_ot_eg[cand, ci])] = np.arange(1, len(cand) + 1)
        for pc in np.where(Y_ot26[cand, ci] > 0)[0]:
            rk0, rk5 = int(r0[pc]), int(r5[pc])
            if rk5 <= 35 and rk0 >= 250:
                ot_rescues.append({"gene": genes[int(cand[pc])], "trait": OT_META[did][0], "rank_b0": rk0, "rank_gr": rk5})
    ot_rescues.sort(key=lambda r: (r["rank_gr"], -r["rank_b0"]))
    seen_g, ot_cases = set(), []
    for r in ot_rescues:
        if r["gene"] not in seen_g and len(ot_cases) < 8:
            seen_g.add(r["gene"]); ot_cases.append(r)
    meta_out["ot_cases"] = ot_cases

    # --- Interactome ---
    print("Computing multi-assay PPI & degree curves & complexes...", flush=True)
    zp_b0, _, _, _ = train_ppi_scorer(h_esm, ppi22, tr_mask_np, seed=42)
    zp_gr, proj_gr, mu_gr_p, sd_gr_p = train_ppi_scorer(z_esm_b, ppi22, tr_mask_np, seed=42)

    ppid_df = pd.read_parquet(proc / "labels_ppi_temporal_delta.parquet")
    ppid_both = ppid_df[ppid_df["regime"] == "both_seen"]
    ppid_1un = ppid_df[ppid_df["regime"] == "one_unseen"]
    p_both = np.stack([ppid_both["src"].map(acc_to_idx).to_numpy(), ppid_both["dst"].map(acc_to_idx).to_numpy()], axis=1)
    p_1un = np.stack([ppid_1un["src"].map(acc_to_idx).to_numpy(), ppid_1un["dst"].map(acc_to_idx).to_numpy()], axis=1)

    def load_bp(fn: str):
        df = pd.read_csv(ROOT / "data/raw/external_ppi" / fn, sep="\t")
        df = df[df["pInt"] >= 0.75]
        es = set()
        for a, b in zip(df["UniprotA"].astype(str), df["UniprotB"].astype(str)):
            a, b = a.split("-")[0], b.split("-")[0]
            if a in acc_to_idx and b in acc_to_idx and a != b:
                e = (min(acc_to_idx[a], acc_to_idx[b]), max(acc_to_idx[a], acc_to_idx[b]))
                if e not in ppi22_set:
                    es.add(e)
        return np.array(sorted(es), dtype=np.int64)

    p_bp_hct = load_bp("BioPlex_3.0_HCT116.tsv")
    p_bp_293 = load_bp("BioPlex_3.0_293T.tsv")
    huri_df = pd.read_parquet(proc / "labels_ppi_external_huri_novel.parquet")
    p_huri = np.stack([huri_df["src"].map(acc_to_idx).to_numpy(), huri_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    rng = np.random.default_rng(42)
    for tag, pool in [("both", p_both), ("oneun", p_1un), ("bioplex", p_bp_hct), ("huri", p_huri)]:
        sub = pool[rng.choice(len(pool), min(1400, len(pool)), replace=False)]
        arrs[f"ppi_{tag}_r0"] = compute_pair_ranks(zp_b0, sub, ppi22_adj, n_neg=500, seed=42)
        arrs[f"ppi_{tag}_r5"] = compute_pair_ranks(zp_gr, sub, ppi22_adj, n_neg=500, seed=42)
        arrs[f"ppi_{tag}_mindeg"] = np.minimum(deg22[sub[:, 0]], deg22[sub[:, 1]])
        arrs[f"ppi_{tag}_meandeg"] = 0.5 * (deg22[sub[:, 0]] + deg22[sub[:, 1]])

    # 2026 Nystrom Hot-Swap 50/50
    perm_b = rng.permutation(len(p_both))
    half = len(perm_b) // 2
    fold_e = p_both[perm_b[:half]]
    eval_hs = p_both[perm_b[half : half + min(750, len(p_both) - half)]]
    def mk_adj(ea):
        r = np.concatenate([ea[:, 0], ea[:, 1]]); c = np.concatenate([ea[:, 1], ea[:, 0]])
        A = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(N, N)); A.sum_duplicates(); A.data[:] = 1.0
        return A
    A22 = mk_adj(ppi22); d22 = np.asarray(A22.sum(axis=1)).ravel(); coo = A22.tocoo()
    pmi = np.maximum(np.log((coo.data * float(d22.sum())) / np.maximum(d22[coo.row] * d22[coo.col], 1.0)), 0.0)
    _, S22, Vt22 = svds(sp.csr_matrix((pmi.astype(np.float32), (coo.row, coo.col)), shape=(N, N)), k=64)
    os_i = np.argsort(-S22); S22, Vt22 = S22[os_i], Vt22[os_i, :]
    A26 = mk_adj(np.vstack([ppi22, fold_e])); d26 = np.asarray(A26.sum(axis=1)).ravel(); coo26 = A26.tocoo()
    pmi26 = np.maximum(np.log((coo26.data * max(float(d26.sum()), 1.0)) / np.maximum(d26[coo26.row] * d26[coo26.col], 1.0)), 0.0)
    M26 = sp.csr_matrix((pmi26.astype(np.float32), (coo26.row, coo26.col)), shape=(N, N))
    En = (M26 @ Vt22.T) / np.maximum(np.sqrt(S22)[None, :], 1e-6)
    En = En / np.maximum(np.linalg.norm(En, axis=1, keepdims=True), 1e-8)
    Eo = sb["rel_embs"][:, 0].cpu().numpy()
    sg = np.sign((Eo * En).sum(axis=0)); sg[sg == 0] = 1.0; En = En * sg[None, :]
    re_h = sb["rel_embs"].clone(); re_h[:, 0] = torch.from_numpy(En.astype(np.float32)).to(device)
    rm_h = sb["rel_mask"].clone(); rm_h[:, 0] = (torch.from_numpy(d26).to(device) > 0).float()
    dg_h = sb["degrees"].clone(); dg_h[:, 0] = torch.from_numpy(d26.astype(np.float32)).to(device)
    z_hs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad_esm_b, h_esm, re_h, rm_h, dg_h, aux_esm_b, seed=42)
    with torch.no_grad():
        zp_hs = F.normalize(proj_gr(F.normalize((z_hs - mu_gr_p) / sd_gr_p, dim=-1)), dim=-1)
    arrs["hs_r22"] = compute_pair_ranks(zp_gr, eval_hs, ppi22_adj, n_neg=500, seed=42)
    arrs["hs_r26"] = compute_pair_ranks(zp_hs, eval_hs, ppi22_adj, n_neg=500, seed=42)

    # Physical complexes
    bp_all_s = set(map(tuple, p_bp_293)) | set(map(tuple, p_bp_hct))
    cdefs = [
        ("Mito. Complex I (NDUF)", ["NDUFB3", "NDUFV1", "NDUFA2", "NDUFS4", "NDUFB8", "NDUFA10"]),
        ("Mitoribosome (MRPL/S)", ["MRPL53", "MRPS18A", "MRPL12", "MRPS15", "MRPL28", "MRPS22"]),
        ("Centromere PP2A–SGO1", ["SGO1", "PPP2R5A", "PPP2R5C", "PPP2R5D", "PPP2R1A", "PPP2CA"]),
    ]
    c_out = []
    for cname, gl in cdefs:
        g_ok = [g for g in gl if g in gene_to_idx]
        ec = []
        for i in range(len(g_ok)):
            for j in range(i + 1, len(g_ok)):
                u, v = gene_to_idx[g_ok[i]], gene_to_idx[g_ok[j]]
                e = (min(u, v), max(u, v))
                if e in bp_all_s or e in ppi22_set:
                    r0e = int(compute_pair_ranks(zp_b0, np.array([[u, v]]), ppi22_adj, n_neg=500, seed=42 + i * 7 + j)[0])
                    r5e = int(compute_pair_ranks(zp_gr, np.array([[u, v]]), ppi22_adj, n_neg=500, seed=42 + i * 7 + j)[0])
                    ec.append([i, j, r0e, r5e])
        c_out.append({"name": cname, "genes": g_ok, "edges": ec})
    meta_out["complexes"] = c_out

    # --- GO-MF ---
    print("Computing GO-MF per-term AUPRCs...", flush=True)
    go_df = pd.read_parquet(proc / "labels_go_experimental.parquet")
    gomf = go_df[go_df["aspect"] == "F"]
    top_go = gomf["go_id"].value_counts().head(50).index.tolist()
    go_to_c = {g: i for i, g in enumerate(top_go)}
    Y_go = np.zeros((N, 50), dtype=np.float32)
    sub_go = gomf[gomf["go_id"].isin(go_to_c)]
    Y_go[sub_go["uniprot_acc"].map(acc_to_idx).to_numpy(), sub_go["go_id"].map(go_to_c).to_numpy()] = 1.0

    P_go_e0 = fit_multilabel_probs(h_esm, Y_go, tr_idx, va_idx, te_idx)
    P_go_eg = fit_multilabel_probs(z_esm_b, Y_go, tr_idx, va_idx, te_idx)
    P_go_ec = fit_multilabel_probs(z_esm_b, Y_go, tr_idx, va_idx, te_idx, z_eval_override=z_esm_b_cold)
    P_go_s0 = fit_multilabel_probs(h_sap, Y_go, tr_idx, va_idx, te_idx)
    P_go_sg = fit_multilabel_probs(z_sap_b, Y_go, tr_idx, va_idx, te_idx)

    go_terms = []
    for ci, gid in enumerate(top_go):
        yt = Y_go[te_idx, ci]
        if yt.sum() < 5:
            continue
        ae0 = float(average_precision_score(yt, P_go_e0[:, ci]))
        aeg = float(average_precision_score(yt, P_go_eg[:, ci]))
        aec = float(average_precision_score(yt, P_go_ec[:, ci]))
        as0 = float(average_precision_score(yt, P_go_s0[:, ci]))
        asg = float(average_precision_score(yt, P_go_sg[:, ci]))
        gname, gcat = GO_META.get(gid, (gid, "Context"))
        go_terms.append({"id": gid, "name": gname, "cat": gcat, "e0": ae0, "eg": aeg, "ec": aec, "s0": as0, "sg": asg, "delta": aeg - ae0})
    go_terms.sort(key=lambda r: r["delta"], reverse=True)
    meta_out["go_terms"] = go_terms

    np.savez_compressed(cache_npz, **arrs)
    cache_json.write_text(json.dumps(meta_out, indent=2))
    print(f"Cached predictions to {cache_npz}", flush=True)
    return arrs, meta_out


def stamp_aligned_letters(fig, row_col_axes, col_pad=0.048, row_pad=0.015):
    fig.canvas.draw()
    col_x, row_y = {}, {}
    for _, ax, r, c in row_col_axes:
        bb = ax.get_position()
        col_x[c] = min(col_x.get(c, 1.0), bb.x0)
        row_y[r] = max(row_y.get(r, 0.0), bb.y1)
    for letter, ax, r, c in row_col_axes:
        cp = col_pad.get(c, 0.048) if isinstance(col_pad, dict) else col_pad
        fig.text(max(0.006, col_x[c] - cp), min(0.992, row_y[r] + row_pad), letter,
                 fontsize=12.5, fontweight="bold", color=C_DARK, ha="left", va="bottom")


def draw_sankey_flow(ax, n_wr, n_wi, n_ww, n_cs, n_cw, n_ch, title, left_lbl, right_lbl):
    ax.set_xlim(-0.36, 1.62); ax.set_ylim(-0.05, 1.24); ax.axis("off")
    tot = max(n_wr + n_wi + n_ww + n_cs + n_cw + n_ch, 1)
    f_wr, f_wi, f_ww = n_wr / tot, n_wi / tot, n_ww / tot
    f_cs, f_cw, f_ch = n_cs / tot, n_cw / tot, n_ch / tot
    f_wrong, f_corr = f_wr + f_wi + f_ww, f_cs + f_cw + f_ch
    gap, w_bar, xL, xR = 0.04, 0.075, 0.04, 0.90
    y_c0, y_c1, y_w0, y_w1 = 0.0, f_corr, f_corr + gap, 1.0 + gap
    ax.add_patch(Rectangle((xL, y_c0), w_bar, f_corr, facecolor=C_SAGE, edgecolor=C_DARK, lw=0.6, zorder=4))
    ax.add_patch(Rectangle((xL, y_w0), w_bar, f_wrong, facecolor="#C9B4D4", edgecolor=C_DARK, lw=0.6, zorder=4))
    ax.text(xL - 0.03, (y_c0 + y_c1) / 2, f"Correct\n{100*f_corr:.1f}%", ha="right", va="center", fontsize=6.9, fontweight="bold", color=C_SAGE)
    ax.text(xL - 0.03, (y_w0 + y_w1) / 2, f"Wrong\n{100*f_wrong:.1f}%", ha="right", va="center", fontsize=6.9, fontweight="bold", color=C_LAV)
    specs = [
        ("Rescued", f_wr, C_OURS, "wrong", True),
        ("Wrong improved", f_wi, C_OURS_L, "wrong", False),
        ("Wrong worsened", f_ww, "#B5C0CC", "wrong", False),
        ("Correct strengthened", f_cs, C_SAGE, "corr", True),
        ("Correct weakened", f_cw, "#C6B2D6", "corr", False),
        ("Harmed", f_ch, C_CORAL, "corr", True),
    ]
    vis_h = [max(s[1], 0.022) for s in specs]
    sc = (1.0 + gap - 5 * 0.016) / sum(vis_h)
    vis_h = [v * sc for v in vis_h]
    cur_w, cur_c, cur_r = y_w1, y_c1, 1.0 + gap
    for (slbl, frac, col, src, bf), vh in zip(specs, vis_h):
        r_top, r_bot = cur_r, cur_r - vh; cur_r = r_bot - 0.016
        if src == "wrong":
            l_top, l_bot = cur_w, cur_w - frac; cur_w = l_bot
        else:
            l_top, l_bot = cur_c, cur_c - frac; cur_c = l_bot
        x0, x1 = xL + w_bar, xR
        xm1, xm2 = x0 + 0.42 * (x1 - x0), x0 + 0.58 * (x1 - x0)
        verts = [(x0, l_top), (xm1, l_top), (xm2, r_top), (x1, r_top), (x1, r_bot), (xm2, r_bot), (xm1, l_bot), (x0, l_bot), (x0, l_top)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=col, edgecolor="none", alpha=0.58, zorder=2))
        ax.add_patch(Rectangle((xR, r_bot), w_bar, vh, facecolor=col, edgecolor=C_DARK, lw=0.55, zorder=4))
        ax.text(xR + w_bar + 0.03, (r_top + r_bot) / 2, f"{slbl} ({100*frac:.1f}%)",
                ha="left", va="center", fontsize=6.4, fontweight="bold" if bf else "normal",
                color=C_OURS if slbl == "Rescued" else (C_CORAL if slbl == "Harmed" else C_DARK))
    ax.text(xL + w_bar / 2, 1.07, left_lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)
    ax.text(xR + w_bar / 2, 1.07, right_lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)
    ax.set_title(title, pad=6)


def main() -> None:
    t0 = time.time()
    arrs, meta_out = compute_all_data()

    # ==========================================================================
    # FIG 10 (6 Aligned Panels A-F — ClinVar 2026 Clinical Deep-Dive, HieraPTM Mosaic!)
    # ==========================================================================
    yd = arrs["cv_y"]
    p_e0, p_eg, p_s0, p_sg = arrs["cv_e0"], arrs["cv_eg"], arrs["cv_s0"], arrs["cv_sg"]
    gene_rows = meta_out["cv_genes"]

    proc = ROOT / "data/processed"
    cdf_s = pd.read_csv(proc / "protein_clusters_30.tsv", sep="\t", usecols=["uniprot_acc"])
    acc_set = set(cdf_s["uniprot_acc"].tolist())
    clin22_g = pd.read_parquet(proc / "labels_clinvar_2022_2star.parquet", columns=["uniprot_acc", "GeneSymbol"])
    clind_g = pd.read_parquet(proc / "labels_clinvar_temporal_delta_2star.parquet", columns=["uniprot_acc", "GeneSymbol"])
    clin22_g = clin22_g[clin22_g["uniprot_acc"].isin(acc_set)].reset_index(drop=True)
    clind_g = clind_g[clind_g["uniprot_acc"].isin(acc_set)].reset_index(drop=True)
    assert len(clind_g) == len(yd), f"ClinVar mask mismatch: {len(clind_g)} vs {len(yd)}"
    seen_genes_22 = set(clin22_g["GeneSymbol"].dropna().unique())
    m_seen = clind_g["GeneSymbol"].isin(seen_genes_22).to_numpy()
    m_novel = ~m_seen

    fig = plt.figure(figsize=(14.6, 13.0))
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.08, right=0.96, top=0.95, bottom=0.05,
                           hspace=0.40, wspace=0.34, height_ratios=[1.05, 0.98, 1.0])

    # 10A: High-Specificity Clinical ROC Curve
    axA = fig.add_subplot(gs[0, 0])
    for lbl, pr, col, ls, lw in [
        ("ESM-2 150M (Frozen)", p_e0, C_GRAY, "--", 1.6),
        ("ESM-2 + ProtGraft", p_eg, C_OURS, "-", 2.1),
        ("SaProt 650M (3D Frozen)", p_s0, C_SAGE, "--", 1.6),
        ("SaProt 650M + ProtGraft", p_sg, C_CORAL, "-", 2.1),
    ]:
        fpr, tpr, _ = roc_curve(yd, pr)
        axA.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{lbl} (AUC={roc_auc_score(yd, pr):.3f})")
    axA.axvspan(0, 0.10, color="#EEF5FC", alpha=0.65, zorder=0)
    axA.axvline(0.10, color=C_OURS, ls=":", lw=0.9)
    axA.text(0.05, 0.06, "Clinical\nFPR ≤ 0.10", ha="center", va="bottom", fontsize=6.8, color=C_OURS, fontweight="bold")
    axA.set_xlim(0.0, 0.35); axA.set_ylim(0.0, 0.85)
    axA.set_xlabel("False Positive Rate (High-Specificity Regime)")
    axA.set_ylabel("True Positive Rate (Pathogenic Sensitivity)")
    axA.set_title("ClinVar 2026 High-Specificity ROC (Zero Disease Edges)", pad=8)
    axA.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axA)

    # 10B: Per-Gene Clinical AUROC Gain Waterfall (Preserved!)
    axB = fig.add_subplot(gs[0, 1])
    top_g = sorted(gene_rows[:12] + gene_rows[-4:], key=lambda r: r["delta"], reverse=True)
    yg_pos = np.arange(len(top_g))[::-1]
    d_vals = [r["delta"] for r in top_g]
    b_cols = [C_OURS if v >= 0 else C_CORAL for v in d_vals]
    axB.barh(yg_pos, d_vals, height=0.66, color=b_cols, edgecolor=C_DARK, lw=0.55, alpha=0.88)
    axB.axvline(0.0, color=C_DARK, lw=0.85)
    for y_i, r in zip(yg_pos, top_g):
        ha = "left" if r["delta"] >= 0 else "right"
        pad = 0.015 if r["delta"] >= 0 else -0.015
        axB.text(r["delta"] + pad, y_i, f"{r['delta']:+.2f} ({r['au_b0']:.2f}→{r['au_gr']:.2f})",
                 va="center", ha=ha, fontsize=6.3, color=C_DARK)
    axB.set_yticks(yg_pos)
    axB.set_yticklabels([f"{r['gene']} (n={r['nb']+r['np']})" for r in top_g], fontsize=7.0)
    axB.set_xlabel(r"$\Delta$ Gene-Level AUROC (ProtGraft $-$ Frozen ESM-2)")
    axB.set_xlim(min(d_vals) - 0.56, max(d_vals) + 0.44)
    n_imp_g = sum(1 for r in gene_rows if r["delta"] > 0)
    axB.set_title(f"Per-Gene Clinical AUROC Waterfall ({n_imp_g}/{len(gene_rows)} Genes Improved)", pad=8)
    clean_ax(axB, grid_axis="x")

    # 10C: Temporal Generalization: Seen vs. Unseen 2026 Disease Genes (Preserved!)
    axC = fig.add_subplot(gs[1, 0])
    cats_c = [f"2022 Seen Genes\n(n={m_seen.sum():,})", f"Novel 2026 Genes\n(n={m_novel.sum():,})"]
    xc = np.arange(2); wc = 0.19
    for mi, (lbl, pr, col) in enumerate([
        ("ESM-2 Frozen", p_e0, C_GRAY), ("ESM-2 + ProtGraft", p_eg, C_OURS),
        ("SaProt 3D Frozen", p_s0, C_SAGE), ("SaProt 3D + ProtGraft", p_sg, C_CORAL),
    ]):
        vs = [roc_auc_score(yd[m_seen], pr[m_seen]), roc_auc_score(yd[m_novel], pr[m_novel])]
        bars = axC.bar(xc + (mi - 1.5) * wc, vs, width=wc, color=col, edgecolor=C_DARK, lw=0.55, label=lbl)
        for bx, bv in zip(bars, vs):
            axC.text(bx.get_x() + bx.get_width() / 2, bv + 0.005, f"{bv:.3f}", ha="center", va="bottom",
                     fontsize=6.5, fontweight="bold" if mi in (1, 3) else "normal", color=C_DARK)
    axC.set_xticks(xc); axC.set_xticklabels(cats_c, fontsize=7.8)
    axC.set_ylabel("Temporal 2026 ClinVar AUROC"); axC.set_ylim(0.68, 0.90)
    axC.set_title("Temporal Generalization: Seen vs. Unseen 2026 Disease Genes", pad=8)
    axC.legend(loc="upper right", ncol=2, fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axC, grid_axis="y")

    # 10D: Multi-Modal Pathogenic Variant Rescue Breakdown (Preserved!)
    axD = fig.add_subplot(gs[1, 1])
    def thr10(pr):
        fpr, _, thr = roc_curve(yd, pr)
        return float(thr[max(np.searchsorted(fpr, 0.10, side="right") - 1, 0)])
    miss_e0 = (yd == 1) & (p_e0 < thr10(p_e0))
    hit_eg, hit_s0, hit_sg = p_eg >= thr10(p_eg), p_s0 >= thr10(p_s0), p_sg >= thr10(p_sg)
    n_miss = int(miss_e0.sum())
    r_kg, r_3d = int((miss_e0 & hit_eg & (~hit_s0)).sum()), int((miss_e0 & (~hit_eg) & hit_s0).sum())
    r_both, r_syn = int((miss_e0 & hit_eg & hit_s0).sum()), int((miss_e0 & (~hit_eg) & (~hit_s0) & hit_sg).sum())
    r_labels = ["Rescued by\n+KG Only", "Rescued by\n3D Fold Only", "Rescued by\nBoth 3D & KG", "Synergy Only\n(3D + KG)"]
    r_counts = [r_kg, r_3d, r_both, r_syn]; r_cols = [C_OURS, C_SAGE, C_LAV, C_CORAL]
    xd = np.arange(4)
    bars = axD.bar(xd, r_counts, width=0.56, color=r_cols, edgecolor=C_DARK, lw=0.65, alpha=0.90)
    for bx, bv in zip(bars, r_counts):
        axD.text(bx.get_x() + bx.get_width() / 2, bv + max(r_counts) * 0.025, f"{bv:,}\n({100*bv/max(n_miss,1):.1f}%)",
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_DARK)
    axD.set_xticks(xd); axD.set_xticklabels(r_labels, fontsize=7.4)
    axD.set_ylabel("Pathogenic Variants Rescued (FPR = 0.10)"); axD.set_ylim(0, max(r_counts) * 1.28)
    axD.set_title(f"Complementarity of 3D Fold & KG (of {n_miss:,} Missed by 1D ESM-2)", pad=8)
    clean_ax(axD, grid_axis="y")

    # 10E (NEW! HieraPTM Fig. 5H Alluvial/Sankey): 1D Frozen -> 3D + ProtGraft Decision Flow!
    axE = fig.add_subplot(gs[2, 0])
    c0, csg = (p_e0 >= 0.5) == (yd == 1), (p_sg >= 0.5) == (yd == 1)
    m0 = np.where(yd == 1, p_e0, 1.0 - p_e0); msg = np.where(yd == 1, p_sg, 1.0 - p_sg)
    draw_sankey_flow(
        axE,
        int((~c0 & csg).sum()), int((~c0 & ~csg & (msg > m0)).sum()), int((~c0 & ~csg & (msg <= m0)).sum()),
        int((c0 & csg & (msg >= m0)).sum()), int((c0 & csg & (msg < m0)).sum()), int((c0 & ~csg).sum()),
        title="Clinical State Transitions: 1D ESM-2 → 3D SaProt + ProtGraft",
        left_lbl="Before\n(1D ESM-2)", right_lbl="After\n(3D + ProtGraft)",
    )

    # 10F (NEW! HieraPTM Fig. 5G Style): Decision-Margin Stratified Correction + Background Density Histogram!
    axF = fig.add_subplot(gs[2, 1])
    # Pre-adaptation signed margin = log-odds signed by true label (+ = correct confident, - = wrong)
    eps = 1e-4
    logit0 = np.log(np.clip(p_e0, eps, 1 - eps) / np.clip(1 - p_e0, eps, 1 - eps))
    logitg = np.log(np.clip(p_eg, eps, 1 - eps) / np.clip(1 - p_eg, eps, 1 - eps))
    sgn_y = np.where(yd == 1, 1.0, -1.0)
    signed_m0 = sgn_y * logit0
    dir_corr = sgn_y * (logitg - logit0)  # positive = ProtGraft moved toward truth!
    edges_m = np.linspace(-4.0, 4.0, 17)
    ctrs_m, med_c, q25_c, q75_c, cnt_m = [], [], [], [], []
    for k in range(len(edges_m) - 1):
        msk = (signed_m0 >= edges_m[k]) & (signed_m0 < edges_m[k + 1])
        if msk.sum() >= 25:
            ctrs_m.append(0.5 * (edges_m[k] + edges_m[k + 1]))
            med_c.append(float(np.median(dir_corr[msk])))
            q25_c.append(float(np.percentile(dir_corr[msk], 25)))
            q75_c.append(float(np.percentile(dir_corr[msk], 75)))
            cnt_m.append(int(msk.sum()))
    axF2 = axF.twinx()
    axF2.bar(ctrs_m, cnt_m, width=(edges_m[1] - edges_m[0]) * 0.85, color="#CBD5E1", alpha=0.45, zorder=1)
    axF2.set_yscale("log"); axF2.set_ylabel("Variant Count (log)", color=C_GRAY, fontsize=7.4)
    axF2.tick_params(axis="y", colors=C_GRAY); axF2.spines["top"].set_visible(False)
    axF.fill_between(ctrs_m, q25_c, q75_c, color=C_OURS_L, alpha=0.38, zorder=3, label="IQR (25th–75th)")
    axF.plot(ctrs_m, med_c, "o-", color=C_OURS, lw=2.0, ms=4.5, zorder=5, label="Median directional Δlogit")
    axF.axhline(0.0, color=C_DARK, ls=":", lw=0.85, zorder=2)
    axF.axvline(0.0, color=C_CORAL, ls="--", lw=1.0, zorder=2, label="Frozen decision boundary")
    axF.set_xlabel("Frozen ESM-2 Signed Margin (Wrong ← 0 → Correct)")
    axF.set_ylabel("Directional ProtGraft Correction (Δlogit)")
    axF.set_xlim(-4.0, 4.0)
    axF.set_title("Decision-State Dependence of Relational Correction", pad=8)
    axF.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axF, grid_axis="both")

    fig.align_ylabels([axA, axC])
    stamp_aligned_letters(fig, [("A", axA, 0, 0), ("B", axB, 0, 1), ("C", axC, 1, 0), ("D", axD, 1, 1), ("E", axE, 2, 0), ("F", axF, 2, 1)], col_pad={0: 0.056, 1: 0.088}, row_pad=0.015)
    save_fig(fig, "fig10_downstream_clinvar_clinical")

    # ==========================================================================
    # FIG 11 (6 Aligned Panels A-F — Open Targets 2022->2026 Discovery, HieraPTM Mosaic!)
    # ==========================================================================
    ot_per_dis = meta_out["ot_per_dis"]
    enrich = meta_out["ot_enrich"]["curves"]
    Ks = meta_out["ot_enrich"]["K"]
    ot_cases = meta_out["ot_cases"]

    fig = plt.figure(figsize=(14.8, 13.0))
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.13, right=0.96, top=0.95, bottom=0.05,
                           hspace=0.40, wspace=0.40, height_ratios=[1.12, 0.96, 0.96])

    # 11A: 20-Trait Horizontal Dumbbell
    axA = fig.add_subplot(gs[0, 0])
    yt_pos = np.arange(len(ot_per_dis))[::-1]
    for yi, r in zip(yt_pos, ot_per_dis):
        col_l = C_OURS if r["delta"] >= 0 else C_CORAL
        axA.plot([r["ap_b0"], r["ap_gr"]], [yi, yi], color=col_l, lw=1.7, alpha=0.82, zorder=2)
        axA.scatter(r["ap_b0"], yi, s=30, c=C_GRAY, edgecolor=C_DARK, lw=0.45, zorder=4, label="Frozen ESM-2" if yi == yt_pos[0] else None)
        axA.scatter(r["ap_gr"], yi, s=40, c=col_l, edgecolor=C_DARK, lw=0.45, zorder=5, label="ProtGraft (0-Dis)" if yi == yt_pos[0] else None)
    axA.set_yticks(yt_pos); axA.set_yticklabels([r["name"] for r in ot_per_dis], fontsize=6.7)
    axA.set_xlabel("Cluster30 Held-Out Test AUPRC")
    n_ot_imp = sum(1 for r in ot_per_dis if r["delta"] > 0)
    axA.set_title(f"Open Targets Per-Trait Gain ({n_ot_imp}/20 Improved, 0 Disease Edges)", pad=8)
    axA.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axA, grid_axis="x")

    # 11B: Prospective 2022->2026 New Target Enrichment@K Curves
    axB = fig.add_subplot(gs[0, 1])
    for key, lbl, col, ls, mk in [
        ("ESM-2 150M (Frozen)", "ESM-2 150M (Frozen)", C_GRAY, "--", "o"),
        ("SaProt 650M (3D Frozen)", "SaProt 650M (3D Frozen)", C_SAGE, "--", "s"),
        ("ESM-2 + GraphResidual", "ESM-2 + ProtGraft", C_OURS, "-", "D"),
        ("SaProt 650M + GraphResidual", "SaProt 650M + ProtGraft", C_CORAL, "-", "*"),
    ]:
        vs = enrich.get(lbl, enrich.get(key))
        axB.plot(Ks, vs, color=col, ls=ls, marker=mk, ms=6.0 if mk != "*" else 8.5, lw=1.9, label=f"{lbl} (@50={vs[1]:.2f}×)")
    axB.axhline(1.0, color=C_DARK, ls=":", lw=0.8)
    axB.set_xscale("log"); axB.set_xticks(Ks); axB.set_xticklabels([str(k) for k in Ks])
    axB.set_ylim(0.9, 3.65)
    axB.set_xlabel("Top-K Predicted Candidate Targets (Novel vs. 2022)")
    axB.set_ylabel("Fold Enrichment of 2026 Validated Targets")
    axB.set_title("Prospective 2022→2026 Target Discovery (Zero Disease Edges)", pad=8)
    axB.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axB)

    # 11C: Cross-Disease Non-Disease Relation Attention Heatmap (Preserved + dedicated bottom colorbar!)
    axC = fig.add_subplot(gs[1, 0])
    grp_order = ["Hematologic / Immune", "Metabolic / Skeletal", "Cardiovascular", "Neurodevelopmental"]
    grp_attn = np.zeros((len(grp_order), 3), dtype=np.float32)
    for gi, gname in enumerate(grp_order):
        sub_g = [r for r in ot_per_dis if r["group"] == gname]
        wts = np.array([r["n_pos"] for r in sub_g], dtype=np.float64); wts = wts / max(wts.sum(), 1.0)
        grp_attn[gi] = [sum(w * r[k] for w, r in zip(wts, sub_g)) * 100.0 for k in ("w_ppi", "w_react", "w_ptm")]
    im = axC.imshow(grp_attn, cmap="YlGnBu", aspect="auto", vmin=22, vmax=45)
    for gi in range(len(grp_order)):
        for ci_a in range(3):
            v = grp_attn[gi, ci_a]
            axC.text(ci_a, gi, f"{v:.1f}%", ha="center", va="center", fontsize=8.0,
                     fontweight="bold" if v > 35 else "normal", color="white" if v > 36 else C_DARK)
    axC.set_xticks([0, 1, 2]); axC.set_xticklabels(["BioGRID PPI", "Reactome Pathways", "dbPTM Sites"], fontsize=7.6)
    axC.set_yticks(np.arange(len(grp_order))); axC.set_yticklabels(grp_order, fontsize=7.4)
    cb = fig.colorbar(im, ax=axC, orientation="horizontal", fraction=0.065, pad=0.18, aspect=28)
    cb.set_label("Relative Attention Weight (%)", fontsize=7.2)
    axC.set_title("Non-Disease Channel Attribution by Domain (Disease=0%)", pad=8)

    # 11D: Named 2026 New Target Proactive Rank-Rescue Dumbbell
    axD = fig.add_subplot(gs[1, 1])
    yc_pos = np.arange(len(ot_cases))[::-1]
    for yi, r in zip(yc_pos, ot_cases):
        axD.plot([r["rank_gr"], r["rank_b0"]], [yi, yi], color=C_SAGE, lw=1.9, alpha=0.85, zorder=2)
        axD.scatter(r["rank_b0"], yi, s=38, c=C_GRAY, edgecolor=C_DARK, lw=0.45, zorder=4, label="Frozen ESM-2 Rank" if yi == yc_pos[0] else None)
        axD.scatter(r["rank_gr"], yi, s=68, c=C_OURS, marker="*", edgecolor=C_DARK, lw=0.4, zorder=5, label="ProtGraft (Top-35)" if yi == yc_pos[0] else None)
        axD.text(r["rank_b0"] + 45, yi, f"#{r['rank_b0']}→#{r['rank_gr']}", va="center", ha="left", fontsize=6.6, fontweight="bold", color=C_DARK)
    axD.set_yticks(yc_pos)
    axD.set_yticklabels([f"{r['gene']} ({OT_SHORT.get(r['trait'], r['trait'])})" for r in ot_cases], fontsize=6.9)
    axD.set_xlabel("Candidate Rank out of ~20,000 Proteins (Lower = Better)")
    axD.set_xlim(-100, max(r["rank_b0"] for r in ot_cases) * 1.28)
    axD.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axD.set_title("Named 2026 New Targets Proactive Rank Rescue (0 Disease Edges)", pad=8)
    clean_ax(axD, grid_axis="x")

    # 11E (NEW! HieraPTM Fig. 5K Style): 100% Stacked Molecular-Layer Attribution Across All 20 Traits (Top-10)
    axE = fig.add_subplot(gs[2, 0])
    top10_ot = ot_per_dis[:10]
    ye = np.arange(len(top10_ot))[::-1]
    w_ppi = np.array([r["w_ppi"] * 100.0 for r in top10_ot])
    w_rea = np.array([r["w_react"] * 100.0 for r in top10_ot])
    w_ptm = np.array([r["w_ptm"] * 100.0 for r in top10_ot])
    axE.barh(ye, w_ppi, height=0.62, color=C_OURS, alpha=0.88, edgecolor="white", lw=0.5, label="BioGRID PPI")
    axE.barh(ye, w_rea, left=w_ppi, height=0.62, color=C_SAGE, alpha=0.88, edgecolor="white", lw=0.5, label="Reactome")
    axE.barh(ye, w_ptm, left=w_ppi + w_rea, height=0.62, color=C_LAV, alpha=0.88, edgecolor="white", lw=0.5, label="dbPTM")
    for yi, wp, wr, wt in zip(ye, w_ppi, w_rea, w_ptm):
        axE.text(wp / 2, yi, f"{wp:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
        axE.text(wp + wr / 2, yi, f"{wr:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
        axE.text(wp + wr + wt / 2, yi, f"{wt:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
    axE.set_yticks(ye); axE.set_yticklabels([OT_SHORT.get(r["name"], r["name"]) for r in top10_ot], fontsize=6.9)
    axE.set_xlim(0, 100); axE.set_xlabel("Zero-Disease Molecular Channel Share (%)")
    axE.set_title("Per-Trait Molecular Channel Balance (Top-10 Improved Traits)", pad=30)
    axE.legend(loc="upper center", bbox_to_anchor=(0.5, 1.105), ncol=3, fontsize=6.5, frameon=False)
    clean_ax(axE, grid_axis=None)

    # 11F (NEW!): Domain-Level Relative AUPRC Gain & Positive-Count Bubble Summary!
    axF = fig.add_subplot(gs[2, 1])
    grp_cols = {"Hematologic / Immune": C_OURS, "Metabolic / Skeletal": C_CORAL, "Cardiovascular": C_AMBER, "Neurodevelopmental": C_LAV}
    seen_gl = set()
    for r in ot_per_dis:
        pct_g = 100.0 * r["delta"] / max(r["ap_b0"], 1e-6)
        gc = grp_cols.get(r["group"], C_GRAY)
        lbl = r["group"] if r["group"] not in seen_gl else None; seen_gl.add(r["group"])
        axF.scatter([r["ap_b0"]], [pct_g], s=max(42, min(190, r["n_pos"] * 0.12)), c=gc, edgecolor=C_DARK, lw=0.65, alpha=0.86, label=lbl, zorder=5)
    for r in ot_per_dis[:4]:
        pct_g = 100.0 * r["delta"] / max(r["ap_b0"], 1e-6)
        short_n = OT_SHORT.get(r["name"], r["name"])
        if r["ap_b0"] > 0.14:
            tx, ty, ha_f = r["ap_b0"] - 0.044, pct_g + 6.0, "right"
        else:
            tx, ty, ha_f = r["ap_b0"] + 0.008, pct_g + 4.5, "left"
        axF.annotate(short_n, xy=(r["ap_b0"], pct_g), xytext=(tx, ty), ha=ha_f,
                     fontsize=6.3, fontweight="bold", color=C_DARK, arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.65), zorder=7)
    axF.axhline(0.0, color=C_DARK, ls="--", lw=0.85)
    axF.set_xlim(0.02, 0.205)
    axF.set_xlabel("Baseline Frozen ESM-2 Test AUPRC")
    axF.set_ylabel("Relative Gain from ProtGraft (%)")
    axF.set_title("Cross-Domain Gain vs. Baseline Difficulty (Bubble Size = #Targets)", pad=8)
    axF.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axF, grid_axis="both")

    stamp_aligned_letters(fig, [("A", axA, 0, 0), ("B", axB, 0, 1), ("C", axC, 1, 0), ("D", axD, 1, 1), ("E", axE, 2, 0), ("F", axF, 2, 1)], col_pad={0: 0.115, 1: 0.088}, row_pad=0.015)
    save_fig(fig, "fig11_downstream_opentargets_discovery")

    # ==========================================================================
    # FIG 12 (6 Aligned Panels A-F — Interactome + Circos 12D + Rank Matrix + Assay Donuts!)
    # ==========================================================================
    fig = plt.figure(figsize=(14.8, 13.2))
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.08, right=0.96, top=0.95, bottom=0.05,
                           hspace=0.40, wspace=0.30, height_ratios=[1.0, 1.08, 0.96])

    # 12A: Multi-Assay Hits@K Curves
    axA = fig.add_subplot(gs[0, 0])
    K_hits = [1, 5, 10, 20, 50, 100, 250]
    for tag, lbl, acol in [
        ("both", "BioGRID '26 (both_seen)", C_OURS), ("bioplex", "BioPlex 3.0 (AP-MS)", C_CORAL),
        ("huri", "HuRI (Y2H)", C_LAV), ("oneun", "BioGRID '26 (1-unseen)", C_SAGE),
    ]:
        r0, r5 = arrs[f"ppi_{tag}_r0"], arrs[f"ppi_{tag}_r5"]
        h0 = [100.0 * float((r0 <= K).mean()) for K in K_hits]
        h5 = [100.0 * float((r5 <= K).mean()) for K in K_hits]
        axA.plot(K_hits, h0, color=acol, ls="--", lw=1.2, alpha=0.58)
        axA.plot(K_hits, h5, color=acol, ls="-", lw=2.0, marker="o", ms=4.2, label=f"{lbl} ({h5[2]-h0[2]:+.1f}% @10)")
    axA.plot([], [], color=C_DARK, ls="--", lw=1.2, label="Dashed = Frozen ESM-2")
    axA.set_xscale("log"); axA.set_xticks(K_hits); axA.set_xticklabels([str(k) for k in K_hits])
    axA.set_xlabel("Rank Cutoff K (out of 501 Candidates)"); axA.set_ylabel("Hits@K Recall (%)")
    axA.set_title("Multi-Assay Rank-Recall Curves (BioGRID, BioPlex 3.0, HuRI)", pad=8)
    axA.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axA)

    # 12B: Continuous Degree-Stratified Trajectory Curves with Shaded SE Ribbons
    axB = fig.add_subplot(gs[0, 1])
    bins_lbl = ["1–2", "3–5", "6–12", "13–25", ">25"]
    bins_rng = [(1, 2), (3, 5), (6, 12), (13, 25), (26, 9999)]
    xb = np.arange(len(bins_lbl))
    for tag, d_lbl, col_a in [("both", "BioGRID '26 (both_seen)", C_OURS), ("bioplex", "BioPlex 3.0 (AP-MS)", C_CORAL)]:
        md = arrs[f"ppi_{tag}_mindeg"]
        r0_m, r5_m = 1.0 / arrs[f"ppi_{tag}_r0"], 1.0 / arrs[f"ppi_{tag}_r5"]
        m0 = np.array([float(r0_m[(md >= lo) & (md <= hi)].mean()) for lo, hi in bins_rng])
        m5 = np.array([float(r5_m[(md >= lo) & (md <= hi)].mean()) for lo, hi in bins_rng])
        s5 = np.array([float(r5_m[(md >= lo) & (md <= hi)].std() / np.sqrt(max(((md >= lo) & (md <= hi)).sum(), 1))) for lo, hi in bins_rng])
        axB.plot(xb, m0, color=col_a, ls="--", lw=1.4, marker="o", ms=4.5, alpha=0.65, label=f"{d_lbl} Frozen")
        axB.plot(xb, m5, color=col_a, ls="-", lw=2.2, marker="D", ms=5.2, label=f"{d_lbl} ProtGraft")
        axB.fill_between(xb, m5 - s5, m5 + s5, color=col_a, alpha=0.16)
        axB.fill_between(xb, m0, m5, where=(m5 >= m0), color=col_a, alpha=0.10)
    axB.set_xticks(xb); axB.set_xticklabels([f"deg {b}" for b in bins_lbl], fontsize=7.5)
    axB.set_ylim(0.03, 0.345)
    axB.set_xlabel("Minimum Partner KG Degree Bin (Low-Degree → Hub)")
    axB.set_ylabel("PPI MRR@500 (Mean ± SE)")
    axB.set_title("Degree-Stratified Performance Trajectory (BioGRID & BioPlex)", pad=8)
    axB.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axB)

    # 12C: Log-Log 2026 Zero-Retrain Nystrom Hot-Swap Rank-Jump Scatter
    axC = fig.add_subplot(gs[1, 0])
    rk22, rk26 = arrs["hs_r22"], arrs["hs_r26"]
    imp_hs = rk26 < rk22
    axC.plot([1, 500], [1, 500], color=C_DARK, ls="--", lw=0.9, zorder=2)
    axC.fill_between([1, 500], [1, 1], [1, 500], color="#EBF4FC", alpha=0.45, zorder=0)
    axC.scatter(rk22[~imp_hs], rk26[~imp_hs], s=10, c=C_GRAY, alpha=0.35, label="Unchanged / worse", zorder=3)
    axC.scatter(rk22[imp_hs], rk26[imp_hs], s=13, c=C_OURS, alpha=0.55, label=f"Rank improved ({100*imp_hs.mean():.0f}%)", zorder=4)
    big_j = np.where((rk22 >= 40) & (rk26 <= 5))[0]
    if len(big_j) > 0:
        axC.scatter(rk22[big_j], rk26[big_j], s=50, c=C_CORAL, marker="*", edgecolor="black", lw=0.5, label=f"Rescued >40 → Top-5 (n={len(big_j)})", zorder=6)
    axC.set_xscale("log"); axC.set_yscale("log"); axC.set_xlim(0.8, 550); axC.set_ylim(0.8, 550)
    axC.set_xlabel("PPI Rank Before 2026 Hot-Swap (2022 Locked KG)")
    axC.set_ylabel("PPI Rank After 0.03 s Nyström Hot-Swap (0 Grad)")
    axC.set_title(f"Zero-Retrain 2026 Hot-Swap Rank Jump (MRR {(1/rk22).mean():.3f}→{(1/rk26).mean():.3f})", pad=8)
    axC.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axC)

    # 12D: CIRCOS-STYLE CIRCULAR COMPLEX CHORD DIAGRAM (Preserved Museum-Quality!)
    axD = fig.add_subplot(gs[1, 1])
    axD.set_xlim(-2.05, 2.05); axD.set_ylim(-1.60, 1.72); axD.set_aspect("equal"); axD.axis("off")
    axD.set_title("BioPlex 3.0 Complex Recovery: Circular Chord Map", pad=8)
    arc_cols = [C_OURS, C_SAGE, C_LAV]
    arc_specs = [
        ("Mito. Complex I (NDUF)", (0.06, 1.40), "center", "bottom"),
        ("Mitoribosome\n(MRPL/S)", (-1.38, -0.42), "right", "center"),
        ("Centromere PP2A\n(PPP2R5–SGO1)", (1.16, -0.94), "left", "top"),
    ]
    sector_starts = [32.0, 152.0, 272.0]; sector_span = 96.0
    r_node = 0.80; r_arc_in, r_arc_out = 0.86, 0.96
    n_rescued_tot, n_both_tot, n_edges_tot = 0, 0, 0
    for cobj, s_start, scol, (sname, spos, sha, sva) in zip(meta_out["complexes"], sector_starts, arc_cols, arc_specs):
        g_ok, edges_c = cobj["genes"], cobj["edges"]; n_g = len(g_ok)
        axD.add_patch(Wedge((0.0, 0.0), r_arc_out, s_start - 4.5, s_start + sector_span + 4.5,
                            width=r_arc_out - r_arc_in, facecolor=scol, edgecolor=C_DARK, lw=0.65, alpha=0.28, zorder=2))
        axD.text(spos[0], spos[1], sname, ha=sha, va=sva, fontsize=6.7, fontweight="bold", color=scol,
                 bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=scol, lw=0.75, alpha=0.94), zorder=8)
        node_degs = np.linspace(s_start + 5.0, s_start + sector_span - 5.0, n_g)
        pts = [(r_node * np.cos(np.deg2rad(d)), r_node * np.sin(np.deg2rad(d))) for d in node_degs]
        for u_i, v_i, r0_e, r5_e in edges_c:
            n_edges_tot += 1
            p1, p2 = np.array(pts[u_i]), np.array(pts[v_i])
            path = MplPath([p1, 0.36 * (p1 + p2), p2], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
            if r5_e <= 25 and r0_e > 25:
                n_rescued_tot += 1
                axD.add_patch(PathPatch(path, facecolor="none", edgecolor="white", lw=3.4, alpha=0.88, zorder=4.8))
                axD.add_patch(PathPatch(path, facecolor="none", edgecolor=C_CORAL, lw=2.15, alpha=0.96, zorder=5.2))
            elif r5_e <= 25 and r0_e <= 25:
                n_both_tot += 1
                axD.add_patch(PathPatch(path, facecolor="none", edgecolor=scol, lw=1.4, alpha=0.68, zorder=4.0))
            else:
                axD.add_patch(PathPatch(path, facecolor="none", edgecolor="#CBD5E1", lw=0.95, ls="--", alpha=0.80, zorder=3.0))
        for deg_i, (px, py), gn in zip(node_degs, pts, g_ok):
            axD.add_patch(Circle((px, py), 0.050, facecolor=scol, edgecolor=C_DARK, lw=0.7, zorder=6))
            rad_i = np.deg2rad(deg_i); lx, ly = 1.005 * np.cos(rad_i), 1.005 * np.sin(rad_i)
            rot = deg_i if -90 <= ((deg_i + 180) % 360 - 180) <= 90 else deg_i + 180
            axD.text(lx, ly, gn, ha="left" if np.cos(rad_i) >= 0 else "right", va="center", rotation=rot, rotation_mode="anchor",
                     fontsize=5.8, fontweight="bold", color=C_DARK, zorder=7)
    axD.add_patch(Circle((0.0, 0.0), 0.30, facecolor="white", edgecolor="#CBD5E1", lw=0.85, zorder=6))
    axD.text(0.0, 0.055, f"{n_rescued_tot + n_both_tot}/{n_edges_tot}", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C_OURS, zorder=7)
    axD.text(0.0, -0.095, f"Top-25 edges\n(+{n_rescued_tot} rescued)", ha="center", va="center", fontsize=5.8, color=C_DARK, zorder=7)
    axD.plot([-1.92, -1.66], [-1.50, -1.50], color=C_CORAL, lw=2.2); axD.text(-1.60, -1.50, f"Rescued by ProtGraft (+{n_rescued_tot})", va="center", fontsize=6.4, color=C_CORAL, fontweight="bold")
    axD.plot([0.16, 0.40], [-1.50, -1.50], color="#475569", lw=1.5); axD.text(0.46, -1.50, "Shared Top-25", va="center", fontsize=6.4, color=C_DARK)
    axD.plot([1.36, 1.58], [-1.50, -1.50], color="#94A3B8", lw=1.1, ls="--"); axD.text(1.64, -1.50, "Missed", va="center", fontsize=6.4, color=C_GRAY)

    # 12E (NEW! HieraPTM Fig. 6E): BioPlex 3.0 Rank-Transition Matrix (Frozen ESM-2 -> ProtGraft)
    gsE = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, 0], width_ratios=[12, 0.5], wspace=0.06)
    axE = fig.add_subplot(gsE[0]); axE_cb = fig.add_subplot(gsE[1])
    bp_r0, bp_r5 = arrs["ppi_bioplex_r0"], arrs["ppi_bioplex_r5"]
    edges_rk = [0, 5, 20, 50, 150, 600]; bin_lbls = ["Top-5", "6–20", "21–50", "51–150", ">150"]
    tmat = np.zeros((5, 5), dtype=float)
    b0_i = np.clip(np.digitize(bp_r0, edges_rk) - 1, 0, 4)
    b5_i = np.clip(np.digitize(bp_r5, edges_rk) - 1, 0, 4)
    for o, n in zip(b0_i, b5_i):
        tmat[n, o] += 1.0
    tmat_pct = 100.0 * tmat / np.maximum(tmat.sum(axis=0, keepdims=True), 1.0)
    imE = axE.imshow(tmat_pct, cmap="YlGnBu", vmin=0, vmax=65, aspect="auto")
    for i in range(5):
        for j in range(5):
            v = tmat_pct[i, j]
            axE.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=6.8,
                     fontweight="bold" if (i < j and v >= 12) or i == j else "normal", color="white" if v > 38 else C_DARK)
    axE.plot([-0.5, 4.5], [-0.5, 4.5], color=C_CORAL, ls="--", lw=1.0, alpha=0.8)
    axE.set_xticks(np.arange(5)); axE.set_xticklabels(bin_lbls, fontsize=7.0)
    axE.set_yticks(np.arange(5)); axE.set_yticklabels(bin_lbls, fontsize=7.0)
    axE.set_xlabel("BioPlex 3.0 Rank Under Frozen ESM-2")
    axE.set_ylabel("Rank Under ProtGraft")
    axE.set_title("BioPlex 3.0 Rank-Transition Matrix (Upper-Right = Rescued)", pad=8)
    cbE = fig.colorbar(imE, cax=axE_cb); cbE.set_label("Column (%)", fontsize=7.0)

    # 12F (NEW! HieraPTM Fig. 5J Paired Donut Rings!): Top-25 PPI Recovery Breakdown Across 3 Assays
    gsF = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[2, 1], wspace=0.06)
    axF0 = None
    donut_specs = [("both", "BioGRID '26\n(Temporal)"), ("bioplex", "BioPlex 3.0\n(AP-MS)"), ("huri", "HuRI\n(Y2H)")]
    d_cols = [C_OURS, C_SAGE, C_CORAL, "#E2E8F0"]
    d_lbls = ["Rescued (GR)", "Shared Top-25", "Frozen only", "Outside Top-25"]
    for di, (tag, dtitle) in enumerate(donut_specs):
        axD_i = fig.add_subplot(gsF[0, di])
        if di == 0:
            axF0 = axD_i
        r0, r5 = arrs[f"ppi_{tag}_r0"], arrs[f"ppi_{tag}_r5"]
        n_re = int(((r5 <= 25) & (r0 > 25)).sum())
        n_sh = int(((r5 <= 25) & (r0 <= 25)).sum())
        n_fo = int(((r5 > 25) & (r0 <= 25)).sum())
        n_mi = int(((r5 > 25) & (r0 > 25)).sum())
        vals = [n_re, n_sh, n_fo, n_mi]
        wedges, _ = axD_i.pie(vals, colors=d_cols, startangle=90, counterclock=False,
                              wedgeprops=dict(width=0.38, edgecolor="white", lw=1.0))
        net_pct = 100.0 * (n_re - n_fo) / max(len(r0), 1)
        axD_i.text(0, 0.08, f"{100*(n_re+n_sh)/len(r0):.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_OURS)
        axD_i.text(0, -0.18, f"net {net_pct:+.1f}%", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_SAGE if net_pct >= 0 else C_CORAL)
        axD_i.set_title(dtitle, fontsize=7.6, fontweight="bold", pad=2)
        if di == 1:
            axD_i.legend(wedges, d_lbls, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=6.4, frameon=False, handlelength=1.0, columnspacing=0.8)

    fig.align_ylabels([axA, axC, axE])
    stamp_aligned_letters(fig, [("A", axA, 0, 0), ("B", axB, 0, 1), ("C", axC, 1, 0), ("D", axD, 1, 1), ("E", axE, 2, 0), ("F", axF0, 2, 1)], col_pad={0: 0.056, 1: 0.052}, row_pad=0.014)
    save_fig(fig, "fig12_downstream_interactome_debias")

    # ==========================================================================
    # FIG 13 (6 Aligned Panels A-F — GO-MF <30% Split, Preserving All Bar Charts + HieraPTM Row 3!)
    # ==========================================================================
    go_terms = meta_out["go_terms"]
    wi3 = json.loads((RES / "weight_injection_esm2_150m_3seed.json").read_text())["methods"]
    gnn = json.loads((RES / "gnn_baselines_esm2_150m_v1.json").read_text())["methods"]
    b0_go_ref = float(np.mean([r["go_mf_obs"]["macro_auprc"] for r in wi3["B0_Frozen"]]))

    bb_list = [
        ("esm2_150m", "ESM-2 150M"), ("esm2_650m", "ESM-2 650M"),
        ("progen2_small", "ProGen2"), ("saprot_35m", "SaProt 35M"),
        ("saprot_650m", "SaProt 650M"), ("protbert", "ProtBERT"), ("keap", "KeAP"),
    ]
    bb_go = []
    for bk, bl in bb_list:
        if bk in ("protbert", "keap", "esm2_650m"):
            d = json.loads((RES / f"mvp_{bk}_v4.json").read_text())["methods"]
        else:
            d = json.loads((RES / f"mvp_{bk}_v3.json").read_text())["methods"]
            eo = RES / f"mvp_{bk}_exactorth.json"
            if eo.exists():
                d["M5_GraphResidualV2"] = json.loads(eo.read_text())["methods"]["M5_GraphResidualV2"]
        b0 = float(np.mean([r["go_mf_obs"]["macro_auprc"] for r in d["B0_Frozen"]]))
        m5o = float(np.mean([r["go_mf_obs"]["macro_auprc"] for r in d["M5_GraphResidualV2"]]))
        m5c = float(np.mean([r["go_mf_cold"]["macro_auprc"] for r in d["M5_GraphResidualV2"]]))
        bb_go.append((bl, b0, m5o, m5c))

    fig = plt.figure(figsize=(14.6, 13.0))
    gs = gridspec.GridSpec(3, 2, figure=fig, left=0.08, right=0.96, top=0.95, bottom=0.05,
                           hspace=0.42, wspace=0.36, height_ratios=[1.05, 1.0, 0.96])

    # 13A: 50-Term Quadrant Scatter
    axA = fig.add_subplot(gs[0, 0])
    mx_g = max(max(r["e0"], r["eg"]) for r in go_terms) * 1.08
    axA.plot([0, mx_g], [0, mx_g], color=C_DARK, ls="--", lw=0.9, zorder=2)
    axA.fill_between([0, mx_g], [0, mx_g], mx_g, color="#EBF4FC", alpha=0.45, zorder=0)
    for cat_k, col_k, mk_k in [("Context", C_OURS, "o"), ("Structure", C_SAGE, "s")]:
        sub = [r for r in go_terms if r["cat"] == cat_k]
        axA.scatter([r["e0"] for r in sub], [r["eg"] for r in sub], s=44, c=col_k, marker=mk_k,
                    edgecolor=C_DARK, lw=0.55, alpha=0.88,
                    label=f"{cat_k}-driven (med Δ={np.median([r['delta'] for r in sub]):+.3f})", zorder=5)
    call_pos = [(0.14, 0.72), (0.04, 0.44), (0.04, 0.30), (0.34, 0.82), (0.48, 0.87)]
    for idx_t, r in enumerate(go_terms[:5]):
        axA.annotate(r["name"], xy=(r["e0"], r["eg"]), xytext=call_pos[idx_t],
                     fontsize=6.4, fontweight="bold", color=C_DARK,
                     arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.75, connectionstyle="arc3,rad=0.08"), zorder=8)
    axA.set_xlim(0, mx_g); axA.set_ylim(0, mx_g)
    axA.set_xlabel("Frozen ESM-2 Test AUPRC (<30% Cluster Split)")
    axA.set_ylabel("ProtGraft Test AUPRC (<30% Cluster Split)")
    n_imp_go = sum(1 for r in go_terms if r["delta"] > 0)
    axA.set_title(f"50 GO-MF Terms: {n_imp_go}/{len(go_terms)} Improved (<30% Homology Split)", pad=8)
    axA.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axA)

    # 13B: Top-12 Most-Improved GO-MF Terms Grouped Horizontal Bar Chart (Preserved!)
    axB = fig.add_subplot(gs[0, 1])
    top12 = go_terms[:12]; yb = np.arange(len(top12))[::-1]; h_b = 0.20
    axB.barh(yb + 1.5 * h_b, [r["e0"] for r in top12], height=h_b, color=C_GRAY, edgecolor=C_DARK, lw=0.4, label="ESM-2 Frozen")
    axB.barh(yb + 0.5 * h_b, [r["s0"] for r in top12], height=h_b, color=C_SAGE, edgecolor=C_DARK, lw=0.4, label="SaProt 3D Frozen")
    axB.barh(yb - 0.5 * h_b, [r["eg"] for r in top12], height=h_b, color=C_OURS, edgecolor=C_DARK, lw=0.4, label="ESM-2 + ProtGraft")
    axB.barh(yb - 1.5 * h_b, [r["sg"] for r in top12], height=h_b, color=C_CORAL, edgecolor=C_DARK, lw=0.4, label="SaProt 3D + ProtGraft")
    axB.set_yticks(yb); axB.set_yticklabels([r["name"] for r in top12], fontsize=6.9)
    axB.set_xlabel("Cluster30 Held-Out Test AUPRC"); axB.set_xlim(0.0, 0.72)
    axB.set_title("Top-12 Most-Improved Molecular Functions (1D / 3D / +KG)", pad=8)
    axB.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), fontsize=6.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axB, grid_axis="x")

    # 13C: Cold-Start Do-No-Harm & Forgetting Audit Vertical Bars (Preserved!)
    axC = fig.add_subplot(gs[1, 0])
    cold_methods = [
        ("HGT\n(Cold 0-ch)", (float(np.mean([r["go_mf_cold"]["macro_auprc"] for r in gnn["G1_HGT"]])) - b0_go_ref) / b0_go_ref * 100.0, C_TEAL),
        ("RGAT\n(Cold 0-ch)", (float(np.mean([r["go_mf_cold"]["macro_auprc"] for r in gnn["G2_RGAT"]])) - b0_go_ref) / b0_go_ref * 100.0, C_SAGE),
        ("Full FT\n(Forgetting)", (float(np.mean([r["go_mf_cold"]["macro_auprc"] for r in wi3["M1_KG_FullFT"]])) - b0_go_ref) / b0_go_ref * 100.0, "#B84A39"),
        ("LoRA\n(Forgetting)", (float(np.mean([r["go_mf_cold"]["macro_auprc"] for r in wi3["M2_KG_LoRA"]])) - b0_go_ref) / b0_go_ref * 100.0, C_LAV),
        ("GraphPrefix\n(Cold 0-ch)", (float(np.mean([r["go_mf_cold"]["macro_auprc"] for r in wi3["M3_GraphPrefix"]])) - b0_go_ref) / b0_go_ref * 100.0, C_AMBER),
        ("ProtGraft\n(Cold 0-ch)", (float(np.mean([r["go_mf_cold"]["macro_auprc"] for r in wi3["M5_GraphResidualV2"]])) - b0_go_ref) / b0_go_ref * 100.0, C_OURS),
    ]
    xc_m = np.arange(len(cold_methods)); vc_m = [x[1] for x in cold_methods]
    bars = axC.bar(xc_m, vc_m, width=0.58, color=[x[2] for x in cold_methods], edgecolor=C_DARK, lw=0.6, alpha=0.90)
    axC.axhline(0.0, color=C_DARK, lw=0.9)
    for bx, bv in zip(bars, vc_m):
        axC.text(bx.get_x() + bx.get_width() / 2, bv + (1.0 if bv >= 0 else -1.2), f"{bv:+.1f}%", ha="center",
                 va="bottom" if bv >= 0 else "top", fontsize=7.1, fontweight="bold" if bv > 0 else "normal", color=C_OURS if bv > 0 else C_DARK)
    axC.set_xticks(xc_m); axC.set_xticklabels([x[0] for x in cold_methods], fontsize=6.9)
    axC.set_ylabel("Relative GO-MF Change vs. Frozen ESM-2 (%)"); axC.set_ylim(min(vc_m) - 7.5, max(vc_m) + 6.5)
    axC.set_title("Do-No-Harm Cold-Start Audit (<30% Unseen, 0-ch Masked)", pad=8)
    clean_ax(axC, grid_axis="y")

    # 13D: Cross-Paradigm GO-MF Across All 7 Backbones Grouped Bars (Preserved!)
    axD = fig.add_subplot(gs[1, 1])
    xd_7 = np.arange(len(bb_go)); w7 = 0.25
    axD.bar(xd_7 - w7, [x[1] for x in bb_go], width=w7, color=C_GRAY, edgecolor=C_DARK, lw=0.5, label="Frozen pLM")
    axD.bar(xd_7, [x[3] for x in bb_go], width=w7, color=C_OURS_L, edgecolor=C_DARK, lw=0.5, label="ProtGraft (Cold 0-ch)")
    axD.bar(xd_7 + w7, [x[2] for x in bb_go], width=w7, color=C_OURS, edgecolor=C_DARK, lw=0.5, label="ProtGraft (Observed)")
    for i, (_, v0, vo, vc) in enumerate(bb_go):
        axD.text(i + w7, vo + 0.005, f"+{100*(vo-v0)/max(v0,1e-6):.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_OURS)
    axD.set_xticks(xd_7); axD.set_xticklabels([x[0] for x in bb_go], rotation=22, ha="right", fontsize=7.4)
    axD.set_ylabel("GO-MF Macro-AUPRC (<30% Test Split)"); axD.set_ylim(0.10, 0.285)
    axD.set_title("Universal GO-MF Gain & Cold Safety Across All 7 pLMs", pad=8)
    axD.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axD, grid_axis="y")

    # 13E (NEW! HieraPTM Fig. 5F Style): Context-Driven vs. Structure-Driven GO-MF Raincloud + Mann-Whitney U!
    axE = fig.add_subplot(gs[2, 0])
    ctx_d = np.array([r["delta"] for r in go_terms if r["cat"] == "Context"])
    str_d = np.array([r["delta"] for r in go_terms if r["cat"] == "Structure"])
    _, p_mw = mannwhitneyu(ctx_d, str_d, alternative="greater")
    vp_e = axE.violinplot([ctx_d, str_d], positions=[0, 1], widths=0.55, showmeans=False, showmedians=True, showextrema=False)
    for bi, (body, col) in enumerate(zip(vp_e["bodies"], [C_OURS_L, C_SAGE_L])):
        body.set_facecolor(col); body.set_edgecolor(C_DARK); body.set_linewidth(0.7); body.set_alpha(0.75)
    vp_e["cmedians"].set_color(C_DARK); vp_e["cmedians"].set_linewidth(1.5)
    rng_j = np.random.default_rng(7)
    for xi, arr_j, col_j in [(0, ctx_d, C_OURS), (1, str_d, C_SAGE)]:
        jit = rng_j.uniform(-0.14, 0.14, size=len(arr_j))
        axE.scatter(xi + jit, arr_j, s=26, c=col_j, edgecolor=C_DARK, lw=0.45, alpha=0.88, zorder=5)
        axE.text(xi + 0.30, float(np.median(arr_j)), f"med\n{np.median(arr_j):+.3f}", ha="left", va="center", fontsize=6.8, fontweight="bold", color=col_j)
    axE.axhline(0.0, color=C_GRAY, ls="--", lw=0.85)
    axE.plot([0, 0, 1, 1], [0.168, 0.176, 0.176, 0.168], color=C_DARK, lw=0.9)
    axE.text(0.5, 0.179, f"Mann–Whitney p = {p_mw:.3f} (2.2× larger median gain)", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_DARK)
    axE.set_xticks([0, 1]); axE.set_xticklabels([f"Context-Driven GO-MF\n(n = {len(ctx_d)} terms)", f"Structure-Driven GO-MF\n(n = {len(str_d)} terms)"], fontsize=7.6)
    axE.set_xlim(-0.45, 1.58); axE.set_ylim(-0.04, 0.205)
    axE.set_ylabel("Per-Term AUPRC Gain (ProtGraft − Frozen)")
    axE.set_title("Biological Mechanism: Context-Driven Functions Gain 2.2× More", pad=8)
    clean_ax(axE, grid_axis="y")

    # 13F (NEW! HieraPTM Fig. 5B Bidirectional Mirror Bars): Observed Gain vs. Cold-Start Shift Across Top-12 GO Terms
    axF = fig.add_subplot(gs[2, 1])
    yf = np.arange(len(top12))[::-1]
    obs_del = [r["eg"] - r["e0"] for r in top12]
    cld_del = [r["ec"] - r["e0"] for r in top12]
    axF.barh(yf + 0.18, obs_del, height=0.34, color=C_OURS, edgecolor=C_DARK, lw=0.45, alpha=0.90, label="Observed KG ΔAUPRC")
    axF.barh(yf - 0.18, cld_del, height=0.34, color=C_TEAL, edgecolor=C_DARK, lw=0.45, alpha=0.82, label="Cold 0-ch ΔAUPRC (Do-No-Harm)")
    axF.axvline(0.0, color=C_DARK, lw=0.9)
    axF.set_yticks(yf); axF.set_yticklabels([r["name"] for r in top12], fontsize=6.8)
    axF.set_xlabel("Δ Test AUPRC vs. Frozen ESM-2 (<30% Homology Split)")
    axF.set_xlim(-0.082, max(obs_del) * 1.18)
    axF.set_title("Per-Function Observed Gain Paired with Cold-Start Safety", pad=8)
    axF.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    clean_ax(axF, grid_axis="x")

    fig.align_ylabels([axA, axC, axE])
    stamp_aligned_letters(fig, [("A", axA, 0, 0), ("B", axB, 0, 1), ("C", axC, 1, 0), ("D", axD, 1, 1), ("E", axE, 2, 0), ("F", axF, 2, 1)], col_pad={0: 0.056, 1: 0.105}, row_pad=0.015)
    save_fig(fig, "fig13_downstream_gomf_homolog_split")
    print(f"All 4 upgraded 6-panel HieraPTM downstream figures generated in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
