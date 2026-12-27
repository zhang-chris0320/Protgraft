#!/usr/bin/env python3
"""
17_run_cross_species_platform.py — Zero-Shot Cross-Platform (HPA IF -> OpenCell CRISPR-GFP)
and Zero-Retrain Cross-Species (Human-Trained ProtGraft -> Yeast S. cerevisiae UP000002311)
Transfer Benchmarks on RTX 4090D.

Saves complete verified results to: results/cross_species_platform_v1.json
"""

from __future__ import annotations
import os

import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import sparse as sp
from scipy.sparse.linalg import svds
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
RAW_BG = ROOT / "data/raw/biogrid"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec is not None and _spec.loader is not None
mvp04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mvp04)

KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def _gpu_logreg_probs(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, l2: float = 5.0, steps: int = 150) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    Xte = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(dev)
    Y = torch.from_numpy(Y_tr.astype(np.float32)).to(dev)
    if Y.ndim == 1:
        Y = Y.unsqueeze(1)
    n, d = Xtr.shape
    c = Y.shape[1]
    pos = Y.sum(dim=0).clamp(min=1.0)
    neg = (n - pos).clamp(min=1.0)
    pos_w = (neg / pos).clamp(max=50.0)
    torch.manual_seed(42)
    W = torch.zeros((d, c), device=dev, requires_grad=True)
    b = torch.zeros((1, c), device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    reg_scale = l2 / float(n)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(Xtr @ W + b, Y) + 0.5 * reg_scale * (W * W).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.sigmoid(Xte @ W + b).cpu().numpy()


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    XtY = Xc.T @ Yc
    num = float(np.sum(XtY * XtY))
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    den = float(np.sqrt(np.sum(XtX * XtX) * np.sum(YtY * YtY)))
    return num / max(den, 1e-12)


def eval_mrr500(X: np.ndarray, mu: np.ndarray, edges: np.ndarray, seed: int = 42) -> Dict[str, float]:
    Z = X - mu
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    N = Zn.shape[0]
    rng = np.random.default_rng(seed)
    if len(edges) > 2500:
        edges = edges[rng.choice(len(edges), 2500, replace=False)]
    mrrs, h10, h25 = [], [], []
    for u, v in edges:
        negs = rng.integers(0, N, size=499)
        cands = np.concatenate([[v], negs])
        scores = Zn[u] @ Zn[cands].T
        rank = int(1 + np.sum(scores[1:] >= scores[0]))
        mrrs.append(1.0 / rank)
        h10.append(1.0 if rank <= 10 else 0.0)
        h25.append(1.0 if rank <= 25 else 0.0)
    return {"mrr500": round(float(np.mean(mrrs)), 4), "hits10": round(float(np.mean(h10)), 4), "hits25": round(float(np.mean(h25)), 4), "n_edges": int(len(edges))}


def load_biogrid_taxid_edges(zip_path: Path, taxid: str, sym_to_idx: Dict[str, int], acc_to_idx: Dict[str, int]) -> Set[Tuple[int, int]]:
    edges: Set[Tuple[int, int]] = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_name = [n for n in zf.namelist() if n.endswith(".txt")][0]
        with zf.open(txt_name) as f:
            header = f.readline().decode("utf-8", errors="ignore").rstrip("\n").split("\t")
            col = {c: i for i, c in enumerate(header)}
            i_ta = col["Organism ID Interactor A"]
            i_tb = col["Organism ID Interactor B"]
            i_sa = col["Official Symbol Interactor A"]
            i_sb = col["Official Symbol Interactor B"]
            i_ua = col.get("SWISS-PROT Accessions Interactor A", -1)
            i_ub = col.get("SWISS-PROT Accessions Interactor B", -1)
            i_sy = col["Experimental System Type"]
            for raw in f:
                parts = raw.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                if len(parts) <= max(i_ta, i_tb, i_sy):
                    continue
                if parts[i_ta] != taxid or parts[i_tb] != taxid:
                    continue
                if parts[i_sy] != "physical":
                    continue
                u = None
                if i_ua >= 0 and parts[i_ua] != "-":
                    for a in parts[i_ua].split("|"):
                        if a in acc_to_idx:
                            u = acc_to_idx[a]
                            break
                if u is None:
                    u = sym_to_idx.get(parts[i_sa].upper())
                v = None
                if i_ub >= 0 and parts[i_ub] != "-":
                    for b in parts[i_ub].split("|"):
                        if b in acc_to_idx:
                            v = acc_to_idx[b]
                            break
                if v is None:
                    v = sym_to_idx.get(parts[i_sb].upper())
                if u is not None and v is not None and u != v:
                    edges.add((min(u, v), max(u, v)))
    return edges


def build_ppmi_svd(N: int, edges: np.ndarray, d_ch: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(edges) == 0:
        return np.zeros((N, d_ch), dtype=np.float32), np.zeros(N, dtype=np.float32), np.zeros(N, dtype=np.float32)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N))
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    M = sp.diags(inv_sqrt) @ A @ sp.diags(inv_sqrt)
    U, S, _ = svds(M, k=d_ch)
    order = np.argsort(-S)
    E = (U[:, order] * np.sqrt(np.maximum(S[order], 1e-6))[None, :]).astype(np.float32)
    mask = (deg > 0).astype(np.float32)
    return E, mask, deg


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[17_xsp] Running on {device}", flush=True)

    # ==================================================================
    # PART 1: Zero-Shot Cross-Platform Transfer (HPA IF -> OpenCell GFP)
    # ==================================================================
    print("[17_xsp] Part 1: Zero-Shot Cross-Platform Transfer (HPA Immunofluorescence -> OpenCell CRISPR-GFP)...", flush=True)
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    genes = meta["gene_symbol"].fillna(meta["uniprot_acc"]).tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    N = len(accs)

    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr = (split_arr == "train")
    tr_idx_t = torch.from_numpy(np.where(is_tr)[0]).long().to(device)
    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)

    hpa = pd.read_csv(BIO / "proteinatlas.tsv", sep="\t", low_memory=False)
    hpa_g2i: Dict[str, int] = {}
    for _, row in hpa.iterrows():
        idx = None
        for u in str(row.get("Uniprot", "")).split(","):
            u = u.strip()
            if u in acc_to_idx:
                idx = acc_to_idx[u]
                break
        g_raw = str(row.get("Gene", ""))
        if idx is None and g_raw in gene_to_idx:
            idx = gene_to_idx[g_raw]
        if idx is not None and g_raw:
            hpa_g2i[g_raw] = idx

    shared_org = [
        ("Nucleoplasm", "nucleoplasm"),
        ("Cytosol", "cytoplasmic"),
        ("Vesicles", "vesicles"),
        ("Plasma membrane", "membrane"),
        ("Endoplasmic reticulum", "er"),
        ("Golgi apparatus", "golgi"),
    ]
    Y_hpa = np.zeros((N, len(shared_org)), dtype=np.int32)
    hpa_mask = np.zeros(N, dtype=bool)
    sub_df = pd.read_csv(BIO / "subcellular_location.tsv", sep="\t")
    for g, ml, al in zip(sub_df["Gene name"].astype(str), sub_df["Main location"].fillna(""), sub_df["Additional location"].fillna("")):
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is None:
            continue
        locs = {x.strip() for x in (str(ml) + ";" + str(al)).split(";") if x.strip()}
        if locs:
            hpa_mask[idx] = True
            for ci, (h_name, _) in enumerate(shared_org):
                if h_name in locs:
                    Y_hpa[idx, ci] = 1

    Y_oc = np.zeros((N, len(shared_org)), dtype=np.int32)
    oc_mask = np.zeros(N, dtype=bool)
    oc_df = pd.read_csv(BIO / "opencell_localization.csv")
    for _, row in oc_df.iterrows():
        g = str(row["target_name"]).strip()
        idx = hpa_g2i.get(g, gene_to_idx.get(g))
        if idx is None:
            continue
        raw = ";".join([str(row.get(c, "")) for c in ["annotations_grade_3", "annotations_grade_2"] if pd.notna(row.get(c))])
        locs = {x.strip().lower() for x in raw.split(";") if x.strip()}
        if locs:
            oc_mask[idx] = True
            for ci, (_, oc_name) in enumerate(shared_org):
                if oc_name in locs:
                    Y_oc[idx, ci] = 1

    # Strict zero-overlap cross-platform split:
    # Train ONLY on HPA proteins whose cluster_rep is NOT in OpenCell!
    oc_clusters = set(cdf.loc[oc_mask, "cluster_rep"].tolist())
    hpa_strict_tr = hpa_mask & (~oc_mask) & (~cdf["cluster_rep"].isin(oc_clusters).to_numpy())
    print(f"  Cross-platform HPA_train={int(hpa_strict_tr.sum())} (0 cluster overlap) -> OpenCell_zero_shot_test={int(oc_mask.sum())}", flush=True)

    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    xplat_res: Dict[str, object] = {
        "n_hpa_train_strict": int(hpa_strict_tr.sum()),
        "n_opencell_test": int(oc_mask.sum()),
        "shared_organelles": [x[0] for x in shared_org],
        "backbones": {},
    }
    human_esm_adapter = None
    human_esm_scale = None
    for bb in ["esm2_150m", "progen2_small", "saprot_650m", "keap"]:
        h_t = torch.load(ROOT / f"data/embeddings_cache/{bb}_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
        ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=42, lam_orth=0.5)
        z_t, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=42)
        if bb == "esm2_150m":
            human_esm_adapter = ad
            human_esm_scale = float(np.median(np.linalg.norm(sb["rel_embs"][:, 0, :].cpu().numpy()[sb["rel_mask"][:, 0].cpu().numpy() > 0], axis=1)))
        h_np, z_np = h_t.cpu().numpy(), z_t.cpu().numpy()
        d_np = z_np - h_np
        bb_out = {}
        for rname, X in [("Frozen", h_np), ("Delta_Orth", d_np), ("ProtGraft", z_np)]:
            probs = _gpu_logreg_probs(X[hpa_strict_tr], Y_hpa[hpa_strict_tr], X[oc_mask], l2=5.0)
            aurocs, auprcs = [], []
            per_org = {}
            for ci, (h_name, _) in enumerate(shared_org):
                au = float(roc_auc_score(Y_oc[oc_mask, ci], probs[:, ci]))
                ap = float(average_precision_score(Y_oc[oc_mask, ci], probs[:, ci]))
                aurocs.append(au)
                auprcs.append(ap)
                per_org[h_name] = {"auroc": round(au, 4), "auprc": round(ap, 4)}
            bb_out[rname] = {"macro_auroc": round(float(np.mean(aurocs)), 4), "macro_auprc": round(float(np.mean(auprcs)), 4), "per_organelle": per_org}
        xplat_res["backbones"][bb] = bb_out
        print(f"  [X-Platform {bb}] HPA(IF)->OpenCell(GFP) Macro-AUROC: {bb_out['Frozen']['macro_auroc']} -> {bb_out['ProtGraft']['macro_auroc']} | Macro-AUPRC: {bb_out['Frozen']['macro_auprc']} -> {bb_out['ProtGraft']['macro_auprc']}", flush=True)

    # ==================================================================
    # PART 2: Cross-Species Zero-Retrain Transfer (Human -> Yeast S. cerevisiae)
    # ==================================================================
    print("\n[17_xsp] Part 2: Cross-Species Zero-Retrain Transfer (Human-Trained ProtGraft -> Yeast UP000002311)...", flush=True)
    yeast_tsv = BIO / "yeast_swissprot.tsv"
    ydf = pd.read_csv(yeast_tsv, sep="\t")
    ydf = ydf[ydf["Sequence"].notna() & (ydf["Sequence"].str.len() >= 20)].reset_index(drop=True)
    y_accs = ydf["Entry"].astype(str).tolist()
    y_syms = ydf["Gene Names (primary)"].fillna(ydf["Entry"]).astype(str).str.upper().tolist()
    y_seqs = ydf["Sequence"].astype(str).tolist()
    Ny = len(y_accs)
    y_acc2i = {a: i for i, a in enumerate(y_accs)}
    y_sym2i: Dict[str, int] = {}
    for i, s in enumerate(y_syms):
        for tok in s.split():
            if tok not in y_sym2i:
                y_sym2i[tok] = i
    print(f"  Yeast S. cerevisiae canonical Swiss-Prot proteome: {Ny} proteins", flush=True)

    # Load or extract ESM-2 150M embeddings for all ~6,060 Yeast proteins!
    yeast_emb_pt = BIO / "yeast_esm2_150m_L1024.pt"
    if yeast_emb_pt.exists():
        h_y = torch.load(yeast_emb_pt, map_location="cpu", weights_only=False)["embeddings"].float()
    else:
        print("  Extracting ESM-2 150M embeddings for Yeast proteome on RTX 4090D...", flush=True)
        from transformers import AutoTokenizer, AutoModel
        # Use local HF cache if available
        model_id = "facebook/esm2_t30_150M_UR50D"
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
        bs = 48
        embs = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in range(0, Ny, bs):
                batch_seqs = [s[:1022] for s in y_seqs[st:st + bs]]
                enc = tok(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
                out = mdl(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                # Exclude BOS/EOS tokens
                mask[:, 0, :] = 0
                lens = enc["attention_mask"].sum(dim=1) - 1
                for bi in range(len(batch_seqs)):
                    mask[bi, lens[bi], :] = 0
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                embs.append(pooled.cpu())
        h_y = torch.cat(embs, dim=0)
        torch.save({"embeddings": h_y, "accs": y_accs}, yeast_emb_pt)
        del mdl
        torch.cuda.empty_cache()
        print(f"  Extracted Yeast ESM-2 150M embeddings {tuple(h_y.shape)} -> {yeast_emb_pt}", flush=True)

    # Extract Yeast Temporal BioGRID Multi-Validated Physical PPIs (2022 vs 2026!)
    y_ppi22_set = load_biogrid_taxid_edges(RAW_BG / "BIOGRID-MV-Physical-4.4.216.tab3.zip", "559292", y_sym2i, y_acc2i)
    y_ppi26_set = load_biogrid_taxid_edges(RAW_BG / "BIOGRID-MV-Physical-5.0.264.tab3.zip", "559292", y_sym2i, y_acc2i)
    y_ppi_delta_set = y_ppi26_set - y_ppi22_set
    y_ppi22 = np.asarray(sorted(y_ppi22_set), dtype=np.int64)
    y_ppi_delta = np.asarray(sorted(y_ppi_delta_set), dtype=np.int64)
    print(f"  Yeast BioGRID MV-Physical: 2022={len(y_ppi22)} edges, 2026 novel delta={len(y_ppi_delta)} edges", flush=True)

    # Build Yeast spectral channel (PPI channel 0 + GO-CC/BP? No, ONLY PPI channel 0 so ZERO leakage into GO-MF & Subcellular!)
    d_ch = int(sb["rel_embs"].shape[-1])
    E_y0, m_y0, deg_y0 = build_ppmi_svd(Ny, y_ppi22, d_ch=d_ch)
    y_norm0 = float(np.median(np.linalg.norm(E_y0[m_y0 > 0], axis=1))) if (m_y0 > 0).any() else 1.0
    E_y0 = (E_y0 * (human_esm_scale / max(y_norm0, 1e-6))).astype(np.float32)

    rel_e_y = torch.zeros((Ny, 4, d_ch), dtype=torch.float32, device=device)
    rel_m_y = torch.zeros((Ny, 4), dtype=torch.float32, device=device)
    deg_y = torch.zeros((Ny, 4), dtype=torch.float32, device=device)
    rel_e_y[:, 0, :] = torch.from_numpy(E_y0).to(device)
    rel_m_y[:, 0] = torch.from_numpy(m_y0).to(device)
    deg_y[:, 0] = torch.from_numpy(deg_y0).to(device)

    # ZERO-RETRAIN CROSS-SPECIES TRANSFER:
    # Apply the HUMAN-TRAINED 1.00M ProtGraft adapter directly to Yeast, updating ONLY the
    # algebraic orthogonal basis U32_yeast (exact closed-form SVD of Yeast frozen ESM-2 embeddings, 0 gradient steps!)
    h_y_dev = h_y.to(device)
    y_rng = np.random.default_rng(42)
    y_perm = y_rng.permutation(Ny)
    y_tr = np.zeros(Ny, dtype=bool)
    y_tr[y_perm[: int(0.75 * Ny)]] = True
    y_te = ~y_tr

    mu_y = h_y_dev[y_tr].mean(dim=0, keepdim=True)
    _, _, Vt_y = torch.linalg.svd(h_y_dev[y_tr] - mu_y, full_matrices=False)
    U32_y = Vt_y[:32].T  # (640, 32)

    # Apply human-trained 1.00M ProtGraft plug-in with ZERO gradient steps on Yeast,
    # projecting the gated residual strictly orthogonal to Yeast's own locked U32_y basis!
    obs_y = rel_m_y > 0
    in_g_y = (obs_y.sum(dim=1, keepdim=True) > 0).float()
    cf_y = mvp04.compute_conf(obs_y.float(), deg_y * obs_y.float(), in_g_y, torch.ones((Ny, 1), device=device))
    with torch.no_grad():
        out_y = human_esm_adapter(h_y_dev, rel_e_y, rel_m_y, cf_y)
        z_raw = out_y.get("e_out", out_y.get("z_out", out_y.get("z", out_y.get("h_out"))))
        if z_raw is None:
            z_raw = next(v for v in out_y.values() if isinstance(v, torch.Tensor) and v.shape == h_y_dev.shape)
        delta_raw_y = z_raw - h_y_dev
        delta_orth_y = delta_raw_y - (delta_raw_y @ U32_y) @ U32_y.T
        z_y_zeroshot = (h_y_dev + delta_orth_y).cpu().numpy()

    h_y_np = h_y.numpy()
    U32_y_np = U32_y.cpu().numpy()
    mu_y_np = mu_y.cpu().numpy()
    y_cka32 = linear_cka((h_y_np - mu_y_np) @ U32_y_np, (z_y_zeroshot - mu_y_np) @ U32_y_np)
    y_max_leak = float(np.max(np.abs((z_y_zeroshot - h_y_np) @ U32_y_np)))

    # Yeast Evaluation 1: Intrinsic GRAVY Hydrophobicity (confirm zero contamination in Yeast!)
    y_gravy = np.array([float(np.mean([KD.get(ch, 0.0) for ch in s])) for s in y_seqs], dtype=np.float32)
    sc = StandardScaler()
    reg_f = Ridge(alpha=100.0).fit(sc.fit_transform(h_y_np[y_tr]), y_gravy[y_tr])
    rho_gr_f = float(spearmanr(y_gravy[y_te], reg_f.predict(sc.transform(h_y_np[y_te]))).statistic)
    reg_p = Ridge(alpha=100.0).fit(sc.fit_transform(z_y_zeroshot[y_tr]), y_gravy[y_tr])
    rho_gr_p = float(spearmanr(y_gravy[y_te], reg_p.predict(sc.transform(z_y_zeroshot[y_te]))).statistic)

    # Yeast Evaluation 2: Temporal 2022->2026 Yeast BioGRID Physical PPI Ranking!
    y_ppi_f = eval_mrr500(h_y_np, mu_y_np, y_ppi_delta, seed=42)
    y_ppi_p = eval_mrr500(z_y_zeroshot, mu_y_np, y_ppi_delta, seed=42)

    # Yeast Evaluation 3: Yeast GO-MF (Top 30 molecular functions from UniProt go_f!)
    go_counts: Dict[str, int] = {}
    y_go_list: List[List[str]] = []
    for raw in ydf["Gene Ontology (molecular function)"].fillna(""):
        terms = [t.strip().split("[")[-1].rstrip("]") for t in str(raw).split(";") if "[GO:" in t]
        terms = list(set(terms))
        y_go_list.append(terms)
        for t in terms:
            go_counts[t] = go_counts.get(t, 0) + 1
    top30_go = [k for k, _ in sorted(go_counts.items(), key=lambda x: -x[1])[:30]]
    g2c = {g: i for i, g in enumerate(top30_go)}
    Y_ygo = np.zeros((Ny, len(top30_go)), dtype=np.int32)
    for i, terms in enumerate(y_go_list):
        for t in terms:
            if t in g2c:
                Y_ygo[i, g2c[t]] = 1
    p_go_f = _gpu_logreg_probs(h_y_np[y_tr], Y_ygo[y_tr], h_y_np[y_te], l2=5.0)
    p_go_p = _gpu_logreg_probs(z_y_zeroshot[y_tr], Y_ygo[y_tr], z_y_zeroshot[y_te], l2=5.0)
    ap_go_f = float(np.mean([average_precision_score(Y_ygo[y_te, c], p_go_f[:, c]) for c in range(len(top30_go)) if Y_ygo[y_te, c].sum() >= 5]))
    ap_go_p = float(np.mean([average_precision_score(Y_ygo[y_te, c], p_go_p[:, c]) for c in range(len(top30_go)) if Y_ygo[y_te, c].sum() >= 5]))

    # Yeast Evaluation 4: Yeast GO-CC Subcellular Localization (Top 15 compartments from UniProt go_c!)
    cc_counts: Dict[str, int] = {}
    y_cc_list: List[List[str]] = []
    for raw in ydf["Gene Ontology (cellular component)"].fillna(""):
        terms = [t.strip().split("[")[-1].rstrip("]") for t in str(raw).split(";") if "[GO:" in t]
        terms = list(set(terms))
        y_cc_list.append(terms)
        for t in terms:
            cc_counts[t] = cc_counts.get(t, 0) + 1
    top15_cc = [k for k, _ in sorted(cc_counts.items(), key=lambda x: -x[1])[:15]]
    c2i = {g: i for i, g in enumerate(top15_cc)}
    Y_ycc = np.zeros((Ny, len(top15_cc)), dtype=np.int32)
    for i, terms in enumerate(y_cc_list):
        for t in terms:
            if t in c2i:
                Y_ycc[i, c2i[t]] = 1
    p_cc_f = _gpu_logreg_probs(h_y_np[y_tr], Y_ycc[y_tr], h_y_np[y_te], l2=5.0)
    p_cc_p = _gpu_logreg_probs(z_y_zeroshot[y_tr], Y_ycc[y_tr], z_y_zeroshot[y_te], l2=5.0)
    ap_cc_f = float(np.mean([average_precision_score(Y_ycc[y_te, c], p_cc_f[:, c]) for c in range(len(top15_cc)) if Y_ycc[y_te, c].sum() >= 5]))
    ap_cc_p = float(np.mean([average_precision_score(Y_ycc[y_te, c], p_cc_p[:, c]) for c in range(len(top15_cc)) if Y_ycc[y_te, c].sum() >= 5]))

    xsp_res = {
        "target_species": "Saccharomyces cerevisiae (UP000002311)",
        "n_proteins": Ny,
        "ppi_2022_edges": int(len(y_ppi22)),
        "ppi_2026_novel_delta_edges": int(len(y_ppi_delta)),
        "zero_retrain_gradient_steps": 0,
        "top32_cka": round(y_cka32, 6),
        "max_u32_leak": float(f"{y_max_leak:.3e}"),
        "intrinsic_gravy_spearman": {"frozen": round(rho_gr_f, 4), "human_protgraft_zeroshot": round(rho_gr_p, 4)},
        "temporal_2026_ppi": {"frozen": y_ppi_f, "human_protgraft_zeroshot": y_ppi_p},
        "go_mf_top30_auprc": {"frozen": round(ap_go_f, 4), "human_protgraft_zeroshot": round(ap_go_p, 4)},
        "go_cc_subcellular_top15_auprc": {"frozen": round(ap_cc_f, 4), "human_protgraft_zeroshot": round(ap_cc_p, 4)},
    }
    print(f"  [X-Species Human->Yeast ZERO-RETRAIN] Top-32 CKA={y_cka32:.4f} | GRAVY={rho_gr_f:.3f}->{rho_gr_p:.3f} | "
          f"Yeast '26 PPI MRR={y_ppi_f['mrr500']}->{y_ppi_p['mrr500']} (Hits@10 {y_ppi_f['hits10']}->{y_ppi_p['hits10']}) | "
          f"Yeast GO-MF={ap_go_f:.4f}->{ap_go_p:.4f} | Yeast GO-CC={ap_cc_f:.4f}->{ap_cc_p:.4f}", flush=True)

    out = {"cross_platform_hpa_to_opencell": xplat_res, "cross_species_human_to_yeast": xsp_res}
    out_path = RES / "cross_species_platform_v1.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[17_xsp] DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
