#!/usr/bin/env python3
"""
28_run_species_ladder.py — Module 1: 7-Species Evolutionary Zero-Retrain Transfer Ladder
  1. Homo sapiens        (Human,       0 Mya,  Mammalia)
  2. Mus musculus        (Mouse,      90 Mya,  Mammalia)
  3. Drosophila mel.     (Fly,       780 Mya,  Arthropoda)
  4. Caenorhabditis el.  (Worm,      780 Mya,  Nematoda)
  5. Saccharomyces cer.  (Yeast,    1100 Mya,  Fungi)
  6. Arabidopsis thal.   (Plant,    1500 Mya,  Viridiplantae)
  7. Escherichia coli    (E. coli,  4200 Mya,  Bacteria — Prokaryotic boundary control)

Applies the HUMAN-TRAINED 1.00M ProtGraft adapter with ZERO gradient steps (0-retrain)
to each target species, swapping ONLY the closed-form species orthogonal basis U32_sp
and the species physical PPI spectral channel (channel 0 only -> ZERO GO leakage).
Compares Frozen vs No_Orth (human adapter without U32_sp projection) vs ProtGraft!

Outputs:
  results/species_ladder_7sp_v1.json
  results/species_ladder_7sp_v1.npz  (2D coords + per-term/per-edge distributions for dense figs)
"""

from __future__ import annotations

import gc
import gzip
import importlib.util
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

import numpy as np
import pandas as pd
import torch
from scipy import sparse as sp
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RAW_BG = ROOT / "data/raw/biogrid"
EXP_SP = ROOT / "data/expansion/species"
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

SPECIES_META = [
    {"key": "human",       "name": "H. sapiens",      "short": "Human",   "kingdom": "Mammalia",     "mya": 0,    "bg_tax": {"9606"},            "str_tax": None},
    {"key": "mouse",       "name": "M. musculus",     "short": "Mouse",   "kingdom": "Mammalia",     "mya": 90,   "bg_tax": {"10090"},           "str_tax": "10090"},
    {"key": "fly",         "name": "D. melanogaster", "short": "Fly",     "kingdom": "Arthropoda",   "mya": 780,  "bg_tax": {"7227"},            "str_tax": "7227"},
    {"key": "worm",        "name": "C. elegans",      "short": "Worm",    "kingdom": "Nematoda",     "mya": 780,  "bg_tax": {"6239"},            "str_tax": "6239"},
    {"key": "yeast",       "name": "S. cerevisiae",   "short": "Yeast",   "kingdom": "Fungi",        "mya": 1100, "bg_tax": {"559292", "4932"},  "str_tax": None},
    {"key": "arabidopsis", "name": "A. thaliana",     "short": "Plant",   "kingdom": "Plantae",      "mya": 1500, "bg_tax": {"3702"},            "str_tax": "3702"},
    {"key": "ecoli",       "name": "E. coli K-12",    "short": "E. coli", "kingdom": "Bacteria",     "mya": 4200, "bg_tax": {"511145", "83333", "562"}, "str_tax": "511145"},
]


def _gpu_logreg_probs(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, l2: float = 5.0, steps: int = 160) -> np.ndarray:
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


def eval_mrr500(X: np.ndarray, mu: np.ndarray, edges: np.ndarray, seed: int = 42) -> Tuple[Dict[str, float], np.ndarray]:
    if len(edges) == 0:
        return {"mrr500": 0.0, "hits10": 0.0, "hits25": 0.0, "n_edges": 0}, np.zeros(0, dtype=np.float32)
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
    mrr_arr = np.asarray(mrrs, dtype=np.float32)
    return {
        "mrr500": round(float(mrr_arr.mean()), 4),
        "hits10": round(float(np.mean(h10)), 4),
        "hits25": round(float(np.mean(h25)), 4),
        "n_edges": int(len(edges)),
    }, mrr_arr


def build_ppmi_svd(N: int, edges: np.ndarray, d_ch: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(edges) == 0:
        return np.zeros((N, d_ch), dtype=np.float32), np.zeros(N, dtype=np.float32), np.zeros(N, dtype=np.float32)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N))
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    M = sp.diags(inv_sqrt) @ A @ sp.diags(inv_sqrt)
    k = min(d_ch, max(2, int((deg > 0).sum()) - 2))
    svd = TruncatedSVD(n_components=k, n_iter=7, random_state=42)
    U_s = svd.fit_transform(M)  # U * S
    S = np.maximum(svd.singular_values_, 1e-6)
    E_raw = (U_s / np.sqrt(S)[None, :]).astype(np.float32)  # U * sqrt(S), never hangs on degenerate graphs!
    E = np.zeros((N, d_ch), dtype=np.float32)
    E[:, :k] = E_raw
    mask = (deg > 0).astype(np.float32)
    return E, mask, deg


def load_biogrid_edges(zip_path: Path, taxids: Set[str], sym2i: Dict[str, int], acc2i: Dict[str, int]) -> Set[Tuple[int, int]]:
    edges: Set[Tuple[int, int]] = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_name = [n for n in zf.namelist() if n.endswith(".txt")][0]
        with zf.open(txt_name) as f:
            header = f.readline().decode("utf-8", errors="ignore").rstrip("\n").split("\t")
            col = {c: i for i, c in enumerate(header)}
            i_ta, i_tb = col["Organism ID Interactor A"], col["Organism ID Interactor B"]
            i_sa, i_sb = col["Official Symbol Interactor A"], col["Official Symbol Interactor B"]
            i_aa = col.get("Synonyms Interactor A", -1)
            i_ab = col.get("Synonyms Interactor B", -1)
            i_ua = col.get("SWISS-PROT Accessions Interactor A", -1)
            i_ub = col.get("SWISS-PROT Accessions Interactor B", -1)
            i_sy = col["Experimental System Type"]
            for raw in f:
                parts = raw.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                if len(parts) <= max(i_ta, i_tb, i_sy):
                    continue
                if parts[i_ta] not in taxids or parts[i_tb] not in taxids or parts[i_sy] != "physical":
                    continue
                def _find(i_u: int, i_s: int, i_a: int):
                    if i_u >= 0 and parts[i_u] != "-":
                        for a in parts[i_u].split("|"):
                            if a in acc2i:
                                return acc2i[a]
                    s0 = parts[i_s].strip().upper()
                    if s0 in sym2i:
                        return sym2i[s0]
                    if i_a >= 0 and parts[i_a] != "-":
                        for syn in parts[i_a].split("|"):
                            su = syn.strip().upper()
                            if su in sym2i:
                                return sym2i[su]
                    return None
                u = _find(i_ua, i_sa, i_aa)
                v = _find(i_ub, i_sb, i_ab)
                if u is not None and v is not None and u != v:
                    edges.add((min(u, v), max(u, v)))
    return edges


def load_string_physical_edges(sp_key: str, sym2i: Dict[str, int], acc2i: Dict[str, int], min_score: int = 700) -> Set[Tuple[int, int]]:
    info_p = EXP_SP / f"{sp_key}_string_info.txt.gz"
    link_p = EXP_SP / f"{sp_key}_string_phys.txt.gz"
    if not (info_p.exists() and link_p.exists()):
        return set()
    str2idx: Dict[str, int] = {}
    with gzip.open(info_p, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            sid, pref = parts[0], parts[1].strip().upper()
            if pref in sym2i:
                str2idx[sid] = sym2i[pref]
            elif pref in acc2i:
                str2idx[sid] = acc2i[pref]
    edges: Set[Tuple[int, int]] = set()
    with gzip.open(link_p, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            sc = int(parts[2])
            if sc < min_score:
                continue
            u = str2idx.get(parts[0])
            v = str2idx.get(parts[1])
            if u is not None and v is not None and u != v:
                edges.add((min(u, v), max(u, v)))
    return edges


@torch.no_grad()
def load_or_extract_esm2_150m(sp_key: str, accs: List[str], seqs: List[str], device: torch.device, model_cache: dict) -> torch.Tensor:
    if sp_key == "human":
        return torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float()
    if sp_key == "yeast":
        yp = BIO / "yeast_esm2_150m_L1024.pt"
        if yp.exists():
            d = torch.load(yp, map_location="cpu", weights_only=False)
            if len(d["embeddings"]) == len(seqs):
                return d["embeddings"].float()
    cache_p = EXP_SP / f"{sp_key}_esm2_150m_L1024.pt"
    if cache_p.exists():
        d = torch.load(cache_p, map_location="cpu", weights_only=False)
        if len(d["embeddings"]) == len(seqs):
            print(f"  [CACHED] {cache_p.name} {tuple(d['embeddings'].shape)}", flush=True)
            return d["embeddings"].float()

    if "model" not in model_cache:
        from transformers import AutoModel, AutoTokenizer
        mid = "facebook/esm2_t30_150M_UR50D"
        print(f"  Loading {mid} on {device} for species extraction...", flush=True)
        model_cache["tok"] = AutoTokenizer.from_pretrained(mid)
        model_cache["model"] = AutoModel.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device).eval()

    tok, mdl = model_cache["tok"], model_cache["model"]
    N = len(seqs)
    trunc = [s[:1022] for s in seqs]
    order = np.argsort([len(s) for s in trunc])
    embs = torch.zeros((N, 640), dtype=torch.float16)
    t0 = time.time()
    i = 0
    while i < N:
        max_l = len(trunc[order[i]])
        bs = 128 if max_l <= 256 else (64 if max_l <= 512 else 24)
        b_idx = order[i : i + bs]
        b_txt = [trunc[idx] for idx in b_idx]
        enc = tok(b_txt, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mdl(**enc).last_hidden_state
        for bi, orig_idx in enumerate(b_idx):
            L = len(trunc[orig_idx])
            embs[orig_idx] = out[bi, 1 : 1 + L].float().mean(dim=0).half().cpu()
        i += len(b_idx)
    torch.save({"embeddings": embs, "accs": accs}, cache_p)
    print(f"  Extracted {sp_key} ESM-2 150M {tuple(embs.shape)} in {time.time()-t0:.1f}s", flush=True)
    return embs.float()


def load_species_dataframe(sp_key: str) -> pd.DataFrame:
    if sp_key == "yeast":
        df = pd.read_csv(BIO / "yeast_swissprot.tsv", sep="\t")
        df = df[df["Sequence"].notna() & (df["Sequence"].str.len() >= 20)].reset_index(drop=True)
        return df
    rev_p = EXP_SP / f"{sp_key}_uniprot.tsv.gz"
    df = pd.read_csv(rev_p, sep="\t", compression="gzip")
    df = df[df["Sequence"].notna() & (df["Sequence"].str.len() >= 20)].copy()
    # For fly & worm where reviewed Swiss-Prot has ~4k proteins, merge reference proteome entries
    # that have unique primary gene names not already in Swiss-Prot (prioritizing GO-annotated entries)
    ref_p = EXP_SP / f"{sp_key}_refproteome.tsv.gz"
    if sp_key in ("fly", "worm") and ref_p.exists():
        rdf = pd.read_csv(ref_p, sep="\t", compression="gzip")
        rdf = rdf[rdf["Sequence"].notna() & (rdf["Sequence"].str.len() >= 20)].copy()
        seen_acc = set(df["Entry"].astype(str))
        seen_gene = {str(g).strip().upper() for g in df["Gene Names (primary)"].dropna() if str(g).strip()}
        rdf["g_up"] = rdf["Gene Names (primary)"].fillna("").astype(str).str.strip().str.upper()
        # Keep non-overlapping primary gene symbols (preferring entries with GO or longer canonical seq)
        rdf["has_go"] = rdf["Gene Ontology (molecular function)"].notna().astype(int) + rdf["Gene Ontology (cellular component)"].notna().astype(int)
        rdf = rdf[(~rdf["Entry"].astype(str).isin(seen_acc)) & (rdf["g_up"] != "") & (~rdf["g_up"].isin(seen_gene))]
        rdf = rdf.sort_values(["has_go", "Length"], ascending=[False, False]).drop_duplicates(subset=["g_up"], keep="first")
        # Cap added unreviewed entries cleanly to 8,000 most-annotated unique genes
        rdf = rdf.head(8000).drop(columns=["g_up", "has_go"])
        df = pd.concat([df, rdf], ignore_index=True)
    return df.reset_index(drop=True)


def parse_go_matrix(series: pd.Series, top_k: int) -> Tuple[np.ndarray, List[str]]:
    counts: Dict[str, int] = {}
    parsed: List[List[str]] = []
    for raw in series.fillna(""):
        terms = list({t.strip().split("[")[-1].rstrip("]") for t in str(raw).split(";") if "[GO:" in t})
        parsed.append(terms)
        for t in terms:
            counts[t] = counts.get(t, 0) + 1
    top_terms = [k for k, _ in sorted(counts.items(), key=lambda x: -x[1])[:top_k]]
    t2c = {t: i for i, t in enumerate(top_terms)}
    Y = np.zeros((len(parsed), len(top_terms)), dtype=np.int32)
    for i, terms in enumerate(parsed):
        for t in terms:
            if t in t2c:
                Y[i, t2c[t]] = 1
    return Y, top_terms


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[28_species_ladder] Running 7-Species Evolutionary Zero-Retrain Ladder on {device}", flush=True)

    # 1. Train HUMAN ProtGraft adapter (seed 42) + get Human U32_human and reference PPI spectral scale
    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    h_accs = meta["uniprot_acc"].tolist()
    h_acc2i = {a: i for i, a in enumerate(h_accs)}
    pdf = pd.read_parquet(PROC / "proteins.parquet")
    h_seqs = pdf["sequence"].tolist()
    Nh = len(h_accs)
    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    h_tr = (cdf["split_cluster30"].to_numpy() == "train")
    h_te = (cdf["split_cluster30"].to_numpy() == "test")
    tr_idx_t = torch.from_numpy(np.where(h_tr)[0]).long().to(device)
    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    h_ppi22 = np.stack([ppi22_df["src"].map(h_acc2i).to_numpy(), ppi22_df["dst"].map(h_acc2i).to_numpy()], axis=1)
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    d_ch = int(sb["rel_embs"].shape[-1])
    h_t = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)

    human_adapter, human_aux = mvp04.train_stage1_adapter(
        "M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, h_ppi22, seed=42, lam_orth=0.5
    )
    human_noorth_adapter, _ = mvp04.train_stage1_adapter(
        "M5_NoOrth", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, h_ppi22, seed=42, lam_orth=0.0
    )
    human_scale = float(np.median(np.linalg.norm(sb["rel_embs"][:, 0, :].cpu().numpy()[sb["rel_mask"][:, 0].cpu().numpy() > 0], axis=1)))
    mu_h = h_t[h_tr].mean(dim=0, keepdim=True)
    _, _, Vt_h = torch.linalg.svd(h_t[h_tr] - mu_h, full_matrices=False)
    U32_human = Vt_h[:32].T.cpu().numpy()  # (640, 32)

    results: Dict[str, dict] = {}
    npz_payload: Dict[str, np.ndarray] = {}
    model_cache: dict = {}

    for sp_info in SPECIES_META:
        sp_key = sp_info["key"]
        print(f"\n=== [{sp_info['short']} ({sp_info['name']}, {sp_info['mya']} Mya)] ===", flush=True)

        if sp_key == "human":
            # Evaluate Human on the exact same PPI-only channel 0 protocol for apple-to-apple ladder comparison!
            N = Nh
            seqs = h_seqs
            h_sp = h_t.cpu()
            sp_tr, sp_te = h_tr, h_te
            ppid_df = pd.read_parquet(PROC / "labels_ppi_temporal_delta.parquet")
            both_df = ppid_df[ppid_df["regime"] == "both_seen"]
            ppi_train = h_ppi22
            ppi_eval_bg = np.stack([both_df["src"].map(h_acc2i).to_numpy(), both_df["dst"].map(h_acc2i).to_numpy()], axis=1)
            ppi_eval_str = np.zeros((0, 2), dtype=np.int64)
            # Human GO-MF & GO-CC
            go_df = pd.read_parquet(PROC / "labels_go_experimental.parquet")
            gomf = go_df[go_df["aspect"] == "F"]
            top_mf = gomf["go_id"].value_counts().head(30).index.tolist()
            mf2c = {g: i for i, g in enumerate(top_mf)}
            Y_mf = np.zeros((N, len(top_mf)), dtype=np.int32)
            sg = gomf[gomf["go_id"].isin(mf2c)]
            Y_mf[sg["uniprot_acc"].map(h_acc2i).to_numpy(), sg["go_id"].map(mf2c).to_numpy()] = 1
            gocc = go_df[go_df["aspect"] == "C"]
            top_cc = gocc["go_id"].value_counts().head(15).index.tolist()
            cc2c = {g: i for i, g in enumerate(top_cc)}
            Y_cc = np.zeros((N, len(top_cc)), dtype=np.int32)
            sc_df = gocc[gocc["go_id"].isin(cc2c)]
            Y_cc[sc_df["uniprot_acc"].map(h_acc2i).to_numpy(), sc_df["go_id"].map(cc2c).to_numpy()] = 1
            n_bg22, n_bg26_delta, n_str_total = int(len(ppi_train)), int(len(ppi_eval_bg)), 0
            ppi_source = "BioGRID_2022_to_2026"
        else:
            df = load_species_dataframe(sp_key)
            accs = df["Entry"].astype(str).tolist()
            seqs = df["Sequence"].astype(str).tolist()
            N = len(accs)
            acc2i = {a: i for i, a in enumerate(accs)}
            sym2i: Dict[str, int] = {}
            for i, (gp, gs) in enumerate(zip(df["Gene Names (primary)"].fillna(""), df.get("Gene Names (synonym)", pd.Series([""]*N)).fillna(""))):
                for tok in str(gp).upper().split():
                    if tok and tok not in sym2i:
                        sym2i[tok] = i
                for tok in str(gs).upper().split():
                    if tok and tok not in sym2i:
                        sym2i[tok] = i
            h_sp = load_or_extract_esm2_150m(sp_key, accs, seqs, device, model_cache)
            rng = np.random.default_rng(42)
            perm = rng.permutation(N)
            sp_tr = np.zeros(N, dtype=bool)
            sp_tr[perm[: int(0.75 * N)]] = True
            sp_te = ~sp_tr

            # BioGRID 2022 & 2026 physical PPIs
            bg22 = load_biogrid_edges(RAW_BG / "BIOGRID-MV-Physical-4.4.216.tab3.zip", sp_info["bg_tax"], sym2i, acc2i)
            bg26 = load_biogrid_edges(RAW_BG / "BIOGRID-MV-Physical-5.0.264.tab3.zip", sp_info["bg_tax"], sym2i, acc2i)
            bg_delta = bg26 - bg22
            n_bg22, n_bg26_delta = len(bg22), len(bg_delta)

            # STRING v12.0 physical edges (score >= 700)
            str_all = load_string_physical_edges(sp_key, sym2i, acc2i, min_score=700)
            n_str_total = len(str_all)
            if n_str_total >= 400:
                str_arr = np.asarray(sorted(str_all), dtype=np.int64)
                sperm = rng.permutation(len(str_arr))
                cut = int(0.80 * len(str_arr))
                str_tr = str_arr[sperm[:cut]]
                ppi_eval_str = str_arr[sperm[cut:]]
            else:
                str_tr = np.zeros((0, 2), dtype=np.int64)
                ppi_eval_str = np.zeros((0, 2), dtype=np.int64)

            # Use BioGRID 2022 as primary spectral channel whenever BioGRID has >= 500 edges;
            # for E. coli (prokaryotic control where BioGRID MV-Physical has <250 edges), use STRING physical 80% train!
            if n_bg22 >= 500:
                ppi_train = np.asarray(sorted(bg22), dtype=np.int64)
                ppi_eval_bg = np.asarray(sorted(bg_delta), dtype=np.int64)
                ppi_source = "BioGRID_2022_to_2026"
            else:
                ppi_train = str_tr
                ppi_eval_bg = np.asarray(sorted(bg_delta), dtype=np.int64)
                ppi_source = "STRING_v12_Physical_80_20"

            Y_mf, top_mf = parse_go_matrix(df["Gene Ontology (molecular function)"], top_k=30)
            Y_cc, top_cc = parse_go_matrix(df["Gene Ontology (cellular component)"], top_k=15)

        print(f"  N={N:,} | BioGRID22={n_bg22:,}, BG26_delta={n_bg26_delta:,}, STRING700={n_str_total:,} | source={ppi_source}", flush=True)

        # Build ONLY PPI channel 0 (ZERO GO/pathway/disease channels!)
        E0, m0, deg0 = build_ppmi_svd(N, ppi_train, d_ch=d_ch)
        med_norm = float(np.median(np.linalg.norm(E0[m0 > 0], axis=1))) if (m0 > 0).any() else 1.0
        E0 = (E0 * (human_scale / max(med_norm, 1e-6))).astype(np.float32)

        rel_e = torch.zeros((N, 4, d_ch), dtype=torch.float32, device=device)
        rel_m = torch.zeros((N, 4), dtype=torch.float32, device=device)
        deg = torch.zeros((N, 4), dtype=torch.float32, device=device)
        rel_e[:, 0, :] = torch.from_numpy(E0).to(device)
        rel_m[:, 0] = torch.from_numpy(m0).to(device)
        deg[:, 0] = torch.from_numpy(deg0).to(device)

        h_dev = h_sp.to(device)
        mu_sp = h_dev[sp_tr].mean(dim=0, keepdim=True)
        _, _, Vt_sp = torch.linalg.svd(h_dev[sp_tr] - mu_sp, full_matrices=False)
        U32_sp = Vt_sp[:32].T  # (640, 32)
        U32_sp_np = U32_sp.cpu().numpy()
        mu_sp_np = mu_sp.cpu().numpy()

        # Subspace principal-angle similarity between Human U32 and Species U32
        s_ang = np.linalg.svd(U32_human.T @ U32_sp_np, compute_uv=False)
        u32_cos_mean = float(np.mean(np.clip(s_ang, 0.0, 1.0)))

        obs = rel_m > 0
        in_g = (obs.sum(dim=1, keepdim=True) > 0).float()
        cf = mvp04.compute_conf(obs.float(), deg * obs.float(), in_g, torch.ones((N, 1), device=device))

        with torch.no_grad():
            out = human_adapter(h_dev, rel_e, rel_m, cf)
            z_raw = out.get("e_out", out.get("z_out", out.get("z", out.get("h_out"))))
            if z_raw is None:
                z_raw = next(v for v in out.values() if isinstance(v, torch.Tensor) and v.shape == h_dev.shape)
            gate_arr = out["gate"].mean(dim=-1).cpu().numpy() if "gate" in out else np.zeros(N, dtype=np.float32)
            delta_raw = z_raw - h_dev
            delta_orth = delta_raw - (delta_raw @ U32_sp) @ U32_sp.T
            z_pg = (h_dev + delta_orth).cpu().numpy()

            out_no = human_noorth_adapter(h_dev, rel_e, rel_m, cf)
            z_no_t = out_no.get("e_out", out_no.get("z_out", out_no.get("z", out_no.get("h_out"))))
            if z_no_t is None:
                z_no_t = next(v for v in out_no.values() if isinstance(v, torch.Tensor) and v.shape == h_dev.shape)
            z_no_orth = z_no_t.cpu().numpy()

        h_np = h_sp.numpy()
        cka32_pg = linear_cka((h_np - mu_sp_np) @ U32_sp_np, (z_pg - mu_sp_np) @ U32_sp_np)
        cka32_no = linear_cka((h_np - mu_sp_np) @ U32_sp_np, (z_no_orth - mu_sp_np) @ U32_sp_np)
        max_leak_pg = float(np.max(np.abs((z_pg - h_np) @ U32_sp_np)))
        pc32_leak_no = float(100.0 * np.sum(((z_no_orth - h_np) @ U32_sp_np) ** 2) / max(np.sum((z_no_orth - h_np) ** 2), 1e-12))

        # Evaluation 1: Intrinsic GRAVY — Legacy Zero-Retrain Probe R² AND Retrained Spearman ρ
        gravy = np.array([float(np.mean([KD.get(ch, 0.0) for ch in s])) for s in seqs], dtype=np.float32)
        sc_g = StandardScaler().fit(h_np[sp_tr])
        leg_ridge = Ridge(alpha=100.0).fit(sc_g.transform(h_np[sp_tr]), gravy[sp_tr])
        leg_r2_f = float(r2_score(gravy[sp_te], leg_ridge.predict(sc_g.transform(h_np[sp_te]))))
        leg_r2_no = float(r2_score(gravy[sp_te], leg_ridge.predict(sc_g.transform(z_no_orth[sp_te]))))
        leg_r2_pg = float(r2_score(gravy[sp_te], leg_ridge.predict(sc_g.transform(z_pg[sp_te]))))
        rho_gr = {}
        for nm, X in [("frozen", h_np), ("no_orth", z_no_orth), ("protgraft", z_pg)]:
            sc_r = StandardScaler()
            rg = Ridge(alpha=100.0).fit(sc_r.fit_transform(X[sp_tr]), gravy[sp_tr])
            rho_gr[nm] = round(float(spearmanr(gravy[sp_te], rg.predict(sc_r.transform(X[sp_te]))).statistic), 4)

        # Evaluation 2: Primary PPI (BioGRID 2022->2026 temporal, plus STRING physical 80/20 when available!)
        ppi_bg_res, ppi_bg_arrs = {}, {}
        for nm, X in [("frozen", h_np), ("no_orth", z_no_orth), ("protgraft", z_pg)]:
            if len(ppi_eval_bg) >= 20:
                d_m, arr_m = eval_mrr500(X, mu_sp_np, ppi_eval_bg, seed=42)
                ppi_bg_res[nm] = d_m
                ppi_bg_arrs[nm] = arr_m
        ppi_str_res, ppi_str_arrs = {}, {}
        if len(ppi_eval_str) >= 50:
            # For STRING eval on eukaryotes where BioGRID was channel 0, evaluate STRING edges NOT in ppi_train!
            tr_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in ppi_train}
            str_clean = np.asarray([e for e in ppi_eval_str if (min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) not in tr_set], dtype=np.int64)
            if len(str_clean) >= 50:
                for nm, X in [("frozen", h_np), ("no_orth", z_no_orth), ("protgraft", z_pg)]:
                    d_m, arr_m = eval_mrr500(X, mu_sp_np, str_clean, seed=42)
                    ppi_str_res[nm] = d_m
                    ppi_str_arrs[nm] = arr_m

        # Evaluation 3: GO-CC (Top-15) & GO-MF (Top-30)
        gocc_res, gocc_per = {}, {}
        gomf_res, gomf_per = {}, {}
        for nm, X in [("frozen", h_np), ("no_orth", z_no_orth), ("protgraft", z_pg)]:
            p_cc = _gpu_logreg_probs(X[sp_tr], Y_cc[sp_tr], X[sp_te], l2=5.0)
            aps_cc = [float(average_precision_score(Y_cc[sp_te, c], p_cc[:, c])) for c in range(Y_cc.shape[1]) if Y_cc[sp_te, c].sum() >= 5]
            gocc_res[nm] = round(float(np.mean(aps_cc)), 4) if aps_cc else 0.0
            gocc_per[nm] = np.asarray(aps_cc, dtype=np.float32)

            p_mf = _gpu_logreg_probs(X[sp_tr], Y_mf[sp_tr], X[sp_te], l2=5.0)
            aps_mf = [float(average_precision_score(Y_mf[sp_te, c], p_mf[:, c])) for c in range(Y_mf.shape[1]) if Y_mf[sp_te, c].sum() >= 5]
            gomf_res[nm] = round(float(np.mean(aps_mf)), 4) if aps_mf else 0.0
            gomf_per[nm] = np.asarray(aps_mf, dtype=np.float32)

        # Paired Wilcoxon p-values on primary PPI & GO-CC
        prim_arrs = ppi_bg_arrs if (ppi_source == "BioGRID_2022_to_2026" and "frozen" in ppi_bg_arrs) else ppi_str_arrs
        ppi_wilc_p = 1.0
        if "frozen" in prim_arrs and len(prim_arrs["frozen"]) >= 10:
            diff = prim_arrs["protgraft"] - prim_arrs["frozen"]
            if np.any(diff != 0):
                ppi_wilc_p = float(wilcoxon(diff, alternative="greater").pvalue)

        # 2D PCA embeddings of Frozen vs ProtGraft (subsample 2,500 points for compact dense plotting)
        sub_rng = np.random.default_rng(100)
        sub_idx = sub_rng.choice(N, min(2500, N), replace=False)
        pca_f = PCA(n_components=2, random_state=42).fit_transform(h_np[sub_idx])
        pca_p = PCA(n_components=2, random_state=42).fit_transform(z_pg[sub_idx])
        # Assign dominant GO-CC label for scatter coloring (-1 = none)
        dom_cc = np.where(Y_cc[sub_idx].sum(axis=1) > 0, np.argmax(Y_cc[sub_idx], axis=1), -1).astype(np.int16)
        npz_payload[f"{sp_key}_pca_frozen"] = pca_f.astype(np.float32)
        npz_payload[f"{sp_key}_pca_pg"] = pca_p.astype(np.float32)
        npz_payload[f"{sp_key}_dom_cc"] = dom_cc
        npz_payload[f"{sp_key}_deg"] = deg0[sub_idx].astype(np.float32)
        npz_payload[f"{sp_key}_gate"] = gate_arr[sub_idx].astype(np.float32)
        npz_payload[f"{sp_key}_gocc_f"] = gocc_per["frozen"]
        npz_payload[f"{sp_key}_gocc_pg"] = gocc_per["protgraft"]
        npz_payload[f"{sp_key}_gomf_f"] = gomf_per["frozen"]
        npz_payload[f"{sp_key}_gomf_pg"] = gomf_per["protgraft"]
        if "frozen" in prim_arrs:
            npz_payload[f"{sp_key}_ppi_mrr_f"] = prim_arrs["frozen"]
            npz_payload[f"{sp_key}_ppi_mrr_pg"] = prim_arrs["protgraft"]

        results[sp_key] = {
            "name": sp_info["name"],
            "short": sp_info["short"],
            "kingdom": sp_info["kingdom"],
            "divergence_mya": sp_info["mya"],
            "n_proteins": N,
            "n_ppi_obs_nodes": int((m0 > 0).sum()),
            "ppi_obs_pct": round(100.0 * float((m0 > 0).mean()), 1),
            "ppi_source": ppi_source,
            "n_bg22_edges": n_bg22,
            "n_bg26_delta_edges": n_bg26_delta,
            "n_string700_edges": n_str_total,
            "u32_human_similarity": round(u32_cos_mean, 4),
            "cka_top32": {"protgraft": round(cka32_pg, 6), "no_orth": round(cka32_no, 4)},
            "max_u32_leak_pg": float(f"{max_leak_pg:.2e}"),
            "pc32_leak_pct_no_orth": round(pc32_leak_no, 1),
            "legacy_gravy_r2": {"frozen": round(leg_r2_f, 4), "no_orth": round(leg_r2_no, 4), "protgraft": round(leg_r2_pg, 4)},
            "retrained_gravy_spearman": rho_gr,
            "biogrid_2026_ppi": ppi_bg_res,
            "string_physical_ppi": ppi_str_res,
            "primary_ppi_wilcoxon_p": float(f"{ppi_wilc_p:.3e}"),
            "go_cc_auprc": gocc_res,
            "go_mf_auprc": gomf_res,
            "mean_gate_obs": round(float(gate_arr[m0 > 0].mean()), 4) if (m0 > 0).any() else 0.0,
            "mean_gate_unobs": round(float(gate_arr[m0 == 0].mean()), 4) if (m0 == 0).any() else 0.0,
        }
        prim_d = ppi_bg_res if ppi_source == "BioGRID_2022_to_2026" else ppi_str_res
        pf = prim_d.get("frozen", {}).get("mrr500", 0.0)
        pp = prim_d.get("protgraft", {}).get("mrr500", 0.0)
        print(
            f"  [SUMMARY {sp_info['short']:7s}] U32sim={u32_cos_mean:.3f} | CKA32 PG={cka32_pg:.4f} vs NoOrth={cka32_no:.3f} | "
            f"LegacyGRAVY R2 F={leg_r2_f:.3f} NoOrth={leg_r2_no:.3f} PG={leg_r2_pg:.3f} | "
            f"PPI MRR {pf:.3f}->{pp:.3f} (p={ppi_wilc_p:.2e}) | GO-CC {gocc_res['frozen']:.3f}->{gocc_res['protgraft']:.3f} | "
            f"GO-MF {gomf_res['frozen']:.3f}->{gomf_res['protgraft']:.3f}",
            flush=True,
        )

    out_json = RES / "species_ladder_7sp_v1.json"
    out_npz = RES / "species_ladder_7sp_v1.npz"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(out_npz, **npz_payload)
    print(f"\n[28_species_ladder] DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
