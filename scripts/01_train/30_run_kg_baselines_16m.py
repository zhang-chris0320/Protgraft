#!/usr/bin/env python3
"""
30_run_kg_baselines_16m.py — Module 5: Head-to-Head Competing KG-pLM & Fusion Baselines
on ESM-2 150M (3 seeds, strict <30% homology split + 2022->2026 temporal PPI + Cold 0-ch
+ Zero-Retrain Legacy Biophysical Probe Compatibility + Geometry Audit).

Adds 5 strong competing baselines to expand Table 2 from 11 -> 16 methods:
  1. Node2Vec_Fusion   : Biased random-walk Skip-Gram node embeddings on 2022 Bio-KG -> MLP fusion
  2. TransE_Fusion     : Translational KGE (||h + r - t||_2) across all 4 Bio-KG channels -> MLP fusion
  3. RotatE_Fusion     : Complex rotational KGE (||h o r - t||_2) across all 4 Bio-KG channels -> MLP fusion
  4. FiLM_Modulation   : Feature-wise Linear Modulation z = (1 + gamma(e)) * h + beta(e) (no orth proj)
  5. Gated_MLP_Fusion  : Pure gated residual h + gate(h, e) * MLP(e) without orthogonal projection
Plus apple-to-apple ProtGraft (Top-32) reference in the exact same run!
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
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
if str(ROOT / "src") not in sys.path: sys.path.insert(0, str(ROOT / "src"))
from protgraft.paths import resolve_kg_snapshots_dir as _resolve_kg_snaps
SNAPS = _resolve_kg_snaps(ROOT)
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

_spec4 = importlib.util.spec_from_file_location("mvp04", str(ROOT / "scripts/01_train/04_run_mvp.py"))
assert _spec4 is not None and _spec4.loader is not None
mvp04 = importlib.util.module_from_spec(_spec4)
_spec4.loader.exec_module(mvp04)

from protgraft.model import RelationDisentangledEncoder

SEEDS = [42, 3407, 2026]
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def load_fasta(path: Path) -> Dict[str, str]:
    seqs, cur, buf = {}, None, []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s: continue
            if s.startswith(">"):
                if cur is not None: seqs[cur] = "".join(buf)
                cur = s[1:].split("|")[1] if "|" in s else s[1:].split()[0]
                buf = []
            else:
                buf.append(s)
    if cur is not None: seqs[cur] = "".join(buf)
    return seqs


def train_node2vec_gpu(N: int, ppi_edges: np.ndarray, dim: int = 64, seed: int = 42, device: torch.device = torch.device("cuda")) -> torch.Tensor:
    """Fast GPU Skip-Gram Node2Vec via 2-hop biased random walks on 2022 BioGRID PPI graph."""
    rng = np.random.default_rng(seed)
    adj: List[List[int]] = [[] for _ in range(N)]
    for u, v in ppi_edges:
        u, v = int(u), int(v)
        adj[u].append(v); adj[v].append(u)
    # Generate 10 walks of length 12 per connected node -> Skip-Gram context pairs (window=3)
    src_l, dst_l = [], []
    for u in range(N):
        if not adj[u]:
            continue
        for _ in range(8):
            walk = [u]
            cur = u
            for _step in range(10):
                nbrs = adj[cur]
                if not nbrs:
                    break
                cur = nbrs[int(rng.integers(0, len(nbrs)))]
                walk.append(cur)
            for i in range(len(walk)):
                for j in range(max(0, i - 2), min(len(walk), i + 3)):
                    if i != j:
                        src_l.append(walk[i]); dst_l.append(walk[j])
    src_t = torch.tensor(src_l, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst_l, dtype=torch.long, device=device)
    mvp04.set_seed(seed)
    emb_u = nn.Embedding(N, dim).to(device)
    emb_v = nn.Embedding(N, dim).to(device)
    nn.init.normal_(emb_u.weight, std=0.1); nn.init.normal_(emb_v.weight, std=0.1)
    opt = torch.optim.Adam(list(emb_u.parameters()) + list(emb_v.parameters()), lr=1e-2)
    bs = 16384
    for _ep in range(8):
        perm = torch.randperm(len(src_t), device=device)
        for s0 in range(0, len(src_t), bs):
            idx = perm[s0 : s0 + bs]
            u_b, v_b = src_t[idx], dst_t[idx]
            neg = torch.randint(0, N, (len(u_b), 4), device=device)
            eu, ev = emb_u(u_b), emb_v(v_b)
            en = emb_v(neg)
            pos_l = F.logsigmoid((eu * ev).sum(-1)).mean()
            neg_l = F.logsigmoid(-(eu.unsqueeze(1) * en).sum(-1)).mean()
            loss = -(pos_l + neg_l)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    out = F.normalize(emb_u.weight.detach(), dim=-1)
    deg = torch.tensor([len(a) for a in adj], device=device)
    out[deg == 0] = 0.0
    return out


def build_kg_triples(N: int, acc_to_idx: Dict[str, int]) -> Tuple[np.ndarray, int]:
    """Build heterogeneous KG triples (head_prot, rel_id, tail_entity) across 4 Bio-KG channels."""
    triples = []
    # Rel 0: PPI 2022 (protein -> protein, entity IDs 0..N-1)
    ppi = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    for s, d in zip(ppi["src"], ppi["dst"]):
        u, v = acc_to_idx.get(s), acc_to_idx.get(d)
        if u is not None and v is not None:
            triples.append((u, 0, v)); triples.append((v, 0, u))
    offset = N
    # Rel 1: Reactome pathways
    pw = pd.read_parquet(PROC / "channel_reactome.parquet")
    p_ids = {p: offset + i for i, p in enumerate(pw["pathway_id"].unique())}
    offset += len(p_ids)
    for a, pid in zip(pw["uniprot_acc"], pw["pathway_id"]):
        u = acc_to_idx.get(a)
        if u is not None:
            triples.append((u, 1, p_ids[pid]))
    # Rel 2: dbPTM modification types
    ptm = pd.read_parquet(PROC / "channel_ptm.parquet")
    ptm_toks = (ptm["ptm_type"].astype(str) + "_" + ptm["residue"].astype(str))
    t_ids = {t: offset + i for i, t in enumerate(ptm_toks.unique())}
    offset += len(t_ids)
    for a, tk in zip(ptm["uniprot_acc"], ptm_toks):
        u = acc_to_idx.get(a)
        if u is not None:
            triples.append((u, 2, t_ids[tk]))
    # Rel 3: Open Targets 22.11 diseases (score >= 0.3 for tractable high-confidence KG)
    ot = pd.read_parquet(PROC / "channel_disease_ot_22.11.parquet")
    ot = ot[ot["max_score"] >= 0.3]
    d_ids = {d: offset + i for i, d in enumerate(ot["diseaseId"].unique())}
    offset += len(d_ids)
    for a, did in zip(ot["uniprot_acc"], ot["diseaseId"]):
        u = acc_to_idx.get(a)
        if u is not None:
            triples.append((u, 3, d_ids[did]))
    arr = np.asarray(triples, dtype=np.int64)
    print(f"  Heterogeneous Bio-KG triples built: {len(arr):,} triples, {offset:,} total entities (4 relation types)", flush=True)
    return arr, offset


def train_kge_gpu(mode: str, N: int, n_ent: int, triples: np.ndarray, dim: int = 64, seed: int = 42, device: torch.device = torch.device("cuda")) -> torch.Tensor:
    """Train TransE or RotatE on GPU across all 4 heterogeneous Bio-KG relations."""
    mvp04.set_seed(seed)
    h_t = torch.from_numpy(triples[:, 0]).long().to(device)
    r_t = torch.from_numpy(triples[:, 1]).long().to(device)
    t_t = torch.from_numpy(triples[:, 2]).long().to(device)
    if mode == "TransE":
        ent = nn.Embedding(n_ent, dim).to(device)
        rel = nn.Embedding(4, dim).to(device)
        nn.init.uniform_(ent.weight, -0.1, 0.1); nn.init.uniform_(rel.weight, -0.1, 0.1)
        opt = torch.optim.Adam(list(ent.parameters()) + list(rel.parameters()), lr=5e-3)
        bs = 16384
        for _ep in range(15):
            perm = torch.randperm(len(h_t), device=device)
            for s0 in range(0, len(h_t), bs):
                idx = perm[s0 : s0 + bs]
                hb, rb, tb = h_t[idx], r_t[idx], t_t[idx]
                neg = torch.randint(0, n_ent, (len(hb),), device=device)
                eh, er, et, en = ent(hb), rel(rb), ent(tb), ent(neg)
                d_pos = (eh + er - et).norm(p=2, dim=-1)
                d_neg = (eh + er - en).norm(p=2, dim=-1)
                loss = F.relu(1.0 + d_pos - d_neg).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        out = F.normalize(ent.weight[:N].detach(), dim=-1)
    else:  # RotatE (complex plane: dim//2 real + dim//2 imag)
        half = dim // 2
        ent_re = nn.Embedding(n_ent, half).to(device)
        ent_im = nn.Embedding(n_ent, half).to(device)
        rel_ph = nn.Embedding(4, half).to(device)
        nn.init.uniform_(ent_re.weight, -0.1, 0.1); nn.init.uniform_(ent_im.weight, -0.1, 0.1)
        nn.init.uniform_(rel_ph.weight, -np.pi, np.pi)
        opt = torch.optim.Adam(list(ent_re.parameters()) + list(ent_im.parameters()) + list(rel_ph.parameters()), lr=5e-3)
        bs = 16384
        for _ep in range(15):
            perm = torch.randperm(len(h_t), device=device)
            for s0 in range(0, len(h_t), bs):
                idx = perm[s0 : s0 + bs]
                hb, rb, tb = h_t[idx], r_t[idx], t_t[idx]
                neg = torch.randint(0, n_ent, (len(hb),), device=device)
                ph = rel_ph(rb)
                cr, sr = torch.cos(ph), torch.sin(ph)
                hr, hi = ent_re(hb), ent_im(hb)
                rot_r = hr * cr - hi * sr
                rot_i = hr * sr + hi * cr
                d_pos = torch.sqrt((rot_r - ent_re(tb)).pow(2) + (rot_i - ent_im(tb)).pow(2) + 1e-8).sum(-1)
                d_neg = torch.sqrt((rot_r - ent_re(neg)).pow(2) + (rot_i - ent_im(neg)).pow(2) + 1e-8).sum(-1)
                loss = F.relu(2.0 + d_pos - d_neg).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        out = F.normalize(torch.cat([ent_re.weight[:N].detach(), ent_im.weight[:N].detach()], dim=-1), dim=-1)
    return out


class KGEConcatAdapter(nn.Module):
    """Project [h_seq_norm; kge_emb] -> adapted D-dim embedding (standard KGE-pLM fusion)."""

    def __init__(self, seq_dim: int, kge_dim: int = 64, hidden: int = 512) -> None:
        super().__init__()
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_std", torch.ones(seq_dim))
        self.net = nn.Sequential(
            nn.Linear(seq_dim + kge_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, seq_dim),
        )

    def forward(self, h: torch.Tensor, kge: torch.Tensor) -> torch.Tensor:
        hn = (h - self.seq_mean) / self.seq_std
        return self.net(torch.cat([hn, kge], dim=-1))


class FiLMAdapter(nn.Module):
    """Feature-wise Linear Modulation (FiLM): z = (1 + gamma(g)) * h + beta(g), no orth proj."""

    def __init__(self, seq_dim: int, num_rel: int, rel_dim: int, graph_dim: int = 256) -> None:
        super().__init__()
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_std", torch.ones(seq_dim))
        self.rel_enc = RelationDisentangledEncoder(num_rel, rel_dim, seq_dim, graph_dim)
        self.gamma_head = nn.Sequential(nn.Linear(graph_dim, graph_dim), nn.GELU(), nn.Linear(graph_dim, seq_dim))
        self.beta_head = nn.Sequential(nn.Linear(graph_dim, graph_dim), nn.GELU(), nn.Linear(graph_dim, seq_dim))
        nn.init.zeros_(self.gamma_head[-1].weight); nn.init.zeros_(self.gamma_head[-1].bias)
        nn.init.zeros_(self.beta_head[-1].weight); nn.init.zeros_(self.beta_head[-1].bias)

    def forward(self, h: torch.Tensor, rel_e: torch.Tensor, rel_m: torch.Tensor) -> torch.Tensor:
        hn = (h - self.seq_mean) / self.seq_std
        g, _ = self.rel_enc(hn, rel_e, rel_m)
        gam = 0.5 * torch.tanh(self.gamma_head(g))
        bet = self.beta_head(g)
        has_any = (rel_m.sum(dim=-1, keepdim=True) > 0).float()
        return h + has_any * (gam * h + bet)


class GatedMLPResidual(nn.Module):
    """Pure Gated-MLP Residual without orthogonal projection and without centered pairwise loss."""

    def __init__(self, seq_dim: int, num_rel: int, rel_dim: int, graph_dim: int = 256) -> None:
        super().__init__()
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_std", torch.ones(seq_dim))
        self.rel_enc = RelationDisentangledEncoder(num_rel, rel_dim, seq_dim, graph_dim)
        self.mlp = nn.Sequential(nn.Linear(graph_dim, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, seq_dim))
        self.gate = nn.Sequential(nn.Linear(seq_dim + graph_dim, 160), nn.GELU(), nn.Linear(160, seq_dim))

    def forward(self, h: torch.Tensor, rel_e: torch.Tensor, rel_m: torch.Tensor) -> torch.Tensor:
        hn = (h - self.seq_mean) / self.seq_std
        g, _ = self.rel_enc(hn, rel_e, rel_m)
        gt = torch.sigmoid(self.gate(torch.cat([hn, g], dim=-1)))
        has_any = (rel_m.sum(dim=-1, keepdim=True) > 0).float()
        return h + has_any * gt * self.mlp(g)


def train_and_export_baseline(
    name: str, h_t: torch.Tensor, sb: Dict, kge_emb: torch.Tensor | None,
    tr_idx_t: torch.Tensor, te_mask_t: torch.Tensor, ppi22: np.ndarray, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, float, float, int]:
    mvp04.set_seed(seed)
    device = h_t.device
    N, D = h_t.shape
    rel_e, rel_m = sb["rel_embs"], sb["rel_mask"]
    _, R, Dr = rel_e.shape

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()

    if name in ("Node2Vec_Fusion", "TransE_Fusion", "RotatE_Fusion"):
        assert kge_emb is not None
        model = KGEConcatAdapter(D, kge_emb.size(1), hidden=512).to(device)
    elif name == "FiLM_Modulation":
        model = FiLMAdapter(D, R, Dr, graph_dim=256).to(device)
    elif name == "Gated_MLP_Fusion":
        model = GatedMLPResidual(D, R, Dr, graph_dim=256).to(device)
    else:
        raise ValueError(name)

    model.seq_mean.copy_(h_t[tr_idx_t].mean(dim=0))
    model.seq_std.copy_(h_t[tr_idx_t].std(dim=0).clamp_min(1e-5))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    head = mvp04.DistMultHead(D, R, Dr).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

    rng = np.random.default_rng(seed)
    ep_perm = rng.permutation(len(ppi22))
    tr_e = torch.from_numpy(ppi22[ep_perm[int(0.1 * len(ppi22)) :]]).long().to(device)
    bs = 1024

    for _ep in range(30):
        model.train(); head.train()
        perm_n = torch.randperm(N, device=device)
        for s0 in range(0, N, bs):
            ni = perm_n[s0 : s0 + bs]
            keep = (rel_m[ni] > 0) & (~(torch.rand((len(ni), 1), device=device) < 0.15)) & (~(torch.rand((len(ni), R), device=device) < 0.25))
            if name in ("Node2Vec_Fusion", "TransE_Fusion", "RotatE_Fusion"):
                km = (keep.sum(dim=1, keepdim=True) > 0).float()
                z = model(h_t[ni], kge_emb[ni] * km)
            else:
                z = model(h_t[ni], rel_e[ni] * keep.float().unsqueeze(-1), keep.float())
            loss_align = head.channel_align_loss(z, rel_e[ni], rel_m[ni])

            ei = torch.randint(0, len(tr_e), (bs,), device=device)
            eu, ev = tr_e[ei, 0], tr_e[ei, 1]
            eneg = torch.randint(0, N, (bs,), device=device)
            uniq_e, inv = torch.unique(torch.cat([eu, ev, eneg]), return_inverse=True)
            iu, iv, ineg = inv[:bs], inv[bs : 2 * bs], inv[2 * bs :]
            ke = (rel_m[uniq_e] > 0) & (~(torch.rand((len(uniq_e), 1), device=device) < 0.15)) & (~(torch.rand((len(uniq_e), R), device=device) < 0.25))
            if name in ("Node2Vec_Fusion", "TransE_Fusion", "RotatE_Fusion"):
                ze = model(h_t[uniq_e], kge_emb[uniq_e] * (ke.sum(dim=1, keepdim=True) > 0).float())
            else:
                ze = model(h_t[uniq_e], rel_e[uniq_e] * ke.float().unsqueeze(-1), ke.float())
            loss_ppi = F.softplus(-(head.ppi_score(ze[iu], ze[iv]) - head.ppi_score(ze[iu], ze[ineg]))).mean()
            loss = loss_ppi + loss_align
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
            opt.step()
        sched.step()

    train_sec = time.time() - t_start
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    model.eval()
    with torch.no_grad():
        if name in ("Node2Vec_Fusion", "TransE_Fusion", "RotatE_Fusion"):
            z_obs = model(h_t, kge_emb)
            kge_cold = kge_emb.clone(); kge_cold[te_mask_t] = 0.0
            z_cold = model(h_t, kge_cold)
        else:
            z_obs = model(h_t, rel_e, rel_m)
            re_c, rm_c = rel_e.clone(), rel_m.clone()
            re_c[te_mask_t] = 0.0; rm_c[te_mask_t] = 0.0
            z_cold = model(h_t, re_c, rm_c)
    return z_obs, z_cold, train_sec, peak_gb, n_params


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[30_kg_baselines] Running 5 new KG/fusion baselines (3 seeds) on {device}", flush=True)

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    acc_to_idx = {a: i for i, a in enumerate(accs)}
    N = len(accs)
    cdf = pd.read_csv(PROC / "protein_clusters_30.tsv", sep="\t")
    split_arr = cdf["split_cluster30"].to_numpy()
    is_tr, is_va, is_te = (split_arr == "train"), (split_arr == "val"), (split_arr == "test")
    tr_idx, va_idx, te_idx = np.where(is_tr)[0], np.where(is_va)[0], np.where(is_te)[0]
    tr_idx_t = torch.from_numpy(tr_idx).long().to(device)
    te_mask_t = torch.from_numpy(is_te).bool().to(device)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    ppi22 = np.stack([ppi22_df["src"].map(acc_to_idx).to_numpy(), ppi22_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    ppid_df = pd.read_parquet(PROC / "labels_ppi_temporal_delta.parquet")
    both_df = ppid_df[ppid_df["regime"] == "both_seen"]
    ppi26_both = np.stack([both_df["src"].map(acc_to_idx).to_numpy(), both_df["dst"].map(acc_to_idx).to_numpy()], axis=1)
    rng_q = np.random.default_rng(42)
    if len(ppi26_both) > 2000:
        ppi26_both = ppi26_both[rng_q.choice(len(ppi26_both), 2000, replace=False)]

    # GO-MF Top-50
    go_df = pd.read_parquet(PROC / "labels_go_experimental.parquet")
    gomf = go_df[go_df["aspect"] == "F"]
    top_go = gomf["go_id"].value_counts().head(50).index.tolist()
    g2c = {g: i for i, g in enumerate(top_go)}
    Y_go = np.zeros((N, 50), dtype=np.float32)
    sub_go = gomf[gomf["go_id"].isin(g2c)]
    Y_go[sub_go["uniprot_acc"].map(acc_to_idx).to_numpy(), sub_go["go_id"].map(g2c).to_numpy()] = 1.0

    # Frozen legacy biophysical probes (Meltome Tm, GRAVY)
    seqs = load_fasta(PROC / "proteins_clean.fasta")
    seq_to_idx = {s: acc_to_idx[a] for a, s in seqs.items() if a in acc_to_idx}
    gravy = np.full(N, np.nan, dtype=np.float32)
    for a, s in seqs.items():
        if a in acc_to_idx and len(s) > 0:
            gravy[acc_to_idx[a]] = float(np.mean([KD.get(ch, 0.0) for ch in s]))
    tm_vals: Dict[int, List[float]] = {}
    for fn in ["meltome_human.csv", "meltome_human_cell.csv"]:
        fp = BIO / fn
        if fp.exists():
            mdf = pd.read_csv(fp)
            if "sequence" in mdf.columns and "target" in mdf.columns:
                for sq, val in zip(mdf["sequence"].astype(str), mdf["target"]):
                    if sq in seq_to_idx and pd.notna(val):
                        tm_vals.setdefault(seq_to_idx[sq], []).append(float(val))
    meltome_tm = np.full(N, np.nan, dtype=np.float32)
    for idx, vs in tm_vals.items():
        meltome_tm[idx] = float(np.mean(vs))
    m_tm, m_gr = np.isfinite(meltome_tm), np.isfinite(gravy)

    h_t = torch.load(ROOT / "data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)["embeddings"].float().to(device)
    sb = torch.load(SNAPS / "base_2022/channels.pt", map_location=device, weights_only=False)
    h_np = h_t.cpu().numpy()

    def fit_fr(m_mask, y_arr):
        sc = StandardScaler().fit(h_np[is_tr & m_mask])
        reg = Ridge(alpha=100.0).fit(sc.transform(h_np[is_tr & m_mask]), y_arr[is_tr & m_mask])
        return sc, reg

    sc_tm, reg_tm = fit_fr(m_tm, meltome_tm)
    sc_gr, reg_gr = fit_fr(m_gr, gravy)

    # Precompute KGE embeddings once per seed (Node2Vec, TransE, RotatE)
    triples, n_ent = build_kg_triples(N, acc_to_idx)
    t_kge0 = time.time()
    kge_n2v = train_node2vec_gpu(N, ppi22, dim=64, seed=42, device=device)
    t_n2v = time.time() - t_kge0
    t_kge1 = time.time()
    kge_transe = train_kge_gpu("TransE", N, n_ent, triples, dim=64, seed=42, device=device)
    t_te = time.time() - t_kge1
    t_kge2 = time.time()
    kge_rotate = train_kge_gpu("RotatE", N, n_ent, triples, dim=64, seed=42, device=device)
    t_re = time.time() - t_kge2
    print(f"  KGE pretraining done: Node2Vec={t_n2v:.1f}s, TransE={t_te:.1f}s, RotatE={t_re:.1f}s", flush=True)

    methods = [
        ("Node2Vec_Fusion", kge_n2v, t_n2v),
        ("TransE_Fusion", kge_transe, t_te),
        ("RotatE_Fusion", kge_rotate, t_re),
        ("FiLM_Modulation", None, 0.0),
        ("Gated_MLP_Fusion", None, 0.0),
        ("ProtGraft_Ref", None, 0.0),
    ]

    out = {"seeds": SEEDS, "methods": {}}
    for mname, kge_e, pre_sec in methods:
        runs = []
        for sd in SEEDS:
            if mname == "ProtGraft_Ref":
                torch.cuda.reset_peak_memory_stats(device)
                ts = time.time()
                ad, aux = mvp04.train_stage1_adapter("M5_GraphResidualV2", h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], tr_idx_t, ppi22, seed=sd, lam_orth=0.5)
                tr_sec = time.time() - ts
                pk_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                n_par = sum(p.numel() for p in ad.parameters() if p.requires_grad)
                z_obs, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, seed=sd)
                z_cold, _ = mvp04.export_embeddings("M5_GraphResidualV2", ad, h_t, sb["rel_embs"], sb["rel_mask"], sb["degrees"], aux, force_zero_graph_mask=te_mask_t, seed=sd)
            else:
                z_obs, z_cold, tr_sec, pk_gb, n_par = train_and_export_baseline(mname, h_t, sb, kge_e, tr_idx_t, te_mask_t, ppi22, sd)

            geom = mvp04.geometry_diagnostics(h_t, z_obs, tr_idx_t)
            go_obs = mvp04.eval_multilabel_probe(z_obs, Y_go, tr_idx, va_idx, te_idx, sd)
            go_cold = mvp04.eval_multilabel_probe(z_obs, Y_go, tr_idx, va_idx, te_idx, sd, z_te_override=z_cold)
            ppi_r = mvp04.train_ppi_scorer_and_eval(z_obs, z_cold, ppi22, {"both_seen": ppi26_both}, sd)

            z_np = z_obs.cpu().numpy()
            tm_r2 = float(r2_score(meltome_tm[is_te & m_tm], reg_tm.predict(sc_tm.transform(z_np[is_te & m_tm]))))
            gr_r2 = float(r2_score(gravy[is_te & m_gr], reg_gr.predict(sc_gr.transform(z_np[is_te & m_gr]))))
            runs.append({
                "seed": sd,
                "params": n_par,
                "train_time_sec": round(tr_sec + pre_sec, 2),
                "peak_vram_gb": round(pk_gb, 3),
                "gomf_obs": round(float(go_obs["macro_auprc"]), 4),
                "gomf_cold": round(float(go_cold["macro_auprc"]), 4),
                "ppi26_mrr": round(float(ppi_r["both_seen"]["mrr"]), 4),
                "cka_top32": round(float(geom["cka_top32_pcs"]), 4),
                "cka_full": round(float(geom["cka_all_centered"]), 4),
                "centered_self_cos": round(float(geom["centered_self_cos_med"]), 4),
                "frozen_tm_r2": round(tm_r2, 4),
                "frozen_gravy_r2": round(gr_r2, 4),
            })
        summary = {
            "params_M": round(runs[0]["params"] / 1e6, 2),
            "train_sec_mean": round(float(np.mean([r["train_time_sec"] for r in runs])), 1),
            "vram_gb_mean": round(float(np.mean([r["peak_vram_gb"] for r in runs])), 2),
            "gomf_obs": f"{np.mean([r['gomf_obs'] for r in runs]):.3f}±{np.std([r['gomf_obs'] for r in runs]):.3f}",
            "gomf_cold": f"{np.mean([r['gomf_cold'] for r in runs]):.3f}±{np.std([r['gomf_cold'] for r in runs]):.3f}",
            "ppi26_mrr": f"{np.mean([r['ppi26_mrr'] for r in runs]):.3f}±{np.std([r['ppi26_mrr'] for r in runs]):.3f}",
            "cka_top32": round(float(np.mean([r["cka_top32"] for r in runs])), 4),
            "cka_full": round(float(np.mean([r["cka_full"] for r in runs])), 4),
            "centered_self_cos": round(float(np.mean([r["centered_self_cos"] for r in runs])), 4),
            "frozen_tm_r2": round(float(np.mean([r["frozen_tm_r2"] for r in runs])), 3),
            "frozen_gravy_r2": round(float(np.mean([r["frozen_gravy_r2"] for r in runs])), 3),
            "runs": runs,
        }
        out["methods"][mname] = summary
        print(
            f"  [{mname:16s}] GO_Obs={summary['gomf_obs']} GO_Cold={summary['gomf_cold']} PPI26={summary['ppi26_mrr']} | "
            f"CKA32={summary['cka_top32']:.4f} FullCKA={summary['cka_full']:.3f} | "
            f"FrozenTmR2={summary['frozen_tm_r2']:+.3f} FrozenGravyR2={summary['frozen_gravy_r2']:+.3f}",
            flush=True,
        )

    out_p = RES / "kg_baselines_16m_v1.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[30_kg_baselines] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
