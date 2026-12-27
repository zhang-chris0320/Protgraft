"""
Unified Graph-Residual v2 — Paradigm-agnostic controlled relational adaptation
for frozen protein language models (pLMs).

Key design guarantees (shared identically across ESM-2, ProSST, ProGen2, SaProt):
  1. NO outer LayerNorm on the residual output (prevents confounding the base space).
  2. Relation-disentangled attention across R explicit biological KG channels
     (PPI, Pathway, PTM, Disease) with presence masks for missing annotations
     and strict task-isolated channel ablation.
  3. Native inductive cold-start fallback for zero-graph proteins using
     centered cosine kNN retrieval over training-visible graph nodes.
  4. Zero-initialized, scale-adaptive, confidence- & channel-gated bounded residual:
       h_final = h_seq + gamma_max * tanh(alpha) * ||h_seq||_2 * (gate * r_hat)
     so at init (alpha=0) h_final == h_seq strictly (Do-No-Harm guarantee),
     and relative perturbation is invariant to each pLM's native embedding norm.
  5. Optional orthogonal subspace regularization against top-k centered sequence PCs.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationDisentangledEncoder(nn.Module):
    """Per-relation projection + mask-aware attention over R KG channels."""

    def __init__(
        self,
        num_relations: int,
        rel_in_dim: int,
        seq_dim: int,
        graph_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.graph_dim = graph_dim
        self.rel_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(rel_in_dim, graph_dim),
                    nn.LayerNorm(graph_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(num_relations)
            ]
        )
        self.seq_query = nn.Linear(seq_dim, graph_dim)
        self.attn_vec = nn.Parameter(torch.randn(num_relations, graph_dim) * 0.02)

    def forward(
        self,
        h_seq_norm: torch.Tensor,  # [B, D_seq] (standardized, gate/query only)
        rel_embs: torch.Tensor,    # [B, R, D_rel]
        rel_mask: torch.Tensor,    # [B, R] in {0, 1}
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = h_seq_norm.size(0)
        proj_list = [self.rel_projs[r](rel_embs[:, r, :]) for r in range(self.num_relations)]
        H = torch.stack(proj_list, dim=1)  # [B, R, D_g]

        q = self.seq_query(h_seq_norm).unsqueeze(1)  # [B, 1, D_g]
        scores = (torch.tanh(H + q) * self.attn_vec.unsqueeze(0)).sum(dim=-1)  # [B, R]
        scores = scores.masked_fill(rel_mask <= 0, -1e9)
        weights = F.softmax(scores, dim=-1)  # [B, R]
        # If a protein has zero valid channels, zero out weights cleanly
        has_any = (rel_mask.sum(dim=-1, keepdim=True) > 0).float()
        weights = weights * has_any
        g = torch.sum(weights.unsqueeze(-1) * H, dim=1)  # [B, D_g]
        return g, weights


class GraphResidualV2(nn.Module):
    """Unified zero-init, scale-adaptive, gated residual adapter."""

    def __init__(
        self,
        seq_dim: int,
        num_relations: int,
        rel_in_dim: int,
        graph_dim: int = 256,
        conf_dim: int = 4,  # [in_graph, log1p_deg, cov_frac, max_knn_sim]
        gamma_max: float = 0.5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_dim = seq_dim
        self.gamma_max = gamma_max

        # Train-set statistics for internal gate/query standardization ONLY
        self.register_buffer("seq_mean", torch.zeros(seq_dim))
        self.register_buffer("seq_std", torch.ones(seq_dim))
        # Optional top-k centered sequence PCs [D_seq, k] for orthogonal penalty
        self.register_buffer("top_pcs", torch.empty(seq_dim, 0))

        self.rel_encoder = RelationDisentangledEncoder(
            num_relations=num_relations,
            rel_in_dim=rel_in_dim,
            seq_dim=seq_dim,
            graph_dim=graph_dim,
            dropout=dropout,
        )
        self.to_seq = nn.Sequential(
            nn.Linear(graph_dim, graph_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(graph_dim * 2, seq_dim),
        )
        gate_in = seq_dim + seq_dim + conf_dim
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in, max(128, seq_dim // 4)),
            nn.GELU(),
            nn.Linear(max(128, seq_dim // 4), seq_dim),
        )
        # Strict identity initialization: alpha = 0 -> tanh(0) = 0 -> h_final == h_seq
        self.alpha = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def set_sequence_stats(
        self,
        train_h_seq: torch.Tensor,
        num_orth_pcs: int = 32,
    ) -> None:
        mean = train_h_seq.mean(dim=0)
        std = train_h_seq.std(dim=0).clamp_min(1e-5)
        self.seq_mean.copy_(mean)
        self.seq_std.copy_(std)
        if num_orth_pcs > 0:
            centered = train_h_seq - mean
            k = min(num_orth_pcs, centered.size(0), centered.size(1))
            _, _, Vh = torch.linalg.svd(centered.float(), full_matrices=False)
            self.top_pcs = Vh[:k].T.contiguous().to(train_h_seq.device, train_h_seq.dtype)

    def forward(
        self,
        h_seq: torch.Tensor,      # [B, D_seq] raw frozen pLM embedding
        rel_embs: torch.Tensor,   # [B, R, D_rel]
        rel_mask: torch.Tensor,   # [B, R] in {0, 1}
        conf: torch.Tensor,       # [B, 4] reliability features
    ) -> Dict[str, torch.Tensor]:
        h_seq_norm = (h_seq - self.seq_mean) / self.seq_std
        g, rel_weights = self.rel_encoder(h_seq_norm, rel_embs, rel_mask)
        r_raw = self.to_seq(g)
        r_hat = F.normalize(r_raw, p=2, dim=-1, eps=1e-6)

        gate = torch.sigmoid(self.gate_net(torch.cat([h_seq_norm, r_hat, conf], dim=-1)))
        has_any = (rel_mask.sum(dim=-1, keepdim=True) > 0).float()
        gated_dir = gate * r_hat * has_any
        # Exact algebraic orthogonal projection onto the complement of top-k sequence PCs:
        # guarantees (h_final - mu) @ U_k == (h_seq - mu) @ U_k identically (CKA_top_k == 1.0)
        # with zero extra loss hyperparameter and zero alpha=0 saddle point!
        if self.top_pcs.numel() > 0:
            gated_dir = gated_dir - (gated_dir @ self.top_pcs) @ self.top_pcs.T

        gamma = self.gamma_max * torch.tanh(self.alpha)
        seq_norm = h_seq.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
        delta = gamma * seq_norm * gated_dir
        h_final = h_seq + delta

        return {
            "h_final": h_final,
            "delta": delta,
            "gated_dir": gated_dir,
            "gate": gate,
            "rel_weights": rel_weights,
            "gamma": gamma,
        }

    def orthogonal_penalty(self, gated_dir: torch.Tensor) -> torch.Tensor:
        # Exact orthogonal projection is already enforced in forward(); returns exact 0.0
        return gated_dir.new_zeros(())

    @classmethod
    def from_checkpoint(
        cls,
        path: str | "os.PathLike[str]",
        map_location: str | torch.device = "cpu",
    ) -> Tuple["GraphResidualV2", Dict]:
        """Load a released ProtGraft checkpoint (.pt) with its embedded U_32 orthogonal basis."""
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        cfg = ckpt["config"]
        model = cls(
            seq_dim=cfg["seq_dim"],
            num_relations=cfg["num_relations"],
            rel_in_dim=cfg["rel_in_dim"],
            graph_dim=cfg.get("graph_dim", 256),
            conf_dim=cfg.get("conf_dim", 4),
            gamma_max=cfg.get("gamma_max", 0.5),
            dropout=cfg.get("dropout", 0.1),
        )
        num_pcs = int(cfg.get("num_orth_pcs", ckpt["state_dict"]["top_pcs"].shape[1]))
        model.register_buffer("top_pcs", torch.empty(cfg["seq_dim"], num_pcs))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, ckpt


@torch.no_grad()
def inductive_knn_fallback(
    query_h_seq: torch.Tensor,    # [Q, D_seq]
    ref_h_seq: torch.Tensor,      # [N_ref, D_seq] (train-visible only!)
    ref_rel_embs: torch.Tensor,   # [N_ref, R, D_rel]
    ref_rel_mask: torch.Tensor,   # [N_ref, R]
    seq_mean: torch.Tensor,
    k: int = 8,
    temperature: float = 0.07,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Retrieve pseudo-graph context for zero-graph proteins via centered cosine kNN."""
    q_c = F.normalize(query_h_seq - seq_mean, p=2, dim=-1)
    r_c = F.normalize(ref_h_seq - seq_mean, p=2, dim=-1)
    sim = q_c @ r_c.T  # [Q, N_ref]
    top_sim, top_idx = sim.topk(min(k, ref_h_seq.size(0)), dim=-1)
    w = F.softmax(top_sim / temperature, dim=-1)  # [Q, k]

    nbr_embs = ref_rel_embs[top_idx]  # [Q, k, R, D_rel]
    nbr_mask = ref_rel_mask[top_idx]  # [Q, k, R]
    eff_w = w.unsqueeze(-1) * nbr_mask
    denom = eff_w.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
    pseudo_embs = (eff_w.unsqueeze(-1) * nbr_embs).sum(dim=1) / denom  # [Q, R, D_rel]
    pseudo_mask = (eff_w.sum(dim=1) > 0).float()  # [Q, R]
    max_sim = top_sim[:, 0:1].clamp(0.0, 1.0)
    return pseudo_embs, pseudo_mask, max_sim


def centered_pairwise_preservation_loss(
    h_seq: torch.Tensor,
    h_final: torch.Tensor,
    seq_mean: torch.Tensor,
) -> torch.Tensor:
    """Preserve centered pairwise cosine geometry (immune to raw pLM anisotropy)."""
    s_c = F.normalize(h_seq - seq_mean, p=2, dim=-1)
    z_c = F.normalize(h_final - seq_mean, p=2, dim=-1)
    return F.mse_loss(z_c @ z_c.T, s_c @ s_c.T)
