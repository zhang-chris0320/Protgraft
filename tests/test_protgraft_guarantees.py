"""Unit tests verifying ProtGraft's core mathematical and algorithmic guarantees."""

from __future__ import annotations

import numpy as np
import torch
from scipy import sparse

from protgraft import (
    GraphResidualV2,
    build_ppmi_svd_channel,
    inductive_knn_fallback,
    linear_cka,
    svd_fold_in_update,
)


def _synthetic_anisotropic_proteome(n: int = 256, d: int = 128, seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    # Create strong low-rank anisotropy mimicking pretrained pLMs
    u = rng.normal(size=(n, 32))
    v = rng.normal(size=(32, d))
    decay = np.geomspace(8.0, 0.5, 32)
    h = (u * decay) @ v + 0.1 * rng.normal(size=(n, d)) + 2.0
    return torch.tensor(h, dtype=torch.float32)


def test_identity_at_initialization() -> None:
    """At alpha = 0, ProtGraft must be strictly identical to frozen h_seq."""
    torch.manual_seed(0)
    h = _synthetic_anisotropic_proteome(n=64, d=128)
    model = GraphResidualV2(seq_dim=128, num_relations=4, rel_in_dim=64, gamma_max=0.5)
    model.set_sequence_stats(h, num_orth_pcs=32)

    rel_embs = torch.randn(64, 4, 64)
    rel_mask = torch.ones(64, 4)
    conf = torch.rand(64, 4)
    out = model(h, rel_embs, rel_mask, conf)

    assert torch.allclose(out["h_final"], h, atol=1e-7)
    assert float(out["delta"].detach().abs().max()) == 0.0


def test_exact_top32_orthogonality_and_displacement_bound() -> None:
    """Even after arbitrary non-zero alpha, U_32 coordinates stay locked (CKA_top32 == 1.0)
    and Euclidean relative displacement ||z - h||_2 / ||h||_2 <= gamma_max."""
    torch.manual_seed(42)
    h = _synthetic_anisotropic_proteome(n=256, d=128)
    gamma_max = 0.5
    model = GraphResidualV2(seq_dim=128, num_relations=4, rel_in_dim=64, gamma_max=gamma_max)
    model.set_sequence_stats(h, num_orth_pcs=32)
    with torch.no_grad():
        model.alpha.fill_(2.5)  # push tanh(alpha) close to 1.0

    rel_embs = torch.randn(256, 4, 64)
    rel_mask = torch.ones(256, 4)
    conf = torch.rand(256, 4)
    out = model(h, rel_embs, rel_mask, conf)

    z = out["h_final"].detach()
    delta = out["delta"].detach()
    u32 = model.top_pcs.detach()

    # 1. Exact algebraic orthogonality: U_32^T delta == 0
    max_proj_leak = float((delta @ u32).abs().max())
    assert max_proj_leak < 1e-4, f"Expected near-zero U_32 leak, got {max_proj_leak}"

    # 2. Top-32 CKA == 1.000
    h_proj = ((h - model.seq_mean) @ u32).numpy()
    z_proj = ((z - model.seq_mean) @ u32).numpy()
    cka_top32 = linear_cka(h_proj, z_proj)
    assert abs(cka_top32 - 1.0) < 1e-6, f"Expected CKA_top32 == 1.0, got {cka_top32}"

    # 3. Bounded Euclidean relative displacement (Eq. 5)
    rel_disp = (delta.norm(dim=-1) / h.norm(dim=-1)).numpy()
    assert float(rel_disp.max()) <= gamma_max + 1e-5


def test_zero_channel_hard_masking_and_knn_fallback() -> None:
    """Zero-channel proteins with rel_mask == 0 receive exact zero residual."""
    torch.manual_seed(7)
    h = _synthetic_anisotropic_proteome(n=64, d=128)
    model = GraphResidualV2(seq_dim=128, num_relations=4, rel_in_dim=64)
    model.set_sequence_stats(h, num_orth_pcs=32)
    with torch.no_grad():
        model.alpha.fill_(1.5)

    rel_embs = torch.randn(64, 4, 64)
    rel_mask = torch.zeros(64, 4)
    conf = torch.zeros(64, 4)
    out = model(h, rel_embs, rel_mask, conf)
    assert torch.allclose(out["h_final"], h, atol=1e-7)

    # Verify inductive kNN fallback produces valid pseudo features
    ref_mask = torch.ones(48, 4)
    pseudo_e, pseudo_m, max_sim = inductive_knn_fallback(
        h[48:], h[:48], rel_embs[:48], ref_mask, model.seq_mean, k=8
    )
    assert pseudo_e.shape == (16, 4, 64)
    assert torch.all(pseudo_m == 1.0)
    assert torch.all((max_sim >= 0.0) & (max_sim <= 1.0))


def test_svd_fold_in_exact_identity_consistency() -> None:
    """With zero new edges (M^(2026) == M^(2022)), SVD fold-in must match training
    spectral embeddings with max error < 1e-5 and median cosine == 1.000000."""
    rng = np.random.default_rng(123)
    n = 150
    rows = rng.integers(0, n, size=1200)
    cols = rng.integers(0, n, size=1200)
    adj = sparse.csr_matrix((np.ones(1200, dtype=np.float32), (rows, cols)), shape=(n, n))
    adj = (adj + adj.T).tocsr()
    adj.data[:] = 1.0

    emb_2022, svd = build_ppmi_svd_channel(adj, dim=64, n_iter=7, random_state=42)
    emb_folded = svd_fold_in_update(adj, svd, dim=64)

    max_diff = float(np.max(np.abs(emb_folded - emb_2022)))
    assert max_diff < 1e-5, f"SVD fold-in identity drift: {max_diff}"
    nz = np.linalg.norm(emb_2022, axis=1) > 0.5
    cos = np.sum(emb_2022[nz] * emb_folded[nz], axis=1)
    assert float(np.median(cos)) > 0.999999


def test_checkpoint_roundtrip_and_snapshot_v83_resolution(tmp_path) -> None:
    """Verify GraphResidualV2.from_checkpoint round-trip and transparent v83 snapshot aliasing."""
    from protgraft.paths import resolve_kg_snapshots_dir

    torch.manual_seed(11)
    h = _synthetic_anisotropic_proteome(n=64, d=128)
    model = GraphResidualV2(seq_dim=128, num_relations=4, rel_in_dim=64, gamma_max=0.2)
    model.set_sequence_stats(h, num_orth_pcs=32)
    with torch.no_grad():
        model.alpha.fill_(1.0)
    ckpt_path = tmp_path / "test_ckpt.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "seq_dim": 128,
                "num_relations": 4,
                "rel_in_dim": 64,
                "graph_dim": 256,
                "conf_dim": 4,
                "num_orth_pcs": 32,
                "gamma_max": 0.2,
                "dropout": 0.1,
            },
        },
        ckpt_path,
    )
    loaded, _ = GraphResidualV2.from_checkpoint(ckpt_path)
    rel_embs, rel_mask, conf = torch.randn(64, 4, 64), torch.ones(64, 4), torch.rand(64, 4)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(h, rel_embs, rel_mask, conf)["h_final"], loaded(h, rel_embs, rel_mask, conf)["h_final"], atol=1e-6)

    # Test transparent kg_snapshots -> kg_snapshots_v83 aliasing
    for snap in ("base_2022_v83", "disease_cross_scale_v83", "pathway_subtree_masked_v83"):
        d = tmp_path / "data" / "kg_snapshots_v83" / snap
        d.mkdir(parents=True)
        (d / "channels.pt").write_bytes(b"stub")
    resolved = resolve_kg_snapshots_dir(tmp_path)
    assert (resolved / "base_2022" / "channels.pt").exists()
    assert (resolved / "disease_cross_scale" / "channels.pt").exists()
    assert (resolved / "pathway_subtree_masked" / "channels.pt").exists()
