#!/usr/bin/env python3
"""Single-command reproducibility smoke test for ProtGraft.

Verifies:
  1. Core mathematical guarantees (alpha=0 identity, CKA_top32=1.000, displacement <= gamma_max,
     cold-start zero-masking, SVD fold-in zero drift, checkpoint round-trip, v83 snapshot aliasing).
  2. Static integrity across all scripts/ Python files (valid AST, zero `models.` imports,
     zero broken cross-script file paths, zero hardcoded server/user paths).
  3. Live dynamic import of representative scripts across all pipeline stages (zero import/path errors).
  4. Optional real-data inference check when v1.0.0 release assets (`checkpoints/` + `data/`) are present.

Usage:
    python scripts/smoke_test.py
"""
from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from protgraft import (
    GraphResidualV2,
    build_ppmi_svd_channel,
    linear_cka,
    resolve_kg_snapshots_dir,
    svd_fold_in_update,
)


def check_core_guarantees() -> None:
    """Run all core algebraic guarantee tests (fast CPU execution)."""
    sys.path.insert(0, str(ROOT / "tests"))
    import test_protgraft_guarantees as t

    t.test_identity_at_initialization()
    t.test_exact_top32_orthogonality_and_displacement_bound()
    t.test_zero_channel_hard_masking_and_knn_fallback()
    t.test_svd_fold_in_exact_identity_consistency()
    with tempfile.TemporaryDirectory() as td:
        t.test_checkpoint_roundtrip_and_snapshot_v83_resolution(Path(td))
    print("[PASS] 1/4 Core mathematical & checkpoint guarantees verified.")


def check_static_script_integrity() -> None:
    """Audit all scripts/ Python files for valid AST, clean imports, and resolvable paths."""
    scripts_dir = ROOT / "scripts"
    py_files = sorted(p for p in scripts_dir.rglob("*.py") if p.name != "smoke_test.py")
    assert len(py_files) >= 50, f"Expected >=50 pipeline scripts, found {len(py_files)}"

    for p in py_files:
        txt = p.read_text(encoding="utf-8")
        ast.parse(txt, filename=str(p))
        assert not re.search(r"\bfrom\s+models\.|\bimport\s+models\b", txt), f"Stale models import in {p}"
        for bad in ("/root/autodl-tmp", "/root/miniconda3", "/Users/"):
            assert bad not in txt, f"Hardcoded path {bad!r} in {p}"
        # Verify every spec_from_file_location / load_mod relative script path exists on disk
        for m in re.finditer(r'["\'](scripts/[^"\']+\.py)["\']', txt):
            target = ROOT / m.group(1)
            assert target.exists(), f"Broken script reference {m.group(1)!r} in {p.relative_to(ROOT)}"
    print(f"[PASS] 2/4 Static audit passed across all {len(py_files)} pipeline scripts (0 broken imports/paths).")


def check_dynamic_stage_imports() -> None:
    """Dynamically load representative scripts across training, ablation, clinical, and 3D stages."""
    probe_scripts = [
        "scripts/01_train/03_build_kg_channels.py",
        "scripts/01_train/04_run_mvp.py",
        "scripts/01_train/08_gnn_baselines.py",
        "scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py",
        "scripts/02_geometry_and_ablations/38b_run_cross_bb_orth_ablation.py",
        "scripts/01_train/44_run_gamma_pareto_and_rgat_res.py",
        "scripts/04_clinical_and_3d_structure/06_eval_clinvar_bioplex_stats.py",
        "scripts/04_clinical_and_3d_structure/46_run_reactome_v83_strict_temporal.py",
    ]
    for rel in probe_scripts:
        path = ROOT / rel
        mod_name = f"_smoke_{path.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, str(path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    print(f"[PASS] 3/4 Live dynamic import succeeded for all {len(probe_scripts)} core pipeline scripts.")


def check_real_release_assets() -> None:
    """If v1.0.0 release assets are extracted locally, verify full-proteome inference & CKA=1.000."""
    ckpt_path = ROOT / "checkpoints" / "protgraft_esm2_150m_base_v83_g050.pt"
    emb_path = ROOT / "data" / "embeddings_cache" / "esm2_150m_L1024.pt"
    snaps = resolve_kg_snapshots_dir(ROOT)
    chan_path = snaps / "base_2022" / "channels.pt"

    if not (ckpt_path.exists() and emb_path.exists() and chan_path.exists()):
        print("[SKIP] 4/4 Real-data inference check skipped (extract v1.0.0 release assets to enable).")
        return

    model, ckpt = GraphResidualV2.from_checkpoint(ckpt_path, map_location="cpu")
    emb_obj = torch.load(emb_path, map_location="cpu", weights_only=False)
    h_seq = (emb_obj["embeddings"] if isinstance(emb_obj, dict) else emb_obj).float()
    snap = torch.load(chan_path, map_location="cpu", weights_only=False)

    rel_mask = snap["rel_mask"].float()
    degrees = snap["degrees"].float()
    in_graph = (rel_mask.sum(dim=1, keepdim=True) > 0).float()
    conf = torch.cat(
        [in_graph, torch.log1p(degrees.sum(dim=1, keepdim=True)) / 10.0, rel_mask.mean(dim=1, keepdim=True), in_graph],
        dim=-1,
    )
    with torch.no_grad():
        out = model(h_seq, snap["rel_embs"].float(), rel_mask, conf)
    z = out["h_final"]
    delta = out["delta"]
    u32 = model.top_pcs
    cka = linear_cka(((h_seq - model.seq_mean) @ u32).numpy(), ((z - model.seq_mean) @ u32).numpy())
    max_disp = float((delta.norm(dim=-1) / h_seq.norm(dim=-1).clamp_min(1e-8)).max())
    assert abs(cka - 1.0) < 1e-6, f"Expected CKA_top32 == 1.0, got {cka}"
    assert max_disp <= ckpt["config"]["gamma_max"] + 1e-4, f"Displacement bound exceeded: {max_disp}"
    print(f"[PASS] 4/4 Real v1.0.0 full-proteome inference verified: shape={tuple(z.shape)}, CKA_top32={cka:.6f}, max_disp={max_disp:.4f}.")


def main() -> None:
    t0 = time.time()
    check_core_guarantees()
    check_static_script_integrity()
    check_dynamic_stage_imports()
    check_real_release_assets()
    print(f"\nAll smoke tests passed in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
