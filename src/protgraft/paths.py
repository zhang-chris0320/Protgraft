"""Centralized path resolution for ProtGraft (zero hardcoded user/server paths)."""

from __future__ import annotations

import os
from pathlib import Path


def get_root_dir() -> Path:
    """Return the ProtGraft repository/workspace root directory."""
    env_root = os.environ.get("PROTGRAFT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    # src/protgraft/paths.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[2]


def get_data_dir(root: Path | None = None) -> Path:
    """Return the data directory (override via PROTGRAFT_DATA_DIR)."""
    env_data = os.environ.get("PROTGRAFT_DATA_DIR")
    if env_data:
        return Path(env_data).expanduser().resolve()
    base = Path(root) if root is not None else get_root_dir()
    return base / "data"


def get_results_dir(root: Path | None = None) -> Path:
    """Return the verified results directory."""
    env_res = os.environ.get("PROTGRAFT_RESULTS_DIR")
    if env_res:
        return Path(env_res).expanduser().resolve()
    base = Path(root) if root is not None else get_root_dir()
    return base / "results"


def get_figures_dir(root: Path | None = None) -> Path:
    """Return the figures output directory."""
    base = Path(root) if root is not None else get_root_dir()
    return base / "figures"


def resolve_kg_snapshots_dir(root: Path | None = None) -> Path:
    """Resolve `data/kg_snapshots`, transparently aliasing pre-2022 `data/kg_snapshots_v83`
    when release v1.0.0 assets are extracted without rebuilding the legacy snapshot directory."""
    data_dir = get_data_dir(root)
    snaps = data_dir / "kg_snapshots"
    snaps_v83 = data_dir / "kg_snapshots_v83"

    if (snaps / "base_2022" / "channels.pt").exists():
        return snaps

    if (snaps_v83 / "base_2022_v83" / "channels.pt").exists():
        snaps.mkdir(parents=True, exist_ok=True)
        mapping = {
            "base_2022": snaps_v83 / "base_2022_v83",
            "disease_cross_scale": snaps_v83 / "disease_cross_scale_v83",
            "pathway_subtree_masked": snaps_v83 / "pathway_subtree_masked_v83",
        }
        for alias_name, target_dir in mapping.items():
            alias_path = snaps / alias_name
            if not alias_path.exists() and target_dir.exists():
                rel_target = Path("..") / "kg_snapshots_v83" / target_dir.name
                try:
                    alias_path.symlink_to(rel_target, target_is_directory=True)
                except OSError:
                    # Fallback for environments without symlink privileges
                    alias_path.mkdir(parents=True, exist_ok=True)
                    src_pt = target_dir / "channels.pt"
                    dst_pt = alias_path / "channels.pt"
                    if src_pt.exists() and not dst_pt.exists():
                        import shutil
                        shutil.copy2(src_pt, dst_pt)
        return snaps

    return snaps


def resolve_result_file(filename: str, root: Path | None = None) -> Path:
    """Locate a verified JSON result file across top-level `results/` or categorized subfolders."""
    res_dir = get_results_dir(root)
    direct = res_dir / filename
    if direct.exists():
        return direct
    for sub in sorted(res_dir.iterdir()):
        if sub.is_dir():
            cand = sub / filename
            if cand.exists():
                return cand
    return direct
