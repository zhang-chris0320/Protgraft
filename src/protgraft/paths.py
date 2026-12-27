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


def get_data_dir() -> Path:
    """Return the data directory (override via PROTGRAFT_DATA_DIR)."""
    env_data = os.environ.get("PROTGRAFT_DATA_DIR")
    if env_data:
        return Path(env_data).expanduser().resolve()
    return get_root_dir() / "data"


def get_results_dir() -> Path:
    """Return the verified results directory."""
    env_res = os.environ.get("PROTGRAFT_RESULTS_DIR")
    if env_res:
        return Path(env_res).expanduser().resolve()
    return get_root_dir() / "results"


def get_figures_dir() -> Path:
    """Return the figures output directory."""
    return get_root_dir() / "figures"
