"""ProtGraft: Orthogonal cellular-context grafting for frozen protein language models."""

from .model import (
    GraphResidualV2,
    RelationDisentangledEncoder,
    centered_pairwise_preservation_loss,
    inductive_knn_fallback,
)
from .paths import (
    get_data_dir,
    get_figures_dir,
    get_results_dir,
    get_root_dir,
    resolve_kg_snapshots_dir,
    resolve_result_file,
)
from .spectral import build_ppmi_svd_channel, linear_cka, svd_fold_in_update

__all__ = [
    "GraphResidualV2",
    "RelationDisentangledEncoder",
    "inductive_knn_fallback",
    "centered_pairwise_preservation_loss",
    "build_ppmi_svd_channel",
    "svd_fold_in_update",
    "linear_cka",
    "get_root_dir",
    "get_data_dir",
    "get_results_dir",
    "get_figures_dir",
    "resolve_kg_snapshots_dir",
    "resolve_result_file",
]
__version__ = "1.0.0"
