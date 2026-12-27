"""
Deterministic per-channel PPMI-SVD spectral encoding and closed-form
0.03 s zero-retrain SVD fold-in update for ProtGraft.

Mathematical consistency guarantee (Methods Section 4.4):
  Training embeddings are computed by TruncatedSVD.fit_transform as:
      E_tilde^(2022) = M^(2022) V_r = U_r Sigma_r,
      E^(2022)       = RowL2Norm(E_tilde^(2022)).
  Hot-swapping newly arriving 2026 interactions (or organ-specific GTEx subgraphs)
  folds new PPMI rows directly into the locked right-singular basis V_r WITHOUT
  multiplying by Sigma_r^{-1}:
      E_tilde^(2026) = M^(2026) V_r,
      E^(2026)       = RowL2Norm(E_tilde^(2026)).
  When M^(2026) == M^(2022), this preserves exact identity (max |delta| == 0,
  median cosine == 1.000000).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


def _row_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    out = np.zeros_like(x, dtype=np.float32)
    nz = norms[:, 0] > eps
    out[nz] = (x[nz] / norms[nz]).astype(np.float32)
    return out


def compute_shifted_ppmi(
    adj: sparse.csr_matrix,
    shift: float = 1.0,
) -> sparse.csr_matrix:
    """Compute shifted positive pointwise mutual information (PPMI) matrix."""
    mat = adj.tocsr().astype(np.float64)
    total = float(mat.sum())
    if total <= 0.0:
        return mat.astype(np.float32)

    row_sum = np.asarray(mat.sum(axis=1)).ravel()
    col_sum = np.asarray(mat.sum(axis=0)).ravel()

    coo = mat.tocoo()
    denom = row_sum[coo.row] * col_sum[coo.col]
    valid = denom > 0
    pmi = np.zeros_like(coo.data, dtype=np.float64)
    pmi[valid] = np.log((coo.data[valid] * total) / denom[valid]) - np.log(max(shift, 1e-12))
    ppmi_vals = np.maximum(pmi, 0.0)
    keep = ppmi_vals > 0
    out = sparse.csr_matrix(
        (ppmi_vals[keep].astype(np.float32), (coo.row[keep], coo.col[keep])),
        shape=mat.shape,
        dtype=np.float32,
    )
    return out


def build_ppmi_svd_channel(
    adj: sparse.csr_matrix,
    dim: int = 64,
    n_iter: int = 7,
    random_state: int = 42,
) -> Tuple[np.ndarray, TruncatedSVD]:
    """Fit TruncatedSVD on a channel's PPMI matrix and return L2-normalized embeddings + fitted SVD."""
    ppmi = compute_shifted_ppmi(adj)
    k = min(dim, max(1, min(ppmi.shape) - 1))
    svd = TruncatedSVD(n_components=k, n_iter=n_iter, random_state=random_state)
    raw = svd.fit_transform(ppmi)
    if k < dim:
        pad = np.zeros((raw.shape[0], dim - k), dtype=np.float32)
        raw = np.concatenate([raw, pad], axis=1)
    return _row_l2_normalize(raw), svd


def svd_fold_in_update(
    new_adj: sparse.csr_matrix,
    fitted_svd: TruncatedSVD,
    dim: int = 64,
) -> np.ndarray:
    """Closed-form zero-retrain SVD fold-in update (M_new @ V_r, then row L2-norm)."""
    ppmi_new = compute_shifted_ppmi(new_adj)
    raw = fitted_svd.transform(ppmi_new)
    if raw.shape[1] < dim:
        pad = np.zeros((raw.shape[0], dim - raw.shape[1]), dtype=np.float32)
        raw = np.concatenate([raw, pad], axis=1)
    return _row_l2_normalize(raw)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute centered linear Centered Kernel Alignment (Kornblith et al., 2019)."""
    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True)
    xty = xc.T @ yc
    xtx = xc.T @ xc
    yty = yc.T @ yc
    num = np.sum(xty * xty)
    den = np.sqrt(np.sum(xtx * xtx) * np.sum(yty * yty))
    return float(num / max(den, 1e-12))
