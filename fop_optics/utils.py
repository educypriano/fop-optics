"""Utility functions for FOP-OPTICS algorithm."""

import numpy as np
from scipy.spatial import KDTree
from typing import Tuple


def pairwise_distances(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Compute pairwise distance matrix via cdist."""
    from scipy.spatial.distance import cdist
    return cdist(X, X, metric=metric)


def k_nearest_neighbors(
    X: np.ndarray, k: int, metric: str = "euclidean"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute k-nearest neighbors for each point (excluding the point itself).
    Returns indices and distances arrays of shape (n_samples, k).
    """
    tree = KDTree(X)
    distances, indices = tree.query(X, k=k + 1)
    return indices[:, 1:], distances[:, 1:]


def normalize_to_01(values: np.ndarray) -> np.ndarray:
    """
    Map values to [0, 1] range using Eq. (7) from Tang et al. (2021):
    Rstd_i = (R_i - (R_max + R_min)/2) / ((R_max - R_min)/2)

    Handles edge cases (all equal, NaN, inf) without warnings.
    """
    values = np.asarray(values, dtype=float)
    # Replace inf with finite max for normalization purposes
    finite_vals = values[np.isfinite(values)]
    if len(finite_vals) == 0:
        return np.full_like(values, 0.5)
    vmin = np.min(finite_vals)
    vmax = np.max(finite_vals)
    if vmax == vmin:
        result = np.full_like(values, 0.5)
        # Keep inf as inf
        result[~np.isfinite(values)] = values[~np.isfinite(values)]
        return result
    mid = (vmax + vmin) / 2.0
    half_range = (vmax - vmin) / 2.0
    result = (values - mid) / half_range
    # Replace any remaining NaN/Inf from inf inputs with 0.5
    result[~np.isfinite(result)] = 0.5
    return result