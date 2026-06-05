"""
Classic OPTICS algorithm (Ankerst et al., 1999) with k-NN optimization.

Generates the Augmented Cluster-Ordering (CO) of a dataset — the foundation
for the FOP-OPTICS algorithm (Tang et al., 2021).
"""

import numpy as np
from typing import Optional, Tuple
from .utils import k_nearest_neighbors


def optics_ordering(
    X: np.ndarray,
    min_pts: int = 5,
    eps: Optional[float] = None,
    k_nn: Optional[int] = None,
    metric: str = "euclidean",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate the Augmented Cluster-Ordering via OPTICS with k-NN optimization.

    Parameters
    ----------
    X : ndarray (n_samples, n_features)
    min_pts : int
        Minimum points to form a core point.
    eps : float or None
        Maximum neighborhood radius. If None, auto-set from k-NN distances.
    k_nn : int or None
        Number of nearest neighbors for optimization. Default: min_pts * 2.
    metric : str
        Distance metric.

    Returns
    -------
    ordering : ndarray (n_samples,)
        Indices of points in cluster-ordering.
    reach_dist : ndarray (n_samples,)
        Reachability-distances for each point in the ordering.
    """
    n = X.shape[0]
    if k_nn is None:
        k_nn = min_pts * 2
    k_nn = max(k_nn, min_pts)

    # Pre-compute k-NN distances and indices
    knn_idx, knn_dist = k_nearest_neighbors(X, k=k_nn, metric=metric)

    # Set eps if not provided: use max k-NN distance * 1.1
    if eps is None:
        eps = np.max(knn_dist[:, -1]) * 1.1

    processed = np.zeros(n, dtype=bool)
    ordering = np.full(n, -1, dtype=int)
    reach_dist = np.full(n, np.inf)
    order_idx = 0

    for seed in range(n):
        if processed[seed]:
            continue

        # Mark seed as processed (first point in cluster)
        processed[seed] = True
        ordering[order_idx] = seed
        reach_dist[order_idx] = np.inf  # undefined for first point
        order_idx += 1

        # Core distance of seed
        if len(knn_dist[seed]) < min_pts:
            continue
        cd_seed = knn_dist[seed][min_pts - 1]

        # Build seed list from k-NN within eps
        seed_list = {}
        for nb, d in zip(knn_idx[seed], knn_dist[seed]):
            if processed[nb] or d > eps:
                continue
            new_rd = max(cd_seed, d)
            if nb not in seed_list or new_rd < seed_list[nb]:
                seed_list[nb] = new_rd

        # Expand cluster
        while seed_list:
            # Get point with smallest reachability-distance
            current = min(seed_list, key=seed_list.get)
            curr_rd = seed_list[current]
            del seed_list[current]

            processed[current] = True
            ordering[order_idx] = current
            reach_dist[order_idx] = curr_rd
            order_idx += 1

            # Core distance of current
            if len(knn_dist[current]) < min_pts:
                continue
            cd_curr = knn_dist[current][min_pts - 1]

            for nb, d in zip(knn_idx[current], knn_dist[current]):
                if processed[nb] or d > eps:
                    continue
                new_rd = max(cd_curr, d)
                if nb not in seed_list or new_rd < seed_list[nb]:
                    seed_list[nb] = new_rd

    # Trim to valid portion
    ordering = ordering[:order_idx]
    reach_dist = reach_dist[:order_idx]

    return ordering, reach_dist
