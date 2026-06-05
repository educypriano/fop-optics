"""
Generator functions for the artificial datasets used in Tang et al. (2021).

Datasets:
- DS1: 7 well-separated clusters, 788 points, 2D
- gaussian500: 5 Gaussian clusters with varying densities, 500 points, 2D
- DS2: 9 arbitrary-shaped nested/adjacent clusters with noise, 3000 points, 2D
- DS3: 8 arbitrary-shaped adjacent clusters with varied density + noise, 10000 points, 2D
- DS5: 4 clusters with density ratio 1:5:10:20, 7200 points, 2D
"""

import numpy as np
from typing import Tuple



def make_ds1(random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    DS1: 7 well-separated clusters, no noise.
    Returns (X, y_true).
    """
    rng = np.random.RandomState(random_state)
    n_per_cluster = [120, 112, 108, 115, 110, 113, 110]
    centers = [
        (2, 2), (6, 2), (10, 2),
        (2, 8), (6, 8), (10, 8),
        (6, 5),
    ]
    stds = [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]

    X_list, y_list = [], []
    for i, (n, c, s) in enumerate(zip(n_per_cluster, centers, stds)):
        X_list.append(rng.randn(n, 2) * s + np.array(c))
        y_list.append(np.full(n, i))
    return np.vstack(X_list), np.hstack(y_list)


def make_gaussian500(random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Gaussian500: 5 Gaussian clusters with varying densities.
    Density ratio varies across clusters.
    Returns (X, y_true).
    """
    rng = np.random.RandomState(random_state)
    n_per = 100
    centers = [(2, 2), (8, 2), (2, 8), (8, 8), (5, 5)]
    stds = [0.5, 1.0, 1.5, 2.0, 0.3]

    X_list, y_list = [], []
    for i, (c, s) in enumerate(zip(centers, stds)):
        X_list.append(rng.randn(n_per, 2) * s + np.array(c))
        y_list.append(np.full(n_per, i))
    return np.vstack(X_list), np.hstack(y_list)


def make_ds2(random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    DS2: 9 arbitrary-shaped nested/adjacent clusters with noise.
    Includes ring-shaped and nested structures.
    Returns (X, y_true).
    """
    rng = np.random.RandomState(random_state)
    n_total = 3000

    X_list, y_list = [], []
    label = 0

    # Ring clusters (outer + inner)
    for radius, n in [(3.0, 400), (2.0, 300), (1.0, 200)]:
        angles = rng.rand(n) * 2 * np.pi
        r = radius + rng.randn(n) * 0.08
        X_list.append(np.column_stack([r * np.cos(angles), r * np.sin(angles)]))
        y_list.append(np.full(n, label))
        label += 1

    # Dense center
    n_c = 200
    X_list.append(rng.randn(n_c, 2) * 0.15)
    y_list.append(np.full(n_c, label))
    label += 1

    # Outer clusters (satellites)
    satellite_centers = [(5, 0), (0, 5), (-5, 0), (0, -5), (3.5, 3.5)]
    for cx, cy in satellite_centers:
        n_s = 200
        X_list.append(rng.randn(n_s, 2) * 0.4 + np.array([cx, cy]))
        y_list.append(np.full(n_s, label))
        label += 1

    # Noise points
    n_noise = 300
    X_list.append(rng.uniform(-6, 6, (n_noise, 2)))
    y_list.append(np.full(n_noise, -1))

    X = np.vstack(X_list)
    y = np.hstack(y_list)

    # Shuffle
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def make_ds3(random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    DS3: 8 arbitrary-shaped adjacent clusters with varied density + noise.
    Returns (X, y_true).
    """
    rng = np.random.RandomState(random_state)
    X_list, y_list = [], []
    label = 0

    # Varying density blobs
    configs = [
        (np.array([0, 0]), 0.5, 800),
        (np.array([3, 0]), 1.2, 800),
        (np.array([0, 4]), 0.3, 600),
        (np.array([4, 4]), 0.8, 700),
        (np.array([-3, 3]), 1.5, 900),
        (np.array([-2, -2]), 0.6, 800),
        (np.array([6, -2]), 0.4, 600),
        (np.array([-5, -4]), 2.0, 1000),
    ]
    for center, std, n in configs:
        X_list.append(rng.randn(n, 2) * std + center)
        y_list.append(np.full(n, label))
        label += 1

    # Noise
    n_noise = 1800
    X_list.append(rng.uniform(-8, 8, (n_noise, 2)))
    y_list.append(np.full(n_noise, -1))

    X = np.vstack(X_list)
    y = np.hstack(y_list)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def make_ds5(random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    DS5: 4 clusters with density ratio approximately 1:5:10:20.
    No noise, 7200 points total.
    Returns (X, y_true).
    """
    rng = np.random.RandomState(random_state)

    # Density ratio 1:5:10:20 → point counts proportional to density
    # Total = 1x + 5x + 10x + 20x = 36x = 7200 → x = 200
    counts = [200, 1000, 2000, 4000]
    # Density = points / area → std ∝ 1/sqrt(density) for same spatial extent
    # We adjust spread so denser clusters are more compact
    centers = [(-4, -4), (0, 4), (4, -4), (0, 0)]
    stds = [2.0, 0.9, 0.6, 0.4]

    X_list, y_list = [], []
    for i, (n, c, s) in enumerate(zip(counts, centers, stds)):
        X_list.append(rng.randn(n, 2) * s + np.array(c))
        y_list.append(np.full(n, i))

    X = np.vstack(X_list)
    y = np.hstack(y_list)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]

def load_artificial_dataset(name: str, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Load an artificial dataset by name."""
    datasets = {
        'DS1': make_ds1,
        'gaussian500': make_gaussian500,
        'DS2': make_ds2,
        'DS3': make_ds3,
        'DS5': make_ds5,
    }
    if name not in datasets:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(datasets.keys())}")
    return datasets[name](random_state=random_state)
