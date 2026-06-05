#!/usr/bin/env python3
"""
FOP-OPTICS Example: drop-in replacement for HDBSCAN.

This script demonstrates how to use FOP_OPTICS as a drop-in replacement
for HDBSCAN. Compare:

    from hdbscan import HDBSCAN
    clusterer = HDBSCAN(min_cluster_size=5)
    labels = clusterer.fit_predict(X)

vs.

    from fop_optics import FOP_OPTICS
    clusterer = FOP_OPTICS(min_pts=5, c_num=None, mu=0.2)
    labels = clusterer.fit_predict(X)
"""

import numpy as np
import matplotlib.pyplot as plt

from fop_optics import FOP_OPTICS
from fop_optics.visualization import plot_complete_analysis


def example_basic():
    """Basic usage with random data."""
    print("=" * 60)
    print("Basic Usage: FOP_OPTICS on random data")
    print("=" * 60)

    # Generate synthetic data (3 blobs)
    rng = np.random.RandomState(42)
    X = np.vstack([
        rng.randn(100, 2) + [0, 0],
        rng.randn(100, 2) + [5, 0],
        rng.randn(100, 2) + [0, 5],
    ])

    # FOP-OPTICS: drop-in for HDBSCAN
    model = FOP_OPTICS(min_pts=10, c_num=3, mu=0.2)
    labels = model.fit_predict(X)

    print(f"Data shape: {X.shape}")
    print(f"Number of clusters found: {len(set(labels)) - (1 if -1 in labels else 0)}")
    print(f"Noise points: {np.sum(labels == -1)}")
    print(f"Labels: {labels}")
    print()

    # Visualize
    fig = plot_complete_analysis(
        X, model.cluster_ordering_,
        model.reachability_distances_,
        labels,
        dp_set=model.demarcation_points_,
        lpp_set=model.lpp_set_,
        figsize=(14, 10),
        title="FOP-OPTICS - Basic Example"
    )
    plt.savefig("example_basic.png", dpi=150, bbox_inches="tight")
    print("Saved example_basic.png")
    plt.close()


def example_uneven_density():
    """Demonstrate advantage on uneven-density datasets."""
    print("=" * 60)
    print("Uneven Density: DS5 (density ratio 1:5:10:20)")
    print("=" * 60)

    from fop_optics.data.datasets import make_ds5

    X, y_true = make_ds5(random_state=42)

    # FOP-OPTICS works without manual eps tuning
    model = FOP_OPTICS(min_pts=15, c_num=4, mu=0.0)
    labels = model.fit_predict(X)

    from sklearn.metrics import adjusted_rand_score
    ari = adjusted_rand_score(y_true, labels)

    print(f"Data shape: {X.shape}")
    print(f"Ground truth clusters: 4 (density ratio 1:5:10:20)")
    print(f"Clusters found: {len(set(labels)) - (1 if -1 in labels else 0)}")
    print(f"Noise points: {np.sum(labels == -1)}")
    print(f"Adjusted Rand Index: {ari:.4f}")
    print(f"Adaptive eps values: {[f'{dp[\"rd\"]:.4f}' for dp in model.demarcation_points_]}")
    print()

    fig = plot_complete_analysis(
        X, model.cluster_ordering_,
        model.reachability_distances_,
        labels,
        dp_set=model.demarcation_points_,
        lpp_set=model.lpp_set_,
        figsize=(14, 10),
        title="FOP-OPTICS - Uneven Density (Ratio 1:5:10:20)"
    )
    plt.savefig("example_uneven_density.png", dpi=150, bbox_inches="tight")
    print("Saved example_uneven_density.png")
    plt.close()


def example_comparison_hdbscan():
    """
    Comparison with HDBSCAN on an uneven-density dataset.
    Shows that FOP-OPTICS handles varying densities more naturally
    without manual parameter tuning.
    """
    print("=" * 60)
    print("Comparison with HDBSCAN")
    print("=" * 60)

    from fop_optics.data.datasets import make_gaussian500
    X, y_true = make_gaussian500(random_state=42)

    # ---- FOP-OPTICS ----
    fop = FOP_OPTICS(min_pts=15, c_num=5, mu=0.1)
    labels_fop = fop.fit_predict(X)
    n_clusters_fop = len([l for l in set(labels_fop) if l >= 0])
    n_noise_fop = np.sum(labels_fop == -1)

    # ---- HDBSCAN equivalent (if available) ----
    try:
        from hdbscan import HDBSCAN
        hdb = HDBSCAN(min_cluster_size=15, min_samples=5)
        labels_hdb = hdb.fit_predict(X)
        n_clusters_hdb = len([l for l in set(labels_hdb) if l >= 0])
        n_noise_hdb = np.sum(labels_hdb == -1)
        hdb_available = True
    except ImportError:
        hdb_available = False
        n_clusters_hdb = n_noise_hdb = -1

    from sklearn.metrics import adjusted_rand_score
    ari_fop = adjusted_rand_score(y_true, labels_fop)
    ari_hdb = adjusted_rand_score(y_true, labels_hdb) if hdb_available else -1

    print(f"Dataset: Gaussian500 (5 varying-density clusters, 500 pts)")
    print()
    print(f"  FOP-OPTICS:")
    print(f"    Clusters: {n_clusters_fop}, Noise: {n_noise_fop}, ARI: {ari_fop:.4f}")
    print(f"    Parameters: min_pts=15, c_num=5, mu=0.1")
    print()
    if hdb_available:
        print(f"  HDBSCAN:")
        print(f"    Clusters: {n_clusters_hdb}, Noise: {n_noise_hdb}, ARI: {ari_hdb:.4f}")
        print(f"    Parameters: min_cluster_size=15, min_samples=5")
    print()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot FOP-OPTICS result
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, n_clusters_fop)))
    for i, c in zip([l for l in set(labels_fop) if l >= 0], colors):
        mask = labels_fop == i
        ax1.scatter(X[mask, 0], X[mask, 1], c=[c], s=10, alpha=0.8, label=f'C{i}')
    noise_mask = labels_fop == -1
    ax1.scatter(X[noise_mask, 0], X[noise_mask, 1], c='gray', marker='x', s=20, alpha=0.6)
    ax1.set_title(f'FOP-OPTICS (ARI={ari_fop:.3f})')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')

    if hdb_available:
        colors_h = plt.cm.tab10(np.linspace(0, 1, max(1, n_clusters_hdb)))
        for i, c in zip([l for l in set(labels_hdb) if l >= 0], colors_h):
            mask = labels_hdb == i
            ax2.scatter(X[mask, 0], X[mask, 1], c=[c], s=10, alpha=0.8, label=f'C{i}')
        noise_mask_h = labels_hdb == -1
        ax2.scatter(X[noise_mask_h, 0], X[noise_mask_h, 1], c='gray', marker='x', s=20, alpha=0.6)
        ax2.set_title(f'HDBSCAN (ARI={ari_hdb:.3f})')
    else:
        ax2.text(0.5, 0.5, 'HDBSCAN not installed', ha='center', va='center',
                transform=ax2.transAxes, fontsize=14)
        ax2.set_title('HDBSCAN (not available)')

    ax2.set_xlabel('x')
    ax2.set_ylabel('y')

    plt.tight_layout()
    plt.savefig("comparison_hdbscan.png", dpi=150, bbox_inches="tight")
    print("Saved comparison_hdbscan.png")
    plt.close()


def example_api_demo():
    """
    Demonstrate sklearn-compatible API.
    Shows that FOP_OPTICS can be used exactly like HDBSCAN.
    """
    print("=" * 60)
    print("Sklearn-Compatible API Demo")
    print("=" * 60)

    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.datasets import make_blobs

    X, y = make_blobs(n_samples=300, centers=4, random_state=42)

    # Pipeline with FOP_OPTICS (just like HDBSCAN)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('cluster', FOP_OPTICS(min_pts=10, c_num=4, mu=0.1)),
    ])
    labels = pipeline.fit_predict(X)

    print("Pipeline: StandardScaler → FOP_OPTICS")
    print(f"Labels shape: {labels.shape}")
    print(f"Unique clusters: {set(labels)}")
    print()

    # sklearn attributes
    model = pipeline.named_steps['cluster']
    print(f"Attributes available:")
    print(f"  .labels_           shape: {model.labels_.shape}")
    print(f"  .cluster_ordering_ shape: {model.cluster_ordering_.shape}")
    print(f"  .reachability_distances_ shape: {model.reachability_distances_.shape}")
    print(f"  .demarcation_points_ count: {len(model.demarcation_points_)}")
    print(f"  .lpp_set_ count: {len(model.lpp_set_)}")


if __name__ == "__main__":
    example_basic()
    example_uneven_density()
    example_comparison_hdbscan()
    example_api_demo()
    print("All examples completed successfully!")
