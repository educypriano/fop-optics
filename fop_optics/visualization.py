"""
Visualization utilities for FOP-OPTICS.

Provides functions to plot reachability-plots and cluster visualizations
similar to Figures 4, 5, 6, 8, and 9 in Tang et al. (2021).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from typing import Optional, List


def plot_reachability(
    reach_dist: np.ndarray,
    labels: Optional[np.ndarray] = None,
    dp_set: Optional[List[dict]] = None,
    lpp_set: Optional[List[dict]] = None,
    ax: Optional[plt.Axes] = None,
    figsize: tuple = (14, 5),
    title: str = "FOP-OPTICS Reachability Plot",
) -> plt.Axes:
    """
    Plot the reachability-distance graph (Cluster-Ordering visualization).

    Similar to Fig. 4 in Tang et al. (2021).

    Parameters
    ----------
    reach_dist : np.ndarray
        Reachability-distances in cluster-ordering.
    labels : np.ndarray or None
        Cluster labels for each point in the ordering (if available).
    dp_set : list of dict or None
        Demarcation Points to mark on the plot.
    lpp_set : list of dict or None
        Local Peak Points to mark.
    ax : matplotlib Axes or None
        Axes to plot on (creates new figure if None).
    figsize : tuple
        Figure size.
    title : str
        Plot title.

    Returns
    -------
    ax : matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    n = len(reach_dist)
    x = np.arange(n)

    # Plot reachability bars
    finite_mask = np.isfinite(reach_dist)
    inf_mask = ~finite_mask

    if labels is not None:
        unique_labels = sorted(set(labels) - {-1})
        colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(unique_labels))))
        for lbl, color in zip(unique_labels, colors):
            mask = labels == lbl
            ax.bar(x[mask], reach_dist[mask], color=color, width=1.0,
                   label=f'Cluster {lbl}')
        # Noise points
        if -1 in labels:
            noise_mask = labels == -1
            ax.bar(x[noise_mask], reach_dist[noise_mask],
                   color='gray', width=1.0, alpha=0.5, label='Noise')
    else:
        ax.bar(x[finite_mask], reach_dist[finite_mask],
               color='steelblue', width=1.0)

    # Mark INF as tall bars
    if np.any(inf_mask):
        max_val = np.max(reach_dist[finite_mask]) if np.any(finite_mask) else 1
        ax.bar(x[inf_mask], max_val * 1.1, color='lightgray', width=1.0, alpha=0.3)

    # Mark Demarcation Points
    if dp_set is not None:
        for dp in dp_set:
            ax.axvline(x=dp['order'], color='red', linestyle='--', linewidth=2,
                       alpha=0.8)
            ax.annotate(f"DP\n({dp['rd']:.3f})",
                        xy=(dp['order'], dp['rd']),
                        xytext=(dp['order'] + 5, dp['rd'] * 1.1),
                        fontsize=8, color='red',
                        arrowprops=dict(arrowstyle='->', color='red', lw=0.8))

    # Mark Local Peak Points
    if lpp_set is not None:
        for lpp in lpp_set:
            ax.plot(lpp['order'], lpp['rd'], 'o',
                    color='orange', markersize=6, markeredgecolor='darkorange',
                    markeredgewidth=1)

    ax.set_xlabel('Cluster-Ordering Index')
    ax.set_ylabel('Reachability-Distance')
    ax.set_title(title)
    if labels is not None:
        ax.legend(fontsize=8, loc='upper right')

    return ax


def plot_clusters_2d(
    X: np.ndarray,
    labels: np.ndarray,
    ax: Optional[plt.Axes] = None,
    figsize: tuple = (8, 6),
    title: str = "FOP-OPTICS Clustering Result",
    dim_indices: tuple = (0, 1),
) -> plt.Axes:
    """
    Scatter plot of clustered data in 2D.

    Points colored by cluster label; noise shown in gray.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Data matrix.
    labels : np.ndarray
        Cluster labels (-1 = noise).
    ax : matplotlib Axes or None
    figsize : tuple
    title : str
    dim_indices : tuple
        Which two dimensions to plot (for high-dimensional data).

    Returns
    -------
    ax : matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    d1, d2 = dim_indices
    unique_labels = sorted(set(labels))
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(unique_labels))))

    for lbl, color in zip(unique_labels, colors):
        mask = labels == lbl
        if lbl == -1:
            ax.scatter(X[mask, d1], X[mask, d2], c='gray', marker='x',
                       s=30, alpha=0.6, label='Noise')
        else:
            ax.scatter(X[mask, d1], X[mask, d2], c=[color], marker='o',
                       s=20, alpha=0.8, label=f'Cluster {lbl}')

    ax.set_xlabel(f'Dimension {d1 + 1}')
    ax.set_ylabel(f'Dimension {d2 + 1}')
    ax.set_title(title)
    ax.legend(fontsize=8, loc='best')

    return ax


def plot_complete_analysis(
    X: np.ndarray,
    ordering: np.ndarray,
    reach_dist: np.ndarray,
    labels: np.ndarray,
    dp_set: Optional[List[dict]] = None,
    lpp_set: Optional[List[dict]] = None,
    figsize: tuple = (14, 10),
    dim_indices: tuple = (0, 1),
) -> plt.Figure:
    """
    Complete visualization: reachability plot + 2D cluster plot.

    Similar to combined Figs 4 & 8 in Tang et al. (2021).
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)

    # Get labels in ordering order for reachability plot
    labels_ordered = labels[ordering] if len(labels) == len(ordering) else None

    plot_reachability(reach_dist, labels=labels_ordered,
                     dp_set=dp_set, lpp_set=lpp_set, ax=ax1,
                     title='Reachability Plot with Demarcation Points')

    plot_clusters_2d(X, labels, ax=ax2,
                     title='FOP-OPTICS Clustering Result',
                     dim_indices=dim_indices)

    plt.tight_layout()
    return fig
