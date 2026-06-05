# FOP-OPTICS

**Finding of the Ordering Peaks Based on OPTICS**

An improved OPTICS clustering algorithm for discovering clusters with uneven densities.

> Tang et al., "An improved OPTICS clustering algorithm for discovering clusters with
> uneven densities", *Intelligent Data Analysis* 25 (2021) 1453–1471.
> DOI: [10.3233/IDA-205497](https://doi.org/10.3233/IDA-205497)

## Why FOP-OPTICS?

Most density-based clustering algorithms (DBSCAN, OPTICS, HDBSCAN) have a **fixed eps**
parameter for all clusters. When datasets have uneven densities, a single eps value cannot
correctly separate dense and sparse clusters simultaneously.

FOP-OPTICS solves this by:

1. **Adaptive eps per cluster** — Each cluster gets its own eps value via *Demarcation Points*
   (DP), automatically determined from the reachability plot
2. **Automatic cluster count** — Determines optimal number of clusters from peak analysis
3. **Better noise recognition** — Uses density-mutation detection (parameter µ)
4. **k-NN optimization** — Reduces time complexity from O(n²) to approximately O(n)

## Drop-in Replacement for HDBSCAN

The API is designed to be compatible with HDBSCAN/scikit-learn:

```python
# Before: using HDBSCAN
from hdbscan import HDBSCAN
clusterer = HDBSCAN(min_cluster_size=5)
labels = clusterer.fit_predict(X)

# After: using FOP-OPTICS
from fop_optics import FOP_OPTICS
clusterer = FOP_OPTICS(min_pts=5, mu=0.2)
labels = clusterer.fit_predict(X)
```

## Installation

```bash
pip install fop-optics
```

Or from source:

```bash
git clone https://github.com/your-org/fop-optics.git
cd fop-optics
pip install -e .
```

## Quick Start

```python
import numpy as np
from fop_optics import FOP_OPTICS

# Generate sample data
rng = np.random.RandomState(42)
X = np.vstack([
    rng.randn(100, 2) + [0, 0],
    rng.randn(100, 2) + [5, 0],
    rng.randn(100, 2) + [0, 5],
])

# Fit and predict
model = FOP_OPTICS(min_pts=10, c_num=3, mu=0.2)
labels = model.fit_predict(X)

print(f"Clusters found: {len(set(labels)) - (1 if -1 in labels else 0)}")
print(f"Noise points: {np.sum(labels == -1)}")
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_pts` | 5 | Minimum points to form a core point. Range [5, 50]. |
| `c_num` | `None` | Number of clusters. If `None`, estimated automatically. |
| `mu` | 0.2 | Noise control rate (0.0 = no noise detection). |
| `alpha` | 2.0 | Exponent for SLPP/DC/IC influence in DP selection. |
| `gamma` | `min_pts * 2` | Local neighbor radius for peak finding. |
| `k_nn` | `min_pts * 2` | k-NN for OPTICS optimization. |
| `eps` | `None` | OPTICS max radius (auto if `None`). |
| `metric` | `'euclidean'` | Distance metric. |

## Attributes

| Attribute | Description |
|-----------|-------------|
| `labels_` | Cluster labels (-1 = noise) |
| `cluster_ordering_` | OPTICS cluster-ordering indices |
| `reachability_distances_` | Reachability-distances for ordering |
| `demarcation_points_` | List of DPs (each with `order` and `rd`) |
| `lpp_set_` | Local Peak Points found |

## Comparison with HDBSCAN

| Feature | FOP-OPTICS | HDBSCAN |
|---------|-----------|---------|
| Adaptive eps per cluster | ✅ Automatic via DP | ❌ Single eps |
| Uneven density handling | ✅ Excellent | ⚠️ Moderate |
| Noise detection | ✅ Density-mutation (µ) | ✅ Via outlier scores |
| Automatic cluster count | ✅ From reachability peaks | ❌ User-provided |
| Time complexity | ~O(n) with k-NN | O(n log n) |
| Parameter sensitivity | Low (defaults work well) | Medium |

## Running the Examples

```bash
cd fop-optics
python example.py
```

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## Project Structure

```
fop-optics/
├── fop_optics/          # Main package
│   ├── __init__.py
│   ├── fop_optics.py    # FOP-OPTICS algorithm (Algorithms 1 & 2)
│   ├── optics.py        # Classic OPTICS with k-NN optimization
│   ├── utils.py         # Distance functions, normalization (Eq. 7)
│   └── visualization.py # Plotting utilities
├── tests/               # Unit tests
├── data/                # Artificial dataset generators
├── example.py           # Usage examples
├── setup.py             # Installation script
├── pyproject.toml
└── README.md
```

## Citation

```bibtex
@article{tang2021improved,
  title={An improved OPTICS clustering algorithm for discovering clusters with uneven densities},
  author={Tang, Chunhua and Wang, Han and Wang, Zhiwen and Zeng, Xiangkun and Yan, Huaran and Xiao, Yingjie},
  journal={Intelligent Data Analysis},
  volume={25},
  number={6},
  pages={1453--1471},
  year={2021},
  publisher={IOS Press}
}
```

## License

MIT
