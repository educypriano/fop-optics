"""Artificial datasets from Tang et al. (2021) for FOP-OPTICS testing.

Available datasets:
- make_ds1: 7 well-separated clusters, 788 points
- make_gaussian500: 5 varying-density clusters, 500 points
- make_ds2: 9 arbitrary-shaped clusters with noise, 3000 points
- make_ds3: 8 clusters with varied density + noise, 10000 points
- make_ds5: 4 clusters with density ratio 1:5:10:20, 7200 points
- load_artificial_dataset: load by name
"""

from .datasets import (
    make_ds1,
    make_gaussian500,
    make_ds2,
    make_ds3,
    make_ds5,
    load_artificial_dataset,
)

__all__ = [
    "make_ds1",
    "make_gaussian500",
    "make_ds2",
    "make_ds3",
    "make_ds5",
    "load_artificial_dataset",
]
