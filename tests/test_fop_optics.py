"""
Tests for FOP-OPTICS algorithm.

Validates key components:
- OPTICS ordering generation
- LPP detection
- DP determination (Algorithm 1)
- Noise recognition (Algorithm 2)
- Full pipeline on artificial datasets
"""

import numpy as np
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fop_optics.optics import optics_ordering
from fop_optics.fop_optics import FOP_OPTICS
from fop_optics.utils import normalize_to_01, k_nearest_neighbors
from fop_optics.data.datasets import make_ds1, make_gaussian500, make_ds5


class TestUtils:
    def test_normalize(self):
        vals = np.array([10.0, 20.0, 30.0])
        norm = normalize_to_01(vals)
        assert norm.shape == vals.shape
        assert np.all(np.isfinite(norm))

    def test_knn(self):
        X = np.array([[0, 0], [1, 0], [0, 1], [0, 2]])
        indices, dists = k_nearest_neighbors(X, k=2)
        assert indices.shape == (4, 2)
        assert dists.shape == (4, 2)


class TestOPTICS:
    def test_ordering_small(self):
        X = np.array([[0, 0], [0, 1], [0, 2], [5, 5], [5, 6]])
        ordering, rd = optics_ordering(X, min_pts=2, k_nn=3)
        assert len(ordering) == 5
        assert len(rd) == 5

    def test_ordering_valid_indices(self):
        X = np.random.randn(20, 2)
        ordering, rd = optics_ordering(X, min_pts=3, k_nn=6)
        assert set(ordering) == set(range(20))


class TestFOPOPTICS:
    def test_fit_ds1(self):
        X, y = make_ds1(random_state=42)
        model = FOP_OPTICS(min_pts=15, c_num=7, mu=0.1)
        labels = model.fit_predict(X)
        assert len(labels) == len(X)
        n_clusters = len([l for l in set(labels) if l >= 0])
        assert 5 <= n_clusters <= 8, f"Expected ~7 clusters, got {n_clusters}"

    def test_fit_gaussian500(self):
        X, y = make_gaussian500(random_state=42)
        model = FOP_OPTICS(min_pts=15, c_num=5, mu=0.1)
        labels = model.fit_predict(X)
        n_clusters = len([l for l in set(labels) if l >= 0])
        assert 4 <= n_clusters <= 6

    def test_fit_ds5(self):
        X, y = make_ds5(random_state=42)
        model = FOP_OPTICS(min_pts=15, c_num=4, mu=0.0)
        labels = model.fit_predict(X)
        n_clusters = len([l for l in set(labels) if l >= 0])
        assert n_clusters >= 3

    def test_demarcation_points(self):
        X, y = make_ds1(random_state=42)
        model = FOP_OPTICS(min_pts=15, c_num=7, mu=0.1)
        model.fit(X)
        assert len(model.demarcation_points_) >= 1
        for dp in model.demarcation_points_:
            assert 'order' in dp
            assert 'rd' in dp
            assert np.isfinite(dp['rd']), "DP RD should be finite"

    def test_lpp_found(self):
        X, y = make_ds1(random_state=42)
        model = FOP_OPTICS(min_pts=15, c_num=7, mu=0.1)
        model.fit(X)
        assert len(model.lpp_set_) > 0, "Should find LPPs"
        for lpp in model.lpp_set_:
            assert np.isfinite(lpp['rd']), "LPP RD should be finite"
