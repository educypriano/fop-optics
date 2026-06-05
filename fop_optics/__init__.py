"""
FOP-OPTICS: Finding of the Ordering Peaks Based on OPTICS.

An improved OPTICS clustering algorithm for discovering clusters with uneven densities.
Based on: Tang et al. (2021) - Intelligent Data Analysis 25, 1453-1471.

The API is designed to be compatible with scikit-learn and similar to HDBSCAN:

    from fop_optics import FOP_OPTICS
    model = FOP_OPTICS(min_pts=5, c_num=None, mu=0.2)
    labels = model.fit_predict(X)
"""

from .fop_optics import FOP_OPTICS
from . import utils, optics, visualization

__version__ = "1.0.0"
__all__ = ["FOP_OPTICS", "utils", "optics", "visualization"]
