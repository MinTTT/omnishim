"""dbscan.DBSCAN, using the optional dbscan package with a scikit-learn fallback."""
from __future__ import annotations

import numpy as np

try:
    from dbscan import DBSCAN
except ImportError:
    def DBSCAN(X, eps=0.5, min_samples=5):
        from sklearn.cluster import DBSCAN as _DBSCAN
        fit = _DBSCAN(eps=eps, min_samples=min_samples).fit(X)
        core = np.zeros(len(X), dtype=bool)
        core[fit.core_sample_indices_] = True
        return fit.labels_, core
