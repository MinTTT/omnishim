# Modified by omnishim: integration patches; see VENDORED.json.
"""Common third-party imports shared across ocdkit modules."""

import numpy as np
import torch
try:
    import dask.array as da
except ImportError:  # omnishim: dask optional
    class _NoDask:
        class Array:
            pass
    da = _NoDask()
import fastremap

__all__ = ['np', 'torch', 'da', 'fastremap']
