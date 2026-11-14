"""edt.edt, using the optional LGPL edt package when installed.

The fallback keeps its semantics: a pixel's distance is to the nearest pixel with a
different label (not only to background), and the image border is not a boundary.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects

try:
    import edt as _edt
except ImportError:
    _edt = None


def edt(data, parallel=1, **kwargs):
    if _edt is not None:
        return _edt.edt(data, parallel=parallel, **kwargs)
    data = np.asarray(data)
    out = np.zeros(data.shape, dtype=np.float32)
    labels, inverse = np.unique(data, return_inverse=True)
    index = inverse.reshape(data.shape) + 1
    for i, slc in enumerate(find_objects(index)):
        if slc is None or labels[i] == 0:
            continue
        grown = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, n)) for s, n in zip(slc, data.shape))
        inside = index[grown] == i + 1
        if inside.all():
            out[grown][inside] = np.inf
            continue
        out[grown][inside] = distance_transform_edt(inside)[inside]
    return out
