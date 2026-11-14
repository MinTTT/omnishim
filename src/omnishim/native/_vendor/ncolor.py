"""ncolor helpers, using the optional compiled ncolor package when installed.

ncolor is a C++ extension, so it cannot be vendored as source. Native train and inference
paths only need format_labels with its defaults, which the fallback reproduces: background
stays 0 (a negative minimum becomes background) and cells are numbered 1..N in ascending
source order, as int32. Anything else raises instead of silently differing.
"""
from __future__ import annotations

import numpy as np

try:
    import ncolor as _ncolor
except ImportError:
    _ncolor = None


def _missing(name):
    return ImportError(f"{name} needs the optional ncolor package: pip install ncolor")


def format_labels(labels, clean=False, min_area=9, despur=False, verbose=False, background=None,
                  ignore=False, first_seen=False, **kwargs):
    if _ncolor is not None:
        return _ncolor.format_labels(labels, clean=clean, min_area=min_area, despur=despur, verbose=verbose,
                                     background=background, ignore=ignore, first_seen=first_seen, **kwargs)
    if clean or despur or ignore or first_seen or background is not None or kwargs:
        raise _missing("format_labels with non-default options")
    arr = np.ascontiguousarray(labels)
    if arr.size == 0:
        return arr.astype(np.int32)
    if arr.dtype.kind == "f":
        arr = np.trunc(arr)
    uniq, inverse = np.unique(arr, return_inverse=True)
    codes = np.asarray(inverse).reshape(arr.shape).astype(np.int32)
    return codes + 1 if uniq[0] > 0 else codes


def expand_labels(label_image, *args, **kwargs):
    if _ncolor is None:
        raise _missing("expand_labels (affinity segmentation)")
    return _ncolor.expand_labels(label_image, *args, **kwargs)


def label(*args, **kwargs):
    if _ncolor is None:
        raise _missing("label")
    return _ncolor.label(*args, **kwargs)
