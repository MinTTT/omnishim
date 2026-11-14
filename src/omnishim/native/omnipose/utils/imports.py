# Modified by omnishim: vendored imports; see VENDORED.json and tools/vendor_native.py.
"""Centralized imports for the utils subpackage (Layer 0).

Layer 0: no omnipose deps — only stdlib, third-party, and ocdkit.
"""

import numpy as np
import torch

from scipy.ndimage import (
    binary_dilation,
    label,
    binary_fill_holes,
)

import fastremap

from omnishim.native._vendor.ocdkit.io import Result
from omnishim.native._vendor.ocdkit.array import get_module
from omnishim.native._vendor.ocdkit.array.spatial import kernel_setup, get_neighbors, get_neigh_inds
