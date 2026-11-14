"""omnishim.decoders.base - the decoder half of the pipeline.

A *decoder* turns prediction planes (flow_y, flow_x, cellprob and optionally
dist/bd) into an instance mask. Swapping the decoder is how the package
supports both Omnipose-style Eikonal reconstruction and Cellpose-style heat
flow dynamics on the same network output.

Adding a decoder is a matter of subclassing :class:Decoder and registering the
class with :data:omnishim.core.registry.decoders.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
import torch

from ..core.types import DecoderOutput

logger = logging.getLogger("omnishim.decoders")


def tier_for_nout(nout: Optional[int]) -> Optional[int]:
    """Omnipose tier implied by a channel count (3 -> tier 1, 5 -> tier 2)."""
    if nout is None:
        return None
    return max(1, int(nout) - 2)


def resize_plane(plane: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Resize a 2-D plane to shape=(Ly, Lx) (used when rescale changed geometry)."""
    plane = np.asarray(plane)
    if plane.shape[-2:] == tuple(int(s) for s in shape):
        return plane
    try:
        from cellpose import transforms
        return transforms.resize_image(plane, Ly=int(shape[0]), Lx=int(shape[1]),
                                       no_channels=True)
    except Exception:  # pragma: no cover - fallback without cellpose
        from scipy.ndimage import zoom
        zy = shape[0] / plane.shape[-2]
        zx = shape[1] / plane.shape[-1]
        return zoom(plane.astype(np.float32), (zy, zx), order=1)


@dataclass
class ReconstructContext:
    """Per-call reconstruction settings handed to a decoder.

    The split mirrors cellpose's eval() arguments (thresholds, niter, sizes)
    plus the fallbacks a concrete decoder may need.
    """

    shape: Tuple[int, int] = (0, 0)
    cellprob_threshold: float = 0.0
    flow_threshold: float = 0.4
    niter: Optional[int] = None
    min_size: int = 15
    max_size: Optional[int] = None
    nclasses: int = 2
    tier: Optional[int] = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    extras: Dict[str, Any] = field(default_factory=dict)

    def replace(self, **kwargs: Any) -> "ReconstructContext":
        return replace(self, **kwargs)


class Decoder:
    """Base class for mask reconstruction.

    Attributes
    ----------
    name:
        Registry key.
    family:
        "omnipose" (Eikonal) or "cellpose" (heat flow) - informational.
    tiers:
        Checkpoint tiers this decoder is designed for (1, 2, 3).
    requires_dist:
        True when the decoder needs the predicted distance plane ("dist").
    default_params:
        Reconstruction defaults, merged with the constructor kwargs.
    """

    name: ClassVar[str] = ""
    family: ClassVar[str] = "omnipose"
    tiers: ClassVar[tuple] = (1,)
    requires_dist: ClassVar[bool] = False
    default_params: ClassVar[Dict[str, Any]] = {}

    def __init__(self, **params: Any):
        self.params: Dict[str, Any] = dict(self.default_params)
        self.params.update(params)

    # -- parameter handling ----------------------------------------------
    def configure(self, **params: Any) -> "Decoder":
        """Update params in place and return self (chainable)."""
        self.params.update(params)
        return self

    def with_params(self, **params: Any) -> "Decoder":
        """Return a copy with params applied."""
        clone = type(self)(**{**self.params, **params})
        return clone

    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    # -- reconstruction ---------------------------------------------------
    def supports(self, tier: Optional[int]) -> bool:
        return tier is None or int(tier) in tuple(int(t) for t in self.tiers)

    def reconstruct(self, planes: Dict[str, np.ndarray],
                    ctx: ReconstructContext) -> DecoderOutput:
        """Turn planes into an instance mask."""
        raise NotImplementedError

    # -- introspection ----------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "tiers": list(self.tiers),
            "requires_dist": self.requires_dist,
            "params": dict(self.params),
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


def slice_planes(planes: Dict[str, np.ndarray], index: int) -> Dict[str, np.ndarray]:
    """Select image index from batched planes (batch axis as produced by encoders)."""
    out: Dict[str, np.ndarray] = {}
    for key, value in planes.items():
        if value is None:
            out[key] = None
            continue
        arr = np.asarray(value)
        if key == "flows" and arr.ndim == 4:        # (2, batch, Ly, Lx)
            out[key] = np.ascontiguousarray(arr[:, index])
        elif arr.ndim == 3:                          # (batch, Ly, Lx)
            out[key] = np.ascontiguousarray(arr[index])
        else:
            out[key] = arr
    return out
