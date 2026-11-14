"""omnishim.decoders.cellpose - Cellpose heat-flow mask reconstruction.

Same interface as the omnipose decoder, but the masks come from cellpose's
histogram-of-final-positions dynamics. Useful as the control arm when comparing
reconstruction algorithms on the same backbone/planes, and as the fallback for
checkpoints trained with cellpose's heat-diffusion targets.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..core.registry import decoders
from ..core.types import DecoderOutput
from .base import Decoder, ReconstructContext


@decoders.register("cellpose", aliases=("heatflow", "cellpose_heatflow", "dynamics"),
                   family="cellpose", tiers=(1,))
class CellposeDecoder(Decoder):
    """Cellpose heat-flow reconstruction (cellpose.dynamics)."""

    name = "cellpose"
    family = "cellpose"
    tiers = (1,)
    requires_dist = False
    default_params: Dict[str, Any] = {
        "max_size_fraction": 0.4,
        "niter_default": 200,
    }

    def reconstruct(self, planes: Dict[str, np.ndarray],
                    ctx: ReconstructContext) -> DecoderOutput:
        from cellpose import dynamics

        niter = ctx.niter
        if niter is None:
            niter = int(self.params.get("niter_default", 200))

        flows = np.ascontiguousarray(planes["flows"])
        cellprob = np.asarray(planes["cellprob"])
        try:
            masks = dynamics.resize_and_compute_masks(
                flows, cellprob,
                niter=niter,
                cellprob_threshold=ctx.cellprob_threshold,
                flow_threshold=ctx.flow_threshold,
                min_size=ctx.min_size,
                max_size_fraction=ctx.extras.get(
                    "max_size_fraction", self.params.get("max_size_fraction", 0.4)),
                device=ctx.device,
            )
        except TypeError:  # pragma: no cover - older cellpose signatures
            masks = dynamics.resize_and_compute_masks(
                flows, cellprob,
                niter=niter,
                cellprob_threshold=ctx.cellprob_threshold,
                flow_threshold=ctx.flow_threshold,
                min_size=ctx.min_size,
            )
        return DecoderOutput(masks=np.asarray(masks))
