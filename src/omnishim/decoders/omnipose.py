"""omnishim.decoders.omnipose - Omnipose (Eikonal) mask reconstruction.

This is the ported body of the vendored OmniCellposeModel._compute_masks: given
the network planes it builds the foreground (hysteresis on the predicted
distance field for tier-2 checkpoints, on cellprob for tier-1 ones), then runs
omnishim.masks.compute_masks (divergence rescaling, suppressed Euler
integration, skeleton/DBSCAN clustering, flow-error QC).

Tier semantics
--------------
tier 1  nout=3  flows + cellprob only; a pseudo distance field is derived from
                the thresholded foreground with an exact Euclidean transform.
tier 2  nout=5  the network predicts dist and bd as well; reconstruction
                thresholds the predicted distance field directly.

"foreground" selects where the hysteresis seed comes from on tier-2
checkpoints: "dist" (paper-faithful, default) or "cellprob" (ablation).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch

from ..core.registry import decoders
from ..core.types import DecoderOutput
from .base import Decoder, ReconstructContext, resize_plane


@decoders.register("omnipose", aliases=("omni", "eikonal", "omnipose_eikonal"),
                   family="omnipose", tiers=(1, 2, 3))
class OmniposeDecoder(Decoder):
    """Eikonal (Omnipose) reconstruction."""

    name = "omnipose"
    family = "omnipose"
    tiers = (1, 2, 3)
    requires_dist = False
    default_params: Dict[str, Any] = {
        "mask_threshold": None,
        "niter": None,
        "flow_threshold": None,
        "cluster": False,
        "diam_threshold": 12.0,
        "eps": None,
        "min_samples": 5,
        "suppress": None,
        "interp": True,
        "use_hysteresis": True,
        "foreground": "dist",
    }

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _hysteresis(plane: np.ndarray, low: float, high: float,
                    device: torch.device) -> np.ndarray:
        from ..utils import hysteresis_threshold
        tensor = torch.as_tensor(np.asarray(plane), dtype=torch.float32)
        if device.type == "cuda":
            tensor = tensor.to(device)
        return hysteresis_threshold(tensor[None, None], low, high).squeeze().cpu().numpy()

    def _foreground(self, cellprob: np.ndarray, mask_threshold: float,
                    device: torch.device) -> np.ndarray:
        if self.params.get("use_hysteresis", True):
            return self._hysteresis(cellprob, mask_threshold - 1, mask_threshold, device)
        return np.asarray(cellprob) > mask_threshold

    # -- reconstruction ---------------------------------------------------
    def reconstruct(self, planes: Dict[str, np.ndarray],
                    ctx: ReconstructContext) -> DecoderOutput:
        from ..masks import compute_masks
        from ..utils import edt

        dP = np.ascontiguousarray(planes["flows"])
        cellprob = np.asarray(planes["cellprob"])
        dist = planes.get("dist")
        bd = planes.get("bd")

        flow_threshold = self.params.get("flow_threshold")
        if flow_threshold is None:
            flow_threshold = ctx.flow_threshold
        niter = self.params.get("niter")
        if niter is None:
            niter = ctx.niter

        if dist is not None:
            # tier 2+: the network predicted the distance field and boundaries
            dist = np.ascontiguousarray(resize_plane(dist, cellprob.shape))
            if bd is not None:
                bd = np.ascontiguousarray(resize_plane(bd, cellprob.shape))
            mask_threshold = self.params.get("mask_threshold")
            if mask_threshold is None:
                mask_threshold = 0.0   # dist > 0 inside cells by convention
            nclasses = 4
            if self.params.get("foreground", "dist") == "cellprob":
                # ablation: foreground from cellprob, dist only for geometry
                iscell = self._foreground(cellprob, ctx.cellprob_threshold, ctx.device)
            else:
                iscell = None          # compute_masks thresholds dist itself
        else:
            # tier 1: no dist head -> hysteresis on cellprob logits, then an
            # exact Euclidean distance transform of the foreground
            mask_threshold = self.params.get("mask_threshold")
            if mask_threshold is None:
                mask_threshold = ctx.cellprob_threshold
            iscell = self._foreground(cellprob, mask_threshold, ctx.device)
            dist = edt(iscell.astype(np.int32))
            bd = None
            nclasses = 2

        out = compute_masks(
            dP, dist, bd=bd, iscell=iscell,
            niter=niter,
            mask_threshold=mask_threshold,
            flow_threshold=flow_threshold,
            interp=self.params.get("interp", True),
            cluster=self.params.get("cluster", False),
            min_size=ctx.min_size,
            max_size=ctx.max_size,
            use_gpu=(ctx.device.type == "cuda"),
            device=ctx.device,
            nclasses=nclasses,
            eps=self.params.get("eps"),
            suppress=self.params.get("suppress"),
            diam_threshold=self.params.get("diam_threshold", 12.0),
        )
        return DecoderOutput(
            masks=np.asarray(out.masks),
            bounds=getattr(out, "bounds", None),
            iscell=None if getattr(out, "iscell", None) is None else np.asarray(out.iscell),
            extras={"dist": np.asarray(dist),
                    "bd": None if bd is None else np.asarray(bd)},
        )
