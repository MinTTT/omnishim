"""Decoders that run the vendored Cellpose 3 and Omnipose reconstruction code unchanged.

The existing "cellpose" and "omnipose" decoders stay as they are, because v3/v4 results depend on
them. Vendored code is imported on first use so importing omnishim stays cheap.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..core.registry import decoders
from ..core.types import DecoderOutput
from ..native.common import cellpose3_precision
from .base import Decoder, ReconstructContext


@decoders.register("cellpose3_native", aliases=("cp3_native",), family="native", tiers=(1,))
class Cellpose3NativeDecoder(Decoder):
    """cellpose.dynamics.resize_and_compute_masks from Cellpose 3.1.1.2."""

    name = "cellpose3_native"
    family = "native"
    tiers = (1,)
    requires_dist = False
    default_params: Dict[str, Any] = {"niter_default": 200, "max_size_fraction": 0.4, "interp": True}

    @cellpose3_precision
    def reconstruct(self, planes: Dict[str, np.ndarray], ctx: ReconstructContext) -> DecoderOutput:
        from ..native.cellpose3 import dynamics

        cellprob = planes["cellprob"]
        shape = tuple(int(s) for s in ctx.shape)
        resize = None if not all(shape) or tuple(cellprob.shape[-2:]) == shape else list(shape)
        niter = ctx.niter if ctx.niter is not None else self.params["niter_default"]
        masks = dynamics.resize_and_compute_masks(
            planes["flows"], cellprob, niter=niter,
            cellprob_threshold=ctx.cellprob_threshold, flow_threshold=ctx.flow_threshold,
            interp=ctx.extras.get("interp", self.params["interp"]), resize=resize, min_size=ctx.min_size,
            max_size_fraction=ctx.extras.get("max_size_fraction", self.params["max_size_fraction"]),
            device=ctx.device)
        return DecoderOutput(masks=masks)


@decoders.register("omnipose_native", aliases=("omni_native",), family="native", tiers=(1, 2, 3))
class OmniposeNativeDecoder(Decoder):
    """omnipose.core.compute_masks from Omnipose 2.0.0, with the pre-step from its model eval.

    Needs the predicted distance plane, so a 3-channel flow+cellprob network cannot use it.
    """

    name = "omnipose_native"
    family = "native"
    tiers = (1, 2, 3)
    requires_dist = True
    default_params: Dict[str, Any] = {"flow_factor": 5.0, "cluster": False, "interp": True}

    def reconstruct(self, planes: Dict[str, np.ndarray], ctx: ReconstructContext) -> DecoderOutput:
        dist = planes.get("dist")
        if dist is None:
            raise ValueError("omnipose_native needs a predicted 'dist' plane; this network does not have one")
        import torch

        from ..native.omnipose import core
        from ..native.omnipose.core.steps import follow_flows_batch
        from ..native.omnipose.transforms.imports import hysteresis_threshold

        flows = np.asarray(planes["flows"], dtype=np.float32)
        dist = np.asarray(dist, dtype=np.float32)
        kw: Dict[str, Any] = dict(self.params)
        kw.update(mask_threshold=ctx.cellprob_threshold, flow_threshold=ctx.flow_threshold,
                  min_size=ctx.min_size, max_size=ctx.max_size, rescale_factor=1.0, omni=True,
                  use_gpu=ctx.device.type != "cpu", device=ctx.device,
                  nclasses=ctx.nclasses if ctx.nclasses > 2 else flows.shape[0] + 2)
        kw.update(ctx.extras.get("mask_kw") or {})
        kw.pop("niter", None)
        threshold = kw["mask_threshold"]
        suppress = kw.get("suppress")
        if suppress is None:
            suppress = kw.get("omni", True) and not kw.get("affinity_seg", False)
        dim = flows.shape[0]

        # models/eval.py, the batched GPU pre-step, for a batch of one
        dP_t = torch.as_tensor(flows, device=ctx.device)[None]
        dist_t = torch.as_tensor(dist, device=ctx.device)[None]
        iscell = hysteresis_threshold(dist_t[:, None], threshold - 1, threshold).squeeze(1)
        foreground = dist_t[iscell]
        extra: Dict[str, Any] = {"iscell": iscell[0].cpu().numpy(), "p": None}
        if foreground.numel() > 0:
            # upstream always estimates niter here; an explicit request from the caller is honoured
            niter = int(ctx.niter) if ctx.niter else int(2 * (dim + 1) * foreground.mean().item())
            p = follow_flows_batch(dP_t / 5.0, niter, omni=kw.get("omni", True), suppress=suppress)
            extra["p"] = p[0].cpu().numpy()
        kw.update(dim=dim, bd=planes.get("bd"))
        out = core.compute_masks(flows, dist, **kw, **extra)
        return DecoderOutput(masks=np.asarray(out[0], dtype=np.int32), bounds=out[3], iscell=extra["iscell"],
                             extras={"p": out[1], "affinity": out[4]})
