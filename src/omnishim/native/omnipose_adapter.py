"""Omnipose model whose mask step goes through the omnishim decoder registry."""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np

from ..core.errors import CheckpointError
from ..core.types import ModelInfo
from ..decoders.base import ReconstructContext
from .common import align_mask, as_images, resolve_device, spatial_shape, validate_niter
from .omnipose.models import OmniModel


class OmniposeNative:
    """Upstream OmniModel run with compute_masks=False, then one decoder call per image.

    Images are processed one at a time so a mask never depends on which other images shared the
    batch (upstream derives one iteration count from a whole batch). diameter None or 0 means no
    rescale; a positive value rescales by diam_mean / diameter.
    """

    native_family = "omnipose"

    def __init__(self, info: ModelInfo, *, decoder: Any, gpu: bool = False, device: Any = None):
        if not getattr(decoder, "requires_dist", False):
            raise CheckpointError(
                f"decoder {getattr(decoder, 'name', decoder)!r} cannot reconstruct Omnipose U-Net output: "
                "this network predicts flows, dist and bd, without a cellprob plane. Use omnipose_native.")
        self.info = info
        self.decoder = decoder
        from ..encoders.unet import OmniposeUNetEncoder
        self.encoder = OmniposeUNetEncoder(nout=info.nout, device=resolve_device(gpu, device), nchan=int(info.extra.get("nchan", 2)))
        self.last_omni_aux: list = []
        self.mask_shape_adjusted = 0
        self.device = resolve_device(gpu, device)
        nout = int(info.nout or 4)
        # the network head has nclasses + dim - 1 channels
        self.model = OmniModel(gpu=self.device.type != "cpu", device=self.device,
                               pretrained_model=os.fspath(info.path), omni=True,
                               nchan=int(info.extra.get("nchan", 2)), nclasses=nout - 1)
        # Upstream CPU loading swallows failures: enforce a complete compatible state here.
        import torch
        self.model.net.load_state_dict(torch.load(info.path, map_location=self.device, weights_only=True), strict=True)
        self.encoder.net = self.model.net
        self.diam_mean = float(getattr(self.model, "diam_mean", 30.0))
        self.nclasses = int(self.model.nclasses)

    @property
    def net(self) -> Any:
        return self.model.net

    def eval(self, x: Any, channels: Any = (0, 0), diameter: Any = None, cellprob_threshold: Any = None,
             mask_threshold: Any = None, flow_threshold: Any = None, min_size: Any = None, niter: Any = None,
             rescale: Any = None, **kwargs: Any):
        """mask_threshold is Omnipose's name for the shared cellprob_threshold argument."""
        options = dict(self.decoder.params)
        niter = validate_niter(niter if niter is not None else options.pop("niter", None))
        options.pop("niter", None)
        threshold_default = options.pop("mask_threshold", options.pop("cellprob_threshold", 0.0))
        default_flow = options.pop("flow_threshold", 0.4)
        default_min = options.pop("min_size", 15)
        flow_threshold = default_flow if flow_threshold is None else flow_threshold
        min_size = default_min if min_size is None else min_size
        if kwargs.get("resample") is False:
            raise ValueError("Native Omnipose requires resample=True; resample=False returns scaled geometry upstream")
        if kwargs.get("do_3D") or kwargs.get("stitch_threshold", 0) > 0:
            raise ValueError("Native model adapters currently support 2-D inference only; 3-D/stitching is not implemented")
        if "rescale_factor" in kwargs:
            if rescale is not None:
                raise ValueError("pass either rescale or rescale_factor, not both")
            rescale = kwargs.pop("rescale_factor")
        threshold = mask_threshold if mask_threshold is not None else cellprob_threshold
        threshold = float(threshold_default) if threshold is None else float(threshold)
        rescale_factor = rescale
        if rescale_factor is None and diameter is not None and float(diameter) > 0:
            rescale_factor = self.diam_mean / float(diameter)
        kwargs = {**options, **kwargs}
        kwargs.pop("progress", None)
        kwargs.pop("show_progress", None)
        kwargs.pop("omni", None)
        compute_masks = bool(kwargs.pop("compute_masks", True))
        channel_axis = kwargs.get("channel_axis")
        images, single = as_images(x, channel_axis=channel_axis, z_axis=kwargs.get("z_axis"))
        masks_out, flows_out = [], []
        self.last_omni_aux = []
        self.mask_shape_adjusted = 0
        for image in images:
            res = self.model.eval([image], channels=None if channels is None else list(channels),
                                  rescale_factor=rescale_factor, mask_threshold=threshold,
                                  flow_threshold=float(flow_threshold), min_size=int(min_size),
                                  omni=True, show_progress=False, compute_masks=False, **kwargs)
            flow = res.flows[0]
            shape = spatial_shape(image, channel_axis)
            if not compute_masks:
                masks_out.append(np.zeros(shape, np.int32))
                flows_out.append([flow.rgb, flow.dP, flow.dist, flow.bd])
                continue
            planes: Dict[str, np.ndarray] = {"flows": flow.dP, "flow_y": flow.dP[0], "flow_x": flow.dP[1],
                                             "dist": flow.dist, "bd": flow.bd}
            ctx = ReconstructContext(shape=shape, cellprob_threshold=threshold,
                                     flow_threshold=float(flow_threshold), niter=niter, min_size=int(min_size),
                                     nclasses=self.nclasses, device=self.device,
                                     extras={"mask_kw": dict(self.model._mask_kw_used)})
            out = self.decoder.reconstruct(planes, ctx)
            mask, adjusted = align_mask(out.masks, shape)
            self.mask_shape_adjusted += int(adjusted)
            masks_out.append(mask)
            flows_out.append([flow.rgb, flow.dP, flow.dist, flow.bd])
            self.last_omni_aux.append(dict(out.extras))
        if single:
            return masks_out[0], flows_out[0], None
        return masks_out, flows_out, None

    def describe(self) -> Dict[str, Any]:
        return {"family": self.native_family, "decoder": getattr(self.decoder, "name", ""),
                "checkpoint": str(self.info.path), "device": str(self.device), "nclasses": self.nclasses}

    def release(self) -> None:
        self.encoder.net = None
        self.model = None
