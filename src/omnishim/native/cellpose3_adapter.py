"""Cellpose 3 model whose mask step goes through the omnishim decoder registry."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from ..core.types import ModelInfo
from ..decoders.base import ReconstructContext
from .cellpose3 import models as cp3_models
from .common import cellpose3_precision, resolve_device, validate_niter


class Cellpose3Native(cp3_models.CellposeModel):
    """Upstream CellposeModel; only _compute_masks is rerouted, and only in 2D.

    diameter follows Cellpose 3: None uses the checkpoint's diam_labels, a positive value rescales
    by diam_mean / diameter. diameter=0 uses size_<name>.npy beside the checkpoint when present.
    """

    native_family = "cellpose3"

    def __init__(self, info: ModelInfo, *, decoder: Any, gpu: bool = False, device: Any = None):
        self.info = info
        if getattr(decoder, "requires_dist", False):
            from ..core.errors import CheckpointError
            raise CheckpointError(f"{decoder.name} needs a predicted distance plane; Cellpose 3 predicts cellprob")
        self.decoder = decoder
        from ..encoders.unet import Cellpose3UNetEncoder
        self.encoder = Cellpose3UNetEncoder(device=resolve_device(gpu, device), nchan=int(info.extra.get("nchan", 2)))
        self.last_omni_aux: list = []
        self._user_niter = None
        self.device_resolved = resolve_device(gpu, device)
        super().__init__(gpu=self.device_resolved.type != "cpu", device=self.device_resolved,
                         pretrained_model=os.fspath(info.path), nchan=int(info.extra.get("nchan", 2)))
        self.net.load_state_dict(torch.load(info.path, map_location=self.device, weights_only=True), strict=True)
        self.encoder.net = self.net
        self.size_model = None
        path = Path(info.path)
        size_file = path.with_name(f"size_{path.name}.npy")
        if size_file.is_file():
            self.size_model = cp3_models.SizeModel(cp_model=self, pretrained_size=str(size_file))

    def _resolve_diameter(self, image: Any, diameter: Any, channels: Any) -> Any:
        if diameter is None or float(diameter) != 0 or self.size_model is None:
            return diameter
        return float(self.size_model.eval(image, channels=channels)[0])

    @cellpose3_precision
    def eval(self, x: Any, channels: Any = (0, 0), diameter: Any = None, niter: Any = None, **kwargs: Any):
        niter = validate_niter(niter)
        if kwargs.get("do_3D") or kwargs.get("stitch_threshold", 0) > 0:
            raise ValueError("Native model adapters currently support 2-D inference only; 3-D/stitching is not implemented")
        channels = None if channels is None else list(channels)
        self._user_niter = niter
        if isinstance(x, (list, tuple)):
            out = [self.eval(image, channels=channels, diameter=diameter, niter=niter, **kwargs) for image in x]
            return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]
        diameter = self._resolve_diameter(x, diameter, channels)
        self._user_niter = niter
        upstream_keys = inspect.signature(cp3_models.CellposeModel.eval).parameters
        runtime_decoder_params = {k: kwargs.pop(k) for k in list(kwargs) if k not in upstream_keys}
        previous_decoder = self.decoder
        try:
            if runtime_decoder_params:
                self.decoder = self.decoder.with_params(**runtime_decoder_params)
            return super().eval(x, channels=channels, diameter=diameter, niter=niter, **kwargs)
        finally:
            self.decoder = previous_decoder

    def _compute_masks(self, shape, dP, cellprob, flow_threshold=0.4, cellprob_threshold=0.0,
                       interp=True, min_size=15, max_size_fraction=0.4, niter=None,
                       do_3D=False, stitch_threshold=0.0):
        if do_3D or stitch_threshold > 0:
            return super()._compute_masks(shape, dP, cellprob, flow_threshold=flow_threshold,
                                          cellprob_threshold=cellprob_threshold, interp=interp,
                                          min_size=min_size, max_size_fraction=max_size_fraction,
                                          niter=niter, do_3D=do_3D, stitch_threshold=stitch_threshold)
        nimg, Ly, Lx = shape[:3]
        # niter is the fractional upstream value (200 / rescale) only for the native decoder;
        # other decoders have their own automatic rule, so they get just what the caller asked for.
        native = getattr(self.decoder, "family", "") == "native"
        decoder_niter = niter if native else (self._user_niter or None)
        result = None
        self.last_omni_aux = []
        for i in range(nimg):
            flows = dP[:, i]
            planes: Dict[str, np.ndarray] = {"flows": flows, "flow_y": flows[0], "flow_x": flows[1],
                                             "cellprob": cellprob[i]}
            ctx = ReconstructContext(shape=(Ly, Lx), cellprob_threshold=float(cellprob_threshold),
                                     flow_threshold=float(flow_threshold), niter=decoder_niter,
                                     min_size=int(min_size), device=self.device,
                                     extras={"interp": interp, "max_size_fraction": max_size_fraction})
            masks = self.decoder.reconstruct(planes, ctx).masks
            if nimg == 1:
                result = masks
            else:
                if result is None:
                    result = np.zeros((nimg, Ly, Lx), masks.dtype)
                result[i] = masks
        return result

    def describe(self) -> Dict[str, Any]:
        return {"family": self.native_family, "decoder": getattr(self.decoder, "name", ""),
                "checkpoint": str(self.info.path), "device": str(self.device),
                "size_model": self.size_model is not None}

    def release(self) -> None:
        self.net = None
        self.encoder.net = None
        self.size_model = None
