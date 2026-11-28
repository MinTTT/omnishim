"""omnishim.models - Cellpose-4 model with pluggable Omnipose reconstruction.

This module is the drop-in replacement for the vendored copy that used to live
inside Moma_cellPose. :class:OmniCellposeModel is a cellpose CellposeModel whose

* forward pass is split into named planes by an **encoder**
  (omnishim.encoders: SAM-ViT / DINOv3 heads, any nout), and
* mask reconstruction is delegated to a **decoder**
  (omnishim.decoders: "omnipose" Eikonal by default, "cellpose" heat flow as
  the control arm).

Why it exists: a network trained on Eikonal flows puts its sinks on the medial
axis, not at a single point per cell, so cellpose's histogram-of-final-positions
clustering fragments long cells. The omnipose decoder instead uses hysteresis
foreground, divergence rescaling, suppressed Euler integration, skeleton/DBSCAN
clustering and flow-error QC.

Legacy checkpoint handling is unchanged: omnipose-trained checkpoints carry a
marker buffer (OMNI_MARKER_KEY) that survives saving and is invisible to stock
cellpose, so automatic engine dispatch keeps working.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from cellpose import models

from .checkpoints import (  # re-exported for backward compatibility
    CP_NEW_API,
    DEEP_ENCODER,
    DEEP_FAMILY,
    OMNI_MARKER_KEY,
    REFINED_ENCODERS,
    SHALLOW_ENCODER,
    SHALLOW_FAMILY,
    build_net,
    detect_checkpoint,
    encoder_key_for_backbone,
    inspect_checkpoint,
    is_deep_checkpoint,
    load_backbone_into_net,
    refined_family_of_checkpoint,
    resolve_model_path,
    tag_checkpoint,
)
from .core.registry import decoders as decoder_registry
from .core.registry import encoders as encoder_registry
from .core.types import CELLPOSE4_FAMILIES, TIER2_CHANNELS
from .decoders.base import ReconstructContext, slice_planes, tier_for_nout

logger = logging.getLogger("omnishim.models")

#: Encoder registry key -> refined family it loads.
_REFINED_FAMILY_BY_ENCODER = {encoder: family for family, encoder in REFINED_ENCODERS.items()}


def _resolve_encoder(encoder: Any, *, nout: int, device: Any,
                     use_bfloat16: bool, backbone: Optional[str] = None):
    """Build the Encoder instance for a str/instance/None spec."""
    dtype = torch.bfloat16 if use_bfloat16 else torch.float32
    if encoder is None:
        key = encoder_key_for_backbone(backbone or "sam_vitl")
        return encoder_registry.create(key, nout=nout, dtype=dtype,
                                       device=device, backbone=backbone)
    if isinstance(encoder, str):
        return encoder_registry.create(encoder, nout=nout, dtype=dtype,
                                       device=device, backbone=backbone)
    # an Encoder instance was handed over
    encoder.nout = int(nout)
    if backbone:
        encoder.backbone = backbone
    return encoder


def _resolve_decoder(decoder: Any, *, nout: int, params: Optional[Dict[str, Any]] = None):
    """Build the Decoder instance for a str/instance/None spec."""
    tier = tier_for_nout(nout)
    if decoder is None:
        # default reconstruction is always Eikonal/omnipose; nout only decides
        # which planes it receives (tier 1 derives dist, tier 2 predicts it)
        decoder = "omnipose"
    if isinstance(decoder, str):
        instance = decoder_registry.create(decoder, **(params or {}))
    else:
        instance = decoder
        if params:
            instance = instance.with_params(**params)
    if not instance.supports(tier):
        logger.warning("decoder %r is designed for tiers %s, checkpoint is tier %s",
                       instance.name, instance.tiers, tier)
    return instance


def _encoder_canonical(spec: Any) -> str:
    """Canonical encoder registry key for a name/instance spec ('' when unknown)."""
    if spec is None:
        return ""
    name = str(spec) if isinstance(spec, str) else str(getattr(spec, "name", "") or "")
    if not name:
        return ""
    try:
        return str(encoder_registry.meta(name).get("canonical", name))
    except Exception:  # unknown spec: leave it to the registry to complain later
        return name


def _refined_request(pretrained_model: Any, encoder: Any) -> Optional[str]:
    """Encoder key of the refined family this model needs, or None for a plain net.

    Decided from the requested encoder, or from the checkpoint's refine.* keys
    (deep: refine.token_projs/fuse, shallow: refine.token_proj); never from the
    file name. When a refined encoder was requested explicitly but the tensors
    name the other family, the checkpoint's family wins here and _init_deep
    rejects the mismatch with a clear message.
    """
    family = None
    if isinstance(pretrained_model, (str, os.PathLike)):
        path = os.fspath(pretrained_model)
        if os.path.isfile(path):
            family = refined_family_of_checkpoint(path)
    if family is not None:
        return REFINED_ENCODERS[family]
    canonical = _encoder_canonical(encoder)
    if canonical in _REFINED_FAMILY_BY_ENCODER:
        return canonical
    return None


def _is_deep_request(pretrained_model: Any, encoder: Any) -> bool:
    """True when this model is a refined family (historical name, deep or shallow)."""
    return _refined_request(pretrained_model, encoder) is not None


class OmniCellposeModel(models.CellposeModel):
    """CellposeModel with Omnipose (Eikonal) mask reconstruction.

    Parameters
    ----------
    gpu:
        Use the GPU (same semantics as cellpose).
    pretrained_model:
        Path or zoo name of a Cellpose-4 checkpoint. A plain cellpose model
        also loads; reconstruction then runs on heat-diffusion flows, which is
        only meaningful for plumbing tests, not for accuracy.
    nout:
        3 for tier 1 (flows + cellprob only), 5 for tier 2
        ([bd, dist, flowY, flowX, cellprob]).
    backbone_model:
        Checkpoint whose encoder weights initialise the net when nout != 3
        (the mismatched readout is re-initialised). Defaults to
        pretrained_model.
    omni_params:
        Reconstruction defaults forwarded to the decoder, keys: mask_threshold,
        niter, flow_threshold, cluster, diam_threshold, eps, min_samples,
        suppress, interp, use_hysteresis, foreground.
    decoder:
        Decoder name ("omnipose", "cellpose", ...) or a Decoder instance.
    encoder:
        Encoder name ("cellpose_sam", "cellpose_dino_vitl", ...) or an
        Encoder instance. When given, the network is rebuilt from the
        checkpoint with that encoder.
    """

    def __init__(self, gpu: bool = False, pretrained_model: Any = None, nout: int = 3,
                 backbone_model: Optional[str] = None,
                 omni_params: Optional[Dict[str, Any]] = None,
                 device: Any = None, use_bfloat16: bool = True,
                 decoder: Any = None, encoder: Any = None):
        if pretrained_model is None:
            pretrained_model = "cpsam_v2" if CP_NEW_API else "cpsam"
        self._encoder_spec = encoder
        self._decoder_spec = decoder
        self._omni_runtime: Dict[str, Any] = {}
        self._planes: Optional[Dict[str, np.ndarray]] = None
        self._yf_aux: Optional[Dict[str, np.ndarray]] = None
        self.last_omni_aux: List[Dict[str, Any]] = []
        self._rebuilt_net = False

        refined_encoder = _refined_request(pretrained_model, encoder)
        if refined_encoder is not None:
            self._init_deep(gpu=gpu, pretrained_model=pretrained_model, nout=nout,
                            backbone_model=backbone_model, omni_params=omni_params,
                            device=device, use_bfloat16=use_bfloat16,
                            decoder=decoder, encoder=encoder,
                            refined_encoder=refined_encoder)
            return

        rebuild = bool(encoder is not None) or nout != 3
        if rebuild:
            # The parent always builds a nout=3 net and strictly loads the given
            # checkpoint, which fails for a tier-2 checkpoint and would ignore
            # an explicitly requested encoder. Initialise from a backbone-matched
            # placeholder and build the real net below.
            backbone = None
            if hasattr(pretrained_model, "__fspath__") or isinstance(pretrained_model, str):
                try:
                    backbone = inspect_checkpoint(str(pretrained_model)).backbone
                except Exception:
                    backbone = None
            placeholder = "cpdino" if (backbone or "").startswith("dino") else "cpsam_v2"
            super().__init__(gpu=gpu, pretrained_model=placeholder,
                             device=device, use_bfloat16=use_bfloat16)
            self.pretrained_model = pretrained_model
        else:
            super().__init__(gpu=gpu, pretrained_model=pretrained_model,
                             device=device, use_bfloat16=use_bfloat16)

        self.nout = int(nout)
        self.tier = tier_for_nout(self.nout)
        backbone = getattr(self, "backbone", None) or "sam_vitl"
        self.encoder = _resolve_encoder(encoder, nout=self.nout, device=self.device,
                                        use_bfloat16=use_bfloat16, backbone=backbone)
        self.decoder = _resolve_decoder(decoder, nout=self.nout, params=omni_params)
        # omni_params stays a live view on the decoder parameters (Moma_cellPose
        # and the viewer read/modify this dict directly).
        self.omni_params = self.decoder.params

        if rebuild:
            self.net, skipped = self.encoder.construct(
                init_from=resolve_model_path(backbone_model or pretrained_model))
            self._rebuilt_net = True
            if skipped:
                logger.info("nout=%d: re-initialised layers: %s", self.nout, skipped)

    # ------------------------------------------------------------------
    def _init_deep(self, *, gpu: bool, pretrained_model: Any, nout: int,
                   backbone_model: Optional[str], omni_params: Optional[Dict[str, Any]],
                   device: Any, use_bfloat16: bool, decoder: Any, encoder: Any,
                   refined_encoder: str = DEEP_ENCODER) -> None:
        """Build a refined family (deep or shallow) without cellpose's placeholder.

        The parent constructor would build a nout=3 CPDINO (a 1.2 GB download for
        a zoo name) and load the checkpoint with strict=False, silently dropping
        the trained refinement head. Here the encoder builds the skeleton from
        the key layout only and loads every tensor strictly; the attribute set is
        otherwise identical to cellpose.models.CellposeModel.__init__.
        """
        from cellpose.core import assign_device

        family = _REFINED_FAMILY_BY_ENCODER.get(refined_encoder, DEEP_FAMILY)
        label = "shallow refiner" if family == SHALLOW_FAMILY else "DeepRefiner"
        if int(nout) != 3:
            raise ValueError(f"the {label} family predicts 3 planes; got nout={nout}")
        if backbone_model is not None:
            raise ValueError(f"the {label} family carries its whole network in the "
                             "checkpoint; backbone_model is not supported")
        canonical = _encoder_canonical(encoder)
        if encoder is not None and canonical != refined_encoder:
            raise ValueError(f"a {label} checkpoint needs encoder {refined_encoder!r}, "
                             f"got {encoder!r}")
        path = os.fspath(pretrained_model)

        # -- the attributes cellpose's CellposeModel.eval/_run_net read ----
        self.device = assign_device(gpu=gpu)[0] if device is None else device
        if torch.cuda.is_available():
            self.gpu = self.device.type == "cuda"
        elif torch.backends.mps.is_available():
            self.gpu = self.device.type == "mps"
        else:
            self.gpu = False
        self.pretrained_model = path
        self.backbone = "dino_vitl"      # cellpose picks the 384 inference tile
        self.nout = 3
        self.tier = tier_for_nout(3)
        self.encoder = _resolve_encoder(refined_encoder, nout=3, device=self.device,
                                        use_bfloat16=use_bfloat16, backbone="dino_vitl")
        self.decoder = _resolve_decoder(decoder, nout=3, params=omni_params)
        self.omni_params = self.decoder.params
        self.net, skipped = self.encoder.construct(init_from=path)
        if skipped:  # the refined encoders never skip a tensor
            raise RuntimeError(f"{label} checkpoint load skipped tensors: {skipped[:5]}")
        self._rebuilt_net = True

    # ------------------------------------------------------------------
    # eval wrapper: accept omni-only kwargs without breaking the cellpose
    # eval signature (MoMa_CPM passes eval params straight through)
    # ------------------------------------------------------------------
    def eval(self, x, *args, omni_mask_threshold=None, omni_niter=None,
             omni_cluster=None, omni_diam_threshold=None, omni_eps=None,
             omni_min_samples=None, omni_suppress=None, omni_interp=None,
             omni_use_hysteresis=None, omni_foreground=None, **kwargs):
        # The cellpose parent eval() re-enters self.eval per image with an
        # explicit parameter list (no omni_* kwargs). Merge only non-None
        # overrides so outer-call values survive the recursion.
        runtime = dict(self._omni_runtime)
        for key, value in {
            "mask_threshold": omni_mask_threshold,
            "niter": omni_niter,
            "cluster": omni_cluster,
            "diam_threshold": omni_diam_threshold,
            "eps": omni_eps,
            "min_samples": omni_min_samples,
            "suppress": omni_suppress,
            "interp": omni_interp,
            "use_hysteresis": omni_use_hysteresis,
            "foreground": omni_foreground,
        }.items():
            if value is not None:
                runtime[key] = value
        self._omni_runtime = runtime
        return super().eval(x, *args, **kwargs)

    # ------------------------------------------------------------------
    def _run_net(self, x, *args, **kwargs):
        """Parent forward pass, plus plane harvesting for nout != 3."""
        if self.nout == 3:
            self._planes = None
            self._yf_aux = None
            return super()._run_net(x, *args, **kwargs)

        augment = kwargs.get("augment", False)
        do_3D = kwargs.get("do_3D", False)
        batch_size = kwargs.get("batch_size", 8)
        tile_overlap = kwargs.get("tile_overlap", 0.1)
        bsize = kwargs.get("bsize", None)
        rescale = kwargs.get("rescale", 1.0)
        resample = kwargs.get("resample", True)
        if do_3D:
            raise NotImplementedError("OmniCellposeModel supports 2D only")
        if augment:
            raise NotImplementedError(
                "cellpose core.run_net augment path hardcodes 3 output channels; "
                "use augment=False with nout != 3")

        if bsize is None:
            bsize = int(self.encoder.bsize)

        from cellpose import transforms
        from cellpose.core import run_net
        rsz = rescale if (rescale is not None and rescale != 1.0) else None
        yf, styles = run_net(self.net, x, bsize=bsize, augment=False,
                             batch_size=batch_size, tile_overlap=tile_overlap,
                             rsz=rsz)
        if resample and rsz is not None:
            yf = transforms.resize_image(yf, x.shape[1], x.shape[2])

        planes = self.encoder.split_output(yf)
        self._planes = planes
        self._yf_aux = {"bd": planes.get("bd"), "dist": planes.get("dist")}
        cellprob = planes["cellprob"]
        return planes["flows"], cellprob, styles

    # ------------------------------------------------------------------
    def _compute_masks(self, shape, dP, cellprob, flow_threshold=0.4,
                       cellprob_threshold=0.0, min_size=15,
                       max_size_fraction=0.4, niter=None, do_3D=False,
                       stitch_threshold=0.0):
        """Reconstruction delegated to the configured decoder."""
        if do_3D:
            raise NotImplementedError("OmniCellposeModel supports 2D only")
        if stitch_threshold and stitch_threshold > 0:
            raise NotImplementedError("OmniCellposeModel does not stitch 3D stacks")

        # per-call decoder with the eval-time overrides applied
        overrides = {k: v for k, v in self._omni_runtime.items() if v is not None}
        decoder = self.decoder.with_params(**overrides) if overrides else self.decoder

        planes = self._planes
        if planes is None:
            planes = {"flows": dP, "cellprob": cellprob}

        nimg = shape[0]
        Ly, Lx = cellprob[0].shape[-2:]
        max_size = int(max_size_fraction * Ly * Lx) if max_size_fraction else None
        masks_all = np.zeros((nimg, Ly, Lx), np.int32)
        self.last_omni_aux = []

        # the omnipose decoder estimates its own iteration count from the
        # object width unless an explicit omni niter was supplied; cellpose
        # dynamics keep the parent's value.
        if decoder.family == "omnipose":
            ctx_niter = decoder.params.get("niter")
        else:
            ctx_niter = niter

        for i in range(nimg):
            image_planes = slice_planes(planes, i)
            ctx = ReconstructContext(
                shape=(Ly, Lx),
                cellprob_threshold=float(cellprob_threshold),
                flow_threshold=float(flow_threshold),
                niter=ctx_niter,
                min_size=int(min_size),
                max_size=max_size,
                nclasses=4 if self.nout >= 5 else 2,
                tier=self.tier,
                device=self.device,
            )
            out = decoder.reconstruct(image_planes, ctx)
            masks_all[i] = out.masks
            aux = dict(out.extras)
            aux["bounds"] = out.bounds
            aux["iscell"] = out.iscell
            aux.setdefault("dist", image_planes.get("dist"))
            aux.setdefault("bd", image_planes.get("bd"))
            self.last_omni_aux.append(aux)

        return masks_all

    # ------------------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        """Provenance of the loaded model (for logs and the GUI)."""
        refined_family = _REFINED_FAMILY_BY_ENCODER.get(str(self.encoder.name))
        deep = refined_family is not None
        return {
            "class": type(self).__name__,
            "family": refined_family or "cellpose4",
            "pretrained_model": str(self.pretrained_model),
            "nout": self.nout,
            "tier": self.tier,
            "encoder": self.encoder.describe(),
            "decoder": self.decoder.describe(),
            "device": str(self.device),
            "load": getattr(self.encoder, "load_info", {}) if deep else None,
        }

    def release(self) -> None:
        """Explicit GPU cache clear (the pipeline deletes the model object)."""
        self.net = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = [
    "CELLPOSE4_FAMILIES", "CP_NEW_API", "DEEP_ENCODER", "DEEP_FAMILY", "OMNI_MARKER_KEY",
    "SHALLOW_ENCODER", "SHALLOW_FAMILY", "TIER2_CHANNELS", "OmniCellposeModel",
    "build_net", "detect_checkpoint", "encoder_key_for_backbone",
    "inspect_checkpoint", "is_deep_checkpoint", "load_backbone_into_net",
    "resolve_model_path", "tag_checkpoint",
]
