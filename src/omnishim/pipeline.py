"""omnishim.pipeline - the Segmenter: one encoder + one decoder + provenance.

Segmenter is the framework entry point. It hides whether the mask came from
Cellpose heat-flow dynamics or from Omnipose Eikonal reconstruction, so trying
a different pair is a one-line change::

    from omnishim import Segmenter
    seg = Segmenter.from_checkpoint("dino_omnipose_v3_20260912_s20260904")
    out = seg.eval(image)                 # -> SegmentationOutput

    # same weights, cellpose reconstruction instead of Eikonal:
    seg2 = Segmenter.from_checkpoint(path, decoder="cellpose")

    # different encoder for the same nout:
    seg3 = Segmenter.from_checkpoint(path, encoder="cellpose_dino_vitb")

Because the checkpoint itself declares nout, backbone and target type, the
default ("decoder='auto'") always picks the pair the weights were trained for.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .checkpoints import encoder_key_for_backbone, inspect_checkpoint, resolve_model_path
from .catalog import find_model
from .core.errors import CheckpointError, ModelNotFoundError
from .core.registry import decoders as decoder_registry
from .core.registry import encoders as encoder_registry
from .core.types import (CELLPOSE4_FAMILIES, DEEP_FAMILY, REFINED_FAMILIES, ModelInfo,  # noqa: F401
                         SegmentationOutput)
from .models import OmniCellposeModel, _resolve_decoder
from .native import NATIVE_FAMILIES, build_native_model
from .native.common import serialized_inference

logger = logging.getLogger("omnishim.pipeline")

#: eval() kwargs forwarded to cellpose (everything else is treated as a decoder
#: override, so omni-specific knobs need no extra plumbing).
_CELLPOSE_EVAL_KEYS = (
    "batch_size", "resample", "channels", "channel_axis", "z_axis", "normalize",
    "rescale", "diameter", "flow_threshold", "cellprob_threshold", "do_3D",
    "anisotropy", "flow3D_smooth", "stitch_threshold", "min_size",
    "max_size_fraction", "niter", "augment", "tile_overlap", "bsize",
    "compute_masks", "progress",
)


def _as_gpu(gpu: Optional[bool]) -> bool:
    if gpu is None:
        return bool(torch.cuda.is_available())
    return bool(gpu)


def _decoder_family(spec: Any) -> str:
    """Family of a decoder spec given as name or instance."""
    if spec is None:
        return ""
    if isinstance(spec, str):
        cls = decoder_registry.get(spec)
        return getattr(cls, "family", "")
    return getattr(spec, "family", "")


class Segmenter:
    """Encoder+decoder composition around a cellpose model.

    Parameters
    ----------
    model:
        A cellpose CellposeModel or an omnishim OmniCellposeModel.
    info:
        Checkpoint identity (ModelInfo). Reconstructed from the model when
        omitted.
    decoder, encoder:
        The specs that were used, kept for provenance.
    """

    def __init__(self, model: Any, info: Optional[ModelInfo] = None, *,
                 decoder: Any = None, encoder: Any = None,
                 owns_model: bool = True):
        self.model = model
        self.owns_model = owns_model
        self._decoder_spec = decoder
        self._encoder_spec = encoder
        if info is None:
            pretrained = getattr(model, "pretrained_model", "")
            info = inspect_checkpoint(str(pretrained))
        self.info = info

    # -- construction ----------------------------------------------------
    @classmethod
    def from_checkpoint(cls, path_or_name: Any, *, decoder: Any = "auto",
                        encoder: Any = None, gpu: Optional[bool] = None,
                        device: Any = None, nout: Optional[int] = None,
                        omni_params: Optional[Dict[str, Any]] = None,
                        backbone_model: Optional[str] = None,
                        use_bfloat16: bool = True) -> "Segmenter":
        """Build a Segmenter from a checkpoint path or a catalog model name."""
        path = _resolve_checkpoint_path(path_or_name)
        info = inspect_checkpoint(str(path))
        if info.family in NATIVE_FAMILIES:
            if nout is not None and int(nout) != info.nout:
                raise CheckpointError("Native output channel count comes from the checkpoint and cannot be overridden")
            if encoder is not None and encoder != info.encoder:
                raise CheckpointError("Native checkpoints require their detected U-Net encoder")
            return cls._from_native_checkpoint(info, decoder, omni_params, gpu, device)
        if info.family not in CELLPOSE4_FAMILIES:
            reason = info.extra.get("error", "not a supported checkpoint")
            raise CheckpointError(f"cannot segment with {path}: {reason}")
        deep = info.family in REFINED_FAMILIES
        if deep:
            # a refined (deep or shallow) head is part of the forward pass: only
            # its own encoder can load these tensors, and the output count is fixed
            if nout is not None and int(nout) != int(info.nout or 3):
                raise CheckpointError(
                    f"{path} is a refined ({info.family}) checkpoint; its {info.nout} "
                    "output planes come from the checkpoint and cannot be overridden")
            if encoder is not None and encoder != info.encoder:
                raise CheckpointError(
                    f"{path} is a refined ({info.family}) checkpoint and needs encoder "
                    f"{info.encoder!r}, got {encoder!r}")

        decoder_spec = decoder
        if decoder_spec is None or (isinstance(decoder_spec, str)
                                    and decoder_spec.lower() == "auto"):
            # 'auto' means "the decoder these weights were trained for":
            # the checkpoint marker decides, the file name is the fallback.
            decoder_spec = info.decoder or ("omnipose" if info.is_omni else "cellpose")
        if isinstance(decoder_spec, str):
            decoder_registry.get(decoder_spec)      # validate early
        family = _decoder_family(decoder_spec)
        needs_dist = (decoder_registry.get(decoder_spec) if isinstance(decoder_spec, str)
                      else decoder_spec).requires_dist if family == "native" else False
        if needs_dist and int(nout if nout is not None else (info.nout or 3)) < 5:
            raise CheckpointError(
                f"decoder {decoder_spec!r} needs a predicted distance plane, which the "
                f"{info.nout}-channel network in {path} does not have")

        encoder_spec = encoder
        if encoder_spec is None:
            encoder_spec = info.encoder or encoder_key_for_backbone(
                info.backbone or "sam_vitl")
        if isinstance(encoder_spec, str):
            encoder_registry.get(encoder_spec)

        model_nout = int(nout if nout is not None else (info.nout or 3))
        gpu_flag = _as_gpu(gpu)

        info = replace(info, encoder=str(encoder_spec) if isinstance(encoder_spec, str)
                       else getattr(encoder_spec, "name", ""),
                       decoder=str(decoder_spec) if isinstance(decoder_spec, str)
                       else getattr(decoder_spec, "name", ""))

        # anything that is not plain cellpose dynamics needs the reconstruction
        # hook, i.e. an OmniCellposeModel (its _compute_masks delegates to the
        # decoder) - this is what makes custom decoders pluggable. DeepRefiner
        # checkpoints always take this route: stock cellpose would drop the head.
        if deep or family != "cellpose":
            model = OmniCellposeModel(
                gpu=gpu_flag, pretrained_model=str(path), nout=model_nout,
                backbone_model=backbone_model, omni_params=omni_params,
                device=device, use_bfloat16=use_bfloat16,
                decoder=decoder_spec, encoder=encoder_spec)
        else:
            from cellpose import models as cp_models
            model = cp_models.CellposeModel(
                gpu=gpu_flag, pretrained_model=str(path),
                device=device, use_bfloat16=use_bfloat16)
        return cls(model, info, decoder=decoder_spec, encoder=encoder_spec)

    @classmethod
    def _from_native_checkpoint(cls, info: ModelInfo, decoder: Any, omni_params: Any, gpu: Any,
                                device: Any) -> "Segmenter":
        """Cellpose 3 / Omnipose U-Net: 'auto' selects the decoder native to the checkpoint."""
        spec = decoder
        if spec is None or (isinstance(spec, str) and spec.lower() == "auto"):
            spec = info.decoder
        instance = _resolve_decoder(spec, nout=int(info.nout or 3), params=omni_params)
        model = build_native_model(info, decoder=instance, gpu=_as_gpu(gpu), device=device)
        info = replace(info, decoder=instance.name)
        return cls(model, info, decoder=spec, encoder=info.encoder)

    @classmethod
    def wrap(cls, model: Any, info: Optional[ModelInfo] = None) -> "Segmenter":
        """Wrap an already-built cellpose/omnishim model."""
        return cls(model, info)

    # -- provenance ------------------------------------------------------
    @property
    def decoder(self):
        return getattr(self.model, "decoder", None)

    @property
    def encoder(self):
        return getattr(self.model, "encoder", None)

    @property
    def is_omni(self) -> bool:
        return isinstance(self.model, OmniCellposeModel)

    @property
    def is_native(self) -> bool:
        return getattr(self.model, "native_family", None) is not None

    def describe(self) -> Dict[str, Any]:
        data = {
            "model_class": type(self.model).__name__,
            "checkpoint": str(getattr(self.model, "pretrained_model", "")),
            "is_omni": self.is_omni,
            "info": self.info.as_dict(),
        }
        describe_fn = getattr(self.model, "describe", None)
        if self.is_omni and callable(describe_fn):
            data["omni"] = describe_fn()
        if self.is_native and callable(describe_fn):
            data["native"] = describe_fn()
        return data

    def __repr__(self) -> str:
        encoder = getattr(self.info, "encoder", "") or "?"
        decoder = getattr(self.info, "decoder", "") or "?"
        return (f"Segmenter({encoder} + {decoder}, checkpoint={self.info.name!r}, "
                f"nout={self.info.nout})")

    # -- inference -------------------------------------------------------
    @serialized_inference
    def eval(self, x: Any, **kwargs: Any) -> SegmentationOutput:
        """Run segmentation.

        Accepts cellpose eval keyword arguments (diameter, flow_threshold,
        cellprob_threshold, niter, min_size, max_size_fraction, rescale,
        normalize, channels, augment, bsize, ...) plus omnipose reconstruction
        overrides passed as omni_* keywords or a dict under omni=.

        Returns
        -------
        SegmentationOutput
            Iterable as (masks, flows, styles, diams) with the per-image
            reconstruction diagnostics in .aux; cellpose 4 itself only returns
            masks/flows/styles, so .diams is usually None.
        """
        if self.is_native:
            overrides = kwargs.pop("omni", None)
            if overrides is not None:
                if not isinstance(overrides, dict):
                    raise ValueError("omni must be a dictionary of decoder parameters")
                kwargs.update(overrides)
            for key in list(kwargs):
                if key.startswith("omni_"):
                    kwargs[key[5:]] = kwargs.pop(key)
            return self._to_output(self.model.eval(x, **kwargs))
        omni_overrides: Dict[str, Any] = dict(kwargs.pop("omni", None) or {})
        for key in list(kwargs):
            if key.startswith("omni_"):
                omni_overrides[key] = kwargs.pop(key)

        cellpose_kwargs = {k: v for k, v in kwargs.items() if k in _CELLPOSE_EVAL_KEYS}
        unknown = set(kwargs) - set(cellpose_kwargs)
        if unknown:
            # treat unknown kwargs as decoder overrides ("cluster", "eps", ...)
            omni_overrides.update({k: kwargs[k] for k in unknown})

        if self.is_omni:
            generic_niter = cellpose_kwargs.pop("niter", None)
            if generic_niter is not None and "omni_niter" not in omni_overrides:
                omni_overrides["omni_niter"] = generic_niter
            cellpose_kwargs.update(omni_overrides)
            result = self.model.eval(x, **cellpose_kwargs)
        else:
            result = self.model.eval(x, **cellpose_kwargs)
        return self._to_output(result)

    def predict(self, x: Any, **kwargs: Any) -> np.ndarray:
        """Mask for one image (or the first image of a stack)."""
        masks = self.eval(x, **kwargs).masks
        return masks[0] if getattr(masks, "ndim", 0) == 3 else masks

    def _to_output(self, result: Any) -> SegmentationOutput:
        # cellpose 4 returns (masks, flows, styles); older versions added diams.
        if not isinstance(result, (tuple, list)):
            result = (result,)
        items = list(result) + [None] * (4 - len(result))
        return SegmentationOutput(
            masks=items[0], flows=items[1], styles=items[2], diams=items[3],
            aux=list(getattr(self.model, "last_omni_aux", []) or []),
            info=self.info,
        )

    # -- lifecycle -------------------------------------------------------
    def release(self) -> None:
        """Drop the model and empty the CUDA cache."""
        if hasattr(self.model, "release"):
            self.model.release()
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "Segmenter":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.release()


def _resolve_checkpoint_path(path_or_name: Any) -> Any:
    """Checkpoint path from a path (existing) or a catalog/zoo name."""
    try:
        return resolve_model_path(str(path_or_name))
    except ModelNotFoundError:
        raise
    except Exception as exc:  # pragma: no cover - zoo download failures
        raise ModelNotFoundError(
            f"could not resolve checkpoint {path_or_name!r}: {exc}") from exc


__all__ = ["Segmenter"]
