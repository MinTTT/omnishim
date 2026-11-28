"""omnishim - standalone Omnipose (Eikonal) segmentation toolkit on Cellpose.

The public entry point is omnishim.Segmenter, which composes

* an **encoder** (image -> prediction planes; SAM-ViT or DINOv3 backbones), and
* a **decoder** (planes -> instance mask; Eikonal/omnipose or cellpose heat flow),

and is normally created from a checkpoint with
Segmenter.from_checkpoint(path): the checkpoint itself declares which
encoder/decoder pair it was trained for.

Legacy flat modules are kept for drop-in compatibility with code written
against the vendored copy that used to live inside Moma_cellPose:

    omnishim.models     OmniCellposeModel, detect_checkpoint, build_net, ...
    omnishim.masks      compute_masks, get_masks, flow_error
    omnishim.flows      masks_to_flows, masks_to_flows_batch
    omnishim.fields     Eikonal solver, div_rescale
    omnishim.steps      Euler integration
    omnishim.targets    on-the-fly training targets
    omnishim.augment    channel-preserving rotate/resize
    omnishim.affinity   affinity graph + boundary extraction
    omnishim.utils      kernels, normalization, hysteresis, diameters
    omnishim.flowgen    offline Eikonal target generation for cellpose training

Eikonal machinery adapted from Omnipose
(https://github.com/kevinjohncutler/omnipose), BSD 3-Clause License,
Copyright (c) 2022 Kevin J. Cutler and contributors.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict

__version__ = "0.6.0"

#: Flat modules that are imported lazily so importing omnishim stays cheap.
_LAZY: Dict[str, str] = {
    "affinity": ".affinity",
    "augment": ".augment",
    "fields": ".fields",
    "flowgen": ".flowgen",
    "flows": ".flows",
    "masks": ".masks",
    "models": ".models",
    "steps": ".steps",
    "targets": ".targets",
    "utils": ".utils",
    "core": ".core",
    "checkpoints": ".checkpoints",
    "catalog": ".catalog",
    "encoders": ".encoders",
    "decoders": ".decoders",
    "pipeline": ".pipeline",
    "training": ".training",
    "native": ".native",
    "compat": ".compat",
    "cli": ".cli",
    "viewer": ".viewer",
}

#: Names exported at package level from the sub-modules.
_LAZY_ATTRS: Dict[str, str] = {
    "Segmenter": ".pipeline",
    "SegmentationOutput": ".core.types",
    "ModelInfo": ".core.types",
    "ModelNotFoundError": ".core.errors",
    "CheckpointError": ".core.errors",
    "OmnishimError": ".core.errors",
    "Registry": ".core.registry",
    "list_models": ".catalog",
    "find_model": ".catalog",
    "inspect_checkpoint": ".checkpoints",
}

__all__ = [
    "__version__",
    "Segmenter", "SegmentationOutput", "ModelInfo",
    "OmnishimError", "CheckpointError", "ModelNotFoundError",
    "Registry", "encoders", "decoders",
    "list_models", "find_model", "inspect_checkpoint",
    "affinity", "augment", "fields", "flowgen", "flows", "masks", "models",
    "steps", "targets", "utils", "core", "checkpoints", "catalog", "pipeline",
    "compat", "cli", "viewer",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_ATTRS:
        module = import_module(_LAZY_ATTRS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _LAZY:
        module = import_module(_LAZY[name], __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(globals()))
