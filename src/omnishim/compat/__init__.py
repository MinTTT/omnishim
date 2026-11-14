"""omnishim.compat - compatibility layer for code written against the vendored copy.

* MoMaCellposeEngine (omnishim.compat.moma): the model-management half of
  Moma_cellPose's MoMa_CPM on top of omnishim.pipeline.Segmenter.
* resolve_engine (omnishim.compat.engines): MoMa_CPM's "auto"/"cellpose"/
  "omnishim"/"omnipose" cell-engine dispatch.
* omnishim.compat.legacy: the old import surface (OmniCellposeModel,
  detect_checkpoint, build_net, ...) and check_moma_imports().

Names are resolved lazily: importing omnishim.compat does not import torch or
cellpose; the legacy names do (they live in omnishim.models).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict

_LAZY_ATTRS: Dict[str, str] = {
    "MoMaCellposeEngine": ".moma",
    "cell_eval_kwargs": ".moma",
    "resolve_engine": ".engines",
    "normalize_engine": ".engines",
    "engine_label": ".engines",
    "is_omnishim_model": ".engines",
    "check_moma_imports": ".legacy",
    "legacy_detect": ".legacy",
    "scan_moma_imports": ".legacy",
    "MOMA_IMPORTS": ".legacy",
    "OmniCellposeModel": ".legacy",
    "detect_checkpoint": ".legacy",
    "tag_checkpoint": ".legacy",
    "build_net": ".legacy",
    "load_backbone_into_net": ".legacy",
    "resolve_model_path": ".legacy",
    "CP_NEW_API": ".legacy",
    "OMNI_MARKER_KEY": ".legacy",
    "TIER2_CHANNELS": ".legacy",
}

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str) -> Any:
    if name in _LAZY_ATTRS:
        value = getattr(import_module(_LAZY_ATTRS[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(globals()))
