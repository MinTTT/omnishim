"""omnishim.compat.engines - MoMa_CPM cell-engine resolution.

MoMa_CPM chooses the reconstruction engine for its cell model from a requested
engine string and the checkpoint itself. The rules are copied from
MoMa_CPM._resolve_cell_model_spec (Moma_CPM_FOV.py) so a project switching to
the installed package keeps the exact same dispatch:

=========  ==========================  =========================================
requested  checkpoint inspection        resolved engine
=========  ==========================  =========================================
cellpose   never performed              cellpose
auto       ok                           omnishim if info.is_omni else cellpose
auto       raises                       cellpose (error recorded)
omnishim   ok                           omnishim (nout/tier from the checkpoint)
omnishim   raises                       omnishim with nout=3 (error recorded)
=========  ==========================  =========================================

A Cellpose 3 or Omnipose U-Net resolves to the "native" engine under auto and omnishim, which uses
the decoder native to the checkpoint. MoMa_CPM has no such case: it only knows Cellpose-4 models.

"omnipose" is accepted as an alias for "omnishim". Inspection uses
omnishim.checkpoints.detect_checkpoint, looked up at call time so tests can
monkeypatch it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

from ..core.types import ModelInfo

logger = logging.getLogger("omnishim.compat.engines")

#: Engines a cell model can resolve to.
ENGINES = ("cellpose", "omnishim", "native")
#: Values accepted for cell_model_engine (after alias normalisation).
REQUESTABLE_ENGINES = ("auto", "cellpose", "omnishim")
#: Alternative spellings accepted for cell_model_engine.
ENGINE_ALIASES: Dict[str, str] = {"omnipose": "omnishim"}
#: Engine -> omnishim decoder registry key used by Segmenter.from_checkpoint.
ENGINE_DECODERS: Dict[str, str] = {"cellpose": "cellpose", "omnishim": "omnipose", "native": "auto"}


def normalize_engine(requested: Any) -> str:
    """Normalise a requested engine string (MoMa_CPM.__init__ rules).

    Raises
    ------
    ValueError
        When the engine is not 'auto', 'cellpose', 'omnishim' or 'omnipose'.
    """
    engine = str(requested).strip().lower()
    engine = ENGINE_ALIASES.get(engine, engine)
    if engine not in REQUESTABLE_ENGINES:
        raise ValueError(
            "cell_model_engine must be 'auto', 'cellpose', or 'omnishim' "
            f"('omnipose' is an alias), got {requested!r}.")
    return engine


def resolve_checkpoint_path(name_or_path: Any) -> str:
    """Existing path, else the catalog match for a model name, else unchanged.

    The fallback keeps MoMa_CPM behaviour for strings that are neither (the
    downstream loader then reports the problem).
    """
    path = os.fspath(name_or_path)
    if os.path.exists(path):
        return path
    try:
        from ..catalog import find_model
        return str(find_model(path))
    except Exception:
        return path


def _coerce_info(found: Any, path: str) -> ModelInfo:
    """ModelInfo from a detect_checkpoint result (also the old SimpleNamespace)."""
    if isinstance(found, ModelInfo):
        return found
    is_omni = bool(getattr(found, "is_omni", False))
    backbone = getattr(found, "backbone", None)
    return ModelInfo(
        path=path,
        name=os.path.basename(path),
        family=getattr(found, "family", None),
        backbone=backbone,
        nout=getattr(found, "nout", None),
        tier=getattr(found, "tier", None),
        is_omni=is_omni,
        tagged=bool(getattr(found, "tagged", False)),
        encoder=str(getattr(found, "encoder", "") or ""),
        decoder=str(getattr(found, "decoder", "") or
                    ("omnipose" if is_omni else "cellpose")),
    )


def resolve_engine(cell_model_path: Any, requested: str = "auto", *,
                   resolve_names: bool = True) -> Tuple[str, ModelInfo]:
    """Resolve the cell reconstruction engine for a checkpoint.

    Parameters
    ----------
    cell_model_path:
        Checkpoint path (or catalog model name when resolve_names is True).
    requested:
        'auto', 'cellpose', 'omnishim' or the alias 'omnipose'.
    resolve_names:
        Look non-existing paths up in the model catalog before inspecting.

    Returns
    -------
    (engine, info)
        engine is 'cellpose', 'omnishim' or 'native'. info.extra carries
        'requested_engine', 'inspected' and, when inspection failed,
        'detection_error' ("<ExcType>: <message>").
    """
    engine_req = normalize_engine(requested)
    raw = os.fspath(cell_model_path)
    path = resolve_checkpoint_path(raw) if resolve_names else raw
    name = os.path.basename(path.rstrip("/\\"))

    if engine_req == "cellpose":
        info = ModelInfo(path=path, name=name, decoder=ENGINE_DECODERS["cellpose"],
                         extra={"requested_engine": engine_req, "inspected": False})
        return "cellpose", info

    from .. import checkpoints as _checkpoints
    try:
        found = _checkpoints.detect_checkpoint(path)
        error = (getattr(found, "extra", None) or {}).get("error")
        if error:   # an inspect_checkpoint-style "unsupported" row
            raise _checkpoints.CheckpointError(error)
    except Exception as exc:
        engine = "cellpose" if engine_req == "auto" else "omnishim"
        message = f"{type(exc).__name__}: {exc}"
        logger.warning("could not inspect cell checkpoint %r (%s); using %s",
                       path, exc, engine)
        info = ModelInfo(
            path=path, name=name,
            nout=3 if engine == "omnishim" else None,
            is_omni=engine == "omnishim",
            decoder=ENGINE_DECODERS[engine],
            extra={"requested_engine": engine_req, "inspected": False,
                   "detection_error": message},
        )
        return engine, info

    info = _coerce_info(found, path)
    if info.family in ("cellpose3", "omnipose"):
        engine = "native"
    else:
        engine = "omnishim" if (engine_req == "omnishim" or info.is_omni) else "cellpose"
    extra = dict(info.extra or {})
    extra.update({"requested_engine": engine_req, "inspected": True})
    # the path that was inspected is the one to load
    return engine, replace(info, path=path, extra=extra)


def engine_label(info: Optional[Any]) -> str:
    """'omnipose' for omni-trained checkpoints, 'cellpose' otherwise (UI label)."""
    return "omnipose" if bool(getattr(info, "is_omni", False)) else "cellpose"


def is_omnishim_model(model: Any) -> bool:
    """True for an omnishim OmniCellposeModel instance (class-name check).

    Mirrors MoMa_CPM._cell_model_is_omnishim: no import of omnishim.models is
    needed, so the check also recognises models built by other copies of the
    package as long as they live in an omnishim module.
    """
    if model is None:
        return False
    cls = model.__class__
    return bool(cls.__name__ == "OmniCellposeModel"
                and str(cls.__module__).startswith("omnishim"))


__all__ = [
    "ENGINES", "ENGINE_ALIASES", "ENGINE_DECODERS", "REQUESTABLE_ENGINES",
    "engine_label", "is_omnishim_model", "normalize_engine",
    "resolve_checkpoint_path", "resolve_engine",
]
