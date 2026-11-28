"""omnishim.compat.moma - MoMa_CPM-shaped model manager on top of Segmenter.

MoMaCellposeEngine reproduces the model-management half of MoMa_CPM
(Moma_CPM_FOV.py): same constructor arguments, attributes, method names,
engine dispatch, eval-parameter mapping and log lines. Loading goes through
omnishim.pipeline.Segmenter.from_checkpoint, so the cell checkpoint picks its
own encoder/decoder pair. The FOV pipeline itself (drift correction, chamber
detection, cell morphology, exports) is not part of omnishim.

Typical use from Moma_cellPose::

    from omnishim.compat import MoMaCellposeEngine
    engine = MoMaCellposeEngine(cell_model_path=r"CPModels/dino_omnipose_v3_...",
                                channel_model_path=r"CPModels/cellpose_sideGrooves_20250708-2")
    masks, flows, styles = engine.eval_images(imgs, model="cell")

cellpose 4 models return (masks, flows, styles) from eval - three values.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

from ..core.errors import ModelNotFoundError
from ..core.types import DEEP_FAMILY, REFINED_FAMILIES, SHALLOW_FAMILY, ModelInfo
from .engines import ENGINE_DECODERS, is_omnishim_model, normalize_engine, resolve_engine

logger = logging.getLogger("omnishim.compat.moma")

#: Catalog names of the models MoMa_CPM used as defaults
#: (./CPModels/cellpose_cells_20250716 and ./CPModels/cellpose_sideGrooves_20250708-2).
DEFAULT_CELL_MODEL = "cellpose_cells_20250716"
DEFAULT_CHANNEL_MODEL = "cellpose_sideGrooves_20250708-2"

#: MoMa_CPM default eval parameters.
DEFAULT_CELL_PARAMS: Dict[str, Any] = {"diameter": 30, "cellprob_threshold": 0,
                                       "flow_threshold": 0.4, "niter": None}
DEFAULT_CHANNEL_PARAMS: Dict[str, Any] = {"diameter": 60, "cellprob_threshold": 0,
                                          "flow_threshold": 0.4, "min_size": 1000}

#: Channel-model eval parameters matched to a model family.
#:
#: Keyed by the family the checkpoint's tensors declare (omnishim.checkpoints),
#: never by file name. Only the refined families (Fine-tuned Deep and shallow,
#: both from the R003/R004 recipe) have an entry: they were trained and
#: evaluated at the native scale (diameter 30, min_size 15), where the legacy
#: channel model uses diameter 60 / min_size 1000. Every family without an
#: entry - including the legacy cellpose channel model - keeps
#: DEFAULT_CHANNEL_PARAMS unchanged.
CHANNEL_PARAMS_BY_FAMILY: Dict[str, Dict[str, Any]] = {
    DEEP_FAMILY: {"diameter": 30.0, "cellprob_threshold": 0.0,
                  "flow_threshold": 0.4, "min_size": 15},
    SHALLOW_FAMILY: {"diameter": 30.0, "cellprob_threshold": 0.0,
                     "flow_threshold": 0.4, "min_size": 15},
}


def get_time_now(format: Optional[str] = None) -> str:
    """Timestamp in the format of Moma_cellPose utilities.get_time_now."""
    if format == "2":
        return time.strftime("%Y%m%d_%H%M%S", time.localtime())
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def cell_eval_kwargs(params: Dict[str, Any], omnishim: bool) -> Dict[str, Any]:
    """Cell-model eval kwargs exactly as MoMa_CPM.eval_images builds them.

    For omnishim models the generic 'niter' is removed and, when it is not
    None and no explicit 'omni_niter' is given, forwarded as 'omni_niter'.
    The input dict is never mutated.
    """
    eval_params = dict(params)
    if omnishim:
        generic_niter = eval_params.pop("niter", None)
        if "omni_niter" not in eval_params and generic_niter is not None:
            eval_params["omni_niter"] = generic_niter
    return eval_params


def channel_params_for(path_or_name: Any) -> Tuple[Dict[str, Any], str]:
    """Model-matched channel eval params and where they came from.

    Returns
    -------
    (params, source)
        params is a fresh dict (callers may mutate it). source is
        "family:<ModelInfo.family>" when a family table entry matched, "legacy"
        for every other checkpoint, and "legacy(uninspected: <Exception>)"
        when the file could not be inspected at all.

    Only the Fine-tuned Deep family is matched; every other channel model keeps
    the historical DEFAULT_CHANNEL_PARAMS.
    """
    from ..checkpoints import inspect_checkpoint

    raw = os.fspath(path_or_name) if path_or_name is not None else ""
    path = raw
    if path and not os.path.isfile(path):
        found = find_default_model(path)      # catalog name -> path
        path = str(found) if found else ""
    if not path or not os.path.isfile(path):
        return dict(DEFAULT_CHANNEL_PARAMS), "legacy"
    try:
        info = inspect_checkpoint(path)
    except Exception as exc:  # inspect_checkpoint does not raise, but stay safe
        logger.info("channel params: could not inspect %s (%s)", path, exc)
        return dict(DEFAULT_CHANNEL_PARAMS), f"legacy(uninspected: {type(exc).__name__})"
    family = str(info.family or "")
    matched = CHANNEL_PARAMS_BY_FAMILY.get(family)
    if matched is not None:
        return dict(matched), f"family:{family}"
    return dict(DEFAULT_CHANNEL_PARAMS), "legacy"


def channel_model_family(path_or_name: Any) -> str:
    """ModelInfo.family of a channel checkpoint ('' when it cannot be read)."""
    from ..checkpoints import inspect_checkpoint

    raw = os.fspath(path_or_name) if path_or_name is not None else ""
    path = raw
    if path and not os.path.isfile(path):
        found = find_default_model(path)
        path = str(found) if found else ""
    if not path or not os.path.isfile(path):
        return ""
    try:
        return str(inspect_checkpoint(path).family or "")
    except Exception:
        return ""


def find_default_model(name: str) -> Optional[str]:
    """Catalog path of a default model name, or None when it is not found."""
    try:
        from ..catalog import find_model
        return str(find_model(name))
    except Exception as exc:
        logger.info("default model %r not found: %s", name, exc)
        return None


def _empty_cuda_cache() -> None:
    """torch.cuda.empty_cache() when torch is loaded and CUDA is available."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # pragma: no cover - broken CUDA runtime
        logger.debug("empty_cache failed: %s", exc)


class MoMaCellposeEngine:
    """Drop-in replacement for the model half of MoMa_CPM.

    Parameters
    ----------
    cell_model_path, channel_model_path:
        Checkpoint paths or catalog model names. None selects the MoMa_CPM
        defaults (DEFAULT_CELL_MODEL / DEFAULT_CHANNEL_MODEL) through
        omnishim.catalog.find_model; loading raises ModelNotFoundError when
        they cannot be found.
    cell_model_params, channel_model_params:
        Eval kwargs (MoMa_CPM defaults when None). The dicts are used as-is
        (not copied), like MoMa_CPM, and never mutated by eval_images.
    cell_model_engine:
        'auto' (default), 'cellpose', 'omnishim' or 'omnipose' (alias).
    log_recorder:
        Optional object with write_log(str) (Moma's LogRecorder); without one
        log lines are print()-ed.
    gpu:
        Keyword-only. None (default) uses CUDA when available, like
        MoMa_CPM's GPU_USED.

    Attributes
    ----------
    cell_model, channel_model:
        The underlying cellpose CellposeModel / omnishim OmniCellposeModel
        (call .eval(...) on them directly, as before).
    cell_segmenter, channel_segmenter:
        The omnishim Segmenter wrapping each loaded model.
    cell_model_engine, cell_model_engine_resolved, cell_model_checkpoint_info,
    cell_model_info, eval_cell_params, eval_channel_params
    """

    #: Prefix used in log lines (kept identical to MoMa_CPM for log parsers).
    LOG_TAG = "MoMa_CPM"

    def __init__(self, cell_model_path: Any = None, channel_model_path: Any = None,
                 cell_model_params: Optional[Dict[str, Any]] = None,
                 channel_model_params: Optional[Dict[str, Any]] = None,
                 cell_model_engine: Any = "auto", log_recorder: Any = None,
                 *, gpu: Optional[bool] = None):
        # MoMa_CPM's positional order is (..., log_recorder, cell_model_engine);
        # accept that order too.
        if hasattr(cell_model_engine, "write_log") and (
                log_recorder is None or isinstance(log_recorder, str)):
            cell_model_engine, log_recorder = (log_recorder or "auto"), cell_model_engine

        self.cell_model_path = cell_model_path
        self.channel_model_path = channel_model_path
        self.cell_model: Any = None
        self.channel_model: Any = None
        self.cell_segmenter: Any = None
        self.channel_segmenter: Any = None
        self.cell_model_engine = normalize_engine(cell_model_engine)
        self.cell_model_engine_resolved: Optional[str] = None
        self.cell_model_checkpoint_info: Optional[Dict[str, Any]] = None
        self.cell_model_info: Optional[ModelInfo] = None
        self.gpu = gpu
        self._cell_model_spec: Optional[Dict[str, Any]] = None
        self._cell_model_load_lock = threading.Lock()
        self._channel_model_load_lock = threading.Lock()
        self._cell_eval_lock = threading.Lock()
        self.eval_cell_params = (dict(DEFAULT_CELL_PARAMS) if cell_model_params is None
                                 else cell_model_params)
        #: Explicit channel params win forever; None means "resolve from the
        #: channel checkpoint the first time they are needed" (see the
        #: eval_channel_params property).
        self._channel_params_override: Optional[Dict[str, Any]] = (
            None if channel_model_params is None else channel_model_params)
        self._channel_params_cache: Optional[Tuple[str, Dict[str, Any], str]] = None
        self._channel_family_cache: Optional[Tuple[str, str]] = None
        self._channel_identity_cache: Optional[Tuple[str, Optional[ModelInfo]]] = None
        self.log_recorder = log_recorder

    # -- logging ---------------------------------------------------------
    def _log(self, message: str) -> None:
        line = f"{get_time_now()} {self.LOG_TAG} -> {message}"
        if self.log_recorder is not None:
            self.log_recorder.write_log(line)
        else:
            print(line)

    # -- paths -----------------------------------------------------------
    def _cell_path(self) -> str:
        if self.cell_model_path is None:
            self.cell_model_path = find_default_model(DEFAULT_CELL_MODEL)
        if self.cell_model_path is None:
            raise ModelNotFoundError(
                f"no cell model configured and the default {DEFAULT_CELL_MODEL!r} "
                "is not in the model catalog; pass cell_model_path or set "
                "OMNISHIM_MODEL_DIRS / run 'omnishim models add-dir DIR'")
        return os.fspath(self.cell_model_path)

    def _channel_path(self) -> str:
        if self.channel_model_path is None:
            self.channel_model_path = find_default_model(DEFAULT_CHANNEL_MODEL)
        if self.channel_model_path is None:
            raise ModelNotFoundError(
                f"no channel model configured and the default "
                f"{DEFAULT_CHANNEL_MODEL!r} is not in the model catalog; pass "
                "channel_model_path or set OMNISHIM_MODEL_DIRS / run "
                "'omnishim models add-dir DIR'")
        return os.fspath(self.channel_model_path)

    def _channel_path_for_params(self) -> str:
        """Channel checkpoint path for parameter matching ('' when unresolved).

        Unlike _channel_path this never mutates state and never raises: a model
        that cannot be found simply keeps the historical default parameters.
        """
        if self.channel_model_path is not None:
            return os.fspath(self.channel_model_path)
        found = find_default_model(DEFAULT_CHANNEL_MODEL)
        return str(found) if found else ""

    def _channel_family_for(self, path: str) -> str:
        """Cached ModelInfo.family of the channel checkpoint ('' when unknown)."""
        if self._channel_family_cache is not None and self._channel_family_cache[0] == path:
            return self._channel_family_cache[1]
        family = channel_model_family(path) if path else ""
        self._channel_family_cache = (path, family)
        return family

    @property
    def eval_channel_params(self) -> Dict[str, Any]:
        """Eval kwargs used for channel detection.

        Precedence:

        1. a non-empty explicit dict (constructor or later assignment) is used
           as-is and always wins;
        2. an *empty* dict means "nothing was specified". For the Fine-tuned
           Deep channel family it resolves to the model-matched parameters;
           for every other model the empty dict is returned unchanged, so the
           historical call paths (MomaFOV passes {} when it creates its own
           engine) keep exactly today's effective parameters;
        3. no dict at all resolves from the checkpoint family: the Fine-tuned
           Deep channel model gets diameter 30 / cellprob 0 / flow 0.4 /
           min_size 15, every other model - legacy included - keeps
           DEFAULT_CHANNEL_PARAMS exactly as before.
        """
        override = self._channel_params_override
        if override:                            # non-empty explicit dict wins
            return override
        path = self._channel_path_for_params()
        family = self._channel_family_for(path)
        if override is not None and family not in CHANNEL_PARAMS_BY_FAMILY:
            return override                     # {} on a legacy path: unchanged
        if self._channel_params_cache is not None and self._channel_params_cache[0] == path:
            return self._channel_params_cache[1]
        if path:
            params, source = channel_params_for(path)
        elif override is None:
            params, source = dict(DEFAULT_CHANNEL_PARAMS), "legacy(no checkpoint)"
        else:
            params, source = dict(override), "explicit(empty, no checkpoint)"
        self._channel_params_cache = (path, params, source)
        logger.debug("channel eval params from %s: %s", source, params)
        return params

    @eval_channel_params.setter
    def eval_channel_params(self, value: Dict[str, Any]) -> None:
        self._channel_params_override = value
        self._channel_params_cache = None

    @property
    def channel_params_source(self) -> str:
        """Where the current channel eval params came from (log/evidence string).

        "explicit" (a non-empty dict was given), "explicit(empty)" (an empty
        dict on a model without family defaults, so it is used as-is),
        "family:<family>" (model-matched) or "legacy".
        """
        override = self._channel_params_override
        if override:
            return "explicit"
        self.eval_channel_params            # resolves and caches
        path = self._channel_path_for_params()
        if override is not None and self._channel_family_for(path) not in CHANNEL_PARAMS_BY_FAMILY:
            return "explicit(empty)"
        return self._channel_params_cache[2] if self._channel_params_cache else "legacy"

    @property
    def channel_model_family(self) -> str:
        """ModelInfo.family of the configured channel checkpoint ('' when unknown)."""
        path = self._channel_path_for_params()
        return channel_model_family(path) if path else ""

    # -- engine resolution -----------------------------------------------
    def _resolve_cell_model_spec(self) -> Dict[str, Any]:
        """Resolve and cache the cell checkpoint's engine (MoMa_CPM rules)."""
        checkpoint_path = self._cell_path()
        if (self._cell_model_spec is not None
                and self._cell_model_spec["checkpoint_path"] == checkpoint_path):
            return self._cell_model_spec

        engine, info = resolve_engine(checkpoint_path, self.cell_model_engine)
        spec: Dict[str, Any] = {
            "engine": engine,
            "is_omni": bool(info.is_omni),
            "tier": info.tier,
            "nout": info.nout,
            "backbone": info.backbone,
            "checkpoint_path": checkpoint_path,
            "resolved_path": info.path,
        }
        error = info.extra.get("detection_error")
        if error:
            spec["detection_error"] = error
            self._log(f"WARNING: Could not inspect cell checkpoint "
                      f"{checkpoint_path!r} ({error}). Using {engine}.")

        self._cell_model_spec = spec
        self.cell_model_info = info
        self.cell_model_engine_resolved = engine
        self.cell_model_checkpoint_info = dict(spec)
        details = ""
        if spec.get("nout") is not None:
            details = (f", nout={spec['nout']}, tier={spec.get('tier')}, "
                       f"backbone={spec.get('backbone')}")
        self._log(f"Cell model engine resolved to {engine}{details}: {checkpoint_path}")
        return spec

    def _cell_model_is_omnishim(self) -> bool:
        if self.cell_model_engine_resolved == "omnishim":
            return True
        return is_omnishim_model(self.cell_model)

    # -- loading ---------------------------------------------------------
    def _build_cell_segmenter(self, spec: Dict[str, Any]) -> Any:
        from .. import pipeline
        from ..core.errors import CheckpointError

        engine = spec["engine"]
        path = spec["resolved_path"]
        decoder = ENGINE_DECODERS[engine]
        kwargs: Dict[str, Any] = {"decoder": decoder, "gpu": self.gpu}
        if engine == "omnishim":
            kwargs["nout"] = spec.get("nout") or 3
        try:
            return pipeline.Segmenter.from_checkpoint(path, **kwargs)
        except CheckpointError:
            if not spec.get("detection_error"):
                raise
        # The checkpoint could not be inspected: like MoMa_CPM, hand it to the
        # model class directly and let cellpose's loader decide.
        from .. import models as omni_models
        gpu = self._gpu_flag()
        if engine == "omnishim":
            model = omni_models.OmniCellposeModel(gpu=gpu, pretrained_model=path,
                                                  nout=spec.get("nout") or 3)
        else:
            from cellpose import models as cp_models
            model = cp_models.CellposeModel(gpu=gpu, pretrained_model=path)
        return pipeline.Segmenter(model, self.cell_model_info, decoder=decoder)

    def _gpu_flag(self) -> bool:
        if self.gpu is not None:
            return bool(self.gpu)
        import torch
        return bool(torch.cuda.is_available())

    def _channel_identity_for(self, path: str) -> Optional[ModelInfo]:
        """detect_checkpoint result for a channel checkpoint (cached, tolerant).

        Returns None when the file cannot be inspected, in which case the
        historical plain-cellpose loader is used unchanged. A checkpoint whose
        refine.* tensors are present but not the supported layout raises: no
        loader may silently drop a trained refinement head.
        """
        from ..checkpoints import detect_checkpoint, is_deep_checkpoint

        if self._channel_identity_cache is not None and self._channel_identity_cache[0] == path:
            return self._channel_identity_cache[1]
        info: Optional[ModelInfo] = None
        try:
            info = detect_checkpoint(path)
        except Exception as exc:
            if is_deep_checkpoint(path):
                raise
            logger.info("channel checkpoint %r could not be inspected (%s); using the "
                        "plain cellpose loader as before", path, exc)
        self._channel_identity_cache = (path, info)
        return info

    def _build_channel_segmenter(self, path: str) -> Any:
        """Load a channel model through the loader its tensors need.

        The refined families (Fine-tuned Deep and shallow) need omnishim's own
        encoders (cellpose would drop the refinement head); every other channel
        model keeps the original path - plain cellpose, no validation - exactly
        as before.
        """
        from cellpose import models as cp_models
        from .. import pipeline

        info = self._channel_identity_for(path)
        if info is not None and info.family in REFINED_FAMILIES:
            return pipeline.Segmenter.from_checkpoint(path, decoder="auto",
                                                      gpu=self._gpu_flag())
        model = cp_models.CellposeModel(gpu=self._gpu_flag(), pretrained_model=path)
        legacy = ModelInfo(path=path, name=os.path.basename(path), decoder="cellpose")
        return pipeline.Segmenter(model, legacy, decoder="cellpose")

    def load_models(self, model: str = "channel") -> None:
        """Load the 'channel', 'cell' or 'all' models (no-op when loaded)."""
        if model == "channel":
            with self._channel_model_load_lock:
                if self.channel_model is not None:
                    return None
                path = self._channel_path()
                self._log(f"Loading channel model from {path}")
                segmenter = self._build_channel_segmenter(path)
                self.channel_segmenter = segmenter
                self.channel_model = segmenter.model
        elif model == "cell":
            with self._cell_model_load_lock:
                if self.cell_model is not None:
                    return None
                spec = self._resolve_cell_model_spec()
                self._log(f"Loading cell model ({spec['engine']}) from "
                          f"{spec['checkpoint_path']}")
                segmenter = self._build_cell_segmenter(spec)
                self.cell_segmenter = segmenter
                self.cell_model = segmenter.model
        elif model == "all":
            self._log("Loading all models")
            self.load_models(model="channel")
            self.load_models(model="cell")
        else:
            raise ValueError("model must be 'channel', 'cell' or 'all'.")
        return None

    def release_models(self, model: str = "all") -> None:
        """Drop the 'channel', 'cell' or 'all' models and empty the CUDA cache.

        Idempotent: releasing an unloaded model does nothing.
        """
        if model == "channel":
            if self.channel_model is None and self.channel_segmenter is None:
                return None
            self._log("Releasing channel model")
            segmenter, self.channel_segmenter = self.channel_segmenter, None
            if segmenter is not None:
                segmenter.model = None
            del segmenter
            del self.channel_model
            self.channel_model = None
            _empty_cuda_cache()
        elif model == "cell":
            with self._cell_eval_lock:     # never pull a model out of a running eval
                if self.cell_model is None and self.cell_segmenter is None:
                    return None
                self._log("Releasing cell model")
                segmenter, self.cell_segmenter = self.cell_segmenter, None
                if segmenter is not None:
                    segmenter.model = None
                del segmenter
                del self.cell_model
                self.cell_model = None
            _empty_cuda_cache()
        elif model == "all":
            if (self.channel_model is None and self.cell_model is None
                    and self.channel_segmenter is None and self.cell_segmenter is None):
                return None
            self._log("Releasing all models")
            self.release_models(model="channel")
            self.release_models(model="cell")
        else:
            raise ValueError("model must be 'channel', 'cell' or 'all'.")
        return None

    # -- provenance ------------------------------------------------------
    def describe_models(self) -> Dict[str, Any]:
        """Model provenance (paths and resolved engine) for logging.

        Same keys as MoMa_CPM.describe_models plus load state and the
        detection error, if any.
        """
        spec = self._resolve_cell_model_spec()
        try:
            channel_path: Optional[str] = os.path.abspath(self._channel_path())
        except ModelNotFoundError:
            channel_path = None
        return {
            "cell_model_path": os.path.abspath(spec["checkpoint_path"]),
            "channel_model_path": channel_path,
            "cell_model_engine_requested": self.cell_model_engine,
            "cell_model_engine_resolved": spec.get("engine"),
            "cell_model_is_omni": spec.get("is_omni"),
            "cell_model_tier": spec.get("tier"),
            "cell_model_nout": spec.get("nout"),
            "cell_model_backbone": spec.get("backbone"),
            "cell_model_detection_error": spec.get("detection_error"),
            "cell_model_loaded": self.cell_model is not None,
            "channel_model_loaded": self.channel_model is not None,
            "channel_model_family": self.channel_model_family,
            "channel_model_params_source": self.channel_params_source,
            "cell_model_class": (type(self.cell_model).__name__
                                 if self.cell_model is not None else None),
        }

    # -- inference -------------------------------------------------------
    def eval_images(self, imgs: Any, model: str = "channel") -> Any:
        """Evaluate images with the channel or cell model.

        Returns whatever the underlying model's eval returns; for cellpose 4
        that is (masks, flows, styles). Cell evaluations are serialised with a
        lock because one engine is shared by the pipeline's worker threads and
        OmniCellposeModel keeps per-call reconstruction state.
        """
        if model == "channel":
            if self.channel_model is None:
                self.load_models(model="channel")
            return self.channel_model.eval(imgs, **self.eval_channel_params)
        if model == "cell":
            with self._cell_eval_lock:
                # (re)load under the lock so a concurrent release_models("cell")
                # cannot leave us without a model between load and eval
                if self.cell_model is None:
                    self.load_models(model="cell")
                eval_params = cell_eval_kwargs(self.eval_cell_params,
                                               self._cell_model_is_omnishim())
                return self.cell_model.eval(imgs, **eval_params)
        raise ValueError("Model must be 'channel' or 'cell'.")

    def __repr__(self) -> str:
        return (f"MoMaCellposeEngine(cell={self.cell_model_path!r}, "
                f"channel={self.channel_model_path!r}, "
                f"engine={self.cell_model_engine!r}->{self.cell_model_engine_resolved!r})")


__all__ = [
    "CHANNEL_PARAMS_BY_FAMILY", "DEFAULT_CELL_MODEL", "DEFAULT_CELL_PARAMS",
    "DEFAULT_CHANNEL_MODEL", "DEFAULT_CHANNEL_PARAMS", "MoMaCellposeEngine",
    "cell_eval_kwargs", "channel_model_family", "channel_params_for",
    "find_default_model", "get_time_now",
]
