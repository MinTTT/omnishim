"""omnishim.viewer.config - settings of the napari cell-mask viewer."""

from __future__ import annotations

import json
import logging
import os
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

logger = logging.getLogger("omnishim.viewer.config")

#: Image formats the viewer accepts (case-insensitive, whole extension).
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".tif", ".tiff", ".png")
#: Trailing stem tokens that mark a file as a mask. '_cp_masks' (Cellpose GUI
#: output) must win over '_masks', so matching is always longest-first.
MASK_NAME_SUFFIXES: Tuple[str, ...] = ("_cp_masks", "_masks")
#: Trailing stem tokens that mark a flow-field file (neither image nor mask).
FLOW_NAME_SUFFIXES: Tuple[str, ...] = ("_cp_flows", "_flows")
#: Engine choices of the viewer; "Auto" lets the checkpoint decide.
ENGINES: Tuple[str, ...] = ("Auto", "cellpose", "omnipose", "cellpose3_native", "omnipose_native")
#: Initial layer parameters, applied only when the layers are first created.
DEFAULT_NAPARI_PARAMS: Dict[str, Any] = {"blending": "additive", "label_opacity": 0.4}

#: Segmentation parameters a model can override, and the limits of their widgets.
MODEL_PARAM_NAMES: Tuple[str, ...] = ("diameter", "cellprob_threshold", "flow_threshold", "niter")
CELLPROB_RANGE: Tuple[float, float] = (-6.0, 6.0)
FLOAT_TEXT_MAX = 999.0
NITER_MAX = 2000
#: Decimals kept by the Diameter and Flow fields. Qt's default of 2 would silently
#: turn a diameter of 30.016 into 30.02, or 30.001 into 30, which changes the masks.
PARAM_DECIMALS = 6

#: Environment variables read by ViewerConfig.from_env().
ENV_IMAGES_DIR = "OMNISHIM_VIEWER_IMAGES_DIR"
ENV_MODELS_DIR = "OMNISHIM_VIEWER_MODELS_DIR"
ENV_ENGINE = "OMNISHIM_VIEWER_ENGINE"
ENV_GPU = "OMNISHIM_VIEWER_GPU"
ENV_AUTOSAVE = "OMNISHIM_VIEWER_AUTOSAVE"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def normalize_engine(engine: Optional[str]) -> str:
    """Map a user-supplied engine name onto one of ENGINES (case-insensitive).

    Raises
    ------
    ValueError
        When the name is not a supported engine (see ENGINES).
    """
    if engine is None or str(engine).strip() == "":
        return "Auto"
    low = str(engine).strip().lower()
    if low == "omnishim":  # historical CLI spelling
        low = "omnipose"
    for choice in ENGINES:
        if choice.lower() == low:
            return choice
    raise ValueError(f"unknown engine {engine!r}; expected one of {ENGINES}")


def _parse_bool(value: Optional[str]) -> Optional[bool]:
    if value is None or value.strip() == "" or value.strip().lower() == "auto":
        return None
    low = value.strip().lower()
    if low in _TRUE:
        return True
    if low in _FALSE:
        return False
    raise ValueError(f"cannot interpret {value!r} as a boolean")


def validate_model_params(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Check segmentation parameters and return them with their canonical types.

    Keys are MODEL_PARAM_NAMES; a value of None means "leave unchanged" and is
    dropped. The whole mapping is checked before anything is returned, so callers
    never apply half of an invalid request.

    Raises
    ------
    ValueError
        For an unknown name or a value the viewer widgets cannot hold.
    """
    unknown = sorted(set(params) - set(MODEL_PARAM_NAMES))
    if unknown:
        raise ValueError(f"unknown model parameter(s) {unknown}; expected {list(MODEL_PARAM_NAMES)}")
    clean: Dict[str, Any] = {}
    for name in MODEL_PARAM_NAMES:
        value = params.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        if name == "niter":
            if value != int(value) or not 0 <= value <= NITER_MAX:
                raise ValueError(f"niter must be a whole number in 0..{NITER_MAX} (0 = automatic), got {value!r}")
            clean[name] = int(value)
            continue
        if name in ("diameter", "flow_threshold") and not 0 <= value <= FLOAT_TEXT_MAX:
            raise ValueError(f"{name} must be in 0..{FLOAT_TEXT_MAX:g} (diameter 0 requests a CP3 size model; "
                             f"flow_threshold 0 turns the flow filter off), got {value!r}")
        if name == "cellprob_threshold" and not CELLPROB_RANGE[0] <= value <= CELLPROB_RANGE[1]:
            raise ValueError(f"cellprob_threshold must be in {CELLPROB_RANGE}, got {value!r}")
        clean[name] = float(value)
    return clean


def load_model_params(path: "os.PathLike[str] | str") -> Dict[str, Dict[str, Any]]:
    """Read per-model parameters from a JSON file: {model: {parameter: value}}.

    A model key is a checkpoint file name or path (see ViewerConfig.params_for_model).

    Raises
    ------
    ValueError
        When the file cannot be read or does not have this shape.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read model parameters from {os.fspath(path)!r}: {exc}") from exc
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError(f"{os.fspath(path)!r} must map model names to parameter objects")
    return {str(k): validate_model_params(v) for k, v in data.items()}


@dataclass
class ViewerConfig:
    """Settings of the cell-mask viewer.

    Parameters
    ----------
    images_dir
        Folder with the phase images and their '<stem>_masks.<ext>' masks.
    models_dir
        Folder listed by omnishim.catalog.list_models(); None lets the catalog
        use its own discovery (OMNISHIM_MODEL_DIRS, config file, CPModels).
    engine
        Initial engine dropdown value; "Auto" uses the checkpoint decoder.
        Explicit choices also include cellpose3_native and omnipose_native.
    model
        Model name or path to preselect in the model dropdown (not loaded).
    mask_suffixes, flow_suffixes, image_extensions
        File-name conventions used to pair images with masks.
    mask_suffix
        Suffix used when a new mask file is written ('<stem>_masks<ext>').
    napari_params
        Initial layer parameters ('blending', 'label_opacity').
    brush_size
        Initial paint brush size of the mask layer.
    autosave
        Initial state of the "Auto save" checkbox.
    save_dir
        Initial target of "Save to other folder".
    gpu
        True/False forces the device; None uses CUDA when it is available.
    diameter, cellprob_threshold, flow_threshold, niter
        Initial segmentation parameters (niter=0 means automatic).
    model_params
        Parameters applied when a model is loaded: {model: {parameter: value}}.
        A key is a checkpoint file name or path; models without a key keep the
        values currently shown in the viewer.
    window_title
        Title of the napari main window.
    """

    images_dir: str = "./cells_mask"
    models_dir: Optional[str] = None
    engine: str = "Auto"
    model: Optional[str] = None
    mask_suffixes: Tuple[str, ...] = MASK_NAME_SUFFIXES
    flow_suffixes: Tuple[str, ...] = FLOW_NAME_SUFFIXES
    image_extensions: Tuple[str, ...] = SUPPORTED_IMAGE_EXTENSIONS
    mask_suffix: str = "_masks"
    napari_params: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_NAPARI_PARAMS))
    brush_size: int = 11
    autosave: bool = False
    save_dir: str = "./"
    gpu: Optional[bool] = None
    diameter: float = 30.0
    cellprob_threshold: float = 0.0
    flow_threshold: float = 0.4
    niter: int = 200
    model_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    window_title: str = "Mask Viewer"

    def __post_init__(self) -> None:
        self.engine = normalize_engine(self.engine)
        if not math.isfinite(self.diameter) or self.diameter < 0:
            raise ValueError("diameter must be nonnegative (0 requests a CP3 size model when present)")
        if self.niter < 0:
            raise ValueError("niter must be nonnegative (0 selects automatic iterations)")
        if not math.isfinite(self.cellprob_threshold) or not math.isfinite(self.flow_threshold):
            raise ValueError("flow and cell probability thresholds must be finite")
        self.images_dir = os.fspath(self.images_dir)
        self.save_dir = os.fspath(self.save_dir)
        if self.models_dir is not None:
            self.models_dir = os.fspath(self.models_dir)
        self.mask_suffixes = tuple(self.mask_suffixes)
        self.flow_suffixes = tuple(self.flow_suffixes)
        self.image_extensions = tuple(e.lower() if e.startswith(".") else "." + e.lower()
                                      for e in self.image_extensions)
        self.model_params = {str(k): validate_model_params(v) for k, v in (self.model_params or {}).items()}
        params = dict(DEFAULT_NAPARI_PARAMS)
        params.update(self.napari_params or {})
        self.napari_params = params

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None, **overrides: Any) -> "ViewerConfig":
        """Build a config from OMNISHIM_VIEWER_* variables, then apply overrides.

        Overrides whose value is None are ignored, so argparse results can be
        passed straight through.
        """
        env = os.environ if environ is None else environ
        kwargs: Dict[str, Any] = {}
        if env.get(ENV_IMAGES_DIR):
            kwargs["images_dir"] = env[ENV_IMAGES_DIR]
        if env.get(ENV_MODELS_DIR):
            kwargs["models_dir"] = env[ENV_MODELS_DIR]
        if env.get(ENV_ENGINE):
            kwargs["engine"] = env[ENV_ENGINE]
        if env.get(ENV_GPU):
            kwargs["gpu"] = _parse_bool(env[ENV_GPU])
        if env.get(ENV_AUTOSAVE):
            kwargs["autosave"] = bool(_parse_bool(env[ENV_AUTOSAVE]))
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)

    def replace(self, **changes: Any) -> "ViewerConfig":
        """Copy of this config with some fields changed."""
        return replace(self, **changes)

    def params_for_model(self, path: "os.PathLike[str] | str") -> Dict[str, Any]:
        """Parameters configured for a checkpoint; empty when it has none.

        A key holding a path wins over one holding only the file name, so two
        checkpoints with the same name in different folders can be told apart.
        """
        path = os.fspath(path)
        target = Path(path).expanduser().resolve()
        for key, value in self.model_params.items():
            if os.path.dirname(key) and Path(key).expanduser().resolve() == target:
                return dict(value)
        return dict(self.model_params.get(os.path.basename(path), {}))

    def use_gpu(self) -> bool:
        """Resolve gpu=None to "CUDA available" (torch is imported lazily)."""
        if self.gpu is not None:
            return bool(self.gpu)
        try:
            import torch

            available = bool(torch.cuda.is_available())
        except Exception:  # pragma: no cover - torch is a hard dependency
            available = False
        if not available:
            logger.info("GPU is not available, using CPU.")
        return available


#: Backwards-compatible alias (the name used in docs/PORT_SPEC.md).
OmnishimViewerConfig = ViewerConfig


def resolve_models_dir(models_dir: Optional[os.PathLike | str] = None) -> Optional[Path]:
    """Folder the model dropdown lists.

    Resolution order: the explicit argument, OMNISHIM_VIEWER_MODELS_DIR, the
    first existing folder from omnishim.catalog.discover_model_dirs(), and
    finally ./CPModels when it exists. Returns None when nothing is found
    (the catalog then applies its own defaults).
    """
    if models_dir is not None and str(models_dir) != "":
        return Path(models_dir).expanduser()
    env = os.environ.get(ENV_MODELS_DIR)
    if env:
        return Path(env).expanduser()
    try:
        from omnishim.catalog import discover_model_dirs

        for candidate in discover_model_dirs():
            if Path(candidate).is_dir():
                return Path(candidate)
    except Exception as exc:
        logger.debug("catalog model-dir discovery unavailable: %s", exc)
    local = Path("CPModels")
    if local.is_dir():
        return local
    return None
