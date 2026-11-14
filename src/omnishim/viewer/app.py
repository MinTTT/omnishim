"""omnishim.viewer.app - napari cell-mask viewer (port of Moma_CPM_cell_mask_viewer.py).

Importing this module has no GUI side effects: napari and magicgui are only
imported when build_viewer() / ViewerApp() / main() run.

Layout
------
* pure helpers (file naming, image/mask pairing, dtype coercion, relabeling,
  model discovery and loading) that can be used and tested without Qt;
* ViewerApp, which owns the napari viewer, the magicgui widgets and the
  per-folder state (images_dir, imgs_masks, image_list);
* build_viewer(config) -> ViewerApp and main(argv) -> napari.run().

Key bindings: Right/Left next/previous image, 's' save mask, 'n' add a new
mask (paint tool with max+1), 'r' run the loaded model.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    ENGINES,
    FLOW_NAME_SUFFIXES,
    MASK_NAME_SUFFIXES,
    SUPPORTED_IMAGE_EXTENSIONS,
    PARAM_DECIMALS,
    ViewerConfig,
    load_model_params,
    normalize_engine,
    resolve_models_dir,
    validate_model_params,
)

logger = logging.getLogger("omnishim.viewer.app")

#: Mask formats that can hold labels > 65535 (PNG is capped at 16 bit).
LOSSLESS_MASK_EXTENSIONS: Tuple[str, ...] = (".tif", ".tiff")
#: Layer names used by the viewer.
IMAGE_LAYER = "phase_image"
MASK_LAYER = "cell_mask"
#: Placeholder shown in the model dropdown when nothing is selected.
NO_MODEL = "None"
#: Engine dropdown value -> decoder name passed to Segmenter.from_checkpoint.
ENGINE_TO_DECODER: Dict[str, str] = {"Auto": "auto", "cellpose": "cellpose", "omnipose": "omnipose",
                                     "cellpose3_native": "cellpose3_native", "omnipose_native": "omnipose_native"}
#: Decoders whose automatic iteration count is requested with niter=None (see eval_kwargs).
_OMNI_DECODERS = ("omnipose", "omnipose_native")

__all__ = [
    "IMAGE_LAYER", "MASK_LAYER", "NO_MODEL", "LOSSLESS_MASK_EXTENSIONS", "ENGINE_TO_DECODER",
    "is_supported_image", "to_2d_grayscale", "mask_for_format", "image_for_format",
    "split_image_name", "mask_name_for_image", "get_image_mask", "getImageMask",
    "sort_image_list", "read_image_dir", "renumber_labels", "next_free_label",
    "ModelChoice", "list_model_choices", "LoadedModel", "load_segmentation_model",
    "ViewerApp", "build_viewer", "build_arg_parser", "config_from_argv", "main",
]


# ---------------------------------------------------------------------------
# file naming / pairing helpers (pure)
# ---------------------------------------------------------------------------

def is_supported_image(filename: str, extensions: Sequence[str] = SUPPORTED_IMAGE_EXTENSIONS) -> bool:
    """True when 'filename' has one of the supported image extensions.

    Case-insensitive and anchored on the whole extension, so 'IMG.PNG' and
    'a.TIFF' match while look-alikes such as 'img.t' / 'img.np' do not.
    """
    return os.path.splitext(filename)[1].lower() in tuple(e.lower() for e in extensions)


def split_image_name(
    filename: str,
    mask_suffixes: Sequence[str] = MASK_NAME_SUFFIXES,
    flow_suffixes: Sequence[str] = FLOW_NAME_SUFFIXES,
) -> Tuple[str, str]:
    """Split a filename into (pairing stem, role).

    role is 'mask', 'flow' or 'image'. Only the mask/flow role suffix is
    stripped; an image keeps its full basename as its stem. Suffix matching is
    case-insensitive and longest-first ('_cp_masks' before '_masks').

    >>> split_image_name('fov_1.png')
    ('fov_1', 'image')
    >>> split_image_name('fov_1_masks.png')
    ('fov_1', 'mask')
    >>> split_image_name('fov_1_cp_masks.png')
    ('fov_1', 'mask')
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    low = stem.lower()
    for sfx in sorted(mask_suffixes, key=len, reverse=True):
        if sfx and low.endswith(sfx.lower()):
            return stem[: -len(sfx)], "mask"
    for sfx in sorted(flow_suffixes, key=len, reverse=True):
        if sfx and low.endswith(sfx.lower()):
            return stem[: -len(sfx)], "flow"
    return stem, "image"


def mask_name_for_image(
    image_name: str,
    suffix: str = "_masks",
    mask_suffixes: Sequence[str] = MASK_NAME_SUFFIXES,
) -> str:
    """Name of the mask file belonging to image_name ('<stem>_masks<ext>').

    >>> mask_name_for_image('fov_1.png')
    'fov_1_masks.png'
    """
    stem, _ = split_image_name(image_name, mask_suffixes=mask_suffixes)
    return stem + suffix + os.path.splitext(image_name)[1]


def get_image_mask(
    images_dir: "os.PathLike[str] | str",
    extensions: Sequence[str] = SUPPORTED_IMAGE_EXTENSIONS,
    mask_suffixes: Sequence[str] = MASK_NAME_SUFFIXES,
    flow_suffixes: Sequence[str] = FLOW_NAME_SUFFIXES,
) -> Dict[str, Optional[str]]:
    """Find image/mask pairs in images_dir.

    Images pair with masks by basename (fov_0_10.tif + fov_0_10_masks.tif).
    Mask and flow files never appear as keys. When several masks share a stem
    the one with the image's extension wins.

    Returns
    -------
    dict
        image filename -> mask filename, or None when the image has no mask yet.
    """
    files = [f for f in os.listdir(images_dir)
             if is_supported_image(f, extensions) and os.path.isfile(os.path.join(images_dir, f))]
    masks_by_stem: Dict[str, List[str]] = {}
    phase_imgs: List[str] = []
    for name in sorted(files):
        stem, role = split_image_name(name, mask_suffixes, flow_suffixes)
        if role == "mask":
            masks_by_stem.setdefault(stem, []).append(name)
        elif role == "image":  # flow files are neither image nor mask
            phase_imgs.append(name)
    image_mask: Dict[str, Optional[str]] = {}
    for phase_img in phase_imgs:
        stem, _ = split_image_name(phase_img, mask_suffixes, flow_suffixes)
        candidates = masks_by_stem.get(stem)
        if not candidates:
            image_mask[phase_img] = None
            continue
        img_ext = os.path.splitext(phase_img)[1].lower()
        same_ext = [m for m in candidates if os.path.splitext(m)[1].lower() == img_ext]
        image_mask[phase_img] = (same_ext or candidates)[0]
    return image_mask


#: Name used by the reference script.
getImageMask = get_image_mask


def sort_image_list(names: Sequence[str]) -> List[str]:
    """Sort by the trailing '_<int>' token (fov_2 < fov_10), else alphabetically."""
    names = list(names)
    try:
        return sorted(names, key=lambda val: int(os.path.splitext(val)[0].split("_")[-1]))
    except ValueError:
        return sorted(names)


def read_image_dir(
    images_dir: "os.PathLike[str] | str", config: Optional[ViewerConfig] = None
) -> Tuple[Dict[str, Optional[str]], List[str]]:
    """Return (imgs_masks, image_list) for a folder (both empty when it does not exist)."""
    cfg = config or ViewerConfig()
    if not os.path.isdir(images_dir):
        logger.warning("image directory %s does not exist", images_dir)
        print(f"Open image directory: {images_dir} does not exist, 0 images found.")
        return {}, []
    imgs_masks = get_image_mask(images_dir, cfg.image_extensions, cfg.mask_suffixes, cfg.flow_suffixes)
    image_list = sort_image_list(imgs_masks.keys())
    print(f"Open new image directory: {images_dir}, {len(image_list)} images found.")
    return imgs_masks, image_list


# ---------------------------------------------------------------------------
# array helpers (pure)
# ---------------------------------------------------------------------------

def to_2d_grayscale(data: np.ndarray, name: str = "") -> np.ndarray:
    """Return image/mask data as a 2-D array (RGB/RGBA colour channels collapsed).

    Integer data keeps its dtype (channels averaged and rounded) so label values
    stay exact; float data goes through skimage.color.rgb2gray.
    """
    data = np.asarray(data)
    if data.ndim == 2:
        return data
    if data.ndim == 3 and data.shape[-1] in (3, 4):
        rgb = data[..., :3]
        if np.issubdtype(data.dtype, np.integer):
            gray = np.rint(rgb.astype(np.float64).mean(axis=-1)).astype(data.dtype)
        else:
            from skimage.color import rgb2gray

            gray = rgb2gray(rgb)
        if name:
            print(f"{name} is a colour image ({data.shape[-1]} channels); "
                  f"converted to grayscale {gray.shape}")
        return gray
    return data


def mask_for_format(mask: np.ndarray, filename: str) -> np.ndarray:
    """Return mask data for saving as filename; warn when PNG would clip labels > 65535."""
    ext = os.path.splitext(filename)[1].lower()
    mask = np.asarray(mask)
    if ext in LOSSLESS_MASK_EXTENSIONS or not np.issubdtype(mask.dtype, np.integer):
        return mask
    max_label = int(mask.max()) if mask.size else 0
    if max_label > np.iinfo(np.uint16).max:
        msg = (f"Warning -> {filename} cannot store label {max_label} "
               f"(PNG is limited to {np.iinfo(np.uint16).max}). Save as .tif/.tiff to keep "
               f'all cells, or use "Renumber masks" to compress the label range first.')
        print(msg)
        logger.warning(msg)
    return mask


def image_for_format(image: np.ndarray, filename: str) -> np.ndarray:
    """Return image data for saving as filename (float -> 8-bit for PNG)."""
    image = np.asarray(image)
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".png" and not np.issubdtype(image.dtype, np.integer):
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    return image


def renumber_labels(mask: np.ndarray) -> np.ndarray:
    """Relabel mask to contiguous labels 1..N (0 stays background), keeping the dtype."""
    mask = np.asarray(mask)
    labs = np.unique(mask)
    labs = labs[labs > 0]
    if len(labs) == 0:
        return mask.copy()
    return np.where(mask > 0, np.searchsorted(labs, mask) + 1, 0).astype(mask.dtype)


def next_free_label(mask: np.ndarray) -> Tuple[int, np.ndarray]:
    """(max + 1, mask); the mask is promoted to uint16/int32 if its dtype would overflow."""
    mask = np.asarray(mask)
    new_label = (int(mask.max()) if mask.size else 0) + 1
    dt = mask.dtype
    if np.issubdtype(dt, np.integer) and new_label > np.iinfo(dt).max:
        mask = mask.astype(np.uint16 if new_label <= np.iinfo(np.uint16).max else np.int32)
    return new_label, mask


def _as_label_array(mask: Any, shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Coerce a model / file mask to an integer array napari's Labels layer accepts."""
    m = mask
    if isinstance(m, (list, tuple)):
        m = m[0]
    m = np.asarray(m)
    if shape is not None and m.ndim == len(shape) + 1 and m.shape[0] == 1:
        m = m[0]
    if not np.issubdtype(m.dtype, np.integer):
        m = np.rint(m).astype(np.int32)
    return m


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelChoice:
    """One entry of the model dropdown."""

    label: str
    path: str
    name: str
    decoder: Optional[str] = None
    backbone: Optional[str] = None
    info: Any = None


def _choice_label(name: str, decoder: Optional[str], backbone: Optional[str]) -> str:
    tags = [t for t in (decoder, backbone) if t]
    return f"{name} [{'/'.join(tags)}]" if tags else name


def _engine_of(info: Any) -> Optional[str]:
    decoder = getattr(info, "decoder", None) or None
    if decoder:
        return str(decoder)
    if getattr(info, "is_omni", False):
        return "omnipose"
    return None


def _list_dir_models(models_dir: Optional[Path]) -> List[ModelChoice]:
    """Reference behaviour: every file in models_dir plus models_dir/models/."""
    if models_dir is None or not models_dir.is_dir():
        return []
    out: List[ModelChoice] = []
    for sub in ("", "models"):
        folder = models_dir / sub if sub else models_dir
        if not folder.is_dir():
            continue
        for entry in sorted(folder.iterdir(), key=lambda p: p.name):
            if entry.is_file() and not entry.name.startswith("."):
                name = f"{sub}/{entry.name}" if sub else entry.name
                out.append(ModelChoice(label=name, path=str(entry), name=name))
    return out


def list_model_choices(models_dir: "os.PathLike[str] | str | None" = None) -> List[ModelChoice]:
    """Models offered by the viewer's dropdown.

    Uses omnishim.catalog.list_models(models_dir=...); the display label is
    "<info.name> [<decoder>/<backbone>]". When the catalog is unavailable or
    fails, the folder from resolve_models_dir() is listed like the reference
    script did (top level + models/ subfolder).
    """
    choices: List[ModelChoice] = []
    try:
        from omnishim import catalog

        infos = catalog.list_models(models_dir=models_dir)
        for info in infos:
            path = str(getattr(info, "path", ""))
            name = getattr(info, "name", "") or Path(path).name
            decoder = _engine_of(info)
            backbone = getattr(info, "backbone", None)
            choices.append(ModelChoice(_choice_label(name, decoder, backbone), path, name,
                                       decoder, backbone, info))
    except Exception as exc:
        logger.info("omnishim.catalog unavailable (%s); listing the models folder", exc)
        choices = _list_dir_models(resolve_models_dir(models_dir))
    # magicgui needs unique labels
    seen: Dict[str, int] = {}
    unique: List[ModelChoice] = []
    for ch in choices:
        n = seen.get(ch.label, 0)
        seen[ch.label] = n + 1
        if n:
            ch = ModelChoice(f"{ch.label} ({n + 1})", ch.path, ch.name, ch.decoder, ch.backbone, ch.info)
        unique.append(ch)
    return unique


@dataclass
class LoadedModel:
    """A model ready to segment the current image.

    backend is 'segmenter' for all supported model families. Legacy CP4
    compatibility loaders may use 'omnishim_legacy' or 'cellpose'.
    decoder records the actual reconstruction algorithm, including native ones.
    """

    model: Any
    backend: str
    decoder: str
    path: str
    info: Any = None

    @property
    def is_omni(self) -> bool:
        return self.decoder in _OMNI_DECODERS

    def eval_kwargs(self, *, diameter: Optional[float] = 30.0, cellprob_threshold: float = 0.0,
                    flow_threshold: float = 0.4, niter: Optional[int] = 0) -> Dict[str, Any]:
        """Keyword arguments passed to model.eval for the viewer parameters.

        niter=0 or None means automatic: None for the omnipose decoder (width-based
        estimate); cellpose treats 0 and None alike (200 / rescale).
        """
        it = int(niter) if niter is not None else 0
        if it < 0:
            raise ValueError("niter must be nonnegative (0 selects automatic iterations)")
        if diameter is not None and (not np.isfinite(diameter) or diameter < 0):
            raise ValueError("diameter must be nonnegative, or None for the model default")
        if not np.isfinite(flow_threshold) or not np.isfinite(cellprob_threshold):
            raise ValueError("flow and cell probability thresholds must be finite")
        kwargs: Dict[str, Any] = dict(diameter=None if diameter is None else float(diameter),
                                      flow_threshold=float(flow_threshold),
                                      cellprob_threshold=float(cellprob_threshold))
        if self.backend == "omnishim_legacy":
            kwargs["omni_niter"] = it if it > 0 else None
        elif self.is_omni:
            kwargs["niter"] = it if it > 0 else None
        else:
            kwargs["niter"] = it
        return kwargs

    def segment(self, image: np.ndarray, **params: Any) -> np.ndarray:
        """Segment one 2-D image and return its label mask (see eval_kwargs)."""
        image = np.asarray(image)
        if image.ndim != 2:
            raise ValueError(f"the mask viewer expects one 2D grayscale image; got shape {image.shape}")
        out = self.model.eval(image, **self.eval_kwargs(**params))
        masks = out.masks if hasattr(out, "masks") else out[0]
        masks = _as_label_array(masks, image.shape)
        if masks.shape != image.shape:
            raise ValueError(f"model returned mask shape {masks.shape} for image shape {image.shape}")
        return masks

    def release(self) -> None:
        rel = getattr(self.model, "release", None)
        if callable(rel):
            try:
                rel()
            except Exception as exc:  # pragma: no cover - best effort
                logger.debug("release failed: %s", exc)


def _decoder_from_info(info: Any, requested: str) -> str:
    if requested in ENGINE_TO_DECODER.values() and requested != "auto":
        return requested
    dec = _engine_of(info)
    return dec if dec in ("omnipose", "cellpose3_native", "omnipose_native") else "cellpose"


def load_segmentation_model(path: "os.PathLike[str] | str", engine: str = "Auto",
                            gpu: bool = False) -> LoadedModel:
    """Load a checkpoint path or catalog name through Segmenter.

    Auto follows checkpoint metadata. Native, missing, corrupt and incompatible
    checkpoints report their load error; they never switch to a stock CP4 model.
    A legacy loader is used only for an inspected CP4 checkpoint with the same
    reconstruction algorithm.
    """
    from omnishim.catalog import find_model
    from omnishim.core.errors import CheckpointError, ModelNotFoundError

    path = os.fspath(path)
    engine = normalize_engine(engine)
    decoder = ENGINE_TO_DECODER[engine]
    try:
        path = str(find_model(path))
    except ModelNotFoundError:
        # Segmenter also resolves built-in model identifiers. Let it report a
        # missing name itself; a failed lookup never authorizes a fallback.
        pass
    try:
        from omnishim import Segmenter

        seg = Segmenter.from_checkpoint(path, decoder=decoder, gpu=gpu)
        info = getattr(seg, "info", None)
        loaded = LoadedModel(seg, "segmenter", _decoder_from_info(info, decoder), path, info)
        print(f"Load Model -> omnishim Segmenter, decoder={loaded.decoder}, "
              f"backbone={getattr(info, 'backbone', None)}, nout={getattr(info, 'nout', None)}")
        return loaded
    except Exception as exc:
        failure = exc
    # Compatibility with old CP4 installations is deliberately narrow. A native
    # loader failure or unknown checkpoint must retain its original error.
    try:
        from omnishim.checkpoints import inspect_checkpoint

        info = inspect_checkpoint(path)
    except Exception:
        info = None
    actual_decoder = _engine_of(info) or decoder
    requested_own_decoder = engine == "Auto" or decoder == actual_decoder
    if (getattr(info, "family", None) == "cellpose4" and requested_own_decoder
            and not decoder.endswith("_native") and not actual_decoder.endswith("_native")):
        logger.warning("Segmenter failed for %s: %s; trying the legacy %s loader",
                       path, failure, actual_decoder)
        try:
            if actual_decoder == "omnipose":
                from omnishim.models import OmniCellposeModel

                model = OmniCellposeModel(gpu=gpu, pretrained_model=path, nout=info.nout or 3)
                return LoadedModel(model, "omnishim_legacy", actual_decoder, path, info)
            from cellpose import models as cp_models

            model = cp_models.CellposeModel(gpu=gpu, pretrained_model=path)
            return LoadedModel(model, "cellpose", actual_decoder, path, info)
        except Exception as exc:
            raise CheckpointError(
                f"could not load {path!r} with engine {engine}: {failure}; "
                f"legacy {actual_decoder} loader also failed: {exc}") from failure
    raise CheckpointError(
        f"could not load {path!r} with engine {engine}: {failure}. "
        "Use Auto for the checkpoint's own decoder; check the file with 'omnishim info MODEL'.") from failure

# ---------------------------------------------------------------------------
# application
# ---------------------------------------------------------------------------

class ViewerApp:
    """The cell-mask viewer: napari viewer + magicgui widgets + folder state.

    Parameters
    ----------
    config
        Viewer settings; defaults to ViewerConfig().
    viewer
        Existing napari Viewer, or a headless napari.components.ViewerModel,
        to attach to. None creates napari.Viewer(show=show).
    show
        Show the window when the viewer is created here.
    """

    #: key -> method name (napari calls key callbacks with the viewer).
    KEY_BINDINGS: Dict[str, str] = {
        "Right": "next_image",
        "Left": "previous_image",
        "r": "evaluate_image",
        "s": "save_mask_image",
        "n": "add_new_mask",
    }

    def __init__(self, config: Optional[ViewerConfig] = None, viewer: Any = None, *,
                 show: bool = True) -> None:
        from magicgui import widgets as W

        self.config = config or ViewerConfig()
        cfg = self.config
        self.images_dir: str = cfg.images_dir
        self.imgs_masks: Dict[str, Optional[str]] = {}
        self.image_list: List[str] = []
        self.model: Optional[LoadedModel] = None
        self._model_choices: Dict[str, ModelChoice] = {}
        self._label_hooked: Any = None

        # Create the window before anything imports torch. On Windows torch adds
        # the conda env's Library\\bin to the DLL search path, and when Qt is only
        # partly loaded, napari's QtSvg import then resolves against conda's
        # different Qt build and fails ("The specified procedure could not be found").
        if viewer is None:
            import napari

            viewer = napari.Viewer(show=show, title=cfg.window_title)
        self.viewer = viewer
        self.gpu: bool = cfg.use_gpu()  # imports torch

        # --- folder / navigation ----------------------------------------------
        self.open_dir_selector = W.FileEdit(name="Select other dir", value=self.images_dir, mode="d")
        self.open_dir_button = W.PushButton(name="Select other folder", text="Select other folder")
        self.slider = W.IntSlider(name="Image_index", min=1, max=1, value=1)
        self.image_label = W.Label(name="image_name", value="Image name")
        self.max_label = W.Label(name="max_label", value="0")
        self.previous_button = W.PushButton(name="Previous Image", text="Previous Image")
        self.next_button = W.PushButton(name="Next Image", text="Next Image")
        # --- saving / editing -----------------------------------------------------
        self.save_button = W.PushButton(name="Save", text="Save")
        self.autosave_check = W.CheckBox(name="Auto save", value=bool(cfg.autosave))
        self.renumber_button = W.PushButton(name="Renumber masks", text="Renumber masks")
        self.add_mask_button = W.PushButton(name="Add new mask", text="Add new mask")
        self.save_dir_selector = W.FileEdit(name="Select save dir", value=cfg.save_dir, mode="d")
        self.save_dir_button = W.PushButton(name="Save to other folder", text="Save to other folder")
        self.delete_button = W.PushButton(name="Delete Current image", text="Delete")
        # --- segmentation -----------------------------------------------------------
        # The model list is read BEFORE the dropdown is built and handed to the
        # constructor on purpose: napari/magicgui rebuilds the native combo box
        # from the *constructor* choices whenever the widget tree is re-synced
        # (adding a layer is enough), which silently drops choices assigned
        # afterwards. _ensure_model_choices() repairs any remaining drift.
        self._choice_labels: List[str] = []
        initial_choices = list_model_choices(cfg.models_dir)
        self._model_choices = {c.label: c for c in initial_choices}
        self._choice_labels = [c.label for c in initial_choices] + [NO_MODEL]
        self.model_selector = W.Dropdown(name="Model", choices=list(self._choice_labels),
                                         value=NO_MODEL)
        self.engine_selector = W.Dropdown(name="Engine", choices=list(ENGINES), value=cfg.engine)
        self.model_info_label = W.Label(name="model_info", value="no model loaded")
        self.load_model_button = W.PushButton(name="Load Model", text="Load Model")
        self.diameter_text = W.FloatText(name="Diameter", value=float(cfg.diameter), step=1)
        self.cellprob_slider = W.FloatSlider(name="CellProb", min=-6, max=6,
                                             value=float(cfg.cellprob_threshold))
        self.flow_text = W.FloatText(name="Flow", value=float(cfg.flow_threshold), step=0.1)
        for widget, value in ((self.diameter_text, cfg.diameter), (self.flow_text, cfg.flow_threshold)):
            widget.native.setDecimals(PARAM_DECIMALS)  # before setting the value, which would round
            widget.value = float(value)
        # niter: 0 = auto (cellpose: 200/rescale, omnipose: width-based estimate)
        self.niter_text = W.IntText(name="niter", value=int(cfg.niter), min=0, max=2000, step=10)
        self.run_model_button = W.PushButton(name="Run Model", text="Run Model")

        # --- containers ---------------------------------------------------------------
        self.select_dir_container = W.Container(widgets=[self.open_dir_selector, self.open_dir_button],
                                                layout="horizontal")
        self.navigation_container = W.Container(widgets=[self.previous_button, self.next_button],
                                                layout="horizontal")
        self.save_container = W.Container(widgets=[self.save_button, self.autosave_check])
        self.edit_container = W.Container(widgets=[self.renumber_button, self.add_mask_button],
                                          layout="horizontal")
        self.save_other_dir_container = W.Container(widgets=[self.save_dir_selector, self.save_dir_button])
        self.widget_container = W.Container(
            widgets=[self.select_dir_container, self.slider, self.image_label, self.max_label,
                     self.navigation_container, self.save_container, self.edit_container,
                     self.save_other_dir_container],
            layout="vertical")
        self.params_container = W.Container(widgets=[self.diameter_text, self.cellprob_slider,
                                                     self.flow_text, self.niter_text])
        self.model_container = W.Container(
            widgets=[self.model_selector, self.engine_selector, self.model_info_label,
                     self.load_model_button, self.params_container, self.run_model_button],
            layout="vertical")

        # --- signals ------------------------------------------------------------------
        self.open_dir_button.changed.connect(self.open_new_image_dir)
        self.slider.changed.connect(self.show_images)
        self.next_button.changed.connect(self.next_image)
        self.previous_button.changed.connect(self.previous_image)
        self.save_button.changed.connect(self.save_mask_image)
        self.save_dir_button.changed.connect(self.save_mask_and_image_to_other_folder)
        self.delete_button.changed.connect(self.delete_image_mask)
        self.renumber_button.changed.connect(self.renumber_masks)
        self.add_mask_button.changed.connect(self.add_new_mask)
        self.load_model_button.changed.connect(self.load_model)
        self.run_model_button.changed.connect(self.evaluate_image)

        self._install_dock_widgets()
        self._bind_keys()
        self._hook_layer_events()

        # apply config.model / current catalog state now that the widgets exist
        self.refresh_model_list()

        self.set_images_dir(self.images_dir)

    # ------------------------------------------------------------------ wiring
    def _install_dock_widgets(self) -> None:
        window = getattr(self.viewer, "window", None)
        if window is None:  # headless ViewerModel
            return
        window.add_dock_widget(self.widget_container, area="right", name="Mask viewer")
        window.add_dock_widget(self.model_container, area="right", name="Segmentation")
        window.add_dock_widget(self.delete_button, area="right", name="Delete")
        try:
            window._qt_window.setWindowTitle(self.config.window_title)
        except Exception:
            pass

    def _bind_keys(self) -> None:
        for key, method in self.KEY_BINDINGS.items():
            func = getattr(self, method)

            def callback(_viewer: Any = None, _func: Any = func) -> None:
                _func()

            callback.__name__ = method
            self.viewer.bind_key(key, callback, overwrite=True)

    def _hook_layer_events(self) -> None:
        """Re-apply the model choices whenever the layer list changes.

        Adding/removing a layer makes napari re-sync the magicgui widget tree,
        which rebuilds the dropdown's native combo box from its constructor
        choices and drops the catalogue items. Repairing on the layer events is
        the cheapest reliable place to catch that.
        """
        events = getattr(getattr(self.viewer, "layers", None), "events", None)
        if events is None:  # pragma: no cover - headless ViewerModel has it too
            return
        for name in ("inserted", "removed"):
            event = getattr(events, name, None)
            if event is None:
                continue
            try:
                event.connect(self._ensure_model_choices)
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("could not hook %s: %s", name, exc)

    def _ensure_model_choices(self, *_: Any) -> None:
        """Restore the model dropdown items if the widget tree reset them."""
        expected = list(self._choice_labels)
        if not expected:
            return
        try:
            if list(self.model_selector.choices) == expected:
                return
        except Exception:  # pragma: no cover - deleted native widget
            return
        current = self.model_selector.value
        try:
            with self.model_selector.changed.blocked():
                self.model_selector.choices = expected
            if current in expected:
                self.model_selector.value = current
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("could not restore model choices: %s", exc)

    def return_focus_to_viewer(self) -> None:
        """Give keyboard focus back to the canvas so the key bindings keep working."""
        try:
            self.slider.native.clearFocus()
        except Exception:
            pass
        try:
            self.viewer.window._qt_window.setFocus()
        except Exception:
            pass

    # ------------------------------------------------------------------ state helpers
    @property
    def current_index(self) -> int:
        """1-based index of the image shown (slider value)."""
        return int(self.slider.value)

    @property
    def current_image_name(self) -> Optional[str]:
        idx = self.current_index
        if self.image_list and 1 <= idx <= len(self.image_list):
            return self.image_list[idx - 1]
        return None

    def mask_name_for(self, image_name: str) -> str:
        """Existing mask file of image_name, or the '<stem>_masks<ext>' name for a new one."""
        mask_name = self.imgs_masks.get(image_name)
        if mask_name:
            return mask_name
        return mask_name_for_image(image_name, self.config.mask_suffix, self.config.mask_suffixes)

    def _has_layer(self, name: str) -> bool:
        return name in self.viewer.layers

    def _clear_view(self) -> None:
        self.viewer.layers.select_all()
        self.viewer.layers.remove_selected()
        self._label_hooked = None
        self.image_label.value = "Image name"
        self.max_label.value = "0"

    def _set_slider_range(self, n_images: int, value: int = 1) -> None:
        # The slider spans 1..n_images. Signals are blocked while the range is
        # changed so a clamped value cannot fire 'changed' half-way through.
        upper = max(int(n_images), 1)
        value = min(max(int(value), 1), upper)
        with self.slider.changed.blocked():
            if upper >= self.slider.max:
                self.slider.max = upper
                self.slider.value = value
            else:
                self.slider.value = value
                self.slider.max = upper

    # ------------------------------------------------------------------ folder
    def set_images_dir(self, images_dir: "os.PathLike[str] | str") -> int:
        """Switch to images_dir and show its first image; returns the number of images."""
        self.images_dir = os.fspath(images_dir)
        self.imgs_masks, self.image_list = read_image_dir(self.images_dir, self.config)
        self._set_slider_range(len(self.image_list), 1)
        if not self.image_list:
            self._clear_view()
            return 0
        self.show_images()
        return len(self.image_list)

    def open_new_image_dir(self, _: Any = None) -> None:
        """'Select other folder' button: open the folder chosen in the dir selector."""
        new_dir = os.fspath(self.open_dir_selector.value)
        if not os.path.exists(new_dir):
            print(f"Error: {new_dir} does not exist")
            return None
        if self.set_images_dir(new_dir) == 0:
            print("No images found in the new directory")
        return None

    # ------------------------------------------------------------------ display
    def show_images(self, _: Any = None) -> None:
        """Show the image at the slider position.

        Existing layers are updated in place, so the user's layer settings
        (brush size, opacity, mode, selected label, ...) survive image changes.
        """
        from skimage import io

        image_name = self.current_image_name
        if image_name is None:
            return None
        print(f"Showing image -> {self.current_index} / {len(self.image_list)}")
        image = to_2d_grayscale(io.imread(os.path.join(self.images_dir, image_name)), name=image_name)
        mask_name = self.imgs_masks.get(image_name)
        if mask_name:
            mask = to_2d_grayscale(io.imread(os.path.join(self.images_dir, mask_name)), name=mask_name)
            mask = _as_label_array(mask)
        else:
            # blank mask; uint16 leaves room for more cells than uint8
            mask = np.zeros(image.shape, dtype=np.uint16)

        params = self.config.napari_params
        if self._has_layer(IMAGE_LAYER):
            layer = self.viewer.layers[IMAGE_LAYER]
            layer.data = image
            layer.reset_contrast_limits()
        else:
            self.viewer.add_image(image, name=IMAGE_LAYER, blending=params.get("blending", "additive"))

        if self._has_layer(MASK_LAYER):
            label_layer = self.viewer.layers[MASK_LAYER]
            label_layer.data = mask  # only the data is swapped, tools are kept
            label_layer.refresh()
        else:
            label_layer = self.viewer.add_labels(mask, name=MASK_LAYER,
                                                 blending=params.get("blending", "additive"),
                                                 opacity=params.get("label_opacity", 0.4))
            label_layer.brush_size = self.config.brush_size
        self._hook_label_layer(label_layer)
        self.image_label.value = image_name
        self.max_label.value = str(int(mask.max()) if mask.size else 0)
        return None

    def _hook_label_layer(self, layer: Any) -> None:
        if self._label_hooked is layer:
            return
        # labels_update fires after a paint/fill stroke is committed,
        # set_data covers wholesale data swaps
        for ev in ("labels_update", "set_data"):
            emitter = getattr(layer.events, ev, None)
            if emitter is not None:
                emitter.connect(self.update_max_label)
        self._label_hooked = layer

    def update_max_label(self, _: Any = None) -> None:
        """Sync the max-label readout with the mask layer's data."""
        if not self._has_layer(MASK_LAYER):
            return None
        m = np.asarray(self.viewer.layers[MASK_LAYER].data)
        self.max_label.value = str(int(m.max()) if m.size else 0)
        return None

    # ------------------------------------------------------------------ navigation
    def _autosave(self) -> None:
        if self.autosave_check.value:
            try:
                self.save_mask_image()
            except Exception as exc:
                logger.warning("autosave failed: %s", exc)

    def next_image(self, _: Any = None) -> None:
        """Next image (wraps to the first); autosaves first when enabled."""
        if not self.image_list:
            return None
        self._autosave()
        idx = self.current_index
        self.slider.value = idx + 1 if idx < len(self.image_list) else 1
        self.return_focus_to_viewer()
        return None

    def previous_image(self, _: Any = None) -> None:
        """Previous image (wraps to the last); autosaves first when enabled."""
        if not self.image_list:
            return None
        self._autosave()
        idx = self.current_index
        self.slider.value = idx - 1 if idx > 1 else len(self.image_list)
        self.return_focus_to_viewer()
        return None

    # ------------------------------------------------------------------ saving
    def save_mask_image(self, _: Any = None) -> Optional[str]:
        """Write the mask layer next to the image as '<stem>_masks<ext>'; returns the path."""
        from skimage import io

        image_name = self.current_image_name
        if image_name is None or not self._has_layer(MASK_LAYER):
            print("Save -> nothing to save")
            return None
        mask_name = self.mask_name_for(image_name)
        mask = mask_for_format(self.viewer.layers[MASK_LAYER].data, mask_name)
        path = os.path.join(self.images_dir, mask_name)
        io.imsave(path, mask, check_contrast=False)
        print(f"Save mask -> {mask_name} at {self.images_dir}")
        self.imgs_masks = get_image_mask(self.images_dir, self.config.image_extensions,
                                         self.config.mask_suffixes, self.config.flow_suffixes)
        return path

    def save_mask_and_image_to_other_folder(self, _: Any = None) -> Optional[Tuple[str, str]]:
        """Write image + mask to the save-dir selector's folder; returns (image_path, mask_path)."""
        from skimage import io

        image_name = self.current_image_name
        if image_name is None or not self._has_layer(MASK_LAYER):
            print("Save to other folder -> nothing to save")
            return None
        mask_name = self.mask_name_for(image_name)
        save_dir = os.fspath(self.save_dir_selector.value)
        os.makedirs(save_dir, exist_ok=True)
        mask = mask_for_format(self.viewer.layers[MASK_LAYER].data, mask_name)
        mask_path = os.path.join(save_dir, mask_name)
        io.imsave(mask_path, mask, check_contrast=False)
        print(f"Save mask -> {mask_name} at {save_dir}")
        image = image_for_format(self.viewer.layers[IMAGE_LAYER].data, image_name)
        image_path = os.path.join(save_dir, image_name)
        io.imsave(image_path, image, check_contrast=False)
        print(f"Save image -> {image_name} at {save_dir}")
        return image_path, mask_path

    def delete_image_mask(self, _: Any = None) -> None:
        """Delete the current image and its mask from disk and from the list."""
        image_name = self.current_image_name
        if image_name is None:
            print(f"Delete -> no image at index {self.current_index}")
            return None
        idx = self.current_index
        mask_name = self.imgs_masks.get(image_name)
        if mask_name:
            os.remove(os.path.join(self.images_dir, mask_name))
        os.remove(os.path.join(self.images_dir, image_name))
        print(f"Delete -> {image_name}" + (f" and {mask_name}" if mask_name else ""))
        self.imgs_masks.pop(image_name, None)
        self.image_list.remove(image_name)
        if not self.image_list:
            self._set_slider_range(0, 1)
            self._clear_view()
            return None
        self._set_slider_range(len(self.image_list), min(idx, len(self.image_list)))
        self.show_images()
        return None

    # ------------------------------------------------------------------ editing
    def renumber_masks(self, _: Any = None) -> None:
        """Relabel the mask layer to contiguous labels 1..N."""
        if not self._has_layer(MASK_LAYER):
            print("Renumber -> no cell_mask layer")
            return None
        layer = self.viewer.layers[MASK_LAYER]
        mask = np.asarray(layer.data)
        n = int(np.count_nonzero(np.unique(mask) > 0))
        if n == 0:
            self.max_label.value = "0"
            print("Renumber -> empty mask")
            return None
        out = renumber_labels(mask)
        layer.data = out
        layer.refresh()
        self.max_label.value = str(int(out.max()))
        print(f"Renumber -> {n} cells relabeled 1..{n}")
        self.return_focus_to_viewer()
        return None

    def add_new_mask(self, _: Any = None) -> Optional[int]:
        """Arm the paint tool with a fresh label (max + 1); returns that label.

        The max-label readout updates itself once pixels are actually painted.
        """
        if not self._has_layer(MASK_LAYER):
            print("Add mask -> no cell_mask layer")
            return None
        layer = self.viewer.layers[MASK_LAYER]
        new_label, data = next_free_label(layer.data)
        if data.dtype != np.asarray(layer.data).dtype:
            layer.data = data
        layer.selected_label = new_label
        self.viewer.layers.selection.active = layer
        layer.mode = "paint"
        print(f"Add mask -> paint tool active, new label {new_label} (shows in max label once drawn)")
        self.return_focus_to_viewer()
        return new_label

    # ------------------------------------------------------------------ models
    def refresh_model_list(self) -> List[ModelChoice]:
        """(Re)build the model dropdown from omnishim.catalog."""
        choices = list_model_choices(self.config.models_dir)
        if self.config.model:
            from omnishim.catalog import find_model

            try:
                requested = find_model(self.config.model, models_dir=self.config.models_dir)
            except (FileNotFoundError, ValueError) as exc:
                logger.warning("could not preselect model %r: %s", self.config.model, exc)
            else:
                if not any(Path(c.path).resolve() == requested.resolve() for c in choices):
                    name = requested.name
                    choices.append(ModelChoice(name, str(requested), name))
        self._model_choices = {c.label: c for c in choices}
        labels = [c.label for c in choices] + [NO_MODEL]
        self._choice_labels = labels
        current = self.model_selector.value
        with self.model_selector.changed.blocked():
            # magicgui keeps surviving items in place when choices are reassigned;
            # clear first so the dropdown follows the catalog order ("None" last)
            self.model_selector.choices = []
            self.model_selector.choices = labels
        wanted = self.config.model
        value = NO_MODEL
        if current in labels and current != NO_MODEL:
            value = current
        elif wanted:
            for c in choices:
                if wanted in (c.label, c.name, c.path) or os.path.basename(c.path) == wanted:
                    value = c.label
                    break
        self.model_selector.value = value
        return choices

    def selected_model_path(self) -> Optional[str]:
        label = self.model_selector.value
        if label in (None, NO_MODEL):
            return None
        choice = self._model_choices.get(label)
        return choice.path if choice else None

    def load_model(self, _: Any = None) -> Optional[LoadedModel]:
        """'Load Model' button: load the dropdown selection with the chosen engine."""
        path = self.selected_model_path()
        if path is None:
            print("Load Model -> no model selected")
            return None
        if self.model is not None:
            self.model.release()
            self.model = None
        self.set_model(None)
        try:
            loaded = load_segmentation_model(path, self.engine_selector.value, gpu=self.gpu)
        except Exception as exc:
            self.model_info_label.value = f"Load failed: {exc}"
            print(f"Load Model -> {exc}")
            logger.warning("could not load viewer model: %s", exc)
            return None
        self.set_model(loaded)
        return loaded

    def set_model(self, loaded: Optional[LoadedModel]) -> None:
        """Install an already loaded model (also usable from scripts/tests)."""
        self.model = loaded
        if loaded is None:
            self.model_info_label.value = "no model loaded"
            return
        backbone = getattr(loaded.info, "backbone", None)
        self.model_info_label.value = (f"{os.path.basename(loaded.path)}: {loaded.decoder}"
                                       + (f"/{backbone}" if backbone else "") + f" ({loaded.backend})")
        if loaded.is_omni:
            # Preserve an explicit CLI/config value or a value edited in the UI.
            if (self.config.niter == 200 and self.niter_text.value == 200
                    and not getattr(self.config, "_niter_explicit", False)):
                self.niter_text.value = 0
            print("Load Model -> omnipose reconstruction (niter=0: width-based auto)")
        preset = self.config.params_for_model(loaded.path)
        if preset:
            self.set_model_params(**preset)
            print(f"Load Model -> parameters for this model: {preset}")

    def get_model_params(self) -> Dict[str, Any]:
        """Segmentation parameters currently shown in the viewer."""
        return {"diameter": self.diameter_text.value, "cellprob_threshold": self.cellprob_slider.value,
                "flow_threshold": self.flow_text.value, "niter": self.niter_text.value}

    def set_model_params(self, **params: Any) -> Dict[str, Any]:
        """Change the segmentation parameters shown in the viewer.

        >>> app.set_model_params(diameter=25, flow_threshold=0)

        Names are omnishim.viewer.config.MODEL_PARAM_NAMES; parameters left out or
        set to None keep their value. The request is validated first, so a bad value
        changes nothing. The next "Run Model" uses the new values; masks already
        shown are not recomputed. Returns the values now in effect.
        """
        clean = validate_model_params(params)
        widgets = {"diameter": self.diameter_text, "cellprob_threshold": self.cellprob_slider,
                   "flow_threshold": self.flow_text, "niter": self.niter_text}
        for name, value in clean.items():
            widgets[name].value = value
        return self.get_model_params()

    def evaluate_image(self, _: Any = None) -> Optional[np.ndarray]:
        """'Run Model' button / key r: segment the shown image into the mask layer."""
        if not self._has_layer(IMAGE_LAYER):
            return None
        if self.model is None:
            print("Segmentation -> No model loaded")
            return None
        image = np.asarray(self.viewer.layers[IMAGE_LAYER].data)
        print("Segmentation -> Run model")
        t0 = time.time_ns()
        try:
            masks = self.model.segment(image, diameter=self.diameter_text.value,
                                       cellprob_threshold=self.cellprob_slider.value,
                                       flow_threshold=self.flow_text.value, niter=self.niter_text.value)
        except Exception as exc:
            self.model_info_label.value = f"Segmentation failed: {exc}"
            print(f"Segmentation -> {exc}")
            logger.warning("viewer inference failed: %s", exc)
            return None
        print(f"Segmentation -> Done, time: {(time.time_ns() - t0) / 1e6} ms")
        layer = self.viewer.layers[MASK_LAYER]
        layer.data = masks
        layer.refresh()
        self.update_max_label()
        return masks

    def close(self) -> None:
        """Release the model and close the viewer window (if any)."""
        if self.model is not None:
            self.model.release()
            self.model = None
        if getattr(self.viewer, "window", None) is not None:
            try:
                self.viewer.close()
            except Exception:  # pragma: no cover - already closed
                pass


def build_viewer(config: Optional[ViewerConfig] = None, *, viewer: Any = None,
                 show: bool = True) -> ViewerApp:
    """Create the viewer application (does not start the Qt event loop)."""
    return ViewerApp(config or ViewerConfig(), viewer=viewer, show=show)


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Argument parser of the omnishim-viewer console script."""
    p = argparse.ArgumentParser(
        prog="omnishim-viewer",
        description="napari viewer to curate cell masks and run omnishim/cellpose models. "
                    "Defaults can also come from OMNISHIM_VIEWER_IMAGES_DIR, "
                    "OMNISHIM_VIEWER_MODELS_DIR, OMNISHIM_VIEWER_ENGINE, OMNISHIM_VIEWER_GPU "
                    "and OMNISHIM_VIEWER_AUTOSAVE.")
    p.add_argument("images_dir", nargs="?", default=None,
                   help="folder with images and <stem>_masks.<ext> masks (default ./cells_mask)")
    p.add_argument("--images-dir", dest="images_dir_opt", default=None, help="same as the positional argument")
    p.add_argument("--models-dir", default=None, help="folder listed in the model dropdown")
    p.add_argument("--model", default=None, help="model name/path to preselect")
    p.add_argument("--engine", default=None, type=normalize_engine,
                   choices=ENGINES,
                   help="Auto follows checkpoint metadata; explicit choices override reconstruction")
    dev = p.add_mutually_exclusive_group()
    dev.add_argument("--gpu", dest="gpu", action="store_true", default=None, help="force GPU")
    dev.add_argument("--cpu", dest="gpu", action="store_false", help="force CPU")
    p.add_argument("--autosave", action="store_true", default=None, help="enable 'Auto save' at start")
    p.add_argument("--save-dir", default=None, help="target of 'Save to other folder'")
    p.add_argument("--diameter", type=float, default=None,
                   help="object diameter in pixels; 0 requests a CP3 size model when present")
    p.add_argument("--cellprob", "--cellprob-threshold", dest="cellprob_threshold", type=float, default=None,
                   help="foreground threshold (native Omnipose: distance/mask threshold)")
    p.add_argument("--flow", "--flow-threshold", dest="flow_threshold", type=float, default=None,
                   help="flow-error rejection threshold")
    p.add_argument("--niter", type=int, default=None, help="0 = automatic")
    p.add_argument("--model-params", default=None, metavar="FILE",
                   help="JSON {model: {parameter: value}} applied when that model is loaded")
    p.add_argument("--list-models", action="store_true", help="print the model dropdown entries and exit")
    return p


def config_from_argv(argv: Optional[Sequence[str]] = None,
                     environ: Optional[Dict[str, str]] = None) -> Tuple[ViewerConfig, argparse.Namespace]:
    """Parse argv (flags override OMNISHIM_VIEWER_* env defaults) into a ViewerConfig."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    images_dir = args.images_dir_opt or args.images_dir
    cfg = ViewerConfig.from_env(
        environ, images_dir=images_dir, models_dir=args.models_dir, model=args.model,
        engine=args.engine, gpu=args.gpu, autosave=args.autosave, save_dir=args.save_dir,
        diameter=args.diameter, cellprob_threshold=args.cellprob_threshold,
        flow_threshold=args.flow_threshold, niter=args.niter,
        model_params=load_model_params(args.model_params) if args.model_params else None)
    cfg._niter_explicit = args.niter is not None
    return cfg, args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point: parse argv/env, build the viewer and run the napari event loop."""
    try:
        cfg, args = config_from_argv(argv)
    except ValueError as exc:
        print(f"omnishim-viewer: {exc}", file=sys.stderr)
        return 2
    if args.list_models:
        for choice in list_model_choices(cfg.models_dir):
            print(f"{choice.label}\t{choice.path}")
        return 0
    try:
        import napari
    except ImportError:
        print('omnishim-viewer: install viewer dependencies with pip install "omnishim[viewer]"',
              file=sys.stderr)
        return 2

    app = build_viewer(cfg)
    try:
        napari.run()
    finally:
        if app.model is not None:
            app.model.release()
    return 0
