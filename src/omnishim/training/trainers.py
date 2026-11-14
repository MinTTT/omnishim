"""One training entry point for every model family.

Each family has a recipe of defaults taken from its own package or from the recorded v3/v4 run, and
any value can be overridden. Every run writes train_manifest.json (config, weight and manifest
hashes, versions, result) next to its checkpoints, so a run can be traced later.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from .data import Dataset, sha256_file

_COMMON = {"min_train_masks": 0, "save_every": 25}
#: Family -> training defaults.
RECIPES: Dict[str, Dict[str, Any]] = {
    # Cellpose 3 fine-tuning recipe (R002 Test 2)
    "cellpose3": {**_COMMON, "n_epochs": 300, "learning_rate": 0.005, "batch_size": 8, "weight_decay": 1e-5,
                  "momentum": 0.9, "SGD": False, "bsize": 224, "rescale": True},
    # Omnipose docs/training.rst recipe for bact_phase_omni (R002 Test 2)
    "omnipose": {**_COMMON, "n_epochs": 300, "learning_rate": 0.1, "batch_size": 16, "weight_decay": 1e-5,
                 "momentum": 0.9, "SGD": False, "do_rescale": False, "tyx": None, "num_workers": 0, "nclasses": 3},
    # dino_omnipose_v3/v4 framework (R001)
    "dino_omni": {"backbone": "dino_vitl", "min_train_masks": 0, "n_epochs": 100, "learning_rate": 1e-5, "batch_size": 1,
                  "weight_decay": 0.1, "bsize": 256, "scale_range": 0.5, "warmup_epochs": 10, "min_delta_rel": 0.005,
                  "patience": 10, "min_epochs": 55, "val_seed_offset": 100000},
    "sam_omni": {"backbone": "sam_vitl", "min_train_masks": 0, "n_epochs": 100, "learning_rate": 1e-5, "batch_size": 1,
                 "weight_decay": 0.1, "bsize": 256, "scale_range": 0.5, "warmup_epochs": 10, "min_delta_rel": 0.005,
                 "patience": 10, "min_epochs": 55, "val_seed_offset": 100000},
    # stock Cellpose 4 heat-flow training
    "dino_cellpose": {"backbone": "dino_vitl", "min_train_masks": 0, "n_epochs": 100, "learning_rate": 1e-5, "batch_size": 1,
                      "weight_decay": 0.1, "bsize": 256, "save_every": 25},
    "sam_cellpose": {"backbone": "sam_vitl", "min_train_masks": 0, "n_epochs": 100, "learning_rate": 1e-5, "batch_size": 1,
                     "weight_decay": 0.1, "bsize": 256, "save_every": 25},
}
FAMILIES = tuple(RECIPES)


@dataclass
class TrainConfig:
    family: str
    train: str                       # manifest or folder; a manifest with a split column is filtered
    out: str
    weights: Optional[str] = None    # starting checkpoint; None trains Omnipose from scratch
    valid: Optional[str] = None      # defaults to split == "valid" of the train source
    name: str = ""
    device: str = "cuda:0"
    seed: int = 20260904
    limit: Optional[int] = None      # first N samples per split, for smoke tests
    verify: bool = True
    allow_mask_drift: bool = False
    overwrite: bool = False
    overrides: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in RECIPES:
            raise ValueError(f"unknown family {self.family!r}; choose from {FAMILIES}")
        if not self.name:
            self.name = f"{self.family}_{Path(self.out).name}"

    @property
    def recipe(self) -> Dict[str, Any]:
        unknown = set(self.overrides) - set(RECIPES[self.family])
        if unknown:
            raise ValueError(f"{self.family} has no setting {sorted(unknown)}; it has {sorted(RECIPES[self.family])}")
        recipe = {**RECIPES[self.family], **self.overrides}
        for key in ("n_epochs", "batch_size", "bsize", "save_every", "patience"):
            if key in recipe and (isinstance(recipe[key], bool) or not isinstance(recipe[key], int) or recipe[key] <= 0):
                raise ValueError(f"{key} must be a positive integer")
        for key in ("min_train_masks", "warmup_epochs", "min_epochs", "val_seed_offset"):
            if key in recipe and (isinstance(recipe[key], bool) or not isinstance(recipe[key], int) or recipe[key] < 0):
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("learning_rate", "weight_decay", "scale_range", "min_delta_rel"):
            if key in recipe and (not np.isfinite(recipe[key]) or recipe[key] < 0):
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.family.startswith("sam_") and recipe["bsize"] != 256:
            raise ValueError("SAM requires bsize=256 for its fixed positional embeddings")
        if self.limit is not None and (isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit <= 0):
            raise ValueError("sample limit must be a positive integer")
        return recipe


@dataclass
class TrainResult:
    out: str
    final_checkpoint: str
    seconds: float
    details: Dict[str, Any]


def _sha(path: Any) -> str:
    return sha256_file(path)


def _save_cp3_losses(out: Path, train_losses: Any, test_losses: Any) -> None:
    np.savetxt(out / "train_losses.csv", np.vstack([train_losses, test_losses]).T, delimiter=",",
               header="train_loss,test_loss", comments="")


def _weight_info(cfg: TrainConfig, expected: str):
    """Refuse incompatible weights before upstream loaders can partially accept them."""
    from ..catalog import find_model
    from ..checkpoints import detect_checkpoint

    if not cfg.weights:
        return None
    path = find_model(cfg.weights)
    info = detect_checkpoint(str(path))
    if info.family != expected:
        raise ValueError(f"{cfg.family} training needs {expected} weights, got {info.family}: {path}")
    if expected == "cellpose4":
        wanted = cfg.recipe["backbone"]
        if info.backbone != wanted:
            raise ValueError(f"{cfg.family} requests backbone {wanted}, but weights use {info.backbone}")
    elif int(info.extra.get("nchan", 2)) != 2:
        raise ValueError("Native training currently uses the upstream two-channel data recipe; weights must have nchan=2")
    return info


def _strict_native_weights(net, info, device):
    import torch
    net.load_state_dict(torch.load(info.path, map_location=device, weights_only=True), strict=True)


def train_cellpose3(cfg: TrainConfig, out: Path, train: Dataset, valid: Optional[Dataset], recipe: Dict[str, Any], device: Any) -> Dict[str, Any]:
    if not cfg.weights:
        raise ValueError("cellpose3 needs --weights: upstream would silently download cyto3 otherwise")
    info = _weight_info(cfg, "cellpose3")
    from ..native.cellpose3 import models, train as cp_train

    tr = train.load()
    va = valid.load() if valid is not None and len(valid) else None
    from ..native.common import native_precision
    with native_precision():
        model = models.CellposeModel(gpu=device.type != "cpu", device=device, pretrained_model=info.path, nchan=info.extra["nchan"])
        _strict_native_weights(model.net, info, device)
        filename, train_losses, test_losses = cp_train.train_seg(
            net=model.net, train_data=tr.images, train_labels=tr.labels,
            test_data=None if va is None else va.images, test_labels=None if va is None else va.labels,
            save_path=str(out), channels=[0, 0], channel_axis=None, normalize=True, save_each=True,
            model_name=cfg.name, **recipe)
    _save_cp3_losses(out, train_losses, test_losses)
    return {"final_checkpoint": str(filename), "stop_reason": "max_epochs"}


def train_omnipose(cfg: TrainConfig, out: Path, train: Dataset, valid: Optional[Dataset], recipe: Dict[str, Any], device: Any) -> Dict[str, Any]:
    from ..native.common import native_precision
    with native_precision():
        return _train_omnipose(cfg, out, train, valid, recipe, device)


def _train_omnipose(cfg: TrainConfig, out: Path, train: Dataset, valid: Optional[Dataset], recipe: Dict[str, Any], device: Any) -> Dict[str, Any]:
    info = _weight_info(cfg, "omnipose")
    from ..native.omnipose.models import OmniModel

    tr = train.load()
    recipe = dict(recipe)
    nclasses = recipe.pop("nclasses")
    if nclasses != 3:
        raise ValueError("Native Omnipose training currently supports the four-plane 2-D head (nclasses=3)")
    model = OmniModel(gpu=device.type != "cpu", device=device, pretrained_model=info.path if info else False,
                      nchan=2, nclasses=nclasses, omni=True, allow_blank_masks=True)
    if info is not None:
        _strict_native_weights(model.net, info, device)
    # Honour --device; upstream otherwise auto-calibrates every visible GPU.
    model.n_gpu = 1
    # upstream computes no validation loss; checkpoints are compared afterwards with select_best
    filename = model.train(tr.images, tr.labels, train_links=[None] * len(tr), save_path=str(out), channels=[0, 0],
                           channel_axis=None, normalize=True, save_each=True, netstr=cfg.name, **recipe)
    hist = model.loss_history
    epochs, losses = np.asarray(hist["epoch"], dtype=int), np.asarray(hist["train_loss"], dtype=float)
    np.savetxt(out / "train_losses.csv", np.asarray([losses[epochs == e].mean() for e in np.unique(epochs)]),
               delimiter=",", header="train_loss", comments="")
    return {"final_checkpoint": str(filename), "stop_reason": "max_epochs"}


def _cellpose4(fn_name: str) -> Callable:
    def run(cfg: TrainConfig, out: Path, train: Dataset, valid: Optional[Dataset], recipe: Dict[str, Any], device: Any) -> Dict[str, Any]:
        from . import cellpose4
        if not cfg.weights:
            raise ValueError(f"{cfg.family} needs --weights (a Cellpose-4 base checkpoint)")
        _weight_info(cfg, "cellpose4")
        return getattr(cellpose4, fn_name)(cfg, out, train, valid, recipe, device)
    return run


TRAINERS: Dict[str, Callable] = {
    "cellpose3": train_cellpose3, "omnipose": train_omnipose,
    "dino_omni": _cellpose4("train_omni"), "sam_omni": _cellpose4("train_omni"),
    "dino_cellpose": _cellpose4("train_heatflow"), "sam_cellpose": _cellpose4("train_heatflow"),
}


def resolve_splits(cfg: TrainConfig):
    """(train, valid) from the config's sources."""
    source = Dataset.load_any(cfg.train)
    def check_splits(data):
        splits = {s.split for s in data}
        if splits - {"", "train", "valid", "test"} or ("" in splits and len(splits) > 1):
            raise ValueError(f"invalid or mixed empty split assignments: {sorted(splits)}")
        groups = {}
        for s in data:
            if s.group and s.split and groups.setdefault(s.group, s.split) != s.split:
                raise ValueError(f"group {s.group!r} crosses split boundaries")
    check_splits(source)
    has_split = any(s.split for s in source)
    train = source.subset("train") if has_split else source
    if cfg.valid:
        valid = Dataset.load_any(cfg.valid)
        check_splits(valid)
        if any(s.split for s in valid):
            valid = valid.subset("valid")
        if not len(valid):
            raise ValueError(f"no validation samples in {cfg.valid}")
    else:
        valid = source.subset("valid") if has_split else None
    if len(train) == 0:
        raise ValueError(f"no training samples in {cfg.train}")
    overlap = {s.sample_id for s in train} & {s.sample_id for s in (valid or [])}
    if overlap:
        raise ValueError(f"{len(overlap)} samples are in both train and valid, e.g. {sorted(overlap)[0]}")
    if valid is not None:
        for attribute, label in (("image_path", "image files"), ("mask_path", "mask files"), ("group", "groups")):
            keys = lambda data: {os.path.normcase(getattr(s, attribute)) for s in data if getattr(s, attribute)}
            if keys(train) & keys(valid):
                raise ValueError(f"{label} are in both train and valid")
    return train.head(cfg.limit), None if valid is None else valid.head(cfg.limit)


def _versions(device: Any = None) -> Dict[str, str]:
    import torch
    use_cuda = isinstance(device, torch.device) and device.type == "cuda" and torch.cuda.is_available()
    index = (device.index if device.index is not None else torch.cuda.current_device()) if use_cuda else None
    out = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
           "cuda_device": torch.cuda.get_device_name(index) if use_cuda else ""}
    try:
        from importlib.metadata import version
        out["cellpose"] = version("cellpose")
    except Exception:  # pragma: no cover
        pass
    return out


def run_training(cfg: TrainConfig) -> TrainResult:
    import torch

    recipe = cfg.recipe
    if cfg.weights:
        from ..catalog import find_model
        cfg = replace(cfg, weights=str(find_model(cfg.weights)))
    out = Path(cfg.out)
    models_dir = out / "models"
    if models_dir.is_dir() and any(models_dir.iterdir()) and not cfg.overwrite:
        raise FileExistsError(f"{models_dir} already has checkpoints; choose another --out or pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    # seed before anything draws random numbers (network initialisation does)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    train, valid = resolve_splits(cfg)
    drift = []
    if cfg.verify:
        drift += train.require_verified(allow_mask_drift=cfg.allow_mask_drift).mask_changed
        if valid is not None:
            drift += valid.require_verified(allow_mask_drift=cfg.allow_mask_drift).mask_changed
    if drift:
        with (out / "mask_drift.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(drift[0]))
            w.writeheader()
            w.writerows(drift)
    # Snapshot the bytes actually accepted, including unhashed sources and allowed drift.
    train = train.with_hashes()
    valid = None if valid is None else valid.with_hashes()
    train.to_manifest(out / "train_samples.csv")
    if valid is not None:
        valid.to_manifest(out / "valid_samples.csv")
    meta: Dict[str, Any] = {
        "config": asdict(cfg), "recipe": recipe, "n_train": len(train), "n_valid": 0 if valid is None else len(valid),
        "weights_sha256": _sha(cfg.weights) if cfg.weights else None, "mask_drift_files": len(drift),
        "train_samples_sha256": _sha(out / "train_samples.csv"),
        "valid_samples_sha256": _sha(out / "valid_samples.csv") if valid is not None else None,
        "source_manifest_sha256": _sha(cfg.train) if Path(cfg.train).is_file() else None,
        "source_valid_manifest_sha256": _sha(cfg.valid) if cfg.valid and Path(cfg.valid).is_file() else None,
        "versions": _versions(device), "argv": sys.argv, "started_utc": datetime.now(timezone.utc).isoformat()}
    manifest = out / "train_manifest.json"
    manifest.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    t0 = time.perf_counter()
    try:
        details = TRAINERS[cfg.family](cfg, out, train, valid, recipe, device)
    except Exception as exc:
        meta.update(error={"type": type(exc).__name__, "message": str(exc)},
                    elapsed_seconds=time.perf_counter() - t0,
                    failed_utc=datetime.now(timezone.utc).isoformat())
        manifest.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        raise
    seconds = time.perf_counter() - t0
    meta.update(result=details, elapsed_seconds=seconds, finished_utc=datetime.now(timezone.utc).isoformat(),
                final_checkpoint_sha256=_sha(details["final_checkpoint"]) if Path(details["final_checkpoint"]).is_file() else None)
    manifest.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return TrainResult(str(out), details["final_checkpoint"], seconds, details)
