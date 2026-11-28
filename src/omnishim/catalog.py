"""omnishim.catalog - discover and resolve the trained checkpoint zoo.

Checkpoints are plain files (the Moma_cellPose project keeps them in a CPModels
folder next to the code, without a file extension). This module answers three
questions the CLI, the viewer and the MoMa compat layer all need:

* which model directories are configured,
* which checkpoints live there (cheap listing, optional deep inspection),
* what does a model name resolve to on disk.

Model directories are resolved from, in order:

1. an explicit argument (models_dir=...),
2. the OMNISHIM_MODEL_DIRS environment variable (os.pathsep separated),
3. model_dirs in ~/.omnishim/config.toml,
4. a few conventional candidates relative to the current directory
   (./CPModels, ./models, ../Moma_cellPose/CPModels, ~/CPModels).

Use omnishim.catalog.add_model_dir() (or "omnishim models add-dir DIR") to
persist a directory in the config file.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .checkpoints import inspect_checkpoint
from .core.errors import ModelNotFoundError
from .core.types import ModelInfo

logger = logging.getLogger("omnishim.catalog")

ENV_MODEL_DIRS = "OMNISHIM_MODEL_DIRS"

#: Files without an extension are checkpoints (the Moma convention); these
#: suffixes are also accepted.
MODEL_SUFFIXES = ("", ".pth", ".pt", ".ckpt", ".bin")
_SKIP_NAMES = {"__pycache__", ".git", ".pytest_cache", "models_info.json"}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def config_path() -> Path:
    """Location of the user config file (~/.omnishim/config.toml)."""
    override = os.environ.get("OMNISHIM_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".omnishim" / "config.toml"


def read_config() -> Dict[str, object]:
    """Read the user config (empty dict when missing/unreadable)."""
    path = config_path()
    if not path.is_file():
        return {}
    try:
        import tomllib
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except Exception as exc:  # pragma: no cover - malformed config is not fatal
        logger.warning("could not read %s: %s", path, exc)
        return {}


def write_config(values: Dict[str, object]) -> Path:
    """Write a flat TOML config file (lists of strings and scalars only)."""
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = ["# omnishim configuration", ""]
    for key, value in values.items():
        if isinstance(value, (list, tuple)):
            items = ", ".join(_toml_string(str(v)) for v in value)
            lines.append(f"{key} = [{items}]")
        else:
            lines.append(f"{key} = {_toml_string(str(value))}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _toml_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def config_model_dirs() -> List[Path]:
    """model_dirs entries from the user config file."""
    raw = read_config().get("model_dirs", [])
    if isinstance(raw, str):
        raw = [raw]
    return [Path(str(item)).expanduser() for item in raw]  # type: ignore[union-attr]


def add_model_dir(path: str | os.PathLike) -> Path:
    """Persist a model directory in the user config (idempotent)."""
    target = Path(path).expanduser().resolve()
    if not target.is_dir():
        raise ModelNotFoundError(f"not a directory: {target}")
    values = dict(read_config())
    dirs = [str(Path(str(d)).expanduser().resolve()) for d in values.get("model_dirs", [])]  # type: ignore[union-attr]
    if str(target) not in dirs:
        dirs.append(str(target))
    values["model_dirs"] = dirs
    return write_config(values)


def default_model_dirs() -> List[Path]:
    """Conventional candidates relative to the current working directory."""
    cwd = Path.cwd()
    candidates = [
        cwd / "CPModels",
        cwd / "models",
        cwd.parent / "Moma_cellPose" / "CPModels",
        Path.home() / "CPModels",
        Path.home() / ".omnishim" / "models",
    ]
    return [p for p in candidates if p.is_dir()]


def discover_model_dirs(extra: Optional[Iterable[str | os.PathLike]] = None) -> List[Path]:
    """All existing model directories, in priority order (de-duplicated)."""
    candidates: List[Path] = []
    if extra:
        if isinstance(extra, (str, os.PathLike)):
            extra = [extra]
        candidates.extend(Path(p).expanduser() for p in extra)
    env = os.environ.get(ENV_MODEL_DIRS, "")
    if env:
        candidates.extend(Path(p).expanduser() for p in env.split(os.pathsep) if p.strip())
    candidates.extend(config_model_dirs())
    candidates.extend(default_model_dirs())
    out: List[Path] = []
    seen = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except Exception:  # pragma: no cover
            continue
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        out.append(resolved)
    return out


def resolve_models_dir(models_dir: Optional[str | os.PathLike] = None) -> Path:
    """The first configured model directory (for UI defaults)."""
    dirs = discover_model_dirs([models_dir] if models_dir else None)
    if not dirs:
        raise ModelNotFoundError(
            "no model directory found; set " + ENV_MODEL_DIRS + " or run "
            "'omnishim models add-dir DIR'")
    return dirs[0]


# ---------------------------------------------------------------------------
# listing
# ---------------------------------------------------------------------------
def _looks_like_checkpoint(name: str) -> bool:
    if name in _SKIP_NAMES or name.startswith("."):
        return False
    suffix = Path(name).suffix.lower()
    if suffix in MODEL_SUFFIXES[1:]:
        return True
    if suffix == "":              # extension-less file: the Moma convention
        return True
    return False


def iter_checkpoint_files(dirs: Sequence[Path], max_depth: int = 3) -> List[Path]:
    """Checkpoint files under dirs (train_seg output usually sits one level down)."""
    files: List[Path] = []
    seen = set()
    for root in dirs:
        root = Path(root)
        if not root.is_dir():
            continue
        base_depth = len(root.parts)
        for path in sorted(root.rglob("*")):
            if not path.is_file() or not _looks_like_checkpoint(path.name):
                continue
            if len(path.parts) - base_depth > max_depth:
                continue
            if any(part in _SKIP_NAMES for part in path.parts):
                continue
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(path)
    return files


def guess_from_name(name: str) -> Dict[str, object]:
    """Best-effort encoder/decoder hints from a checkpoint file name.

    The Moma_cellPose naming convention is <encoder>_<decoder>_<version>_<date>,
    e.g. dino_omnipose_v3_20260912_s20260904 or sam_cellpose_dev_20260904.
    """
    low = Path(name).stem.lower()
    # These are display hints only. Never infer architecture from file size:
    # compressed, half-precision and tiny test checkpoints break that heuristic.
    if "dino" not in low and "sam" not in low:
        cp3 = (low in {"cyto", "cyto2", "cyto3", "nuclei"}
               or re.search(r"(?:^|[_.-])(?:cp3|cellpose3)(?:[_.-]|$)", low))
        omni = ("omnitorch" in low
                or re.match(r"^(?:omni|omnipose)_(?:finetuned|native)(?:_|$)", low))
        if cp3 or omni:
            return {"encoder": "unet_omnipose" if omni else "unet_cellpose3",
                    "decoder": "omnipose_native" if omni else "cellpose3_native",
                    "backbone": "unet", "hint": True}
    # The naming convention is <encoder>_<decoder>_..., but names are only a
    # hint: several checkpoints are dino-backed without saying so. Use
    # list_models(inspect=True) or inspect_checkpoint() for the truth.
    encoder = "cellpose_dino_vitl" if ("dino" in low) else "cellpose_sam"
    decoder = "omnipose" if ("omnipose" in low or low.startswith("omni_")
                             or "_omni_" in low) else "cellpose"
    return {"encoder": encoder, "decoder": decoder, "hint": True}


def list_models(models_dir: Optional[str | os.PathLike] = None,
                *, inspect: bool = False,
                dirs: Optional[Iterable[str | os.PathLike]] = None,
                max_depth: int = 3) -> List[ModelInfo]:
    """List checkpoints found in the configured directories.

    Parameters
    ----------
    models_dir:
        Directory to scan. When given, only that directory (and its nested model
        folders) is listed; otherwise the configured search path is used.
    inspect:
        Open every checkpoint to read nout/backbone/decoder. Costs a few hundred
        milliseconds per file (mmap), so it is opt-in.
    dirs:
        Explicit directory list overriding the discovery rules.
    max_depth:
        Maximum relative file-path depth (2 includes models/; 3 includes
        baselines/cellpose3/ and baselines/omnipose/).
    """
    if dirs is not None:
        search = [Path(p).expanduser() for p in dirs]
        search = [p for p in search if p.is_dir()]
    elif models_dir is not None:
        # an explicit directory means "list exactly this folder" (the viewer and
        # "omnishim models list --dir" rely on that), not "search everywhere"
        explicit = Path(models_dir).expanduser()
        search = [explicit] if explicit.is_dir() else []
    else:
        search = discover_model_dirs()
    out: List[ModelInfo] = []
    for path in iter_checkpoint_files(search, max_depth=max_depth):
        if inspect:
            from dataclasses import replace

            info = replace(inspect_checkpoint(str(path)), name=_display_name(path, search))
        else:
            hints = guess_from_name(path.stem)
            info = ModelInfo(
                path=str(path),
                name=_display_name(path, search),
                family=None,
                # backbone is a name hint too (dino_* files carry it); nout/tier
                # need the file to be opened, see inspect=True
                backbone=str(hints.get("backbone") or (
                    "dino_vitl" if hints["encoder"] == "cellpose_dino_vitl" else "sam_vitl")),
                encoder=str(hints["encoder"] or ""),
                decoder=str(hints["decoder"] or ""),
                size_bytes=path.stat().st_size,
                extra={"hint": True},
            )
        out.append(info)
    out.sort(key=lambda info: info.name.lower())
    return out


def _display_name(path: Path, dirs: Sequence[Path]) -> str:
    """Name shown in listings/UI: path relative to its model dir."""
    for root in dirs:
        try:
            return str(path.relative_to(root)).replace("\\", "/")
        except ValueError:
            continue
    return path.name


def find_model(name_or_path: str | os.PathLike,
               models_dir: Optional[str | os.PathLike] = None) -> Path:
    """Resolve a model name or path to an existing checkpoint file.

    Per model directory (in priority order) a checkpoint file name wins; only
    when that directory has no such file is a stable alias of that name
    (omnishim.model_store, omnishim_aliases.json) followed.
    """
    raw = os.fspath(name_or_path)
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return candidate
    if candidate.is_absolute() or candidate.is_dir():
        raise ModelNotFoundError(f"checkpoint file not found: {candidate}")
    wanted = raw.replace("\\", "/").removeprefix("./").lower()
    search = discover_model_dirs([models_dir] if models_dir else None)
    relative_name = "/" in wanted

    # Directories retain explicit -> env -> config -> conventional priority.
    # A relative catalog path must match that path, never an unrelated basename.
    for root in search:
        files = iter_checkpoint_files([root])
        exact = [p for p in files if _display_name(p, [root]).lower() == wanted]
        if exact:
            return exact[0]
        if relative_name:
            continue
        found = [p for p in files if p.name.lower() == wanted]
        if not found:
            found = [p for p in files if p.stem.lower() == Path(wanted).stem.lower()]
        if len(found) > 1:
            names = [_display_name(p, [root]) for p in found]
            raise ModelNotFoundError(
                f"model {raw!r} is ambiguous in {root}: {names}; "
                "use a relative catalog name or a full checkpoint path")
        if found:
            return found[0]
        from .model_store import resolve_alias_in
        aliased = resolve_alias_in(root, raw)
        if aliased is not None:
            return aliased
    raise ModelNotFoundError(
        f"model {raw!r} not found in {[str(d) for d in search]}; "
        f"available: {[p.name for p in iter_checkpoint_files(search)][:10]}")


def model_table(models: Sequence[ModelInfo]) -> str:
    """Fixed-width table for CLI output."""
    header = (f"{'name':48s} {'family':15s} {'encoder':16s} {'decoder':17s} "
              f"{'nout':>4s} {'tier':>4s} {'size':>9s}")
    lines = [header, "-" * len(header)]
    for info in models:
        size = info.size_bytes / (1024 ** 3) if info.size_bytes else 0.0
        lines.append(
            f"{info.name[:48]:48s} {(info.family or '-'):15s} {(info.encoder or '-'):16s} "
            f"{(info.decoder or '-'):17s} "
            f"{(str(info.nout) if info.nout is not None else '-'):>4s} "
            f"{(str(info.tier) if info.tier is not None else '-'):>4s} "
            f"{size:8.2f}G")
    if not models:
        lines.append("(no checkpoints found)")
    return "\n".join(lines)


__all__ = [
    "ENV_MODEL_DIRS", "MODEL_SUFFIXES", "add_model_dir", "config_model_dirs",
    "config_path", "default_model_dirs", "discover_model_dirs", "find_model",
    "guess_from_name", "iter_checkpoint_files", "list_models", "model_table",
    "read_config", "resolve_models_dir", "write_config",
]
