"""omnishim.model_store - verified installs and stable aliases for checkpoints.

Versioned checkpoint files never change in place. A *stable alias* is a short
name (for example dino_omnipose_cell_deep) that points at one versioned file
(dino_omnipose_cell_deep_r004_n2048_20261107_s20260904). Updating a model is:

1. install the new weights under a new versioned name (verified copy, never an
   overwrite):  install_model(...) / "omnishim models install";
2. repoint the alias:  set_alias(...) / "omnishim models alias NAME TARGET".

The previous target stays on disk and in the alias history, so a rollback is
the same set_alias call with the old file name. Code that loads models by the
alias name (Segmenter.from_checkpoint("dino_omnipose_cell_deep"), the MoMa
engine, the CLI, the viewer's --model) follows the update automatically; code
that pins a versioned name or path is unaffected.

Aliases live in a JSON file named ALIAS_FILE next to the checkpoints it points
at (target names are relative to that file). catalog.find_model consults it
only after no checkpoint file of that name exists in the same model directory,
and an alias whose target is missing or has changed size fails loudly instead
of resolving to something else.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .core.errors import CheckpointError, ModelNotFoundError

logger = logging.getLogger("omnishim.model_store")

#: Alias file name; searched in every model directory and its models/ subfolder.
ALIAS_FILE = "omnishim_aliases.json"
#: Format tag written into the alias file.
ALIAS_FORMAT = "omnishim-model-aliases/1"
#: Sidecar suffix of a model card (<checkpoint>.model_card.json).
CARD_SUFFIX = ".model_card.json"

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")

PathLike = Union[str, os.PathLike]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: PathLike, chunk: int = 1 << 24) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_name(name: str, what: str) -> str:
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError(f"{what} {name!r} must start with a letter or digit and contain only "
                         "letters, digits, '_' and '-' (no dots, spaces or path separators)")
    return name


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _alias_files(dirs: List[Path]) -> List[Path]:
    files: List[Path] = []
    for root in dirs:
        for candidate in (Path(root) / ALIAS_FILE, Path(root) / "models" / ALIAS_FILE):
            if candidate.is_file() and candidate not in files:
                files.append(candidate)
    return files


def _search_dirs(models_dir: Optional[PathLike]) -> List[Path]:
    from .catalog import discover_model_dirs
    return discover_model_dirs([models_dir] if models_dir else None)


# ---------------------------------------------------------------------------
# alias file
# ---------------------------------------------------------------------------
def read_alias_file(path: PathLike) -> Dict[str, Any]:
    """Parsed alias file (an empty table when the file does not exist)."""
    path = Path(path)
    if not path.is_file():
        return {"format": ALIAS_FORMAT, "aliases": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelNotFoundError(f"alias file {path} is not valid JSON: {exc}") from exc
    if data.get("format") != ALIAS_FORMAT or not isinstance(data.get("aliases"), dict):
        raise ModelNotFoundError(f"alias file {path} is not an {ALIAS_FORMAT} file")
    return data


def list_aliases(models_dir: Optional[PathLike] = None) -> List[Dict[str, Any]]:
    """Every alias in the model search path (first definition of a name wins)."""
    rows: List[Dict[str, Any]] = []
    seen = set()
    for alias_file in _alias_files(_search_dirs(models_dir)):
        for name, entry in sorted(read_alias_file(alias_file)["aliases"].items()):
            key = name.lower()
            rows.append({"alias": name, "alias_file": str(alias_file),
                         "path": str(alias_file.parent / entry["target"]),
                         "shadowed": key in seen, **entry})
            seen.add(key)
    return rows


def _entry_path(alias_file: Path, name: str, entry: Dict[str, Any]) -> Path:
    target = alias_file.parent / str(entry.get("target", ""))
    if not entry.get("target") or not target.is_file():
        raise ModelNotFoundError(
            f"alias {name!r} in {alias_file} points to {target}, which does not exist; "
            "repoint it with 'omnishim models alias' instead of letting it resolve elsewhere")
    expected = entry.get("bytes")
    if expected is not None and target.stat().st_size != int(expected):
        raise ModelNotFoundError(
            f"alias {name!r} points to {target}, whose size {target.stat().st_size} differs "
            f"from the recorded {expected} bytes; the file changed after the alias was set")
    return target


def resolve_alias_in(root: PathLike, name: str) -> Optional[Path]:
    """Target of alias name defined in one model directory (or its models/), else None."""
    wanted = str(name).lower()
    for alias_file in _alias_files([Path(root)]):
        for alias, entry in read_alias_file(alias_file)["aliases"].items():
            if alias.lower() == wanted:
                return _entry_path(alias_file, alias, entry)
    return None


def resolve_alias(name: str, models_dir: Optional[PathLike] = None) -> Optional[Path]:
    """Target of a stable alias in the model search path, or None when undefined."""
    for root in _search_dirs(models_dir):
        found = resolve_alias_in(root, name)
        if found is not None:
            return found
    return None


def _supported_identity(path: Path) -> Dict[str, Any]:
    from .checkpoints import inspect_checkpoint
    from .core.types import CELLPOSE4_FAMILIES

    info = inspect_checkpoint(str(path))
    if info.family not in (*CELLPOSE4_FAMILIES, "cellpose3", "omnipose"):
        raise CheckpointError(
            f"{path} is not a checkpoint omnishim can load "
            f"({info.extra.get('error', info.family)})")
    return {"family": info.family, "encoder": info.encoder, "decoder": info.decoder}


def set_alias(alias: str, target: PathLike, *, reason: str = "",
              models_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """Point a stable alias at a checkpoint (create, repoint or roll back).

    The alias is written into ALIAS_FILE in the target's directory. The
    previous target, if any, is appended to the alias history; nothing is
    deleted. Returns the new alias entry.
    """
    from .catalog import find_model, iter_checkpoint_files

    _check_name(alias, "alias")
    raw = Path(os.fspath(target)).expanduser()
    path = raw if raw.is_file() else find_model(os.fspath(target), models_dir=models_dir)
    path = Path(path).resolve()
    if path.name.lower() == alias.lower():
        raise ValueError(f"alias {alias!r} must differ from the file name it points to")
    for root in {path.parent, *_search_dirs(models_dir)}:
        clash = [p for p in iter_checkpoint_files([root]) if p.name.lower() == alias.lower()]
        if clash:
            raise ValueError(f"alias {alias!r} would be hidden by the checkpoint file {clash[0]}")
    identity = _supported_identity(path)
    alias_file = path.parent / ALIAS_FILE
    data = read_alias_file(alias_file)
    aliases = data["aliases"]
    current = next((v for k, v in aliases.items() if k.lower() == alias.lower()), None)
    entry = {"target": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
             **identity, "set_utc": _utc_now(), "reason": reason, "history": []}
    if current is not None:
        if current.get("target") == entry["target"] and current.get("sha256") == entry["sha256"]:
            return current
        history = list(current.get("history", []))
        previous = {k: v for k, v in current.items() if k != "history"}
        previous["replaced_utc"] = entry["set_utc"]
        entry["history"] = history + [previous]
        for key in [k for k in aliases if k.lower() == alias.lower()]:
            del aliases[key]
    aliases[alias] = entry
    data["format"] = ALIAS_FORMAT
    _write_json_atomic(alias_file, data)
    logger.info("alias %s -> %s (%s)", alias, path.name, entry["sha256"][:12])
    return entry


def remove_alias(alias: str, *, models_dir: Optional[PathLike] = None) -> bool:
    """Delete an alias definition (checkpoint files are never touched)."""
    for alias_file in _alias_files(_search_dirs(models_dir)):
        data = read_alias_file(alias_file)
        keys = [k for k in data["aliases"] if k.lower() == alias.lower()]
        if keys:
            for key in keys:
                del data["aliases"][key]
            _write_json_atomic(alias_file, data)
            return True
    return False


def verify_aliases(models_dir: Optional[PathLike] = None) -> List[Dict[str, Any]]:
    """Re-hash every alias target and compare with the recorded SHA-256."""
    rows = []
    for row in list_aliases(models_dir):
        path = Path(row["path"])
        status = {"alias": row["alias"], "target": row["target"], "path": str(path)}
        if not path.is_file():
            status.update(ok=False, problem="target missing")
        else:
            actual = sha256_file(path)
            status.update(ok=actual == row.get("sha256"), sha256=actual,
                          problem=None if actual == row.get("sha256") else "sha256 differs")
        rows.append(status)
    return rows


# ---------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------
def install_model(source: PathLike, name: str, dest_dir: PathLike, *,
                  expected_sha256: Optional[str] = None, alias: Optional[str] = None,
                  card: Union[None, PathLike, Dict[str, Any]] = None,
                  reason: str = "") -> Dict[str, Any]:
    """Copy a checkpoint into a model directory under a new versioned name.

    The copy goes to <name>.partial first, is hashed, compared with
    expected_sha256 (when given) and inspected; only then is it renamed. An
    existing file of that name is never overwritten. When card is given (a dict
    or a JSON file), <name>.model_card.json is written with installed_* fields
    added. When alias is given, the alias is pointed at the new file.
    """
    _check_name(name, "model name")
    source = Path(os.fspath(source)).expanduser()
    if not source.is_file():
        raise ModelNotFoundError(f"source checkpoint not found: {source}")
    dest_dir = Path(os.fspath(dest_dir)).expanduser()
    if not dest_dir.is_dir():
        raise ModelNotFoundError(f"destination model directory not found: {dest_dir}")
    final = dest_dir / name
    card_path = dest_dir / (name + CARD_SUFFIX)
    for existing in (final, card_path):
        if existing.exists():
            raise FileExistsError(f"{existing} already exists; install under a new versioned name")
    card_data: Optional[Dict[str, Any]] = None
    if card is not None:
        card_data = dict(card) if isinstance(card, dict) else json.loads(
            Path(os.fspath(card)).read_text(encoding="utf-8"))
    partial = dest_dir / (name + ".partial")
    if partial.exists():
        raise FileExistsError(f"{partial} exists from an interrupted install; remove it first")
    digest = hashlib.sha256()
    try:
        with open(source, "rb") as src, open(partial, "wb") as dst:
            for block in iter(lambda: src.read(1 << 24), b""):
                digest.update(block)
                dst.write(block)
        actual = digest.hexdigest()
        if expected_sha256 and actual != expected_sha256.lower():
            raise CheckpointError(
                f"SHA-256 mismatch for {source}: got {actual}, expected {expected_sha256}")
        identity = _supported_identity(partial)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, final)
    shutil.copystat(source, final, follow_symlinks=True)
    record = {"installed_as": name, "path": str(final), "installed_sha256": actual,
              "installed_bytes": final.stat().st_size, "installed_utc": _utc_now(),
              "source": str(source), **identity}
    if card_data is not None:
        card_data.update({k: record[k] for k in
                          ("installed_as", "installed_sha256", "installed_bytes", "installed_utc")})
        _write_json_atomic(card_path, card_data)
        record["card"] = str(card_path)
    if alias:
        record["alias"] = set_alias(alias, final, reason=reason or f"install {name}")
    return record


__all__ = [
    "ALIAS_FILE", "ALIAS_FORMAT", "CARD_SUFFIX", "install_model", "list_aliases",
    "read_alias_file", "remove_alias", "resolve_alias", "resolve_alias_in", "set_alias",
    "sha256_file", "verify_aliases",
]
