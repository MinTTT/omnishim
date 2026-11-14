"""omnishim.compat.legacy - import surface of the vendored omnishim copy.

Code written against the copy that used to live in Moma_cellPose/omnishim keeps
working with the installed package:

    from omnishim.models import OmniCellposeModel, detect_checkpoint   # unchanged
    from omnishim.compat.legacy import OmniCellposeModel, legacy_detect  # same objects

detect_checkpoint now returns a frozen omnishim.core.types.ModelInfo instead of
the old types.SimpleNamespace. ModelInfo keeps the attributes the old callers
read - .is_omni, .tier, .nout, .backbone - so attribute access is unchanged;
only code that *assigned* to the result or used vars()/__dict__ needs
info.as_dict() or dataclasses.replace(info, ...).

check_moma_imports() verifies every symbol Moma_cellPose imports from omnishim
(collected from its sources, see MOMA_IMPORTS) and reports where omnishim was
imported from, which exposes the "local omnishim/ folder shadows the installed
package" problem.

This module imports omnishim.models and therefore cellpose/torch.
"""

from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.types import ModelInfo
from ..models import (
    CP_NEW_API,
    OMNI_MARKER_KEY,
    TIER2_CHANNELS,
    OmniCellposeModel,
    build_net,
    detect_checkpoint,
    load_backbone_into_net,
    resolve_model_path,
    tag_checkpoint,
)

#: Every "from omnishim.<module> import <name>" in Moma_cellPose (top level,
#: tests and benchmarks; .history snapshots and the vendored copy excluded),
#: plus attributes reached through "from omnishim import fields/utils/..."
#: module aliases (ofields.div_rescale, outils.kernel_setup, ...).
MOMA_IMPORTS: Dict[str, List[str]] = {
    "omnishim": ["fields", "flows", "masks", "utils"],
    "omnishim.augment": ["random_rotate_and_resize_omni"],
    "omnishim.fields": ["div_rescale"],
    "omnishim.flows": ["masks_to_flows", "masks_to_flows_batch"],
    "omnishim.masks": ["compute_masks", "flow_error"],
    "omnishim.models": ["CP_NEW_API", "OmniCellposeModel", "build_net",
                        "detect_checkpoint", "tag_checkpoint"],
    "omnishim.targets": ["flows_from_masks", "targets_from_masks", "weight_map"],
    "omnishim.utils": ["EDT_BACKEND", "dist_to_diam", "divergence_torch",
                       "kernel_setup", "normalize99"],
}

#: Attributes old callers read from the detect_checkpoint result.
LEGACY_DETECT_ATTRS = ("is_omni", "tier", "nout", "backbone")


def legacy_detect(path: Any) -> ModelInfo:
    """detect_checkpoint with the old SimpleNamespace contract.

    The returned ModelInfo exposes .is_omni/.tier/.nout/.backbone exactly like
    the old SimpleNamespace did (it is frozen: use dataclasses.replace to
    derive a modified copy).
    """
    return detect_checkpoint(os.fspath(path))


def check_moma_imports(imports: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    """Verify that every symbol Moma_cellPose imports from omnishim resolves.

    Parameters
    ----------
    imports:
        module -> names mapping; defaults to MOMA_IMPORTS.

    Returns
    -------
    dict
        ok:        True when every symbol resolved and omnishim is not shadowed
        checked:   number of symbols checked
        resolved:  ["module:name", ...]
        missing:   {"module:name": "<error>"}
        origin:    file omnishim was imported from
        shadowed:  True when that file is not this installed package (e.g. the
                   vendored Moma_cellPose/omnishim folder won on sys.path)
        legacy_detect_attrs: ModelInfo exposes the old detect_checkpoint attrs
    """
    imports = MOMA_IMPORTS if imports is None else imports
    resolved: List[str] = []
    missing: Dict[str, str] = {}
    for module_name, names in sorted(imports.items()):
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            for name in names:
                missing[f"{module_name}:{name}"] = f"{type(exc).__name__}: {exc}"
            continue
        for name in names:
            key = f"{module_name}:{name}"
            try:
                getattr(module, name)
            except Exception as exc:
                missing[key] = f"{type(exc).__name__}: {exc}"
            else:
                resolved.append(key)

    import omnishim
    origin = str(Path(omnishim.__file__).resolve())
    expected = str(Path(__file__).resolve().parents[1] / "__init__.py")
    shadowed = os.path.normcase(origin) != os.path.normcase(expected)
    fields = getattr(ModelInfo, "__dataclass_fields__", {})
    legacy_attrs = all(attr in fields for attr in LEGACY_DETECT_ATTRS)
    return {
        "ok": not missing and not shadowed and legacy_attrs,
        "checked": len(resolved) + len(missing),
        "resolved": resolved,
        "missing": missing,
        "origin": origin,
        "shadowed": shadowed,
        "legacy_detect_attrs": legacy_attrs,
    }


def scan_moma_imports(root: Any) -> Dict[str, List[str]]:
    """Collect "from omnishim... import ..." names from a source tree.

    Skips dot-directories (.history editor snapshots, .git, ...) and the
    vendored omnishim/ package at the root. Files that do not parse are
    ignored. Used to keep MOMA_IMPORTS in sync with Moma_cellPose.
    """
    root = Path(root)
    found: Dict[str, set] = {}
    for path in root.rglob("*.py"):
        rel = path.relative_to(root)
        if rel.parts[0] == "omnishim" or any(part.startswith(".") for part in rel.parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.ImportFrom) and node.module
                    and node.module.split(".")[0] == "omnishim" and not node.level):
                found.setdefault(node.module, set()).update(a.name for a in node.names)
    return {module: sorted(names) for module, names in sorted(found.items())}


__all__ = [
    "CP_NEW_API", "LEGACY_DETECT_ATTRS", "MOMA_IMPORTS", "OMNI_MARKER_KEY",
    "TIER2_CHANNELS", "OmniCellposeModel", "build_net", "check_moma_imports",
    "detect_checkpoint", "legacy_detect", "load_backbone_into_net",
    "resolve_model_path", "scan_moma_imports", "tag_checkpoint",
]
