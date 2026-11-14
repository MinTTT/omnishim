"""Regenerate omnishim/native vendored code from pinned upstream sources.

Every deviation from upstream is a literal PATCH below (a patch that no longer
applies aborts the run), and VENDORED.json records the SHA-256 of each source
file. Hand-written integration code lives outside cellpose3/, omnipose/ and
_vendor/ and is never touched.

    python tools/vendor_native.py
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "src" / "omnishim" / "native"
REF = Path(r"G:/python_code/Moma_cellPose/reference_code")
SITE = Path(r"G:/miniconda3/envs/omni_baseline/Lib/site-packages")
V = "omnishim.native._vendor"

CP3_FILES = ["core", "dynamics", "io", "metrics", "models", "plot", "resnet_torch", "train",
             "transforms", "utils"]
OMNI_DIRS = ["core", "data", "gpu", "io", "logger", "metrics", "models", "networks", "pkg",
             "transforms", "utils"]
OCDKIT = {"load": None, "array": None, "measure": None,
          "utils": ["__init__", "gpu", "kwargs", "collections", "paths"],
          "io": ["__init__", "image", "imports", "path", "result", "files"],
          "logging": None}

# (relative path under native/, old text, new text, reason)
PATCHES = [
    ("_vendor/torchvf_numerics/__init__.py",
     "from omnishim.native._vendor.torchvf_numerics.vector_fields import compute_vector_field\nfrom omnishim.native._vendor.torchvf_numerics.affinity import affinity_vf\n",
     "# omnishim: only interpolation/integration are used by the Omnipose loss; no CLI/YAML helpers.\n",
     "avoid importing unused torchvf tilers, YAML parsing and vector-field construction"),
    ("_vendor/ocdkit/array/spatial.py", "max_size=max(min_size - 1, 0)", "min_size=min_size",
     "preserve strictly-less-than size removal on scikit-image >=0.20 as well as newer versions"),
    ("omnipose/logger/__init__.py", "from omnishim.native._vendor.ocdkit.logging import (",
     "from omnishim.native.logging import (",
     "library logging must not clear root handlers, change other loggers, or require Rich"),
    ("cellpose3/version.py", None,
     'version = "3.1.1.2"\nversion_str = "cellpose version: \\t3.1.1.2 (vendored in omnishim)"\n',
     "importlib.metadata would report the installed Cellpose 4"),
    ("omnipose/core/fields.py", "return torch.compile(fn)", "return fn",
     "torch.compile needs Triton, absent on Windows; R002 ran with it disabled"),
    ("omnipose/data/eval.py", "from bioio import BioImage",
     "BioImage = type('BioImage', (), {})  # omnishim: bioio unused, arrays only",
     "bioio only handles CZI/OME files, which omnishim does not route here"),
    ("omnipose/models/train.py", "import torch_optimizer as optim # for RADAM optimizer",
     f"from {V} import radam as optim # for RADAM optimizer",
     "RAdam copied from torch_optimizer"),
    ("omnipose/core/imports.py", "from dbscan import DBSCAN as new_DBSCAN",
     f"from {V}.dbscan import DBSCAN as new_DBSCAN", "dbscan package optional, sklearn fallback"),
    ("omnipose/core/masks.py", "nearest_dists, nearest_indices = tree.query(outliers, k=5)",
     "nearest_dists, nearest_indices = tree.query(outliers, k=min(5, len(newinds)))\n"
     "                if nearest_indices.ndim == 1:  # omnishim: k=1 returns 1-D arrays\n"
     "                    nearest_dists, nearest_indices = nearest_dists[:, None], nearest_indices[:, None]",
     "upstream raises IndexError with fewer than 5 foreground pixels (found in R002)"),
    ("omnipose/models/eval.py",
     "    _mask_kw.update(use_gpu=self.gpu, device=self.device, nclasses=self.nclasses)\n",
     "    _mask_kw.update(use_gpu=self.gpu, device=self.device, nclasses=self.nclasses)\n"
     "    self._mask_kw_used = dict(_mask_kw)  # omnishim: handed to the omnipose_native decoder\n",
     "lets the decoder registry reconstruct with exactly the kwargs upstream would use"),
    ("_vendor/ocdkit/imports.py", "import dask.array as da",
     "try:\n    import dask.array as da\nexcept ImportError:  # omnishim: dask optional\n"
     "    class _NoDask:\n        class Array:\n            pass\n    da = _NoDask()",
     "dask only handles lazy arrays"),
    ("_vendor/ocdkit/array/transform.py", "import dask\n",
     "try:\n    import dask\nexcept ImportError:  # omnishim: dask optional\n    dask = None\n",
     "dask only handles lazy arrays"),
    ("_vendor/ocdkit/io/image.py", "import imagecodecs\n",
     "try:\n    import imagecodecs\nexcept ImportError:  # omnishim: optional, arrays are passed in\n    imagecodecs = None\n",
     "imagecodecs only needed for path inputs in exotic formats"),
]

SUBS = [
    (r"\bfrom ocdkit\b", f"from {V}.ocdkit"),
    (r"^(\s*)import ncolor\b", rf"\1from {V} import ncolor"),
    (r"^(\s*)import edt as (\w+)", rf"\1from {V} import edt as \2"),
    (r"^(\s*)import edt\b", rf"\1from {V} import edt"),
    (r"^(\s*)import mgen\b", rf"\1from {V} import mgen"),
    (r"\bfrom opensimplex import", f"from {V}.opensimplex import"),
    (r"\bfrom torchvf\.numerics\b", f"from {V}.torchvf_numerics"),
    (r"\bfrom torchvf\.utils\b", f"from {V}.torchvf_numerics._utils"),
    (r"\bfrom cellpose\.(\w+) import", r"from .\1 import"),
    (r"\bfrom cellpose import", "from . import"),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Copier:
    def __init__(self):
        self.sources = {}

    def copy(self, src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = src.read_text(encoding="utf-8")
        for pat, rep in SUBS:
            text = re.sub(pat, rep, text, flags=re.M)
        if text != src.read_text(encoding="utf-8"):
            text = "# Modified by omnishim: vendored imports; see VENDORED.json and tools/vendor_native.py.\n" + text
        dst.write_text(text, encoding="utf-8", newline="\n")
        self.sources[dst.relative_to(NATIVE).as_posix()] = {"source": str(src), "sha256": sha(src)}

    def tree(self, src: Path, dst: Path):
        for f in sorted(src.rglob("*.py")):
            self.copy(f, dst / f.relative_to(src))


def main():
    for sub in ("cellpose3", "omnipose", "_vendor", "LICENSES"):
        shutil.rmtree(NATIVE / sub, ignore_errors=True)
    c = Copier()
    # --- Cellpose 3.1.1.2
    src = REF / "cellpose-3.1.1.2" / "cellpose"
    for name in CP3_FILES:
        c.copy(src / f"{name}.py", NATIVE / "cellpose3" / f"{name}.py")
    (NATIVE / "cellpose3" / "__init__.py").write_text(
        '"""Cellpose 3.1.1.2, vendored by tools/vendor_native.py. See VENDORED.json."""\n'
        "from .version import version, version_str\n", encoding="utf-8")
    # --- Omnipose 2.0.0 (GUI, CLI, experimental and plotting left out)
    src = REF / "omnipose-main" / "src" / "omnipose"
    for name in OMNI_DIRS:
        c.tree(src / name, NATIVE / "omnipose" / name)
    c.copy(src / "kwargs.py", NATIVE / "omnipose" / "kwargs.py")
    c.copy(src / "__init__.py", NATIVE / "omnipose" / "__init__.py")
    plot = NATIVE / "omnipose" / "plot"
    plot.mkdir()
    (plot / "__init__.py").write_text(
        '"""omnishim: only rgb_flow is needed by inference; mpl defaults are not applied."""\n'
        f"from {V}.ocdkit.plot.color import rgb_flow\n", encoding="utf-8")
    # --- helpers
    for pkg, files in OCDKIT.items():
        s, d = SITE / "ocdkit" / pkg, NATIVE / "_vendor" / "ocdkit" / pkg
        if files is None:
            c.tree(s, d)
        else:
            for f in files:
                if (s / f"{f}.py").exists():
                    c.copy(s / f"{f}.py", d / f"{f}.py")
    c.copy(SITE / "ocdkit" / "imports.py", NATIVE / "_vendor" / "ocdkit" / "imports.py")
    c.copy(SITE / "ocdkit" / "plot" / "color.py", NATIVE / "_vendor" / "ocdkit" / "plot" / "color.py")
    c.copy(SITE / "ocdkit" / "plot" / "imports.py", NATIVE / "_vendor" / "ocdkit" / "plot" / "imports.py")
    (NATIVE / "_vendor" / "ocdkit" / "__init__.py").write_text("", encoding="utf-8")
    (NATIVE / "_vendor" / "ocdkit" / "plot" / "__init__.py").write_text("", encoding="utf-8")
    (NATIVE / "_vendor" / "__init__.py").write_text(
        '"""Upstream helpers needed by native code. See VENDORED.json and LICENSES/."""\n', encoding="utf-8")
    (NATIVE / "_vendor" / "ncolor.py").write_text(NCOLOR, encoding="utf-8", newline="\n")
    c.copy(SITE / "mgen" / "rotation_matrix_nd.py", NATIVE / "_vendor" / "mgen_impl.py")
    (NATIVE / "_vendor" / "mgen.py").write_text(
        "from .mgen_impl import rotation_from_angle_and_plane\n", encoding="utf-8")
    c.tree(SITE / "opensimplex", NATIVE / "_vendor" / "opensimplex")
    c.tree(SITE / "torchvf" / "numerics", NATIVE / "_vendor" / "torchvf_numerics")
    c.tree(SITE / "torchvf" / "utils", NATIVE / "_vendor" / "torchvf_numerics" / "_utils")
    radam = (SITE / "torch_optimizer" / "radam.py").read_text(encoding="utf-8")
    radam = radam.replace("from .types import Betas2, OptFloat, OptLossClosure, Params\n",
                          "from typing import Any as Betas2, Any as OptFloat, Any as OptLossClosure, Any as Params\n")
    radam = "# Modified by omnishim: local typing aliases; see VENDORED.json.\n" + radam
    (NATIVE / "_vendor" / "radam.py").write_text(radam, encoding="utf-8", newline="\n")
    c.sources["_vendor/radam.py"] = {"source": str(SITE / "torch_optimizer" / "radam.py"),
                                     "sha256": sha(SITE / "torch_optimizer" / "radam.py")}
    # hand-written fallbacks
    (NATIVE / "_vendor" / "edt.py").write_text(EDT, encoding="utf-8", newline="\n")
    (NATIVE / "_vendor" / "dbscan.py").write_text(DBSCAN, encoding="utf-8", newline="\n")
    # --- patches
    applied = []
    for rel, old, new, why in PATCHES:
        path = NATIVE / rel
        if old is None:
            path.write_text(new, encoding="utf-8", newline="\n")
        else:
            text = path.read_text(encoding="utf-8")
            if old not in text:
                raise SystemExit(f"patch no longer applies: {rel}: {old[:60]!r}")
            if old != new:
                path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
                applied.append({"file": rel, "reason": why})
    # --- licences
    lic = NATIVE / "LICENSES"
    lic.mkdir()
    shutil.copy(REF / "cellpose-3.1.1.2" / "LICENSE", lic / "cellpose.txt")
    shutil.copy(REF / "omnipose-main" / "LICENSE", lic / "omnipose.txt")
    for pkg in ("ocdkit", "ncolor", "mgen", "opensimplex", "torchvf", "torch_optimizer"):
        hits = [f for dist in SITE.glob(f"{pkg}-*.dist-info") for f in dist.rglob("*")
                if f.is_file() and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING"))]
        if not hits:
            raise RuntimeError(f"Required upstream licence missing: {pkg}")
        for i, hit in enumerate(hits):
            shutil.copy(hit, lic / (f"{pkg}.txt" if i == 0 else f"{pkg}_{i}_{hit.name}.txt"))
        for dist in SITE.glob(f"{pkg}-*.dist-info"):
            for notice in dist.rglob("*NOTICE*"):
                if notice.is_file():
                    shutil.copy(notice, lic / f"{pkg}_{notice.name}.txt")
    for rel in {p[0] for p in PATCHES}:
        path = NATIVE / rel
        text = path.read_text(encoding="utf-8")
        if not text.startswith("# Modified by omnishim:"):
            path.write_text("# Modified by omnishim: integration patches; see VENDORED.json.\n" + text,
                            encoding="utf-8", newline="\n")
    generated = {}
    for sub in ("cellpose3", "omnipose", "_vendor", "LICENSES"):
        for file in (NATIVE / sub).rglob("*"):
            if file.is_file() and file.suffix in (".py", ".txt"):
                generated[file.relative_to(NATIVE).as_posix()] = sha(file)
    (NATIVE / "VENDORED.json").write_text(json.dumps(
        {"cellpose": "3.1.1.2", "omnipose": "2.0.0", "ocdkit": "0.0.8", "patches": applied,
         "files": c.sources, "generated_sha256": generated,
         "source_note": "Local reference source trees; no repository commit identifier was available. Original file hashes pin the exact source snapshot.",
         "helper_versions": {pkg: next((p.name for p in SITE.glob(f"{pkg}-*.dist-info")), "unknown")
                             for pkg in ("ocdkit", "mgen", "ncolor", "opensimplex", "torchvf", "torch_optimizer")}},
        indent=1), encoding="utf-8")
    print(f"vendored {len(c.sources)} files, {len(applied)} patches")


EDT = '''"""edt.edt, using the optional LGPL edt package when installed.

The fallback keeps its semantics: a pixel's distance is to the nearest pixel with a
different label (not only to background), and the image border is not a boundary.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects

try:
    import edt as _edt
except ImportError:
    _edt = None


def edt(data, parallel=1, **kwargs):
    if _edt is not None:
        return _edt.edt(data, parallel=parallel, **kwargs)
    data = np.asarray(data)
    out = np.zeros(data.shape, dtype=np.float32)
    labels, inverse = np.unique(data, return_inverse=True)
    index = inverse.reshape(data.shape) + 1
    for i, slc in enumerate(find_objects(index)):
        if slc is None or labels[i] == 0:
            continue
        grown = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, n)) for s, n in zip(slc, data.shape))
        inside = index[grown] == i + 1
        if inside.all():
            out[grown][inside] = np.inf
            continue
        out[grown][inside] = distance_transform_edt(inside)[inside]
    return out
'''

NCOLOR = '''"""ncolor helpers, using the optional compiled ncolor package when installed.

ncolor is a C++ extension, so it cannot be vendored as source. Native train and inference
paths only need format_labels with its defaults, which the fallback reproduces: background
stays 0 (a negative minimum becomes background) and cells are numbered 1..N in ascending
source order, as int32. Anything else raises instead of silently differing.
"""
from __future__ import annotations

import numpy as np

try:
    import ncolor as _ncolor
except ImportError:
    _ncolor = None


def _missing(name):
    return ImportError(f"{name} needs the optional ncolor package: pip install ncolor")


def format_labels(labels, clean=False, min_area=9, despur=False, verbose=False, background=None,
                  ignore=False, first_seen=False, **kwargs):
    if _ncolor is not None:
        return _ncolor.format_labels(labels, clean=clean, min_area=min_area, despur=despur, verbose=verbose,
                                     background=background, ignore=ignore, first_seen=first_seen, **kwargs)
    if clean or despur or ignore or first_seen or background is not None or kwargs:
        raise _missing("format_labels with non-default options")
    arr = np.ascontiguousarray(labels)
    if arr.size == 0:
        return arr.astype(np.int32)
    if arr.dtype.kind == "f":
        arr = np.trunc(arr)
    uniq, inverse = np.unique(arr, return_inverse=True)
    codes = np.asarray(inverse).reshape(arr.shape).astype(np.int32)
    return codes + 1 if uniq[0] > 0 else codes


def expand_labels(label_image, *args, **kwargs):
    if _ncolor is None:
        raise _missing("expand_labels (affinity segmentation)")
    return _ncolor.expand_labels(label_image, *args, **kwargs)


def label(*args, **kwargs):
    if _ncolor is None:
        raise _missing("label")
    return _ncolor.label(*args, **kwargs)
'''

DBSCAN = '''"""dbscan.DBSCAN, using the optional dbscan package with a scikit-learn fallback."""
from __future__ import annotations

import numpy as np

try:
    from dbscan import DBSCAN
except ImportError:
    def DBSCAN(X, eps=0.5, min_samples=5):
        from sklearn.cluster import DBSCAN as _DBSCAN
        fit = _DBSCAN(eps=eps, min_samples=min_samples).fit(X)
        core = np.zeros(len(X), dtype=bool)
        core[fit.core_sample_indices_] = True
        return fit.labels_, core
'''

if __name__ == "__main__":
    main()
