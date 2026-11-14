"""Training data: the single description of "which images, which masks, which split".

A Dataset is a list of Sample records. It comes from a folder or a CSV manifest, stores paths and
SHA-256 hashes rather than copies, and is the same object for every model family. Pixels are read
only when load() is called, and each framework's own conventions live in the trainers.

Manifest columns: sample_id, image_path, mask_path, and optionally split, group_key (or source_fov),
image_sha256, mask_sha256, mask_sha256_used. mask_sha256_used, when present, overrides mask_sha256:
it records the annotation revision a run must use after masks were deliberately edited.
Other columns are kept.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
#: Removes the frame token, so frames of one movie stay in the same group.
DEFAULT_GROUP_REGEX = r"(_t_?\d+|_time_?\d+|_frame_?\d+)"
_CORE = ("sample_id", "image_path", "mask_path", "split", "group_key", "image_sha256", "mask_sha256")


def sha256_file(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_image(path: Any) -> np.ndarray:
    p = os.fspath(path)
    if p.lower().endswith((".tif", ".tiff")):
        import tifffile
        data = np.asarray(tifffile.imread(p))
        return np.squeeze(data) if data.ndim > 2 and 1 in data.shape else data
    import cv2
    data = cv2.imread(p, -1)
    if data is None:
        raise ValueError(f"could not read image: {p}")
    return np.asarray(data)


def read_label(path: Any) -> np.ndarray:
    return validate_label(read_image(path), path)


def validate_label(label: Any, source: Any = "label") -> np.ndarray:
    """Require a 2-D instance-ID mask without lossy numeric conversion."""
    label = np.asarray(label)
    if label.ndim != 2 or not all(label.shape):
        raise ValueError(f"label must be a nonempty 2-D instance mask, got {label.shape}: {source}")
    if label.dtype.kind not in "buif" or not np.isfinite(label).all():
        raise ValueError(f"label must contain finite integer IDs: {source}")
    if np.any(label < 0) or np.any(label > int(np.iinfo(np.int32).max)):
        raise ValueError(f"label IDs must be nonnegative and fit int32: {source}")
    if label.dtype.kind == "f" and np.any(label != np.floor(label)):
        raise ValueError(f"label must contain integer IDs: {source}")
    return label.astype(np.int32, copy=False)


def validate_pair(image: Any, label: Any, source: Any = "sample"):
    image, label = np.asarray(image), validate_label(label, source)
    if image.dtype.kind not in "buif" or not np.isfinite(image).all():
        raise ValueError(f"image must contain finite real pixels: {source}")
    matches = image.ndim == 2 and image.shape == label.shape
    if image.ndim == 3:
        # Only one channel axis may explain a 2-D mask; volume data is unsupported here.
        layouts = [image.shape[:2] == label.shape and image.shape[2] <= 4,
                   image.shape[1:] == label.shape and image.shape[0] <= 4]
        if sum(layouts) > 1:
            raise ValueError(f"ambiguous image channel axis {image.shape}: {source}")
        matches = sum(layouts) == 1
    if not matches:
        raise ValueError(f"image/mask shape mismatch {image.shape} {label.shape}: {source}")
    return image, label


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image_path: str
    mask_path: str
    split: str = ""
    group: str = ""
    image_sha256: str = ""
    mask_sha256: str = ""
    extra: Dict[str, str] = field(default_factory=dict)


@dataclass
class LoadedData:
    images: List[np.ndarray]
    labels: List[np.ndarray]
    sample_ids: List[str]

    def __len__(self) -> int:
        return len(self.images)


@dataclass
class VerifyReport:
    n_samples: int
    missing: List[str] = field(default_factory=list)
    image_changed: List[str] = field(default_factory=list)
    mask_changed: List[Dict[str, str]] = field(default_factory=list)
    no_hash: int = 0

    @property
    def ok(self) -> bool:
        return not (self.missing or self.image_changed or self.mask_changed)

    def summary(self) -> str:
        return (f"{self.n_samples} samples: {len(self.missing)} missing, {len(self.image_changed)} images changed, "
                f"{len(self.mask_changed)} masks changed, {self.no_hash} without stored hashes")


class Dataset:
    """Ordered, immutable-in-spirit collection of samples."""

    def __init__(self, samples: Iterable[Sample]):
        self.samples: List[Sample] = list(samples)
        seen, images, masks = set(), set(), set()
        for i, s in enumerate(self.samples):
            if not s.sample_id or not s.image_path or not s.mask_path:
                raise ValueError("sample_id, image_path and mask_path must be nonempty")
            if s.sample_id in seen:
                raise ValueError(f"duplicate sample_id: {s.sample_id}")
            seen.add(s.sample_id)
            s = replace(s, image_path=str(Path(s.image_path).resolve()), mask_path=str(Path(s.mask_path).resolve()))
            for path, paths in ((s.image_path, images), (s.mask_path, masks)):
                key = os.path.normcase(path)
                if key in paths:
                    raise ValueError(f"duplicate file path: {path}")
                paths.add(key)
            if images & masks:
                raise ValueError(f"a file is used as both image and mask: {s.sample_id}")
            self.samples[i] = s

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def __repr__(self) -> str:
        counts: Dict[str, int] = {}
        for s in self.samples:
            counts[s.split or "-"] = counts.get(s.split or "-", 0) + 1
        return f"Dataset({len(self.samples)} samples, splits={counts})"

    # -- construction ----------------------------------------------------
    @classmethod
    def from_folder(cls, root: Any, *, mask_suffix: str = "_masks", recursive: bool = True,
                    group_regex: str = DEFAULT_GROUP_REGEX, compute_hashes: bool = False,
                    workers: int = 8) -> "Dataset":
        """Pair <name>.<ext> with <name><mask_suffix>.<ext>; files without a partner are skipped."""
        if not mask_suffix:
            raise ValueError("mask_suffix must be nonempty")
        root = Path(root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"not a folder: {root}")
        files = [p for p in (root.rglob("*") if recursive else root.iterdir())
                 if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        masks: Dict[Tuple[Path, str], Path] = {}
        for p in files:
            if p.stem.endswith(mask_suffix):
                key = (p.parent, p.stem[: -len(mask_suffix)])
                if key in masks:
                    raise ValueError(f"ambiguous masks for {key}: {masks[key]} and {p}")
                masks[key] = p
        pattern = re.compile(group_regex) if group_regex else None
        samples = []
        image_keys = set()
        for p in sorted(files):
            if p.stem.endswith(mask_suffix):
                continue
            mask = masks.get((p.parent, p.stem))
            if mask is None:
                continue
            key = (p.parent, p.stem)
            if key in image_keys:
                raise ValueError(f"ambiguous images for {p.stem}: {p.parent}")
            image_keys.add(key)
            rel = p.relative_to(root).with_suffix("")
            sample_id = "__".join(rel.parts)
            base = pattern.sub("", sample_id) if pattern else sample_id
            samples.append(Sample(sample_id, str(p), str(mask), group=base))
        data = cls(samples)
        return data.with_hashes(workers=workers) if compute_hashes else data

    @classmethod
    def from_manifest(cls, path: Any) -> "Dataset":
        path = Path(path).resolve()
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError(f"{path}: missing or duplicate CSV headers")
            rows = list(reader)
        samples = []
        for r in rows:
            if None in r:
                raise ValueError(f"{path}: row has more fields than headers")
            r = {k: (v or "").strip() for k, v in r.items()}
            for key in ("image_path", "mask_path"):
                if not r.get(key):
                    raise ValueError(f"{path}: row without {key}: {r.get('sample_id')}")
                p = Path(r[key])
                r[key] = str(p if p.is_absolute() else path.parent / p)
            sample_id = r.get("sample_id") or Path(r["image_path"]).stem
            extra = {k: v for k, v in r.items() if k not in _CORE and k != "source_fov"}
            if r.get("mask_sha256_used") and r.get("mask_sha256") and r["mask_sha256_used"] != r["mask_sha256"]:
                extra.setdefault("mask_sha256_manifest", r["mask_sha256"])
            samples.append(Sample(sample_id, r["image_path"], r["mask_path"], split=r.get("split") or "",
                                  group=r.get("group_key") or r.get("source_fov") or sample_id,
                                  image_sha256=r.get("image_sha256") or "",
                                  mask_sha256=r.get("mask_sha256_used") or r.get("mask_sha256") or "", extra=extra))
        return cls(samples)

    @classmethod
    def load_any(cls, source: Any, **folder_kwargs: Any) -> "Dataset":
        """A CSV manifest or a folder of image/mask pairs."""
        path = Path(source)
        return cls.from_folder(path, **folder_kwargs) if path.is_dir() else cls.from_manifest(path)

    def to_manifest(self, path: Any) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extras = sorted({k for s in self.samples for k in s.extra} - set(_CORE))
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=[*_CORE, *extras])
            w.writeheader()
            for s in self.samples:
                w.writerow({"sample_id": s.sample_id, "image_path": s.image_path, "mask_path": s.mask_path,
                            "split": s.split, "group_key": s.group, "image_sha256": s.image_sha256,
                            "mask_sha256": s.mask_sha256, **{k: v for k, v in s.extra.items() if k in extras}})
        return path

    # -- selection -------------------------------------------------------
    def subset(self, split: str) -> "Dataset":
        return Dataset(s for s in self.samples if s.split == split)

    def head(self, n: Optional[int]) -> "Dataset":
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n <= 0):
            raise ValueError("sample limit must be a positive integer")
        return self if n is None else Dataset(self.samples[:n])

    def where(self, predicate: Callable[[Sample], bool]) -> "Dataset":
        return Dataset(s for s in self.samples if predicate(s))

    def with_group_split(self, fractions: Sequence[float] = (0.8, 0.1, 0.1),
                         names: Sequence[str] = ("train", "valid", "test"), seed: int = 0) -> "Dataset":
        """Assign splits by group, so frames of one source never cross a split boundary."""
        if (not fractions or len(fractions) != len(names) or len(set(names)) != len(names)
                or any(not name for name in names) or not np.isfinite(fractions).all()
                or any(f < 0 for f in fractions) or abs(sum(fractions) - 1.0) > 1e-6):
            raise ValueError("fractions must be finite, nonnegative, match unique names and sum to 1")
        groups: Dict[str, List[Sample]] = {}
        for s in self.samples:
            groups.setdefault(s.group or s.sample_id, []).append(s)
        order = sorted(groups)
        random.Random(seed).shuffle(order)
        total = len(self.samples)
        targets = [f * total for f in fractions]
        filled = [0] * len(names)
        assigned: Dict[str, str] = {}
        for g in order:
            # the split with the largest remaining shortfall takes the whole group
            i = max((k for k, f in enumerate(fractions) if f > 0), key=lambda k: targets[k] - filled[k])
            filled[i] += len(groups[g])
            for s in groups[g]:
                assigned[s.sample_id] = names[i]
        return Dataset(replace(s, split=assigned[s.sample_id]) for s in self.samples)

    # -- integrity -------------------------------------------------------
    def with_hashes(self, workers: int = 8) -> "Dataset":
        def one(s: Sample) -> Sample:
            ih, mh = sha256_file(s.image_path), sha256_file(s.mask_path)
            extra = dict(s.extra)
            for kind, expected, actual in (("image", s.image_sha256, ih), ("mask", s.mask_sha256, mh)):
                if expected and expected != actual:
                    extra.setdefault(f"{kind}_sha256_manifest", expected)
            if "mask_sha256_used" in extra or (s.mask_sha256 and s.mask_sha256 != mh):
                extra["mask_sha256_used"] = mh
            return replace(s, image_sha256=ih, mask_sha256=mh, extra=extra)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return Dataset(pool.map(one, self.samples))

    def verify(self, workers: int = 8) -> VerifyReport:
        """Compare files with the stored hashes. Nothing is raised here; see require_verified."""
        report = VerifyReport(len(self.samples))

        def one(s: Sample):
            if not (os.path.isfile(s.image_path) and os.path.isfile(s.mask_path)):
                return s, None, None
            return (s, sha256_file(s.image_path) if s.image_sha256 else "",
                    sha256_file(s.mask_path) if s.mask_sha256 else "")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for s, image_hash, mask_hash in pool.map(one, self.samples):
                if image_hash is None:
                    report.missing.append(s.sample_id)
                    continue
                if not s.image_sha256 or not s.mask_sha256:
                    report.no_hash += 1
                if s.image_sha256 and image_hash != s.image_sha256:
                    report.image_changed.append(s.sample_id)
                if s.mask_sha256 and mask_hash != s.mask_sha256:
                    report.mask_changed.append({"sample_id": s.sample_id, "mask_path": s.mask_path,
                                                "mask_sha256_manifest": s.mask_sha256, "mask_sha256_used": mask_hash})
        return report

    def require_verified(self, *, allow_mask_drift: bool = False, workers: int = 8) -> VerifyReport:
        """Raise on missing files or changed images; masks may drift only when explicitly allowed."""
        report = self.verify(workers=workers)
        if report.missing or report.image_changed:
            raise ValueError(f"dataset failed verification: {report.summary()}; first: "
                             f"{(report.missing + report.image_changed)[0]}")
        if report.mask_changed and not allow_mask_drift:
            raise ValueError(f"{len(report.mask_changed)} masks differ from the manifest (first: "
                             f"{report.mask_changed[0]['sample_id']}). Update the manifest, or pass "
                             "allow_mask_drift / --allow-mask-drift to accept and record them.")
        return report

    # -- pixels ----------------------------------------------------------
    def load(self, workers: int = 8, reader: Callable[[Any], np.ndarray] = read_image,
             label_reader: Callable[[Any], np.ndarray] = read_label) -> LoadedData:
        """Read every pair, in manifest order, and check that image and mask match."""
        def one(s: Sample):
            image, label = reader(s.image_path), label_reader(s.mask_path)
            return validate_pair(image, label, s.sample_id)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(one, self.samples))
        return LoadedData([p[0] for p in pairs], [p[1] for p in pairs], [s.sample_id for s in self.samples])
