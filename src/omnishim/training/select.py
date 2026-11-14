"""Choose a checkpoint by validation average precision.

Score = mean(AP50, AP75, AP90) over validation images that have at least one GT cell, where
AP = TP / (TP + FP + FN) from the vendored Cellpose metrics. Not COCO AP.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .data import Dataset

THRESHOLDS = (0.5, 0.75, 0.9)


def score_masks(truths: Sequence[np.ndarray], preds: Sequence[np.ndarray]) -> Dict[str, float]:
    from ..native.cellpose3 import metrics

    if len(truths) != len(preds):
        raise ValueError("truth and prediction counts must match")
    if any(np.shape(t) != np.shape(p) for t, p in zip(truths, preds)):
        raise ValueError("truth and prediction shapes must match")
    keep = [i for i, t in enumerate(truths) if np.asarray(t).size and np.max(t) > 0]
    if not keep:
        raise ValueError("checkpoint selection requires at least one nonempty ground-truth mask")
    ap = metrics.average_precision([truths[i].astype(np.int32) for i in keep],
                                   [np.asarray(preds[i]).astype(np.int32) for i in keep],
                                   threshold=list(THRESHOLDS))[0]
    means = np.asarray(ap).mean(axis=0)
    return {"n_images": len(keep), "ap50": float(means[0]), "ap75": float(means[1]), "ap90": float(means[2]),
            "valid_map": float(means.mean())}


def candidates(models_dir: Any, every: Optional[int] = None) -> List[Dict[str, Any]]:
    """Checkpoints named *_epoch_<n>: multiples of 'every' plus the last. Epoch 0 is never a candidate."""
    if every is not None and (isinstance(every, bool) or not isinstance(every, int) or every <= 0):
        raise ValueError("checkpoint interval must be a positive integer")
    found = {}
    for path in Path(models_dir).iterdir():
        m = re.search(r"_epoch_(\d+)$", path.name)
        if m and path.is_file() and int(m.group(1)) > 0:
            epoch = int(m.group(1))
            if epoch in found:
                raise ValueError(f"ambiguous checkpoints for epoch {epoch}: {found[epoch]} and {path}")
            found[epoch] = path
    # CP3 saves its last epoch without an _epoch_N suffix. Recover it from the completed
    # run manifest so validation selection always considers the final checkpoint too.
    manifest_path = Path(models_dir).parent / "train_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        final = manifest.get("result", {}).get("final_checkpoint")
        epochs = manifest.get("recipe", {}).get("n_epochs")
        if manifest.get("finished_utc") and final and isinstance(epochs, int) and epochs > 0:
            final_path = Path(final)
            if not final_path.is_absolute():
                final_path = (Path.cwd() / final_path).resolve()
            if final_path.is_file():
                found[epochs - 1] = final_path
    if not found:
        raise FileNotFoundError(f"no *_epoch_<n> or completed final checkpoint in {models_dir}")
    last = max(found)
    keep = [e for e in sorted(found) if e > 0 and (e == last or not every or e % every == 0)]
    return [{"epoch": e, "path": str(found[e])} for e in keep]


def select_best(run_dir: Any, valid: Dataset, *, every: Optional[int] = None, inference: Optional[Dict[str, Any]] = None,
                device: Any = "cuda:0", gpu: bool = True) -> Dict[str, Any]:
    """Score every candidate in run_dir/models; write checkpoint_scores.csv and selected.json."""
    import torch

    from ..pipeline import Segmenter

    run_dir = Path(run_dir)
    data = valid.load()
    device = torch.device(device)
    scores = []
    for cand in candidates(run_dir / "models", every):
        seg = Segmenter.from_checkpoint(cand["path"], gpu=gpu, device=device)
        preds = [np.asarray(seg.eval(image, **(inference or {})).masks) for image in data.images]
        seg.release()
        scores.append({**cand, **score_masks(data.labels, preds)})
        print(json.dumps(scores[-1]), flush=True)
    # ties go to the earlier checkpoint
    best = max(scores, key=lambda s: (s["valid_map"], -s["epoch"]))
    with (run_dir / "checkpoint_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    result = {"best": best, "candidates": scores, "inference": inference or {}, "n_valid": len(valid)}
    (run_dir / "selected.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
