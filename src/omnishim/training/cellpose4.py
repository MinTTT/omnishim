"""Cellpose-4 ViT trainers (DINOv3 or SAM backbone).

train_omni is the loop used for dino_omnipose_v3/v4: tier 1 (nout=3), on-the-fly unit Eikonal targets
recomputed from the warped instance mask, the stock Cellpose loss, AdamW and the Cellpose warm-up and
halving schedule. Validation runs on one fixed augmentation draw so its loss is comparable between
epochs, and early stopping never fires before min_epochs.
train_heatflow is stock Cellpose 4 train_seg with omnishim's network builder.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def lr_schedule(learning_rate: float, n_epochs: int) -> np.ndarray:
    """Cellpose schedule: 10 warm-up epochs, then halving at the end."""
    LR = np.linspace(0, learning_rate, 10)
    LR = np.append(LR, learning_rate * np.ones(max(0, n_epochs - 10)))
    if n_epochs > 300:
        LR = LR[:-100]
        for _ in range(10):
            LR = np.append(LR, LR[-1] / 2 * np.ones(10))
    elif n_epochs > 99:
        LR = LR[:-50]
        for _ in range(10):
            LR = np.append(LR, LR[-1] / 2 * np.ones(5))
    return LR


def _load(dataset: Any):
    """Cellpose 4's reader, with the omni_otf 4-channel label stack (channel 0 = instances)."""
    import fastremap
    from cellpose import io

    imgs, labs, names = [], [], []
    for s in dataset:
        imgs.append(io.imread(s.image_path))
        from .data import validate_pair
        _, m = validate_pair(imgs[-1], np.squeeze(io.imread(s.mask_path)), s.sample_id)
        labs.append(fastremap.renumber(m, preserve_zero=True)[0])
        names.append(s.image_path)
    labs = [np.stack([np.asarray(l)] * 4).astype(np.float32) for l in labs]
    return imgs, labs, names


def _omni_batch(imgs, labels, inds, rsc, bsize, scale_range, device):
    from ..augment import random_rotate_and_resize_omni
    from ..targets import flows_from_masks

    masks_b = [np.asarray(labels[i][0], dtype=np.float32)[None] for i in inds]
    X, msk, _ = random_rotate_and_resize_omni(imgs, lbls=masks_b, rescale=rsc, bsize=bsize,
                                              scale_range=scale_range, device=device)
    lbl = flows_from_masks([msk[i, 0].cpu().numpy() for i in range(msk.shape[0])], device=device)
    return X, lbl


def train_omni(cfg: Any, out: Path, train: Any, valid: Any, recipe: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    from cellpose import models
    from cellpose.train import _get_batch, _loss_fn_seg, _process_train_test

    from ..models import build_net

    if valid is None or len(valid) == 0:
        raise ValueError(f"{cfg.family} selects its best epoch on validation loss, so a valid set is required")
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    tr_x, tr_y, tr_n = _load(train)
    va_x, va_y, va_n = _load(valid)
    net, skipped = build_net(nout=3, backbone=recipe["backbone"], init_from=cfg.weights, device=device,
                             use_bfloat16=False, mark_omni=True)
    if skipped:
        print(f"re-initialized layers (shape mismatch vs {cfg.weights}): {skipped}", flush=True)
    normalize_params = dict(models.normalize_default)
    normalize_params["normalize"] = True
    (tr_x, tr_y, tr_n, _, _, diam_train, va_x, va_y, va_n, _, _, _, normed) = _process_train_test(
        train_data=tr_x, train_labels=tr_y, train_files=tr_n, test_data=va_x, test_labels=va_y, test_files=va_n,
        load_files=True, min_train_masks=recipe["min_train_masks"], compute_flows=False, channel_axis=None,
        normalize_params=normalize_params, device=device)
    kwargs = {} if normed else {"normalize_params": normalize_params, "channel_axis": None}
    net.diam_labels.data = torch.Tensor([float(np.nanmean(diam_train))]).to(device)
    nimg, nimg_val = len(tr_x), len(va_x)
    n_epochs, batch_size = recipe["n_epochs"], recipe["batch_size"]
    bsize, scale_range = recipe["bsize"], recipe["scale_range"]
    LR = lr_schedule(recipe["learning_rate"], n_epochs)
    optimizer = torch.optim.AdamW(net.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    (out / "models").mkdir(parents=True, exist_ok=True)
    final, best_path = out / "models" / cfg.name, out / "models" / f"{cfg.name}_best"
    fields = ["epoch", "lr", "train_loss", "val_loss", "best_val_loss", "best_epoch", "epochs_since_sig", "saved_best", "epoch_seconds"]
    metrics = out / "training_metrics.csv"
    with metrics.open("w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=fields).writeheader()
    best, best_epoch, sig_best, sig_epoch = math.inf, None, math.inf, None
    stop_reason, iepoch = "max_epochs", -1
    for iepoch in range(n_epochs):
        te = time.time()
        np.random.seed(cfg.seed + iepoch)
        rperm = np.random.permutation(np.arange(nimg))
        for g in optimizer.param_groups:
            g["lr"] = LR[iepoch]
        net.train()
        tot = 0.0
        for k in range(0, nimg, batch_size):
            inds = rperm[k:k + batch_size]
            imgs, _ = _get_batch(inds, data=tr_x, labels=tr_y, files=tr_n, **kwargs)
            X, lbl = _omni_batch(imgs, tr_y, inds, np.ones(len(inds), "float32"), bsize, scale_range, device)
            X, lbl = X.to(net.dtype), lbl.to(net.dtype)
            loss = _loss_fn_seg(lbl, net(X)[0], device)
            if not torch.isfinite(loss):
                stop_reason = f"non_finite_train_loss_epoch_{iepoch}_batch_{k}"
                break
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot += loss.item() * len(X)
        if stop_reason.startswith("non_finite"):
            break
        train_loss = tot / nimg
        # fixed-draw validation (identical crops and rotations every epoch)
        rng_state = np.random.get_state()
        np.random.seed(cfg.seed + recipe["val_seed_offset"])
        vt = 0.0
        net.eval()
        with torch.no_grad():
            for k in range(0, nimg_val, batch_size):
                inds = np.arange(nimg_val)[k:k + batch_size]
                imgs, _ = _get_batch(inds, data=va_x, labels=va_y, files=va_n, **kwargs)
                X, lbl = _omni_batch(imgs, va_y, inds, np.ones(len(inds), "float32"), bsize, scale_range, device)
                vt += _loss_fn_seg(lbl.to(net.dtype), net(X.to(net.dtype))[0], device).item() * len(X)
        np.random.set_state(rng_state)
        val_loss = vt / nimg_val
        warm = recipe["warmup_epochs"]
        saved = False
        if iepoch >= warm and val_loss < best:
            best, best_epoch, saved = val_loss, iepoch, True
            net.save_model(str(best_path))
        if iepoch >= warm and val_loss < sig_best * (1 - recipe["min_delta_rel"]):
            sig_best, sig_epoch = val_loss, iepoch
        since = (iepoch - sig_epoch) if sig_epoch is not None else None
        row = {"epoch": iepoch, "lr": float(LR[iepoch]), "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6),
               "best_val_loss": round(best, 6) if best_epoch is not None else "", "best_epoch": best_epoch if best_epoch is not None else "",
               "epochs_since_sig": since if since is not None else "", "saved_best": int(saved), "epoch_seconds": round(time.time() - te, 1)}
        with metrics.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=fields).writerow(row)
        print(json.dumps(row), flush=True)
        if iepoch + 1 >= recipe["min_epochs"] and since is not None and since >= recipe["patience"]:
            stop_reason = f"early_stop_epoch_{iepoch}"
            break
    net.save_model(str(final))
    return {"final_checkpoint": str(final), "best_checkpoint": str(best_path) if best_epoch is not None else None,
            "best_epoch": best_epoch, "best_val_loss": None if best_epoch is None else best,
            "stop_reason": stop_reason, "last_epoch": iepoch}


def train_heatflow(cfg: Any, out: Path, train: Any, valid: Any, recipe: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    from cellpose import train as cp_train

    from ..models import build_net

    tr = train.load()
    va = valid.load() if valid is not None and len(valid) else None
    net, skipped = build_net(nout=3, backbone=recipe["backbone"], init_from=cfg.weights, device=device,
                             use_bfloat16=False, mark_omni=False)
    if skipped:
        print(f"re-initialized layers (shape mismatch vs {cfg.weights}): {skipped}", flush=True)
    filename, train_losses, test_losses = cp_train.train_seg(
        net, train_data=tr.images, train_labels=tr.labels, test_data=None if va is None else va.images,
        test_labels=None if va is None else va.labels, batch_size=recipe["batch_size"],
        learning_rate=recipe["learning_rate"], n_epochs=recipe["n_epochs"], weight_decay=recipe["weight_decay"],
        bsize=recipe["bsize"], min_train_masks=recipe["min_train_masks"], save_every=recipe["save_every"], save_each=True,
        save_path=str(out), model_name=cfg.name)
    np.savetxt(out / "train_losses.csv", np.vstack([train_losses, test_losses]).T, delimiter=",",
               header="train_loss,test_loss", comments="")
    return {"final_checkpoint": str(filename), "stop_reason": "max_epochs"}
