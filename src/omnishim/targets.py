"""
omnishim.targets - on-the-fly tier-2.1 training targets from instance masks.

R004 / method 1.2.0. Instead of warping precomputed field channels through
the augmentation grid (tier-2.0), only the instance mask is warped (nearest-
neighbour, omnishim.augment 1-channel mode) and every target field is then
recomputed exactly from the warped mask - the omnipose main-branch approach.
Measured cost: ~12 ms per 256x256 crop on an RTX 5090.

Returns per batch a 6-channel label stack [cellprob, dist, bd, w, flowY, flowX]:

* cellprob : mask > 0
* dist     : solved Eikonal field T inside cells; background = -diameters/2
             (omnipose v0.3.0 adaptive convention; -5 fallback for empty masks)
* bd       : affinity-graph boundary map (0/1)
* w        : boundary-emphasized weight map
             gaussian(1 - clip(bg_edt, 0, cutoff)/cutoff, sigma=1) + 0.5
             with bg_edt the background-to-cell distance transform and
             cutoff = diameters/2 (omnipose v0.3.0); constant 0.5 for empty masks
* flowY/X  : unit-magnitude Eikonal gradient (the loss applies the x5)
"""

from __future__ import annotations

import numpy as np
import torch

from .flows import masks_to_flows_batch
from .utils import dist_to_diam

T21_CHANNELS = ("cellprob", "dist", "bd", "w", "flowY", "flowX")


def weight_map(mask: np.ndarray, cutoff: float, sigma: float = 1.0) -> np.ndarray:
    """Boundary-emphasized per-pixel weight (omnipose v0.3.0 batch_labels).

    w = gaussian(1 - clip(bg_edt, 0, cutoff)/cutoff, sigma) + 0.5,
    i.e. ~1.5 inside/at cells decaying to 0.5 in far background. Empty masks
    and nonpositive cutoffs return a constant 0.5 map.
    """
    from scipy.ndimage import distance_transform_edt
    from skimage.filters import gaussian

    if not np.any(mask) or cutoff <= 0:
        return np.full(mask.shape, 0.5, np.float32)
    bg_edt = distance_transform_edt(mask == 0)
    w = gaussian(1.0 - np.clip(bg_edt, 0, cutoff) / cutoff, sigma=sigma) + 0.5
    return w.astype(np.float32)


def flows_from_masks(masks, device=None):
    """Tier-1 on-the-fly targets (R007): [cellprob, flowY, flowX] per image.

    Recomputes unit-magnitude Eikonal flows from (augmented) instance masks
    instead of reading precomputed _flows.tif files - immune to disk-flow
    collisions (R006 erratum). The training loss applies the x5 convention.
    """
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    masks = [np.rint(np.asarray(m)).astype(np.int64) for m in masks]
    if len(masks) == 0:
        raise ValueError("empty batch")
    shapes = {m.shape for m in masks}
    if len(shapes) != 1:
        raise ValueError(f"masks must share one shape, got {shapes}")
    B = len(masks)
    Ly, Lx = masks[0].shape
    res = masks_to_flows_batch(masks, device=device)
    mu = res.mu  # (2, B*Ly, Lx) torch, unit magnitude
    out = torch.zeros((B, 3, Ly, Lx), dtype=torch.float32, device=device)
    for i in range(B):
        out[i, 0] = torch.as_tensor((masks[i] > 0).astype(np.float32), device=device)
        out[i, 1] = mu[0, i * Ly:(i + 1) * Ly]
        out[i, 2] = mu[1, i * Ly:(i + 1) * Ly]
    return out


def targets_from_masks(masks, device=None, dist_bg_fallback: float = 5.0):
    """Recompute the tier-2.1 label stack from warped instance masks.

    Args:
        masks: list/array of B same-shape 2D integer label images (0 = background).
        device: torch device for the Eikonal solve (GPU recommended).
        dist_bg_fallback: background magnitude for empty masks.

    Returns:
        (B, 6, Ly, Lx) float32 tensor on device with the T21_CHANNELS layout.
    """
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    masks = [np.rint(np.asarray(m)).astype(np.int64) for m in masks]
    if len(masks) == 0:
        raise ValueError("empty batch")
    shapes = {m.shape for m in masks}
    if len(shapes) != 1:
        raise ValueError(f"masks must share one shape, got {shapes}")

    B = len(masks)
    Ly, Lx = masks[0].shape
    res = masks_to_flows_batch(masks, device=device)
    T = res.T.reshape(B, Ly, Lx)          # torch, on device
    mu = res.mu                            # (2, B*Ly, Lx) torch, unit magnitude
    bd = res.boundaries.reshape(B, Ly, Lx) # numpy bool

    out = torch.zeros((B, 6, Ly, Lx), dtype=torch.float32, device=device)
    for i in range(B):
        Ti = T[i]
        pos = Ti[Ti > 0]
        if pos.numel():
            diam = dist_to_diam(pos.detach().cpu().numpy(), 2)
            dist_bg = -0.5 * diam
        else:
            dist_bg = -abs(dist_bg_fallback)
        out[i, 0] = torch.as_tensor((masks[i] > 0).astype(np.float32), device=device)
        out[i, 1] = torch.where(Ti > 0, Ti, torch.full_like(Ti, float(dist_bg)))
        out[i, 2] = torch.as_tensor(bd[i].astype(np.float32), device=device)
        out[i, 3] = torch.as_tensor(weight_map(masks[i], 0.5 * diam if pos.numel() else 0.0),
                                    device=device)
        out[i, 4] = mu[0, i * Ly:(i + 1) * Ly]
        out[i, 5] = mu[1, i * Ly:(i + 1) * Ly]
    return out
