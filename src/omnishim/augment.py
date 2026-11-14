"""
omnishim.augment - channel-preserving random rotate/resize augmentation.

cellpose 4.2's transforms.random_rotate_and_resize keeps only the last
three label channels (lbls_aug[n] = lbla_flows; the cellprob branch is
commented out in transforms.py). For a Tier-1 label stack
[cellprob, flowY, flowX] that is exactly right, but for a Tier-2
omnishim stack [cellprob, dist, bd, flowY, flowX] it silently drops
cellprob and dist. This module re-implements the SAME augmentation - same
random-parameter distributions and draw order (numpy RNG), same affine grid
math (torchvision functional internals, as cellpose), same flow-vector
rotation and flip handling - while preserving every label channel:

* cellprob : bilinear interpolation (matches stock behaviour)
* dist     : bilinear; positive (in-cell) values are then multiplied by the
             per-image affine scale, because a distance field must scale with
             the image. The background sentinel (dist <= 0, written as -5 by
             omni_flowgen) is left unscaled so the background target stays
             fixed across augmentation scales.
* bd       : nearest-neighbour interpolation (stays binary)
* flowY/X  : bilinear + vector rotation; flip negates flowX (channel -1),
             byte-identical to stock

For a 3-channel input the output is numerically identical to the stock
cellpose function under the same numpy RNG state (guarded by
tests/unit/test_augment_tier2.py).
"""

from __future__ import annotations

import numpy as np
import torch
from torchvision.transforms import functional as F
from torchvision.transforms import _functional_tensor as F_t

# Tier layouts AFTER cellpose.train._get_batch drops the instance-label
# channel (labels[i][1:]):
#   3 channels: [cellprob, flowY, flowX]                    (Tier 1 / stock)
#   5 channels: [cellprob, dist, bd, flowY, flowX]          (Tier 2)
TIER1_CHANNELS = 3
TIER2_CHANNELS = 5


def random_rotate_and_resize_omni(imgs, lbls=None, scale_range=1., bsize=256,
                                  rescale=None, device=torch.device("cpu")):
    """Channel-preserving drop-in for cellpose random_rotate_and_resize.

    Args/returns are identical to the stock function:
    (imgs_aug, lbls_aug, scale_per_image) with imgs_aug
    (nimg, nchan, yx[0], yx[1]) and lbls_aug (nimg, nlbl, yx[0], yx[1])
    torch tensors on device.

    Label handling depends on the channel count of each label array:
    3 channels -> stock Tier-1 behaviour; 5 channels -> Tier-2 layout
    [cellprob, dist, bd, flowY, flowX] with dist scale correction and
    nearest-neighbour bd.
    """
    yx = bsize if isinstance(bsize, (list, tuple, np.ndarray)) else (bsize, bsize)

    scale_range = max(0, min(2, float(scale_range))) if scale_range is not None else scale_range
    nimg = len(imgs)
    scale_per_image = np.ones(nimg, np.float32)
    imgs_aug = torch.zeros((nimg, imgs[0].shape[0], yx[0], yx[1]), device=device)
    lbls_aug = (torch.zeros((nimg, *lbls[0].shape[:-2], yx[0], yx[1]), device=device)
                if lbls is not None else None)

    for n in range(nimg):
        # random rotate/resize/crop/flip parameters - SAME draw order as stock
        if scale_range is None:
            scale = 2 ** (4 * np.random.rand() - 2)
        else:
            scale = (1 - scale_range / 2) + scale_range * np.random.rand()
        if rescale is not None:
            scale *= 1. / rescale[n]
        scale_per_image[n] = scale
        angle = np.float32(360 * np.random.rand() - 180)
        Ly, Lx = imgs[n].shape[-2:]
        dyx = np.maximum(0, np.array([Ly * scale - yx[0], Lx * scale - yx[1]])).astype("float32")
        flip = np.random.rand() > 0.5
        translations = list(dyx * np.random.rand(2).astype("float32") * 1 - dyx * 0.5)
        matrix = F._get_inverse_affine_matrix(np.zeros(2, "float32"), angle, translations,
                                              scale, np.zeros(2, "float32"))
        theta = torch.tensor(matrix, device=device).reshape(1, 2, 3)
        grid = F_t._gen_affine_grid(theta, w=Lx, h=Ly, ow=yx[1], oh=yx[0])

        # image: stock transform
        img = torch.from_numpy(np.ascontiguousarray(imgs[n])).unsqueeze(0).to(device)
        img = F_t.hflip(img) if flip else img
        imga = F_t._apply_grid_transform(img, grid, "bilinear", fill=0)
        imgs_aug[n] = imga

        # labels: channel-aware transform preserving all channels
        if lbls is not None:
            lbl = torch.from_numpy(np.ascontiguousarray(lbls[n])).to(device)
            lbl = lbl.unsqueeze(0) if lbl.ndim == 3 else lbl
            nch = lbl.shape[1]
            if nch == 1:
                dist_idx, bd_idx = None, None  # instance-mask mode
            elif nch == TIER1_CHANNELS:
                dist_idx, bd_idx = None, None
            elif nch == TIER2_CHANNELS:
                dist_idx, bd_idx = 1, 2
            else:
                raise ValueError(
                    f"unsupported label channel count {nch}: expected 1 "
                    f"(instance mask), {TIER1_CHANNELS} (tier 1) or "
                    f"{TIER2_CHANNELS} (tier 2)")

            if flip:
                lbl = F_t.hflip(lbl)
                if nch > 1:
                    # flip X-flow if image is flipped (stock behaviour)
                    lbl[:, -1] = -lbl[:, -1]

            if nch == 1:
                # instance-mask mode: nearest-neighbour, no channel semantics;
                # targets are recomputed from the warped mask downstream
                lbls_aug[n] = F_t._apply_grid_transform(lbl, grid, "nearest",
                                                        fill=0)[0]
                continue

            out = []
            # cellprob: bilinear (stock interpolates it bilinearly too)
            out.append(F_t._apply_grid_transform(lbl[:, 0:1], grid, "bilinear", fill=0))
            if dist_idx is not None:
                dch = F_t._apply_grid_transform(lbl[:, dist_idx:dist_idx + 1],
                                                grid, "bilinear", fill=0)
                # distances scale with the image; keep the background
                # sentinel (<= 0) fixed so the background target is constant
                dch = torch.where(dch > 0, dch * float(scale), dch)
                out.append(dch)
            if bd_idx is not None:
                out.append(F_t._apply_grid_transform(lbl[:, bd_idx:bd_idx + 1],
                                                     grid, "nearest", fill=0))

            # flows: bilinear + vector rotation, identical math to stock
            flows = F_t._apply_grid_transform(lbl[:, -2:], grid, "bilinear", fill=0)
            theta_r = angle * np.pi / 180
            v1 = flows[:, -1].clone()
            v2 = flows[:, -2].clone()
            flows[:, -2] = (-v1 * np.sin(-theta_r) + v2 * np.cos(-theta_r))
            flows[:, -1] = (v1 * np.cos(-theta_r) + v2 * np.sin(-theta_r))
            out.append(flows)

            lbls_aug[n] = torch.cat(out, dim=1)[0]

    return imgs_aug, lbls_aug, scale_per_image
