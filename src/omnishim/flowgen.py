r"""
omnishim.flowgen — offline Omnipose (Eikonal) flow-target generation.

Ported from the Moma_cellPose omni_flowgen.py script; the targets come from
omnishim.flows.masks_to_flows (Eikonal machinery adapted from Omnipose,
https://github.com/kevinjohncutler/omnipose, BSD 3-Clause License,
Copyright (c) 2022 Kevin J. Cutler and contributors).

Mount point 1 of the cellpose<->omnipose compatibility layer: writes
<image_stem>_flows.tif files that the STOCK cellpose 4.x training stack
(train.train_seg) consumes unchanged (cellpose.io.load_train_test_data ->
dynamics.labels_to_flows short-circuits on precomputed multi-channel labels).
No cellpose code is patched or reimplemented.

Tier 1 (default, 4 channels, stock cellpose layout):
    [labels, cellprob, flowY, flowX]      float32
    flowY/flowX are the unit-magnitude Eikonal gradient field (the training
    loss multiplies by 5, exactly as for cellpose heat-diffusion targets).
    Train with the unmodified cellpose train.train_seg (or omni_train_model.py
    --tier 1).

Tier 2 (--tier 2, 6 channels, for the nout=5 distance+boundary head):
    [labels, cellprob, dist, bd, flowY, flowX]      float32
    dist is the solved Eikonal field T with background (T<=0) set to -5
    (Omnipose batch_labels convention); bd is the 0/1 boundary map from the
    affinity graph. Requires omni_train_model.py --tier 2 (custom loss) and an
    nout=5 OmniCellposeModel at inference.

Flow channels MUST stay last: cellpose.transforms.random_rotate_and_resize
rotates/negates the final two label channels as the (flowY, flowX) vectors.

Usage:
    python -m omnishim.flowgen --train_dir Y:\...\cell_seg_train_data_12
    python -m omnishim.flowgen --train_dir <dir> --tier 2 --overwrite

The dataset follows cellpose conventions: images <name>.<ext> with labels
<name>_masks.<tif|tiff|png> (mask_filter configurable).
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from cellpose import io

from .flows import masks_to_flows
from .utils import EDT_BACKEND

def build_flow_array(masks, tier=1, device=None, dist_bg=5.0, verbose=False):
    """Compute the omnipose flow stack for one label image.

    Returns a float32 array of shape (4, Ly, Lx) (tier 1) or (6, Ly, Lx)
    (tier 2).
    """
    res = masks_to_flows(masks, device=device, verbose=verbose)
    mu = res.mu.cpu().numpy().astype(np.float32)          # (2, Ly, Lx) unit
    labels = res.masks.astype(np.float32)
    cellprob = (labels > 0.5).astype(np.float32)

    if tier == 1:
        return np.concatenate([labels[None], cellprob[None], mu], axis=0)

    # tier 2: append dist (background -> -dist_bg) and boundary before flows
    T = res.T.cpu().numpy().astype(np.float32)
    T[T <= 0] = -float(dist_bg)
    bd = res.boundaries.astype(np.float32)
    return np.concatenate([labels[None], cellprob[None], T[None], bd[None], mu],
                          axis=0)


def generate_flows_for_dir(train_dir, mask_filter="_masks", tier=1,
                           overwrite=False, device=None, verbose=False):
    """Write <stem>_flows.tif for every <stem><mask_filter>.* in train_dir."""
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # reuse cellpose discovery so naming conventions stay identical
    image_names = io.get_image_files(train_dir, mask_filter)
    if len(image_names) == 0:
        raise ValueError(f"no images found in {train_dir}")
    # NB: masks/flows are resolved per-file below so partial progress and
    # partially-labelled folders are possible.

    n_written, n_skipped = 0, 0
    for n, image_name in enumerate(image_names):
        stem = os.path.splitext(image_name)[0]
        label_file = None
        for ext in (".tif", ".tiff", ".png"):
            cand = stem + mask_filter + ext
            if os.path.exists(cand):
                label_file = cand
                break
        if label_file is None:
            print(f"[skip] no mask for {image_name}")
            continue
        flow_file = stem + "_flows.tif"
        if os.path.exists(flow_file) and not overwrite:
            n_skipped += 1
            continue

        t0 = time.time()
        masks = io.imread(label_file)
        flows = build_flow_array(masks, tier=tier, device=device)
        import tifffile
        tifffile.imwrite(flow_file, flows)
        n_written += 1
        if verbose:
            print(f"[{n + 1}/{len(image_names)}] {os.path.basename(flow_file)} "
                  f"shape={flows.shape} in {time.time() - t0:.2f}s")

    print(f"done: {n_written} flow files written, {n_skipped} skipped "
          f"(edt backend: {EDT_BACKEND}, device: {device})")




def load_omni_dataset(data_dir, mask_filter="_masks"):
    """Load an omnishim mirror directory as (images, labels, names).

    Unlike cellpose.io.load_train_test_data this handles mixed file extensions
    (the dev mirror links .png and .tif/.tiff subsets into one folder) and
    requires precomputed <stem>_flows.tif (eikonal targets). Labels returned
    are the full 4/6-channel flow stacks; the cellpose training stack passes
    them through unchanged.
    """
    import tifffile
    files = set(os.listdir(data_dir))
    flow_files = sorted(f for f in files if f.endswith("_flows.tif"))
    images, labels, names = [], [], []
    for fl in flow_files:
        stem = fl[: -len("_flows.tif")]
        img = next((stem + e for e in (".png", ".tif", ".tiff", ".jpg", ".jpeg")
                    if stem + e in files), None)
        mask = next((stem + mask_filter + e
                     for e in (".png", ".tif", ".tiff")
                     if stem + mask_filter + e in files), None)
        if img is None or mask is None:
            continue
        images.append(io.imread(os.path.join(data_dir, img)))
        labels.append(tifffile.imread(os.path.join(data_dir, fl)).astype(np.float32))
        names.append(os.path.join(data_dir, img))
    print(f"{len(images)} / {len(flow_files)} images with flows in {data_dir}")
    return images, labels, names

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_dir", required=True,
                    help="directory with <name>.<ext> images and <name>_masks labels")
    ap.add_argument("--mask_filter", default="_masks")
    ap.add_argument("--tier", type=int, default=1, choices=[1, 2],
                    help="1: 4ch stock layout; 2: 6ch with dist+boundary")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute even when _flows.tif exists")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu") if args.cpu else None
    generate_flows_for_dir(args.train_dir, mask_filter=args.mask_filter,
                           tier=args.tier, overwrite=args.overwrite,
                           device=device, verbose=args.verbose)


if __name__ == "__main__":
    main()