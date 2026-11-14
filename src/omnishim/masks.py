"""
omnishim.masks — Omnipose mask reconstruction from predicted flow fields.

Adapted from Omnipose (https://github.com/kevinjohncutler/omnipose),
BSD 3-Clause License, Copyright (c) 2022 Kevin J. Cutler and contributors.
Source: refactored main branch (src/omnipose/core/masks.py). Kept: the 2D,
non-affinity, omni=True reconstruction path (hysteresis iscell, div_rescale,
suppressed Euler integration, skeleton/DBSCAN clustering, flow-error QC).
Removed: affinity_seg, links/self-contact, 3D, and resize branches.

DBSCAN uses scikit-learn when the (optional, faster) dbscan package is absent.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import fastremap
import numpy as np
import torch
from scipy.ndimage import binary_dilation, mean as ndi_mean
from scipy.spatial import cKDTree
from skimage import measure
from skimage.segmentation import find_boundaries

from .fields import div_rescale
from .flows import masks_to_flows_batch
from .steps import _follow_flows_sparse, steps_batch
from .utils import (diameters, dist_to_diam, fill_holes_and_remove_small_masks,
                    hysteresis_threshold)

try:
    from dbscan import DBSCAN as _fast_DBSCAN  # optional accelerated package
except ImportError:
    _fast_DBSCAN = None


def _dbscan(points, eps, min_samples):
    """DBSCAN clustering; returns (labels, ...) with -1 marking outliers."""
    if _fast_DBSCAN is not None:  # pragma: no cover - optional dependency
        return _fast_DBSCAN(points, eps=eps, min_samples=min_samples)
    from sklearn.cluster import DBSCAN
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points)
    return labels, None


def get_masks(p, bd, dist, mask, inds, nclasses=2, cluster=False,
              diam_threshold=12., eps=None, min_samples=5, verbose=False):
    """Omnipose mask reconstruction algorithm.

    Assigns cell labels from the final pixel coordinates p: either by snapping
    each converged position to the grid and labelling connected components of
    the resulting skeleton (default for elongated cells), or by DBSCAN on the
    sub-pixel positions (used automatically below diam_threshold, where label
    continuity benefits from clustering).
    """
    if nclasses > 1:
        dt = np.abs(dist[mask])
        d = dist_to_diam(dt, mask.ndim)
    else:
        d = diameters(mask, dist)

    if eps is None:
        eps = 2 ** 0.5
    if verbose:
        print("Mean diameter is %f" % d)

    if d <= diam_threshold:
        cluster = True
        if verbose:
            print("Turning on subpixel clustering for label continuity.")

    cell_px = tuple(inds)
    newinds = p[(Ellipsis,) + cell_px].T
    mask = np.zeros(p.shape[1:], np.uint32)

    if verbose:
        print("cluster: {}".format(cluster))

    if cluster:
        if verbose:
            startTime = time.time()
            print("Doing DBSCAN clustering with eps={}, min_samples={}".format(eps, min_samples))

        labels, _ = _dbscan(newinds, eps=eps, min_samples=min_samples)

        if verbose:
            print("DBSCAN execution time: " + str(time.time() - startTime))
            print("{} unique labels found".format(len(np.unique(labels)) - 1))

        # snap outliers within eps of a clustered point to that cluster
        tree = cKDTree(newinds)
        o_inds = np.where(labels == -1)[0]
        if len(o_inds):
            outliers = newinds[o_inds]
            # cKDTree pads with out-of-range indices when k exceeds the
            # number of points (degenerate tiny foregrounds); clip k
            k_nn = min(5, len(newinds))
            nearest_dists, nearest_indices = tree.query(outliers, k=k_nn)
            # k=1 squeezes away the neighbour axis; restore it
            nearest_dists = np.atleast_1d(nearest_dists)
            nearest_indices = np.atleast_1d(nearest_indices)
            if nearest_dists.ndim == 1:
                nearest_dists = nearest_dists[:, None]
                nearest_indices = nearest_indices[:, None]

            nearest_labels = labels[nearest_indices]

            nearest_idx = [np.where(n != -1)[0][0] if np.any(n != -1) else 0
                           for n in nearest_labels]
            dist_thresh = eps
            l = [nl[i] if nd[i] < dist_thresh else -1
                 for i, nl, nd in zip(nearest_idx, nearest_labels, nearest_dists)]
            labels[o_inds] = l

        mask[cell_px] = labels + 1

    else:
        newinds = np.rint(newinds.T).astype(int)
        new_px = tuple(newinds)
        skelmask = np.zeros_like(dist, dtype=bool)
        skelmask[new_px] = 1

        # 5-px frame from the image borders; the boundary field (if the model
        # has one, i.e. nclasses == ndim + 2) suppresses skeleton points there
        border_mask = np.zeros(skelmask.shape, dtype=bool)
        border_px = border_mask.copy()
        border_mask = binary_dilation(border_mask, border_value=1, iterations=5)

        border_px[border_mask] = skelmask[border_mask]
        if nclasses == mask.ndim + 2 and bd is not None:
            border_px[bd > -1] = 0

        skelmask[border_mask] = border_px[border_mask]

        cnct = skelmask.ndim
        labels = measure.label(skelmask, connectivity=cnct)
        mask[cell_px] = labels[new_px]

    if verbose:
        print("Done finding masks.")
    return mask, labels


def follow_flows(dP, dist, inds, niter=None, interp=True, use_gpu=True,
                 device=None, omni=True, suppress=False, calc_trace=False,
                 verbose=False):
    """Run Euler dynamics on foreground pixels and return final positions."""
    if verbose:
        print(f"niter: {niter}, interp: {interp}, suppress: {suppress}, calc_trace: {calc_trace}")

    if niter is None:
        niter = 200

    niter = np.uint32(niter)
    cell_px = (Ellipsis,) + tuple(inds)

    flow_pred = torch.tensor(dP, device=device).unsqueeze(0)
    shape = flow_pred.shape
    B = shape[0]
    dim = shape[1]
    dims = shape[-dim:]

    coords = [torch.arange(0, l, device=device) for l in dims]
    mesh = torch.meshgrid(coords, indexing="ij")
    init_shape = [B, 1] + ([1] * len(dims))
    initial_points = torch.stack(mesh, dim=0)
    initial_points = initial_points.repeat(init_shape).float()

    final_points = initial_points.clone()

    if inds.ndim < 2 or inds.shape[0] < dim:
        print("WARNING: no mask pixels found")
        tr = None
    else:
        final_p, tr = steps_batch(initial_points[cell_px],
                                  flow_pred,
                                  niter,
                                  omni=omni,
                                  suppress=suppress,
                                  interp=interp,
                                  calc_trace=calc_trace,
                                  verbose=verbose)

        # steps_batch returns a trailing singleton dim; reshape to the exact
        # indexed shape (B, dim, npix) — squeeze() breaks when npix == 1
        final_points[cell_px] = final_p.reshape(final_points[cell_px].shape)

    p = final_points.squeeze().cpu().numpy()
    if verbose:
        print("done follow_flows")
    return p, inds, tr


def flow_error(maski, dP_net, use_gpu=True, device=None, omni=True):
    """Per-mask error between flows of the predicted masks and network flows."""
    if dP_net.shape[1:] != maski.shape:
        print("ERROR: net flow is not same size as predicted masks")
        return

    fastremap.renumber(maski, in_place=True)

    if device is None:
        device = torch.device("cuda") if (use_gpu and torch.cuda.is_available()) \
            else torch.device("cpu")

    res = masks_to_flows_batch(np.array([maski]), device=device)
    dP_masks = res.mu.cpu().numpy()

    flow_errors = np.zeros(maski.max())
    for i in range(dP_masks.shape[0]):
        flow_errors += ndi_mean((dP_masks[i] - dP_net[i] / 5.) ** 2, maski,
                                index=np.arange(1, maski.max() + 1))

    return flow_errors, dP_masks


def remove_bad_flow_masks(masks, flows, threshold=0.4, use_gpu=True,
                          device=None, omni=True):
    """Remove masks whose flows are inconsistent with the network flows."""
    merrors, _ = flow_error(masks, flows, use_gpu, device, omni)
    badi = 1 + (merrors > threshold).nonzero()[0]
    masks[np.isin(masks, badi)] = 0
    return masks


def compute_masks(dP, dist, bd=None, p=None, iscell=None, niter=None,
                  mask_threshold=0.0, flow_threshold=0.4, interp=True,
                  cluster=False, min_size=None, max_size=None, hole_size=None,
                  omni=True, calc_trace=False, verbose=False, use_gpu=True,
                  device=None, nclasses=2, dim=2, eps=None, suppress=None,
                  diam_threshold=12.):
    """Compute masks from flow (dP) and scalar (dist) fields — Omnipose path.

    Steps: hysteresis-threshold dist to get the foreground mask; rescale flows
    by divergence; suppressed Euler integration; cluster converged positions
    into masks (skeleton connected components, or DBSCAN for small objects);
    discard masks with high flow error; fill holes / remove small objects.

    Returns SimpleNamespace(masks, p, tr, bounds, iscell).
    """
    if not omni:
        raise NotImplementedError("omnishim.compute_masks implements omni=True only")
    if dim != 2:
        raise NotImplementedError("omnishim.compute_masks is 2D only")

    if hole_size is None:
        hole_size = 3 ** (dim // 2)

    if verbose:
        startTime0 = time.time()
        print(f"mask_threshold is {mask_threshold}")

    if iscell is None:
        if use_gpu and torch.cuda.is_available():
            _dev = device if device is not None else torch.device("cuda")
            dist_t = torch.as_tensor(np.asarray(dist), dtype=torch.float32).to(_dev)
            iscell = hysteresis_threshold(
                dist_t[None, None], mask_threshold - 1, mask_threshold
            ).squeeze()
        else:
            from skimage.filters import apply_hysteresis_threshold
            iscell = apply_hysteresis_threshold(np.asarray(dist),
                                                mask_threshold - 1, mask_threshold)

    iscell_is_tensor = isinstance(iscell, torch.Tensor)
    has_cells = iscell.any() if iscell_is_tensor else np.any(iscell)
    if not has_cells:
        if verbose:
            print("No cell pixels found.")
        empty = iscell.cpu().numpy() if iscell_is_tensor else iscell
        return SimpleNamespace(masks=np.zeros_like(empty, np.int32),
                               p=np.zeros([2, 1, 1]), tr=[],
                               bounds=np.zeros_like(empty, bool), iscell=empty)

    if device is None:
        device = torch.device("cuda") if (use_gpu and torch.cuda.is_available()) \
            else torch.device("cpu")
    use_gpu = use_gpu and device.type != "cpu"

    if suppress is None:
        suppress = omni

    iscell_np = iscell.cpu().numpy() if iscell_is_tensor else np.asarray(iscell)
    coords = np.array(np.nonzero(iscell_np)).astype(np.int32)

    # divergence-suppressed flows (default) or plain /5 scaling
    if suppress:
        dP_ = div_rescale(dP, iscell_np)
    else:
        dP_ = dP.copy() / 5.

    dt_pad = dist
    bd_pad = bd if bd is not None else np.zeros_like(dt_pad)

    if niter is None:
        niter = int(diameters(iscell_np, dist))

    if p is None:
        if use_gpu and suppress and not calc_trace:
            # GPU-native sparse path
            dP_t = torch.as_tensor(dP_, dtype=torch.float32).to(device)
            mask_t = torch.as_tensor(iscell_np, dtype=torch.float32).to(device)
            p_torch, _ = _follow_flows_sparse(dP_t, mask_t, niter=niter,
                                              device=device, suppress=True,
                                              interp=interp)
            p = p_torch.cpu().numpy()
            tr = []
        else:
            p, coords, tr = follow_flows(dP_, dt_pad, coords, niter=niter,
                                         interp=interp, use_gpu=use_gpu,
                                         device=device, omni=omni,
                                         suppress=suppress,
                                         calc_trace=calc_trace, verbose=verbose)
    else:
        tr = []
        p[:, ~iscell_np] = np.stack(np.nonzero(~iscell_np))

    labels, _ = get_masks(p, bd_pad, dt_pad, iscell_np, coords, nclasses,
                          cluster=cluster, diam_threshold=diam_threshold,
                          verbose=verbose, eps=eps)

    # flow-error QC on the raw (unscaled) network flows
    if labels.max() > 0 and flow_threshold is not None and flow_threshold > 0:
        labels = remove_bad_flow_masks(labels, dP, threshold=flow_threshold,
                                       use_gpu=use_gpu, device=device, omni=omni)
        _, labels = np.unique(labels, return_inverse=True)
        labels = np.reshape(labels, dP.shape[1:]).astype(np.int32)

    masks = fill_holes_and_remove_small_masks(labels, min_size=min_size,
                                              max_size=max_size,
                                              hole_size=hole_size,
                                              dim=dim) * iscell_np

    bounds = find_boundaries(masks, mode="inner", connectivity=dim)
    fastremap.renumber(masks, in_place=True)

    if verbose:
        print("compute_masks() execution time: {:.3g} sec".format(time.time() - startTime0))

    return SimpleNamespace(masks=masks.astype(np.int32), p=p, tr=tr,
                           bounds=bounds, iscell=iscell_np)
