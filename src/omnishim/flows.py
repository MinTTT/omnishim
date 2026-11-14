"""
omnishim.flows — Eikonal flow-field generation from label masks (training targets).

Adapted from Omnipose (https://github.com/kevinjohncutler/omnipose),
BSD 3-Clause License, Copyright (c) 2022 Kevin J. Cutler and contributors.
Source: refactored main branch (src/omnipose/core/flows.py). Only the 2D,
no-links, full-grid GPU path (and a per-image CPU fallback) is kept.

Convention: the returned flow field mu has unit magnitude inside cells
(identical convention to cellpose.dynamics.masks_to_flows_gpu). The factor-5
scaling lives in the training loss on both sides, which is what makes the
cellpose-layout _flows.tif interchange possible.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch

from .affinity import affinity_to_boundary_gpu, compute_affinity_gpu
from .fields import _gradient_grid, _iterate_grid
from .utils import edt, kernel_setup


def get_niter(dists):
    """Number of iterations: empirical lower bound for Eikonal convergence."""
    return int(np.ceil(np.max(dists) * 1.16) + 1)


def concatenate_labels(masks: np.ndarray, nsample: int):
    """Concatenate a list of same-shape label images along axis 0.

    Labels are shifted so every tile keeps unique ids. Returns a namespace with
    flat (flattened concatenated array), shape (final grid shape), and dL
    (tile height, i.e. the seam period).
    """
    masks = masks.astype(np.int64)
    if len(masks) != nsample:
        raise ValueError(f"masks length ({len(masks)}) must match nsample ({nsample})")
    dtype = masks[0].dtype
    shape = masks[0].shape
    dL = shape[0]

    final_shape = (shape[0] * nsample,) + shape[1:]
    stride = int(np.prod(shape))
    length = int(np.prod(final_shape))

    final_flat = np.empty(length, dtype=dtype)

    label_shift = 0  # shift labels of each tile outside the range of the last
    for i, mask in enumerate(masks):
        mask_temp = np.ravel(mask)
        sel = np.nonzero(mask_temp)
        mask_temp[sel] = mask_temp[sel] + label_shift
        final_flat[(i * stride):(i + 1) * stride] = mask_temp
        label_shift += mask_temp.max() + 1

    return SimpleNamespace(flat=final_flat, shape=final_shape, dL=dL)


def _extend_centers_torch_grid(clabels_gpu: torch.Tensor,
                               affinity: torch.Tensor,
                               n_iter: int = 50,
                               return_flows: bool = True,
                               verbose: bool = False,
                               seam_ends: Sequence[int] = (),
                               seam_starts: Sequence[int] = ()):
    """Full-grid Eikonal solve entirely on device.

    Args:
        clabels_gpu: (*spatial) int tensor (0 = background).
        affinity:    (nsteps, *spatial) bool tensor from compute_affinity_gpu.
        n_iter:      iteration budget (early exit on convergence inside).
        return_flows: if True, also compute and return the flow field.
        seam_ends / seam_starts: tile seam rows (concatenation axis).

    Returns:
        (T, mu) if return_flows else (T,) — T: (*spatial) distance field,
        mu: (ndim, *spatial) unit flow field.
    """
    device = clabels_gpu.device
    ndim = clabels_gpu.ndim

    steps_np, inds, idx_center, fact, sign = kernel_setup(ndim)
    steps_list = [tuple(int(s) for s in row) for row in steps_np]
    steps_t = torch.tensor(steps_np, device=device)
    fact_t = torch.tensor(fact, device=device, dtype=torch.float32)
    inds_t = tuple(torch.tensor(i, device=device) for i in inds)
    d_scalar = torch.tensor(ndim)

    # initial field: 1 inside masks, 0 outside
    T = (clabels_gpu > 0).float()

    T = _iterate_grid(T, affinity, steps_list, idx_center,
                      d_scalar, inds_t, fact_t,
                      n_iter, True,
                      seam_ends=seam_ends, seam_starts=seam_starts,
                      verbose=verbose)

    if return_flows:
        mu = _gradient_grid(T, affinity, steps_t, fact_t, inds_t,
                            seam_ends=seam_ends, seam_starts=seam_starts,
                            steps_list=steps_list)
        return T, mu
    return (T,)


def masks_to_flows(masks, dists=None, device=None, dim=2, n_iter=None,
                   verbose=False):
    """Convert a 2D label matrix to the Omnipose distance and flow fields.

    Args:
        masks:  2D int array, 0 = background, 1..N = mask labels.
        dists:  optional precomputed distance field (used only to estimate the
                iteration count). Computed via edt(masks) when None.
        device: torch device (CPU works; GPU is faster).
        dim:    dimensionality (only dim == masks.ndim == 2 supported here).
        n_iter: override iteration budget.

    Returns:
        SimpleNamespace(masks, dists, boundaries, T, mu) where T is the solved
        Eikonal distance field (torch tensor on device), mu the (2, Ly, Lx)
        unit flow field (torch tensor on device), boundaries a numpy bool map,
        dists the edt distance field used for niter estimation.
    """
    if masks.ndim != 2 or dim != 2:
        raise NotImplementedError("omnishim.masks_to_flows supports 2D masks only")

    import fastremap

    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    masks = fastremap.renumber(np.asarray(masks), preserve_zero=True, in_place=False)[0]
    masks = np.ascontiguousarray(masks.astype(np.int32))

    if dists is None:
        dists = edt(masks)

    if n_iter is None:
        n_iter = int(get_niter(dists)) if np.any(dists) else 0

    if not np.any(masks):
        return SimpleNamespace(masks=masks, dists=dists,
                               boundaries=np.zeros_like(masks, bool),
                               T=torch.zeros(masks.shape),
                               mu=torch.zeros((2,) + masks.shape))

    steps_np, _, _, _, _ = kernel_setup(2)
    clabels_gpu = torch.tensor(masks, device=device)
    affinity_gpu = compute_affinity_gpu(clabels_gpu, steps_np)
    boundaries_gpu = affinity_to_boundary_gpu(affinity_gpu, clabels_gpu > 0)

    T, mu = _extend_centers_torch_grid(clabels_gpu, affinity_gpu,
                                       n_iter=int(n_iter),
                                       return_flows=True,
                                       verbose=verbose)
    return SimpleNamespace(masks=masks, dists=dists,
                           boundaries=boundaries_gpu.cpu().numpy(),
                           T=T, mu=mu)


def masks_to_flows_batch(batch, device=torch.device("cpu"), n_iter=None,
                         verbose=False):
    """Batched flow generation: tiles stacked along axis 0, solved jointly on GPU.

    Args:
        batch:  list/array of nsample 2D label images of identical shape.
        device: torch device.
        n_iter: override iteration budget (default 50 with early convergence,
                matching omnipose behaviour for masks_to_flows_batch).

    Returns:
        SimpleNamespace(labels, boundaries, T, mu, slices) — labels/boundaries/T
        as (nsample*Ly, Lx) tensors (boundaries numpy), mu as (2, nsample*Ly, Lx),
        slices to cut each tile back out.
    """
    nsample = len(batch)
    if nsample == 0:
        raise ValueError("empty batch")

    batch = np.asarray(batch)
    out = concatenate_labels(batch, nsample)
    clabels = out.flat.reshape(out.shape)
    dL = out.dL

    slices = [tuple([slice(i * dL, (i + 1) * dL)] + [slice(None, None)])
              for i in range(nsample)]

    if device.type != "cpu":
        # GPU fast path: full-grid solve with seam clamping between tiles
        steps_np, _, _, _, _ = kernel_setup(2)
        clabels_gpu = torch.tensor(clabels.astype(np.int32), device=device)
        seam_ends = [i * dL - 1 for i in range(1, nsample)]
        seam_starts = [i * dL for i in range(1, nsample)]
        affinity_gpu = compute_affinity_gpu(clabels_gpu, steps_np,
                                            seam_ends=seam_ends,
                                            seam_starts=seam_starts)
        boundaries_gpu = affinity_to_boundary_gpu(affinity_gpu, clabels_gpu > 0)

        n_iter_eff = 50 if n_iter is None else int(n_iter)
        T, mu = _extend_centers_torch_grid(clabels_gpu, affinity_gpu,
                                           n_iter=n_iter_eff,
                                           return_flows=True,
                                           verbose=verbose,
                                           seam_ends=seam_ends,
                                           seam_starts=seam_starts)
        return SimpleNamespace(labels=clabels_gpu, boundaries=boundaries_gpu.cpu().numpy(),
                               T=T, mu=mu, slices=slices)

    # CPU fallback: per-image solve (slower but needs no GPU affinity memory)
    # NB: labels come from the joint concatenate_labels table (per-image
    # renumbering would collide across tiles).
    T_list, mu_list, bd_list = [], [], []
    for i in range(nsample):
        res = masks_to_flows(batch[i], device=device, n_iter=n_iter,
                             verbose=verbose)
        T_list.append(res.T)
        mu_list.append(res.mu)
        bd_list.append(res.boundaries)
    T = torch.stack(T_list).reshape(out.shape)
    mu = torch.stack(mu_list, dim=1)  # (2, nsample*Ly, Lx)
    boundaries = np.concatenate(bd_list, axis=0)
    labels = torch.tensor(clabels.astype(np.int64), device=device)
    return SimpleNamespace(labels=labels, boundaries=boundaries, T=T, mu=mu,
                           slices=slices)
