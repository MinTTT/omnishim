"""
omnishim.fields — Eikonal field solver and flow-field helpers.

Adapted from Omnipose (https://github.com/kevinjohncutler/omnipose),
BSD 3-Clause License, Copyright (c) 2022 Kevin J. Cutler and contributors.
Primary source: refactored main branch (src/omnipose/core/fields.py),
cross-checked against canonical v1.0.6 core.py (_extend_centers_torch).
Only the full-grid torch solver (omni=True) is kept; the sparse CPU path,
non-omni heat diffusion, and MPS/ND special cases beyond 2D/3D are trimmed.
"""

from __future__ import annotations

import os
from typing import List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .utils import divergence, normalize99, normalize_field

_USE_COMPILE = os.environ.get("OMNISHIM_COMPILE", "0") == "1"


def _maybe_compile(fn):
    """Apply torch.compile only when requested and CUDA is available."""
    if not _USE_COMPILE:
        return fn
    try:
        if torch.cuda.is_available():
            return torch.compile(fn)
    except Exception:
        pass
    return fn


def _pad_and_stack_neighbors(x: torch.Tensor,
                             steps: Sequence[Sequence[int]]) -> torch.Tensor:
    """Vectorized neighbour extraction via F.pad (replicate) + slice stack.

    Args:
        x:     (*spatial) or (C, *spatial) tensor. Spatial dims are the LAST
               len(steps[0]) dims.
        steps: iterable of int sequences, length = n_spatial_dims.

    Returns:
        (nsteps, *x.shape) tensor — x shifted by each step, with clamped
        (Neumann no-flux) boundary conditions.
    """
    ndim_spatial = len(steps[0])
    x_shape = x.shape
    spatial = x_shape[-ndim_spatial:]
    non_sp = x.ndim - ndim_spatial

    pad_widths = (1, 1) * ndim_spatial
    x_pad = F.pad(x.unsqueeze(0), pad_widths, mode="replicate").squeeze(0)

    slices_list = []
    for step in steps:
        idx = ([slice(None)] * non_sp
               + [slice(1 + s, sh + 1 + s) for s, sh in zip(step, spatial)])
        slices_list.append(x_pad[tuple(idx)])

    return torch.stack(slices_list)  # (nsteps, *x_shape)


def _make_seam_mask(nsteps: int,
                    spatial,
                    steps_list: List[Sequence[int]],
                    seam_ends: Sequence[int],
                    seam_starts: Sequence[int],
                    device) -> torch.Tensor:
    """(nsteps, *spatial) bool mask: True where a step crosses a tile seam."""
    mask = torch.zeros((nsteps,) + tuple(spatial), dtype=torch.bool, device=device)
    for k, step in enumerate(steps_list):
        s0 = step[0]
        if s0 > 0:          # downward step: last row of each tile crosses seam
            for se in seam_ends:
                mask[k, se] = True
        elif s0 < 0:        # upward step: first row of next tile crosses seam
            for ss in seam_starts:
                mask[k, ss] = True
    return mask


def update_torch(a, f, fsq):
    """Update function for solving the Eikonal equation.

    For sorted neighbour minima a (stacked along dim 0) with grid spacing f,
    returns the upwind Eikonal update. Evaluated piecewise via cumsum-free
    masking: the nonnegativity of the radicand sets the admissible upper limit.
    """
    d = a.shape[0]  # number of elements being compared, not dimension
    if d == 2:
        # for exactly 2 inputs min/max is ~70x faster than sort
        a0 = torch.minimum(a[0], a[1])
        a1 = torch.maximum(a[0], a[1])
        sum_a = a0 + a1
        sum_a2 = a0 * a0 + a1 * a1
        return 0.5 * (sum_a + torch.sqrt(torch.clamp(sum_a * sum_a - 2 * (sum_a2 - fsq), min=0)))
    a, _ = torch.sort(a, dim=0)
    am = a * ((a - a[-1]) < f)
    sum_a = am.sum(dim=0)
    sum_a2 = (am ** 2).sum(dim=0)
    return (1 / d) * (sum_a + torch.sqrt(torch.clamp((sum_a ** 2) - d * (sum_a2 - fsq), min=0)))


@_maybe_compile
def eikonal_update_torch(Tneigh: torch.Tensor,
                         r: torch.Tensor,
                         d: torch.Tensor,
                         index_list: List[torch.Tensor],
                         factors: torch.Tensor):
    """Vectorized Eikonal update over all connectivity classes.

    For each class (cardinal, ordinal, ...), opposite neighbour pairs are
    reduced to their minima and passed through update_torch; the per-class
    updates are combined by a geometric mean (Omnipose improved fast
    iterative method).
    """
    geometric = 1
    phi_total = torch.ones_like(Tneigh[0, :]) if geometric else torch.zeros_like(Tneigh[0, :])

    n = len(factors) - 1

    for inds, f, fsq in zip(index_list[1:], factors[1:], factors[1:] ** 2):
        npair = len(inds) // 2
        left = inds[:npair]
        right = torch.flip(inds, dims=[0])[:npair]
        mins = torch.minimum(Tneigh[left], Tneigh[right])

        update = update_torch(mins, f, fsq)

        if geometric:
            phi_total *= update
        else:
            phi_total += update

    phi_total = torch.pow(phi_total, 1 / n) if geometric else phi_total / n
    return phi_total


@_maybe_compile
def _eikonal_step(T: torch.Tensor,
                  affinity: torch.Tensor,
                  seam_mask,
                  fg_float: torch.Tensor,
                  d: torch.Tensor,
                  inds: List[torch.Tensor],
                  fact: torch.Tensor,
                  steps_list) -> torch.Tensor:
    """One Eikonal grid step (seam/smoothing handled by caller conventions)."""
    Tneigh = _pad_and_stack_neighbors(T, steps_list)
    if seam_mask is not None:
        Tneigh = torch.where(seam_mask, T.unsqueeze(0), Tneigh)
    Tneigh.mul_(affinity)
    T_new = eikonal_update_torch(Tneigh, None, d, inds, fact)
    T_new.mul_(fg_float)
    return T_new


def _iterate_grid(T: torch.Tensor,
                  affinity: torch.Tensor,
                  steps_list: List[Sequence[int]],
                  idx_center: int,
                  d: torch.Tensor,
                  inds: List[torch.Tensor],
                  fact: torch.Tensor,
                  n_iter: int,
                  omni: bool,
                  alpha: float = 1.0,
                  seam_ends: Sequence[int] = (),
                  seam_starts: Sequence[int] = (),
                  verbose: bool = False) -> torch.Tensor:
    """Full-grid Eikonal fixed-point iteration.

    t = 0: one Eikonal step followed by a neighbour-mean smoothing (matches the
    one-time initial smoothing of the original sparse _iterate).
    t = 1..n_iter-1: fixed-point loop, early exit when MSE < 1e-3 (checked every
    10 iterations to amortise the GPU sync).
    """
    if not omni:
        raise NotImplementedError("_iterate_grid only supports omni=True")

    fg_float = affinity.any(0).float()   # (*spatial) float

    seam_mask = None
    if seam_ends or seam_starts:
        seam_mask = _make_seam_mask(len(steps_list), T.shape, steps_list,
                                    seam_ends, seam_starts, T.device)

    # t = 0: Eikonal step then smooth with neighbour mean
    Tneigh = _pad_and_stack_neighbors(T, steps_list)
    if seam_mask is not None:
        Tneigh = torch.where(seam_mask, T.unsqueeze(0), Tneigh)
    Tneigh.mul_(affinity)
    T_new = eikonal_update_torch(Tneigh, None, d, inds, fact)

    Tneigh2 = _pad_and_stack_neighbors(T_new, steps_list)
    if seam_mask is not None:
        Tneigh2 = torch.where(seam_mask, T_new.unsqueeze(0), Tneigh2)
    Tneigh2.mul_(affinity)
    T = Tneigh2.mean(dim=0).mul_(fg_float)

    # t = 1..n_iter-1: fixed-point loop with early convergence check
    eps = 1e-3
    CHECK_EVERY = 10
    T0 = T.clone()
    t = 0
    for t in range(1, n_iter):
        T = _eikonal_step(T, affinity, seam_mask, fg_float, d, inds, fact, steps_list)

        if (t % CHECK_EVERY) == (CHECK_EVERY - 1):
            err = (T - T0).square().mean()
            if err.item() < eps:
                break
            T0.copy_(T)

    if verbose:
        final_err = (T - T0).square().mean().item() if t >= CHECK_EVERY else 0.0
        print(f"_iterate_grid: {t + 1} iters, final MSE={final_err:.2e}")
    return T


def _gradient_grid(T: torch.Tensor,
                   affinity: torch.Tensor,
                   steps: torch.Tensor,
                   fact: torch.Tensor,
                   inds: List[torch.Tensor],
                   seam_ends: Sequence[int] = (),
                   seam_starts: Sequence[int] = (),
                   steps_list=None) -> torch.Tensor:
    """Full-grid gradient of T with coherence-weighted neighbour smoothing.

    Central differences per connectivity class, averaged, then re-weighted by
    alignment with the local flow direction (suppresses gradient noise on the
    medial axis). Returns mu with shape (ndim, *spatial).
    """
    spatial = T.shape
    ndim = len(spatial)
    if steps_list is None:
        steps_list = steps.tolist()
    n_axes = len(fact) - 1

    seam_mask = None
    if seam_ends or seam_starts:
        seam_mask = _make_seam_mask(len(steps_list), spatial, steps_list,
                                    seam_ends, seam_starts, T.device)

    rolled_T = _pad_and_stack_neighbors(T, steps_list)
    if seam_mask is not None:
        rolled_T = torch.where(seam_mask, T.unsqueeze(0), rolled_T)
    rolled_T = rolled_T * affinity                   # (nsteps, *spatial)

    finite_differences = torch.zeros(
        (n_axes, ndim) + tuple(spatial), device=T.device, dtype=T.dtype
    )

    for ax, (ind, f) in enumerate(zip(inds[1:], fact[1:])):
        vals = rolled_T[ind]                         # (len(ind), *spatial)
        mid = len(ind) // 2
        r = torch.arange(mid, device=T.device)
        vecs = steps[ind].float()                    # (len(ind), ndim)
        uvecs = (vecs[-(r + 1)] - vecs[r]).T         # (ndim, mid)

        diff = vals[-(r + 1)] - vals[r]              # (mid, *spatial)
        flat_diff = diff.flatten(1)                  # (mid, prod_spatial)
        result = torch.matmul(uvecs, flat_diff) / (2.0 * f) ** 2
        finite_differences[ax] = result.view(ndim, *spatial)

    mu = finite_differences.mean(dim=0)              # (ndim, *spatial)

    # coherence weighting: favour neighbour flows aligned with the local flow
    rolled_mu = _pad_and_stack_neighbors(mu, steps_list)
    if seam_mask is not None:
        rolled_mu = torch.where(seam_mask.unsqueeze(1), mu.unsqueeze(0), rolled_mu)

    weight = (rolled_mu * mu.unsqueeze(0)).sum(dim=1).abs()  # (nsteps, *spatial)
    weight = weight * affinity
    wsum = weight.sum(dim=0)                         # (*spatial)

    numerator = (rolled_mu * weight.unsqueeze(1)).sum(dim=0)  # (ndim, *spatial)
    return torch.where(
        wsum.unsqueeze(0) != 0,
        numerator / wsum.unsqueeze(0),
        torch.zeros_like(mu),
    )


# ---------------------------------------------------------------------------
# Euler integration suppression factor + divergence rescaling
# ---------------------------------------------------------------------------
def step_factor(t):
    """Euler integration suppression factor (Omnipose suppressed stepping)."""
    return (1 + t)


def div_rescale(dP, mask, p=1):
    """Normalize flow magnitude to the rescaled 0-1 divergence.

    Flow vectors are normalized to unit magnitude, then scaled by the
    normalized divergence (raised to power p): steps shrink where the field
    converges (sinks along the medial axis), which prevents overshoot during
    Euler integration of Eikonal flows.
    """
    dP = dP.copy()
    dP *= mask
    dP = normalize_field(dP)
    if p > 0:
        div = normalize99(divergence(dP)) ** p
        dP *= div
    return dP
