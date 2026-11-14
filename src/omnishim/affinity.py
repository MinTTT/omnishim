"""
omnishim.affinity — hyperpixel affinity graph and boundary extraction.

Adapted from Omnipose (https://github.com/kevinjohncutler/omnipose),
BSD 3-Clause License, Copyright (c) 2022 Kevin J. Cutler and contributors.
Source: refactored main branch (src/omnipose/core/affinity.py), GPU full-grid
path only (no links / self-contact, no CPU sparse path).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .fields import _make_seam_mask, _pad_and_stack_neighbors


def compute_affinity_gpu(clabels: torch.Tensor, steps: np.ndarray,
                         seam_ends: Sequence[int] = (),
                         seam_starts: Sequence[int] = ()) -> torch.Tensor:
    """Full-grid affinity mask computed on-device.

    affinity[k, p] is True when pixel p and its neighbour p+steps[k] share the
    same (nonzero) label. Boundary handling matches the CPU get_neighbors
    clamp: at grid edges (and stitching seams) the neighbour coordinate clamps
    to the pixel itself, so foreground pixels report affinity True there
    (Neumann boundary condition).

    Args:
        clabels:     (*spatial) int tensor on the target device (0 = background).
        steps:       (nsteps, dim) NumPy array of neighbour offsets.
        seam_ends:   rows (spatial dim 0) that are the last row of a tile.
        seam_starts: rows that are the first row of the next tile.

    Returns:
        affinity: (nsteps, *spatial) bool tensor; the centre step is always
        False (no self-connection).
    """
    nsteps = len(steps)
    idx_center = nsteps // 2          # the (0, ..., 0) step
    foreground = clabels > 0
    device = clabels.device

    steps_list = [list(s) for s in steps]
    rolled_cl = _pad_and_stack_neighbors(
        clabels.float(), steps_list,
    ).long()                                          # (nsteps, *spatial)

    if seam_ends or seam_starts:
        seam_mask = _make_seam_mask(nsteps, clabels.shape, steps_list,
                                    seam_ends, seam_starts, device)
        rolled_cl = torch.where(seam_mask, clabels.long().unsqueeze(0), rolled_cl)

    affinity = (rolled_cl == clabels.unsqueeze(0)) & foreground.unsqueeze(0)
    affinity[idx_center] = False                      # no self-connection
    return affinity


def affinity_to_boundary_gpu(affinity: torch.Tensor,
                             foreground: torch.Tensor) -> torch.Tensor:
    """Boundary pixels: at least one active connection but not fully internal."""
    nsteps = affinity.shape[0]
    csum = affinity.sum(0)
    return (csum < (nsteps - 1)) & (csum > 0) & foreground


def affinity_to_boundary(masks, affinity_graph, coords=None, dim=None):
    """Convert an affinity graph to a boundary map (numpy version).

    Internal pixels are connected to all 3**dim - 1 neighbours; boundary pixels
    have at least 1 but fewer connections. Accepts either a full-grid
    (nsteps, *spatial) graph or a sparse (nsteps, npix) graph plus foreground
    coords.
    """
    if dim is None:
        dim = masks.ndim
    csum = np.sum(affinity_graph, axis=0)
    boundary = np.logical_and(csum < (3 ** dim - 1), csum > 0)

    if boundary.shape == masks.shape:
        return boundary
    bd_matrix = np.zeros(masks.shape, int)
    bd_matrix[tuple(coords)] = boundary
    return bd_matrix
