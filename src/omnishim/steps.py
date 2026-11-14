"""
omnishim.steps — Euler integration of the flow field (follow-the-flow dynamics).

Adapted from Omnipose (https://github.com/kevinjohncutler/omnipose),
BSD 3-Clause License, Copyright (c) 2022 Kevin J. Cutler and contributors.
Source: refactored main branch (src/omnipose/core/steps.py), kept verbatim for
the 2D/3D grid_sample paths used by mask reconstruction.
"""

from __future__ import annotations

import numpy as np
import torch

from .fields import step_factor


def steps_batch(p, dP, niter, omni=True, suppress=True, interp=True,
                calc_trace=False, verbose=False):
    """Euler integration of pixel locations p subject to flow dP, niter steps.

    Args:
        p:   (B, D, I) initial positions (pixel coordinates).
        dP:  (B, D, *spatial) flow field, already scaled (e.g. divided by 5).
        omni / suppress: suppress=True enables the Omnipose damped-momentum step
             (averages with the previous step and divides by step_factor(t));
             suppress forces nearest-neighbour sampling.

    Returns:
        (p_final, trace) — p_final: (B, D, I) final positions in pixel coords;
        trace is None unless calc_trace.
    """
    align_corners = True

    interp = interp and not suppress
    mode = "bilinear" if interp else "nearest"

    d = dP.shape[1]
    shape = dP.shape[2:]
    inds = list(range(d))[::-1]

    shape = np.array(shape)[inds] - 1.
    B, D, I = p.shape
    pt = p[:, inds].permute(0, 2, 1).view([B] + [1] * (D - 1) + [I, D]).float()

    flow = dP[:, inds]

    for k in range(d):
        if shape[k] == 0:
            # degenerate dimension (size 1): no movement possible
            pt[..., k] = 0.0
            flow[:, k] = 0.0
        else:
            pt[..., k] = 2 * pt[..., k] / shape[k] - 1
            flow[:, k] = 2 * flow[:, k] / shape[k]

    if calc_trace:
        dims = [-1, niter] + [-1] * (pt.ndim - 1)
        trace = torch.clone(pt).detach().unsqueeze(1).expand(*dims)

    if omni and suppress:
        dPt0 = torch.nn.functional.grid_sample(flow, pt, mode=mode,
                                               align_corners=align_corners)

    for t in range(niter):
        if calc_trace and t > 0:
            trace[:, t].copy_(pt)

        dPt = torch.nn.functional.grid_sample(flow, pt, mode=mode,
                                              align_corners=align_corners)

        if omni and suppress:
            dPt = (dPt + dPt0) / 2.
            dPt0.copy_(dPt)
            dPt /= step_factor(t)

        for k in range(d):
            pt[..., k] = torch.clamp(pt[..., k] + dPt[:, k], -1., 1.)

    pt = (pt + 1) * 0.5
    for k in range(d):
        pt[..., k] *= shape[k]

    if calc_trace:
        trace = (trace + 1) * 0.5
        for k in range(d):
            trace[..., k] *= shape[k]
        tr = trace[..., inds].transpose(-1, 1).contiguous()
    else:
        tr = None
    p = pt[..., inds].transpose(-1, 1).contiguous()

    return p, tr


def _follow_flows_sparse(flow, mask, niter, device, suppress=False, interp=True):
    """Foreground-only Euler integration. Torch in, torch out.

    Args:
        flow: (D, *spatial) torch tensor, already scaled (e.g. /5 or
              div_rescale output).
        mask: (*spatial) binary foreground tensor.
        niter: number of Euler steps.
        suppress: damped-momentum integration (matches steps_batch).
        interp: bilinear sampling; suppress=True forces nearest.

    Returns:
        p: (D, *spatial) final pixel positions; inds: foreground indices.
    """
    dim = flow.shape[0]
    spatial = flow.shape[1:]

    if mask is None:
        mask = flow.abs().sum(dim=0) > 0

    inds = torch.nonzero(mask, as_tuple=True)
    if len(inds[0]) == 0:
        return torch.zeros((dim,) + tuple(spatial), dtype=torch.float32,
                           device=device), inds

    # pre-normalize flow to normalized-coordinate units (2/(size-1) per dim)
    shape = [s - 1.0 for s in spatial]
    scale = torch.tensor([2.0 / s for s in shape], dtype=torch.float32, device=device)
    flow_norm = flow.unsqueeze(0) * scale.view(1, dim, *([1] * len(spatial)))

    # initial positions in normalized space
    pt = torch.stack([2.0 * inds[d].float() / shape[d] - 1.0 for d in range(dim)])

    mode = "bilinear" if (interp and not suppress) else "nearest"

    if dim == 2:
        def _grid(q): return torch.stack([q[1], q[0]], dim=-1).view(1, 1, -1, 2)
    else:
        def _grid(q): return torch.stack([q[2], q[1], q[0]], dim=-1).view(1, 1, 1, -1, 3)

    F_gs = torch.nn.functional.grid_sample

    if suppress:
        dPt0 = F_gs(flow_norm, _grid(pt), mode=mode, align_corners=True,
                    padding_mode="zeros").view(dim, -1)

    for t in range(niter):
        dPt = F_gs(flow_norm, _grid(pt), mode=mode, align_corners=True,
                   padding_mode="zeros").view(dim, -1)

        if suppress:
            dPt = (dPt + dPt0) / 2.0
            dPt0.copy_(dPt)
            dPt = dPt / step_factor(t)

        pt = torch.clamp(pt + dPt, -1.0, 1.0)

    # denormalize back to pixel coordinates
    positions = torch.stack([(pt[d] + 1.0) * 0.5 * shape[d] for d in range(dim)])

    # background pixels keep their grid coords
    coords_grid = [torch.arange(s, dtype=torch.float32, device=device) for s in spatial]
    mesh = torch.meshgrid(coords_grid, indexing="ij")
    p = torch.stack(mesh)
    for d in range(dim):
        p[d][inds] = positions[d]

    return p, inds
