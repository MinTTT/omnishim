"""
omnishim.utils — small numerical helpers vendored for the Omnipose-on-Cellpose shim.

Adapted from Omnipose (https://github.com/kevinjohncutler/omnipose),
BSD 3-Clause License, Copyright (c) 2022 Kevin J. Cutler and the Omnipose contributors.
Sources: canonical v1.0.6 tag (utils.py / core.py) cross-checked against the
refactored main branch. Only the 2D-relevant, dependency-light functions are
kept; ocdkit / ncolor / dbscan / edt hard dependencies are replaced
by local equivalents or optional fallbacks (scipy / scikit-image / scikit-learn /
fastremap, all already in the Moma_cellpose environment).
"""

import functools
import itertools

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# distance transform (edt package if present, scipy otherwise)
# ---------------------------------------------------------------------------
try:
    import edt as _edt_pkg

    def edt(masks, parallel=-1):
        """Euclidean distance transform of a (labelled) foreground mask."""
        return _edt_pkg.edt(masks, parallel=parallel)

    EDT_BACKEND = "edt"
except ImportError:  # pragma: no cover - depends on environment
    from scipy.ndimage import distance_transform_edt as _scipy_edt

    def edt(masks, parallel=-1):
        return _scipy_edt(masks)

    EDT_BACKEND = "scipy"


# ---------------------------------------------------------------------------
# kernel tables (from omnipose.utils, v1.0.6)
# ---------------------------------------------------------------------------
def cartesian(arrays):
    """Cartesian product of input arrays; last axis varies fastest.

    Drop-in replacement for sklearn.utils.extmath.cartesian restricted to
    integer step tables (identical ordering and dtype for int inputs).
    """
    return np.array(list(itertools.product(*arrays)), dtype=np.asarray(arrays[0]).dtype)


@functools.lru_cache(maxsize=None)
def get_steps(dim):
    """All 3**dim neighbour offsets in a hypercube, symmetric ordering.

    The opposite of step i is at index -(i+1); the centre (0,...,0)
    is at index (3**dim)//2.
    """
    neigh = [[-1, 0, 1] for _ in range(dim)]
    return cartesian(neigh)


def steps_to_indices(steps):
    """Bin kernel points by connectivity class (centre, cardinal, ordinal, ...).

    Returns
    -------
    inds : list of ndarray
        inds[0] = central point, inds[1] = cardinal (face) neighbours,
        inds[2] = ordinal (diagonal) neighbours, ...
    fact : ndarray
        Euclidean distance of each class from the centre (sqrt of the
        number of nonzero components).
    sign : ndarray
        Per-step class id (number of nonzero components).
    """
    import fastremap

    sign = np.sum(np.abs(steps), axis=1)
    uniq = fastremap.unique(sign)
    inds = [np.where(sign == i)[0] for i in uniq]
    fact = np.sqrt(uniq)
    return inds, fact, sign


@functools.lru_cache(maxsize=None)
def kernel_setup(dim):
    """Kernel information for the 3**dim hypercube around a pixel.

    Returns (steps, inds, idx, fact, sign) — see get_steps/steps_to_indices.
    """
    steps = get_steps(dim)
    inds, fact, sign = steps_to_indices(steps)
    idx = inds[0][0]  # the central point is always first
    return steps, inds, idx, fact, sign


# ---------------------------------------------------------------------------
# field helpers (from omnipose.utils / omnipose.core, v1.0.6)
# ---------------------------------------------------------------------------
def safe_divide(num, den, cutoff=0):
    """Division ignoring zeros and NaNs in the denominator."""
    return np.divide(num, den, out=np.zeros_like(num),
                     where=np.logical_and(den > cutoff, ~np.isnan(den)))


def torch_norm(a, dim=0, keepdim=False):
    return torch.linalg.norm(a, dim=dim, keepdim=keepdim)


def normalize_field(mu, use_torch=False, cutoff=0):
    """Normalize all nonzero field vectors to magnitude 1."""
    if use_torch:
        mag = torch_norm(mu, dim=0)
        return torch.where(mag > cutoff, mu / mag, mu)
    mag = np.sqrt(np.nansum(mu ** 2, axis=0))
    return safe_divide(mu, mag, cutoff)


def normalize99(Y, lower=0.01, upper=99.99, dim=None):
    """Normalize so 0.0 is the lower percentile and 1.0 the upper."""
    quantiles = np.array([lower, upper]) / 100
    if isinstance(Y, np.ndarray):
        module = np
    elif torch.is_tensor(Y):
        module = torch
        quantiles = torch.tensor(quantiles, dtype=Y.dtype, device=Y.device)
    else:
        raise ValueError("Input should be either a numpy array or a torch tensor.")
    if dim is not None:
        Y_reshaped = Y.transpose(0, dim).reshape(Y.shape[dim], -1)
        lower_val, upper_val = module.quantile(Y_reshaped, quantiles, dim=-1)
        if dim == 0:
            lower_val = lower_val.reshape(Y.shape[dim], *([1] * (len(Y.shape) - 1)))
            upper_val = upper_val.reshape(Y.shape[dim], *([1] * (len(Y.shape) - 1)))
        else:
            lower_val = lower_val.reshape(*Y.shape[:dim], *([1] * (len(Y.shape) - dim - 1)))
            upper_val = upper_val.reshape(*Y.shape[:dim], *([1] * (len(Y.shape) - dim - 1)))
    else:
        lower_val, upper_val = module.quantile(Y, quantiles)
    denom = upper_val - lower_val
    # Constant (or near-constant) fields give denom == 0. Guard the divide
    # itself so no divide-by-zero/invalid RuntimeWarning fires, mapping those
    # outputs to 0 (identical result to a post-hoc NaN cleanup) so downstream
    # Euler/DBSCAN never sees NaN.
    if isinstance(Y, np.ndarray):
        num = Y - lower_val
        result = np.divide(num, denom, out=np.zeros_like(num), where=denom != 0)
        result = np.clip(result, 0, 1)
        # belt-and-suspenders: inputs containing NaN still map to 0
        return np.where(np.isnan(result), 0.0, result)
    safe_denom = torch.where(denom != 0, denom, torch.ones_like(denom))
    result = torch.where(denom != 0, (Y - lower_val) / safe_denom,
                         torch.zeros_like(Y))
    result = result.clip(0, 1)
    return torch.nan_to_num(result, nan=0.0)


def divergence(f, sp=None):
    """Divergence of a vector field with components f = [Fx, Fy, ...]."""
    num_dims = len(f)
    return np.ufunc.reduce(np.add, [np.gradient(f[i], axis=i) for i in range(num_dims)])


def divergence_torch(f):
    """Torch divergence of a (..., 2, H, W) vector field (central differences,
    replicate-padded edges; 2D only). Matches numpy divergence() up to the
    edge-difference convention."""
    fy, fx = f[..., 0, :, :], f[..., 1, :, :]

    def _grad_central(x, dim):
        x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        if dim == -2:
            return (x[..., 2:, 1:-1] - x[..., :-2, 1:-1]) / 2.0
        return (x[..., 1:-1, 2:] - x[..., 1:-1, :-2]) / 2.0

    return _grad_central(fy, -2) + _grad_central(fx, -1)


def hysteresis_threshold(image, low, high):
    """Torch port of skimage.filters.apply_hysteresis_threshold (GPU-friendly).

    Expects an (N, C, *spatial) tensor; supports 2D and 3D spatial dims.
    """
    if not isinstance(image, torch.Tensor):
        image = torch.tensor(image)

    mask_low = image > low
    mask_high = image > high
    thresholded = mask_low.clone()

    spatial_dims = len(image.shape) - 2
    kernel_size = [3] * spatial_dims
    hysteresis_kernel = torch.ones([1, 1] + kernel_size, device=image.device,
                                   dtype=image.dtype)

    thresholded_old = torch.zeros_like(thresholded)
    while (thresholded_old != thresholded).any():
        if spatial_dims == 2:
            hysteresis_magnitude = F.conv2d(thresholded.float(), hysteresis_kernel,
                                            padding=1)
        elif spatial_dims == 3:
            hysteresis_magnitude = F.conv3d(thresholded.float(), hysteresis_kernel,
                                            padding=1)
        else:
            raise ValueError(f"Unsupported number of spatial dimensions: {spatial_dims}")
        thresholded_old.copy_(thresholded)
        thresholded = ((hysteresis_magnitude > 0) & mask_low) | mask_high

    return thresholded.bool()


# ---------------------------------------------------------------------------
# diameter estimation (from omnipose.core, v1.0.6)
# ---------------------------------------------------------------------------
def dist_to_diam(dt_pos, n):
    """Convert positive distance-field values to a mean diameter.

    2*(n+1)*mean(dt_pos) equals the diameter of an N-sphere and, unlike the
    equivalent-area diameter, stays at the *width* for elongated rods — the key
    property that keeps Omnipose iteration budget morphology-independent.
    """
    return 2 * (n + 1) * np.mean(dt_pos)


def diameters(masks, dt=None, dist_threshold=0):
    """Mean cell diameter from a label matrix (see dist_to_diam)."""
    if dist_threshold < 0:
        dist_threshold = 0
    if dt is None and np.any(masks):
        dt = edt(np.int32(masks))
    dt_pos = np.abs(dt[dt > dist_threshold])
    if np.any(dt_pos):
        diam = dist_to_diam(np.abs(dt_pos), n=masks.ndim)
    else:
        diam = 0
    return diam


# ---------------------------------------------------------------------------
# mask cleanup (from refactored omnipose utils/morph.py — vectorized variant)
# ---------------------------------------------------------------------------
def fill_holes_and_remove_small_masks(masks, min_size=None, max_size=None,
                                      hole_size=3, dim=2):
    """Fill holes in masks (2D/3D) and discard masks outside [min_size, max_size]."""
    from scipy.ndimage import binary_fill_holes

    if min_size is None:
        min_size = 3 ** dim

    masks = masks.copy()

    if min_size > 0 or max_size is not None:
        label_ids, counts = np.unique(masks[masks > 0], return_counts=True)
        remove = np.zeros(len(label_ids), dtype=bool)
        if min_size > 0:
            remove |= counts < min_size
        if max_size is not None:
            remove |= counts > max_size
        if remove.any():
            masks[np.isin(masks, label_ids[remove])] = 0

    fill_holes = hole_size > 0
    if fill_holes and masks.max() > 0:
        fg = masks > 0
        filled_fg = binary_fill_holes(fg)
        holes = filled_fg & ~fg
        if holes.any():
            from scipy.ndimage import distance_transform_edt
            _, nearest_idx = distance_transform_edt(~fg, return_distances=True,
                                                    return_indices=True)
            masks[holes] = masks[tuple(nearest_idx[:, holes])]

    if masks.max() > 0:
        unique_ids = np.unique(masks)
        remap = np.zeros(masks.max() + 1, dtype=masks.dtype)
        for new_id, old_id in enumerate(unique_ids):
            remap[old_id] = new_id
        masks = remap[masks]

    return masks
