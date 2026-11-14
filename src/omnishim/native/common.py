"""Helpers shared by the native adapters."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from threading import RLock
from typing import Any, Tuple

import numpy as np
import torch


# PyTorch's matmul precision is process-wide. Cellpose 4 sets it to "high" at import, whereas
# Cellpose 3 uses "highest". Calls through Segmenter share this reentrant lock, including ViT
# calls, so another viewer worker cannot run a ViT while a U-Net temporarily changes precision.
INFERENCE_LOCK = RLock()


@contextmanager
def native_precision():
    """Run Cellpose 3 using its original FP32 policy, then restore the caller's policy."""
    with INFERENCE_LOCK:
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            yield
        finally:
            torch.set_float32_matmul_precision(previous)


def serialized_inference(fn):
    """Serialize calls that share process-wide precision policy or model scratch state."""
    @wraps(fn)
    def guarded(*args, **kwargs):
        with INFERENCE_LOCK:
            return fn(*args, **kwargs)
    return guarded


def cellpose3_precision(fn):
    """Precision guard for recursive eval/size-model/decoder calls."""
    @wraps(fn)
    def guarded(*args, **kwargs):
        with native_precision():
            return fn(*args, **kwargs)
    return guarded


def resolve_device(gpu: bool, device: Any) -> torch.device:
    """Always an explicit device: Omnipose's assign_device would change global cudnn flags."""
    if device is not None:
        return device if isinstance(device, torch.device) else torch.device(str(device))
    if gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def validate_niter(niter: Any):
    """None or zero selects upstream's automatic rule; explicit counts must be positive integers."""
    if niter is None:
        return None
    value = float(niter)
    if not np.isfinite(value) or value < 0 or not value.is_integer():
        raise ValueError("niter must be a non-negative integer (0 or None means automatic)")
    return int(value) or None


def align_mask(masks: np.ndarray, shape: Tuple[int, int], tolerance: int = 2) -> Tuple[np.ndarray, bool]:
    """Pad or crop a mask to shape, top-left aligned.

    Omnipose resampling can round odd image sizes by up to 2 px. Anything larger is an error.
    """
    masks = np.asarray(masks)
    shape = tuple(int(s) for s in shape)
    if masks.shape == shape:
        return masks, False
    dh, dw = shape[0] - masks.shape[0], shape[1] - masks.shape[1]
    if abs(dh) > tolerance or abs(dw) > tolerance:
        raise ValueError(f"mask shape {masks.shape} does not match image shape {shape}")
    if dh > 0 or dw > 0:
        masks = np.pad(masks, ((0, max(dh, 0)), (0, max(dw, 0))), mode="constant")
    return masks[: shape[0], : shape[1]], True


def spatial_shape(image: Any, channel_axis=None) -> Tuple[int, int]:
    """(Ly, Lx) of a 2-D image; an explicit channel axis takes precedence over size guesses."""
    shape = np.shape(image)
    if len(shape) == 2:
        return tuple(shape)
    if len(shape) != 3:
        raise ValueError(f"expected a 2-D image with optional channels, got shape {shape}")
    if channel_axis is not None:
        axis = int(channel_axis)
        if not -3 <= axis < 3:
            raise ValueError("channel_axis must index one of the image's three axes")
        return tuple(size for i, size in enumerate(shape) if i != axis % 3)
    if shape[0] <= 4 < shape[-1]:
        return tuple(shape[1:])
    return tuple(shape[:2])


def as_images(x: Any, channel_axis=None, z_axis=None) -> Tuple[list, bool]:
    """(images, was_single). Explicit channel axes describe one image, never a frame stack.

    This adapter only reconstructs 2-D frames. For a stack with explicit axes, pass a list of
    frames instead of z_axis; that avoids silently treating channels as independent images.
    """
    if z_axis is not None:
        raise ValueError("Native inference is 2-D; pass a list of frames instead of z_axis")
    if isinstance(x, (list, tuple)):
        images, single = list(x), False
    else:
        arr = np.asarray(x)
        if arr.ndim == 3 and channel_axis is None and not (arr.shape[-1] <= 4 or arr.shape[0] <= 4):
            images, single = [arr[i] for i in range(arr.shape[0])], False
        else:
            images, single = [arr], True
    for image in images:
        spatial_shape(image, channel_axis)
    return images, single
