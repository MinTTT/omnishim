"""omnishim.encoders.base - the encoder half of the pipeline.

An *encoder* owns a network backbone and knows how to

1. build the network for a given number of output channels (nout),
2. load a Cellpose-4 state dict into it (tolerating shape mismatches in the
   readout for nout != 3 checkpoints), and
3. split the network output into the named prediction *planes* consumed by a
   decoder: flow_y, flow_x, cellprob and, for tier-2 checkpoints, dist/bd.

Adding a backbone is a matter of subclassing :class:Encoder and registering the
class with :data:omnishim.core.registry.encoders.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..core.types import TIER1_CHANNELS, TIER2_CHANNELS

logger = logging.getLogger("omnishim.encoders")


def resolve_device(device: Any = None) -> torch.device:
    """Normalise None/str/torch.device into a torch.device (cuda when available)."""
    if device is None:
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if isinstance(device, torch.device):
        return device
    return torch.device(str(device))


class Encoder:
    """Base class for prediction backbones.

    Attributes
    ----------
    name:
        Registry key (set by subclasses and re-registered in omnishim.encoders).
    family:
        Backbone family, e.g. "cellpose" (Cellpose-4 ViT heads).
    backbone:
        Concrete backbone id: "sam_vitl", "dino_vitl", "dino_vitb", ...
    bsize:
        Inference tile size handed to cellpose.core.run_net.
    """

    name: ClassVar[str] = ""
    family: ClassVar[str] = "cellpose"
    backbone: ClassVar[str] = ""
    net_bsize: ClassVar[int] = 256      # token/pos-embed layout of the network
    bsize: ClassVar[int] = 256          # inference tile size

    def __init__(self, nout: int = 3, *, dtype: torch.dtype = torch.bfloat16,
                 device: Any = None, backbone: Optional[str] = None):
        self.nout = int(nout)
        self.dtype = dtype
        self.device = resolve_device(device)
        if backbone:
            self.backbone = str(backbone)
        self.net: Optional[nn.Module] = None

    # -- network ---------------------------------------------------------
    def build(self) -> nn.Module:
        """Construct the network with nout output channels on self.device."""
        raise NotImplementedError

    def load_weights(self, net: nn.Module, path: str,
                     device: Any = None) -> list:
        """Load a Cellpose-4 checkpoint into net; return the skipped keys."""
        from ..checkpoints import load_backbone_into_net
        return load_backbone_into_net(net, path, device or self.device)

    def construct(self, init_from: Optional[str] = None) -> Tuple[nn.Module, list]:
        """Build the network and optionally initialise it from a checkpoint."""
        net = self.build()
        skipped: list = []
        if init_from is not None:
            skipped = self.load_weights(net, init_from)
            # CPSAM/CPDINO constructors only cast the encoder; make the whole
            # network match the requested dtype/device (same as net.load_model).
            net = net.to(device=self.device, dtype=self.dtype)
        self.net = net
        return net, skipped

    # -- output layout ---------------------------------------------------
    @property
    def channels(self) -> tuple:
        """Output channel names implied by nout, in model-output order."""
        return TIER2_CHANNELS if self.nout >= 5 else TIER1_CHANNELS

    def split_output(self, yf: Any) -> Dict[str, np.ndarray]:
        """Split a network output into named planes.

        Parameters
        ----------
        yf:
            Network output of shape (batch, Ly, Lx, nout) (torch or numpy).

        Returns
        -------
        dict with

        * "flows": (2, batch, Ly, Lx) unit flow vectors (y, x),
        * "cellprob": (batch, Ly, Lx) logits,
        * "dist"/"bd": (batch, Ly, Lx) only for nout >= 5.
        """
        if isinstance(yf, torch.Tensor):
            yf = yf.detach().float().cpu().numpy()
        yf = np.asarray(yf)
        if yf.ndim == 3:            # single image without a batch axis
            yf = yf[None]
        # Cellpose contract: flows are the three-before-last channels and
        # cellprob is always the last one; auxiliary channels sit in front.
        planes: Dict[str, np.ndarray] = {
            "flows": np.ascontiguousarray(yf[..., -3:-1].transpose(3, 0, 1, 2)),
            "cellprob": yf[..., -1],
        }
        if self.nout >= 5:
            planes["bd"] = yf[..., 0]
            planes["dist"] = yf[..., 1]
        return planes

    # -- misc ------------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "backbone": self.backbone,
            "nout": self.nout,
            "bsize": self.bsize,
            "device": str(self.device),
        }

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(name={self.name!r}, "
                f"backbone={self.backbone!r}, nout={self.nout})")
