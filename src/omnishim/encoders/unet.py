"""U-Net encoders for Cellpose 3 and Omnipose checkpoints.

The two networks share their layer layout but not their output: Cellpose 3 predicts
flow_y, flow_x, cellprob and Omnipose predicts flow_y, flow_x, dist, bd. The channel count alone
cannot tell a layout apart, so each encoder names its channels explicitly.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, Tuple

import numpy as np
import torch

from ..core.registry import encoders
from .base import Encoder


class UNetEncoder(Encoder):
    family = "unet"
    backbone = "unet"
    net_bsize = 224
    bsize = 224
    channel_names: ClassVar[Tuple[str, ...]] = ()

    def __init__(self, nout: Any = None, *, dtype: torch.dtype = torch.float32, device: Any = None,
                 backbone: Any = None, nchan: int = 2):
        super().__init__(nout=int(nout) if nout else len(self.channel_names), dtype=dtype, device=device)
        self.nchan = int(nchan)

    @property
    def channels(self) -> tuple:
        return self.channel_names[: self.nout]

    def load_weights(self, net: torch.nn.Module, path: str, device: Any = None) -> list:
        state = torch.load(path, map_location=device or self.device, weights_only=True)
        net.load_state_dict(state, strict=True)
        return []

    def split_output(self, yf: Any) -> Dict[str, np.ndarray]:
        """yf has shape (batch, nout, Ly, Lx), the layout these networks return."""
        if isinstance(yf, torch.Tensor):
            yf = yf.detach().float().cpu().numpy()
        yf = np.asarray(yf)
        if yf.ndim == 3:
            yf = yf[None]
        if yf.shape[1] != self.nout:
            raise ValueError(f"{self.name} expects {self.nout} channels on axis 1, got shape {yf.shape}")
        planes = {name: yf[:, i] for i, name in enumerate(self.channels)}
        planes["flows"] = np.ascontiguousarray(np.stack([planes["flow_y"], planes["flow_x"]]))
        return planes


@encoders.register("unet_cellpose3", aliases=("cellpose3", "cp3"), family="unet", backbone="unet")
class Cellpose3UNetEncoder(UNetEncoder):
    name = "unet_cellpose3"
    channel_names = ("flow_y", "flow_x", "cellprob")

    def build(self) -> torch.nn.Module:
        from ..native.cellpose3.resnet_torch import CPnet
        self.net = CPnet([self.nchan, 32, 64, 128, 256], self.nout, sz=3).to(self.device)
        return self.net


@encoders.register("unet_omnipose", aliases=("omnipose_unet",), family="unet", backbone="unet")
class OmniposeUNetEncoder(UNetEncoder):
    name = "unet_omnipose"
    channel_names = ("flow_y", "flow_x", "dist", "bd")

    def build(self) -> torch.nn.Module:
        from ..native.omnipose.networks.network import UnetND
        self.net = UnetND([self.nchan, 32, 64, 128, 256], self.nout, sz=3).to(self.device)
        return self.net
