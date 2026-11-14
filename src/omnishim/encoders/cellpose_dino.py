"""omnishim.encoders.cellpose_dino - Cellpose-4 CPDINO (DINOv3 ViT) encoder."""

from __future__ import annotations

import torch

from ..core.registry import encoders
from .base import Encoder

try:  # cellpose >= 4.2 with dinov3 installed
    from cellpose.vit import CPDINO as _CPDINO
except Exception:  # pragma: no cover - dinov3 not installed
    _CPDINO = None


class CellposeDINOEncoder(Encoder):
    """DINOv3 ViT encoder with the Cellpose-4 pixel-shuffle readout."""

    name = "cellpose_dino"
    family = "cellpose"
    backbone = "dino_vitl"
    net_bsize = 256
    bsize = 384   # cellpose uses a larger inference tile for dino backbones

    def build(self) -> torch.nn.Module:
        if _CPDINO is None:
            raise RuntimeError(
                "the DINOv3 backbone needs cellpose >= 4.2 with dinov3 installed "
                "(pip install dinov3); use encoder='cellpose_sam' instead")
        # cellpose names the DINOv3 variants "vitl"/"vitb"
        net = _CPDINO(model_name=self.backbone[-4:], nout=self.nout, dtype=self.dtype)
        return net.to(self.device)


@encoders.register("cellpose_dino_vitl", aliases=("dino", "cpdino", "dino_vitl"),
                   family="cellpose", backbone="dino_vitl")
class CellposeDINOViTLEncoder(CellposeDINOEncoder):
    name = "cellpose_dino_vitl"
    backbone = "dino_vitl"


@encoders.register("cellpose_dino_vitb", aliases=("dino_vitb", "cpdino-vitb", "cpdino_vitb"),
                   family="cellpose", backbone="dino_vitb")
class CellposeDINOViTBEncoder(CellposeDINOEncoder):
    name = "cellpose_dino_vitb"
    backbone = "dino_vitb"
