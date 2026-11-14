"""omnishim.encoders.cellpose_sam - Cellpose-4 CPSAM (SAM ViT-L) encoder."""

from __future__ import annotations

import torch

from ..core.registry import encoders
from .base import Encoder

try:  # cellpose >= 4.2
    from cellpose.vit import CPSAM as _CPSAM
    _NEW_API = True
except ImportError:  # pragma: no cover - cellpose 4.0.x
    from cellpose.vit_sam import Transformer as _CPSAM
    _NEW_API = False


@encoders.register("cellpose_sam", aliases=("sam", "cpsam", "sam_vitl"),
                   family="cellpose", backbone="sam_vitl")
class CellposeSAMEncoder(Encoder):
    """CPSAM backbone: SAM ViT-L encoder + pixel-shuffle readout.

    Works on cellpose >= 4.2 (cellpose.vit.CPSAM) and 4.0.x
    (cellpose.vit_sam.Transformer).
    """

    name = "cellpose_sam"
    family = "cellpose"
    backbone = "sam_vitl"
    net_bsize = 256
    bsize = 256

    def build(self) -> torch.nn.Module:
        net = _CPSAM(nout=self.nout, dtype=self.dtype)
        return net.to(self.device)
