"""Encoder registry: image -> prediction planes.

Shipped encoders
----------------
cellpose_sam       Cellpose-4 CPSAM, SAM ViT-L backbone       (aliases: sam, cpsam)
cellpose_dino_vitl Cellpose-4 CPDINO, DINOv3 ViT-L backbone   (aliases: dino, cpdino)
cellpose_dino_vitb Cellpose-4 CPDINO, DINOv3 ViT-B backbone
cellpose_dino_deep Cellpose-4 CPDINO ViT-L + R004 DeepRefiner (aliases: dino_deep)
cellpose_dino_shallow Cellpose-4 CPDINO ViT-L + R003/R004 48-ch shallow refiner (aliases: dino_shallow)
unet_cellpose3     Cellpose 3 U-Net: flow_y, flow_x, cellprob (aliases: cellpose3, cp3)
unet_omnipose      Omnipose U-Net: flow_y, flow_x, dist, bd

Every entry is created through :data:omnishim.core.registry.encoders, so a new
backbone only needs::

    from omnishim.core.registry import encoders
    @encoders.register("my_backbone")
    class MyEncoder(Encoder): ...

Third-party packages can also advertise encoders through the
"omnishim.encoders" entry-point group (name = encoder name).
"""

from ..core.registry import encoders
from .base import Encoder, resolve_device

# importing the modules registers the shipped encoders
from . import cellpose_sam, cellpose_dino, dino_deep, dino_shallow, unet  # noqa: F401,E402

__all__ = ["Encoder", "resolve_device", "encoders",
           "cellpose_sam", "cellpose_dino", "dino_deep", "dino_shallow", "unet"]
