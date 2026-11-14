"""Decoder registry: prediction planes -> instance mask.

Shipped decoders
----------------
omnipose   Eikonal / Omnipose reconstruction      (aliases: omni, eikonal)
cellpose   Cellpose heat-flow dynamics            (aliases: heatflow, dynamics)
cellpose3_native  Cellpose 3.1.1.2 dynamics, vendored unchanged
omnipose_native   Omnipose 2.0.0 reconstruction, vendored unchanged

A new decoder only needs::

    from omnishim.core.registry import decoders
    @decoders.register("my_decoder", family="custom", tiers=(1,))
    class MyDecoder(Decoder):
        def reconstruct(self, planes, ctx): ...

Third-party packages can also advertise decoders through the
"omnishim.decoders" entry-point group (name = decoder name).
"""

from ..core.registry import decoders
from .base import Decoder, ReconstructContext, resize_plane, slice_planes, tier_for_nout

# importing the modules registers the shipped decoders
from . import cellpose, native, omnipose  # noqa: F401,E402

__all__ = ["Decoder", "ReconstructContext", "cellpose", "decoders", "native", "omnipose",
           "resize_plane", "slice_planes", "tier_for_nout"]
