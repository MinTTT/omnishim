"""omnishim.core.types - value objects shared by encoders, decoders and pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import numpy as np

#: Channel layout of a Cellpose-4 network output, keyed by tier.
TIER1_CHANNELS = ("flow_y", "flow_x", "cellprob")
TIER2_CHANNELS = ("bd", "dist", "flow_y", "flow_x", "cellprob")

#: Backbone identifiers reported by detect_checkpoint().
BACKBONES = ("sam_vitl", "sam_vitb", "dino_vitl", "dino_vitb", "unet")

#: ModelInfo.family of a Cellpose-4 CPDINO carrying the R004 "finetune_deep"
#: DeepRefiner head (refine.* tensors). Detected from the state-dict keys, never
#: from the file name; it needs its own encoder (cellpose_dino_deep) because a
#: stock cellpose load silently drops the refinement head.
DEEP_FAMILY = "cellpose4_deep"

#: ModelInfo.family of a Cellpose-4 CPDINO carrying the R003/R004 shallow
#: refiner ("finetune_refine" arm: one final-block token map, 48 channels,
#: refine.token_proj.* tensors). Same rules as DEEP_FAMILY: detected from the
#: state-dict keys only, loaded by its own encoder (cellpose_dino_shallow).
SHALLOW_FAMILY = "cellpose4_shallow"

#: Families whose forward pass contains a trained refine.* head. A tolerant
#: (strict=False) loader would drop that head, so these always go through
#: omnishim's strict refined loaders.
REFINED_FAMILIES = (DEEP_FAMILY, SHALLOW_FAMILY)

#: Families served by the Cellpose-4 encoder/decoder split of omnishim.
CELLPOSE4_FAMILIES = ("cellpose4", DEEP_FAMILY, SHALLOW_FAMILY)


@dataclass(frozen=True)
class ModelInfo:
    """Identity of a segmentation checkpoint.

    Every field is best-effort: a checkpoint that cannot be introspected keeps
    None in the unknown fields instead of raising, so callers can always print
    a row in a model table.
    """

    path: str
    name: str = ""
    family: Optional[str] = None      # "cellpose4" | "cellpose4_deep" | "cellpose4_shallow" | "cellpose3" | "omnipose" | "legacy_cellpose3" | "unknown"
    backbone: Optional[str] = None    # "sam_vitl" | "dino_vitl" | "unet" | ...
    nout: Optional[int] = None        # 3 (tier 1), 5 (tier 2), ...
    tier: Optional[int] = None        # omnipose tier = nout - 2 (1 for nout=3)
    is_omni: bool = False             # trained with Eikonal ("omni") targets
    tagged: bool = False              # carries the omni marker buffer
    encoder: str = ""                 # encoder registry key that can load it
    decoder: str = ""                 # decoder registry key it was trained for
    size_bytes: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def channels(self) -> tuple:
        """Output channel names implied by nout."""
        if self.extra.get("channels"):
            return tuple(self.extra["channels"])
        if self.nout is None:
            return ()
        if self.nout >= 5:
            return TIER2_CHANNELS
        return TIER1_CHANNELS

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DecoderOutput:
    """Result of one mask-reconstruction call."""

    masks: np.ndarray
    bounds: Optional[np.ndarray] = None
    iscell: Optional[np.ndarray] = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentationOutput:
    """Result of one Segmenter.eval call.

    Mirrors the tuple a plain cellpose eval returns, plus named fields, so it
    unpacks as masks, flows, styles, diams = out like cellpose does.
    """

    masks: np.ndarray
    flows: Optional[List[Any]] = None       # [(rgb, dP, cellprob, p), ...]
    styles: Optional[np.ndarray] = None
    diams: Optional[np.ndarray] = None
    aux: List[Dict[str, Any]] = field(default_factory=list)
    info: Optional[ModelInfo] = None

    def __iter__(self):
        yield self.masks
        yield self.flows
        yield self.styles
        yield self.diams

    def __getitem__(self, index: int):
        return tuple(self)[index]

    def __len__(self) -> int:
        return 4

    @property
    def mask(self) -> np.ndarray:
        """First image's mask (common single-image convenience)."""
        masks = self.masks
        return masks[0] if getattr(masks, "ndim", 0) == 3 else masks
