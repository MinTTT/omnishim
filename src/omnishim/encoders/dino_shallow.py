"""omnishim.encoders.dino_shallow - CPDINO with the R003/R004 shallow refiner.

This encoder serves the Fine-tuned shallow family ("finetune_refine" arm of the
R004 cellseg_all study): a Cellpose-4 DINOv3 ViT-L/16 network (patch stride 8,
padding 4) whose final-token tile output is corrected by the original R003
48-channel convolutional refiner:

    block 24 -> encoder.norm -> drop 5 prefix tokens -> token grid
    -> (1024 -> 48) Conv1x1 -> bilinear upsample to full resolution
    -> concat(projected tokens, raw channel 0, tile 3 planes)  (52 ch)
    -> 4 x [Conv3x3(dilation 1,2,4,1) + GroupNorm(8) + GELU]  (48 ch)
    -> zero-initialized Conv1x1 -> 3 planes
    -> output = final-token tile + refine(grid, raw_channel0, tile)

It differs from the deep family (omnishim.encoders.dino_deep) only in the head:
one final-block token map instead of four fused intermediate maps, 48 instead
of 128 channels, and the state-dict names refine.token_proj.* instead of
refine.token_projs.N.* / refine.fuse.*. The rules are the same: the family is
recognized from those tensor keys, cellpose's strict=False loader would drop the
head, so the skeleton is rebuilt here and every tensor is loaded strictly
(omnishim.checkpoints.load_deep_state_dict).

Inference only. The forward pass is the evaluation branch of the R003/R004
training forward (arms_r004.forward_finetune with self.training False): no
layer-dropout, no RoPE jitter, patch projection read through .data.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.registry import encoders
from ..core.types import SHALLOW_FAMILY
from .dino_deep import (BODY_DILATIONS, DEEP_GROUPS, PREFIX_TOKENS, REFINE_PREFIX,
                        CellposeDINODeepEncoder, _CPDINO, _DeepRefinerNet,
                        _block_run, backbone_state_problems)

logger = logging.getLogger("omnishim.encoders.dino_shallow")

#: Refiner width of the R003 refiner (arms_r004.REFINE_CH).
SHALLOW_CH = 48
#: One-based block whose normalized token map feeds the shallow refiner.
SHALLOW_BLOCKS: Tuple[int, ...] = (24,)
#: Key that identifies the shallow layout (the deep layout has token_projs.N).
SHALLOW_MARKER_KEY = REFINE_PREFIX + "token_proj.weight"


class ShallowRefiner(nn.Module):
    """The R003 single-map refiner.

    Parameter names match the training source (arms_r004.Refiner) exactly, so a
    finetune_refine / frozen_refine checkpoint loads without renaming.
    """

    def __init__(self, token_dim: int, nout: int, ch: int = SHALLOW_CH):
        super().__init__()
        self.token_proj = nn.Conv2d(token_dim, ch, 1)
        layers: List[nn.Module] = []
        in_ch = ch + 1 + nout
        for dilation in BODY_DILATIONS:
            layers += [nn.Conv2d(in_ch, ch, 3, padding=dilation, dilation=dilation),
                       nn.GroupNorm(DEEP_GROUPS, ch), nn.GELU()]
            in_ch = ch
        self.body = nn.Sequential(*layers)
        self.last = nn.Conv2d(ch, nout, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, tokens: torch.Tensor, raw: torch.Tensor,
                tile: torch.Tensor) -> torch.Tensor:
        feat = F.interpolate(self.token_proj(tokens), size=tile.shape[-2:],
                             mode="bilinear", align_corners=False)
        return self.last(self.body(torch.cat([feat, raw, tile], dim=1)))


class _ShallowRefinerNet(_DeepRefinerNet):
    """Mixin implementing the finetune_refine eval forward on a CPDINO network."""

    deep_ch = SHALLOW_CH

    def eval_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Planes of shape (B, nout, H, W): final-token tile + learned correction."""
        proj = self.encoder.patch_embed.proj
        patches = F.conv2d(x, proj.weight.data[:, : x.shape[1]], bias=proj.bias.data,
                           stride=proj.stride, padding=proj.padding)
        hw = patches.shape[-2:]
        tokens = self.prefix_tokens(patches)
        for block in self.encoder.blocks:
            tokens = block(tokens, self.encoder.rope_embed(H=hw[0], W=hw[1]))
        tokens = self.encoder.norm(tokens)[:, PREFIX_TOKENS:]
        tile = self.tile_from_tokens(tokens, hw)
        return tile + self.refine(self.token_grid(tokens, hw), x[:, :1], tile)


if _CPDINO is not None:
    class ShallowRefinedCPDINO(_ShallowRefinerNet, _CPDINO):
        """CPDINO (ps=8, nout=3) whose readout is refined by the shallow refiner."""
else:  # pragma: no cover - only reached without cellpose/dinov3
    class ShallowRefinedCPDINO(_ShallowRefinerNet, nn.Module):  # type: ignore[misc]
        """Placeholder so the module imports; building raises in build()."""


# ---------------------------------------------------------------------------
# state-dict layout of the family (identity detection and strict load)
# ---------------------------------------------------------------------------
def is_shallow_state(state: Dict[str, torch.Tensor]) -> bool:
    """True when the refine.* tensors use the shallow names (token_proj, no fuse)."""
    return SHALLOW_MARKER_KEY in state and not any(
        str(k).startswith((REFINE_PREFIX + "token_projs.", REFINE_PREFIX + "fuse."))
        for k in state)


def shallow_refine_keys() -> List[str]:
    """Every refine.* tensor name of the shallow layout."""
    names = [REFINE_PREFIX + "token_proj.weight", REFINE_PREFIX + "token_proj.bias"]
    for index in _block_run():
        names += [f"refine.body.{index}.weight", f"refine.body.{index}.bias",
                  f"refine.body.{index + 1}.weight", f"refine.body.{index + 1}.bias"]
    names += ["refine.last.weight", "refine.last.bias"]
    return names


def _shapes(token_dim: int, nout: int, ch: int) -> Dict[str, Tuple[int, ...]]:
    """Expected refine.* shapes for a given token width / output count."""
    shapes: Dict[str, Tuple[int, ...]] = {
        "refine.token_proj.weight": (ch, token_dim, 1, 1),
        "refine.token_proj.bias": (ch,),
    }
    first_in = ch + 1 + nout
    for step, index in enumerate(_block_run()):
        in_ch = first_in if step == 0 else ch
        shapes[f"refine.body.{index}.weight"] = (ch, in_ch, 3, 3)
        shapes[f"refine.body.{index}.bias"] = (ch,)
        shapes[f"refine.body.{index + 1}.weight"] = (ch,)
        shapes[f"refine.body.{index + 1}.bias"] = (ch,)
    shapes["refine.last.weight"] = (nout, ch, 1, 1)
    shapes["refine.last.bias"] = (nout,)
    return shapes


def shallow_refine_layout(state: Dict[str, torch.Tensor], *,
                          path: str = "") -> Optional[Dict[str, Any]]:
    """Describe the shallow refiner layout in a state dict, or None when it has none.

    Raises
    ------
    CheckpointError
        When the shallow marker tensor is present but the remaining refine.*
        tensors do not match the layout, so a damaged head is never dropped.
    """
    from ..core.errors import CheckpointError

    if not is_shallow_state(state):
        return None
    where = path or "<state dict>"
    keys = [str(k) for k in state if str(k).startswith(REFINE_PREFIX)]
    head = state.get("refine.last.weight")
    if head is None or head.ndim != 4:
        raise CheckpointError(
            f"{where}: refine.token_proj is present but refine.last.weight is missing, so "
            "the refinement head is not the R004 finetune_refine layout")
    nout = int(head.shape[0])
    if nout != 3:
        raise CheckpointError(f"{where}: shallow refiner predicts {nout} planes, expected 3")
    proj = state[SHALLOW_MARKER_KEY]
    if proj.ndim != 4 or int(proj.shape[2]) != 1 or int(proj.shape[3]) != 1:
        raise CheckpointError(f"{where}: refine.token_proj.weight is not a 1x1 projection")
    token_dim, ch = int(proj.shape[1]), int(proj.shape[0])
    expected = _shapes(token_dim, nout, ch)
    missing = sorted(set(expected) - set(keys))
    unexpected = sorted(set(keys) - set(expected))
    if missing or unexpected:
        raise CheckpointError(
            f"{where}: refine.* does not match the R004 finetune_refine layout "
            f"(missing={missing[:4]}, unexpected={unexpected[:4]})")
    wrong = sorted(k for k, shape in expected.items() if tuple(state[k].shape) != shape)
    if wrong:
        raise CheckpointError(
            f"{where}: refine.* shapes do not match the shallow layout: "
            + ", ".join(f"{k}{tuple(state[k].shape)}!={expected[k]}" for k in wrong[:4]))
    if ch % DEEP_GROUPS:
        raise CheckpointError(
            f"{where}: shallow refiner width {ch} is not a multiple of {DEEP_GROUPS}")
    return {"nout": nout, "token_dim": token_dim, "channels": ch,
            "capture_blocks": list(SHALLOW_BLOCKS), "n_tensors": len(expected)}


def shallow_state_problems(state: Dict[str, torch.Tensor], *, path: str = "") -> Optional[str]:
    """Why a state dict is not the supported shallow family, or None when it is."""
    layout = shallow_refine_layout(state, path=path)
    if layout is None:
        return "no shallow refine.* tensors"
    if layout["channels"] != SHALLOW_CH:
        where = path or "<state dict>"
        return (f"{where}: shallow refiner width {layout['channels']} is not the "
                f"R003 width {SHALLOW_CH} this encoder rebuilds")
    return backbone_state_problems(state, layout, path=path, label="shallow refiner")


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------
@encoders.register("cellpose_dino_shallow", aliases=("dino_shallow", "cpdino_shallow"),
                   family="cellpose", backbone="dino_vitl", model_family=SHALLOW_FAMILY)
class CellposeDINOShallowEncoder(CellposeDINODeepEncoder):
    """CPDINO backbone whose readout is refined by the R003 shallow refiner.

    Loading, dtype handling and the strict tensor check are inherited from the
    deep encoder; only the skeleton (and therefore the forward pass) differs.
    """

    name = "cellpose_dino_shallow"

    def build(self, *, seed: int = 0, with_marker: bool = False) -> nn.Module:
        """Construct the fp32 skeleton on the CPU (no weights, no downloads)."""
        if _CPDINO is None:
            raise RuntimeError(
                "the shallow refiner family needs cellpose >= 4.2 with dinov3 installed "
                "(pip install dinov3)")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            if seed:
                torch.random.default_generator.manual_seed(int(seed))
            net = ShallowRefinedCPDINO(model_name="vitl", ps=8, nout=3, bsize=self.net_bsize,
                                       dtype=torch.float32)
        net.refine = ShallowRefiner(1024, net.nout).to(device="cpu", dtype=torch.float32)
        net.deep_ch = SHALLOW_CH
        if with_marker:
            net.register_buffer("omni_reconstruction", torch.tensor([1.0]))
        return net

    def describe(self) -> Dict[str, Any]:
        data = super().describe()
        data["refiner_channels"] = self.load_info.get("channels", SHALLOW_CH)
        data["capture_blocks"] = list(SHALLOW_BLOCKS)
        return data


__all__ = [
    "SHALLOW_BLOCKS", "SHALLOW_CH", "SHALLOW_FAMILY", "SHALLOW_MARKER_KEY",
    "CellposeDINOShallowEncoder", "ShallowRefinedCPDINO", "ShallowRefiner",
    "is_shallow_state", "shallow_refine_keys", "shallow_refine_layout",
    "shallow_state_problems",
]
