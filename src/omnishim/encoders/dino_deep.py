"""omnishim.encoders.dino_deep - CPDINO with the R004 "finetune_deep" refiner.

This encoder serves the Fine-tuned Deep channel model family: a Cellpose-4
DINOv3 ViT-L/16 network (patch stride 8, padding 4) whose final-token tile
output is corrected by a convolutional *DeepRefiner* that fuses four
normalized intermediate token maps.

The head is the R004 arm used by the cellseg_all / channelseg research runs:

    blocks 6,12,18,24 -> encoder.norm each -> 4 x (1024 -> 128) Conv1x1
    -> concat(512) -> Conv3x3 + GroupNorm(8) + GELU
    -> 4 x [Conv3x3(dilation 1,2,4,1) + GroupNorm(8) + GELU]  (128 ch)
    -> zero-initialized Conv1x1 -> 3 planes
    -> output = final-token tile + refine(grids, raw_channel0, tile)

Why a separate encoder: the refinement tensors are ordinary parameters named
refine.*. cellpose's BaseModel.load_model is strict=False, so it would silently
drop them and produce wrong masks. This module rebuilds the same state-dict
layout (DeepRefiner parameter names match the research source exactly) and loads
it strictly (see omnishim.checkpoints.load_deep_state_dict).

Inference only. The skeleton is constructed without the 1.2 GB public DINOv3
file and without network access: every tensor is replaced by the checkpoint, so
only the key set and shapes of the skeleton matter. Construction happens inside
torch.random.fork_rng so the caller's RNG state is untouched.

The forward pass is the evaluation branch of the training-time forward: no
layer-dropout, no RoPE jitter, patch projection read through .data (as in the
trained model), so it reproduces the published inference route.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.registry import encoders
from ..core.types import DEEP_FAMILY
from .base import Encoder

logger = logging.getLogger("omnishim.encoders.dino_deep")

try:  # cellpose >= 4.2 with the dinov3 package installed
    from cellpose.vit import CPDINO as _CPDINO
except Exception:  # pragma: no cover - dinov3/cellpose not installed
    _CPDINO = None

#: One-based indices of the transformer blocks whose normalized token maps feed
#: the refiner (R004 DEEP_BLOCKS).
DEEP_BLOCKS: Tuple[int, ...] = (6, 12, 18, 24)
#: Refiner width (R004 DEEP_CH).
DEEP_CH = 128
#: GroupNorm groups used by the refiner (R004 GroupNorm(8)).
DEEP_GROUPS = 8
#: Number of tokens dropped before the tile readout: 1 cls + 4 storage tokens.
PREFIX_TOKENS = 5
#: Dilations of the four full-resolution body convolutions (R004 body_dilations).
BODY_DILATIONS: Tuple[int, ...] = (1, 2, 4, 1)
#: Decoder seed offset of the R004 decoder RNG (seed + 1009).
DECODER_SEED_OFFSET = 1009
#: Prefix of every refinement tensor in the state dict.
REFINE_PREFIX = "refine."


def _block_run() -> List[int]:
    """Sequential module indices of the body conv/norm pairs.

    Each (Conv, GroupNorm, GELU) triple is appended, so the conv of step i sits
    at index 3*i and its norm at 3*i + 1 - the names the checkpoint stores.
    """
    return [3 * i for i in range(len(BODY_DILATIONS))]


class DeepRefiner(nn.Module):
    """Four-map token fusion plus a full-resolution residual body.

    Parameter names match the training source exactly, so a checkpoint of the
    finetune_deep arm loads without renaming.
    """

    def __init__(self, token_dim: int, nout: int, ch: int = DEEP_CH):
        super().__init__()
        self.token_projs = nn.ModuleList([nn.Conv2d(token_dim, ch, 1) for _ in DEEP_BLOCKS])
        self.fuse = nn.Sequential(nn.Conv2d(len(DEEP_BLOCKS) * ch, ch, 3, padding=1),
                                  nn.GroupNorm(DEEP_GROUPS, ch), nn.GELU())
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

    def forward(self, grids: List[torch.Tensor], raw: torch.Tensor,
                tile: torch.Tensor) -> torch.Tensor:
        if len(grids) != len(self.token_projs):
            raise ValueError("the deep refiner needs four normalized token grids")
        feat = self.fuse(torch.cat([proj(grid) for proj, grid in zip(self.token_projs, grids)],
                                   dim=1))
        feat = F.interpolate(feat, size=tile.shape[-2:], mode="bilinear", align_corners=False)
        return self.last(self.body(torch.cat([feat, raw, tile], dim=1)))


class _DeepRefinerNet:
    """Mixin implementing the finetune_deep eval forward on a CPDINO network."""

    #: Refiner width (reported by the encoder).
    deep_ch = DEEP_CH

    # -- token helpers ---------------------------------------------------
    @staticmethod
    def token_grid(tokens: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        """(B, HW, C) tokens -> (B, C, H, W)."""
        return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], *hw)

    def tile_from_tokens(self, tokens: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
        """Final-token tile output (the stock CPDINO readout, pixels at stride ps)."""
        y = self.out(tokens).reshape(tokens.shape[0], *hw, self.nout * self.ps ** 2)
        return F.conv_transpose2d(y.permute(0, 3, 1, 2), self.W2, stride=self.ps, padding=0)

    def prefix_tokens(self, patches: torch.Tensor) -> torch.Tensor:
        """Patch tokens preceded by the cls and storage tokens."""
        x = self.encoder.patch_embed.norm(patches.flatten(2).transpose(1, 2))
        return torch.cat([self.encoder.cls_token.expand(x.shape[0], -1, -1),
                          self.encoder.storage_tokens.expand(x.shape[0], -1, -1), x], dim=1)

    # -- forward ---------------------------------------------------------
    def eval_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Planes of shape (B, nout, H, W): final-token tile + learned correction."""
        proj = self.encoder.patch_embed.proj
        patches = F.conv2d(x, proj.weight.data[:, : x.shape[1]], bias=proj.bias.data,
                           stride=proj.stride, padding=proj.padding)
        hw = patches.shape[-2:]
        tokens = self.prefix_tokens(patches)
        grids: List[torch.Tensor] = []
        for index, block in enumerate(self.encoder.blocks, start=1):
            tokens = block(tokens, self.encoder.rope_embed(H=hw[0], W=hw[1]))
            if index in DEEP_BLOCKS:
                # encoder.norm is applied independently to every captured map
                grids.append(self.token_grid(self.encoder.norm(tokens)[:, PREFIX_TOKENS:], hw))
        tokens = self.encoder.norm(tokens)[:, PREFIX_TOKENS:]
        tile = self.tile_from_tokens(tokens, hw)
        return tile + self.refine(grids, x[:, :1], tile)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            raise RuntimeError(
                "the DeepRefiner network is inference-only (the trained forward "
                "includes layer-dropout and RoPE augmentation that training code "
                "must implement explicitly); call net.eval() first")
        planes = self.eval_forward(x)
        # cellpose's contract: the second output is a 256-wide style vector
        styles = torch.randn((x.shape[0], 256), device=x.device, dtype=planes.dtype)
        return planes, styles


if _CPDINO is not None:
    class DeepRefinedCPDINO(_DeepRefinerNet, _CPDINO):
        """CPDINO (ps=8, nout=3) whose readout is refined by a DeepRefiner."""
else:  # pragma: no cover - only reached without cellpose/dinov3
    class DeepRefinedCPDINO(_DeepRefinerNet, nn.Module):  # type: ignore[misc]
        """Placeholder so the module imports; building raises in build()."""


# ---------------------------------------------------------------------------
# state-dict layout of the family (identity detection and strict load)
# ---------------------------------------------------------------------------
def is_available() -> bool:
    """True when the CPDINO backbone can be constructed (cellpose + dinov3)."""
    return _CPDINO is not None


def refine_keys() -> List[str]:
    """Every refine.* tensor name of the deep layout."""
    names: List[str] = []
    for index in range(len(DEEP_BLOCKS)):
        names += [f"refine.token_projs.{index}.weight", f"refine.token_projs.{index}.bias"]
    names += ["refine.fuse.0.weight", "refine.fuse.0.bias"]
    names += ["refine.fuse.1.weight", "refine.fuse.1.bias"]
    for index in _block_run():
        names += [f"refine.body.{index}.weight", f"refine.body.{index}.bias",
                  f"refine.body.{index + 1}.weight", f"refine.body.{index + 1}.bias"]
    names += ["refine.last.weight", "refine.last.bias"]
    return names


def _shapes(token_dim: int, nout: int, ch: int) -> Dict[str, Tuple[int, ...]]:
    """Expected refine.* shapes for a given token width / output count."""
    shapes: Dict[str, Tuple[int, ...]] = {}
    for index in range(len(DEEP_BLOCKS)):
        shapes[f"refine.token_projs.{index}.weight"] = (ch, token_dim, 1, 1)
        shapes[f"refine.token_projs.{index}.bias"] = (ch,)
    shapes["refine.fuse.0.weight"] = (ch, len(DEEP_BLOCKS) * ch, 3, 3)
    shapes["refine.fuse.0.bias"] = (ch,)
    shapes["refine.fuse.1.weight"] = (ch,)
    shapes["refine.fuse.1.bias"] = (ch,)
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


def refine_layout(state: Dict[str, torch.Tensor], *, path: str = "") -> Optional[Dict[str, Any]]:
    """Describe the DeepRefiner layout in a state dict, or None when it has none.

    Raises
    ------
    CheckpointError
        When refine.* tensors are present but do not match the deep layout, so
        an unknown refinement head can never be dropped silently.
    """
    from ..core.errors import CheckpointError

    keys = [str(k) for k in state if str(k).startswith(REFINE_PREFIX)]
    if not keys:
        return None
    where = path or "<state dict>"
    head = state.get("refine.last.weight")
    if head is None or head.ndim != 4:
        raise CheckpointError(
            f"{where}: refine.* tensors are present but refine.last.weight is missing, so "
            "the refinement head is not the R004 finetune_deep layout this loader supports")
    nout = int(head.shape[0])
    if nout != 3:
        raise CheckpointError(f"{where}: deep refiner predicts {nout} planes, expected 3")
    proj = state.get("refine.token_projs.0.weight")
    if proj is None or proj.ndim != 4 or int(proj.shape[2]) != 1 or int(proj.shape[3]) != 1:
        raise CheckpointError(
            f"{where}: refine.token_projs.0.weight is missing or is not a 1x1 projection")
    token_dim, ch = int(proj.shape[1]), int(proj.shape[0])
    expected = _shapes(token_dim, nout, ch)
    missing = sorted(set(expected) - set(keys))
    unexpected = sorted(set(keys) - set(expected))
    if missing or unexpected:
        raise CheckpointError(
            f"{where}: refine.* does not match the R004 finetune_deep layout "
            f"(missing={missing[:4]}, unexpected={unexpected[:4]})")
    wrong = sorted(k for k, shape in expected.items() if tuple(state[k].shape) != shape)
    if wrong:
        raise CheckpointError(
            f"{where}: refine.* shapes do not match the deep layout: "
            + ", ".join(f"{k}{tuple(state[k].shape)}!={expected[k]}" for k in wrong[:4]))
    if ch % DEEP_GROUPS:
        raise CheckpointError(
            f"{where}: deep refiner width {ch} is not a multiple of {DEEP_GROUPS}")
    return {"nout": nout, "token_dim": token_dim, "channels": ch,
            "capture_blocks": list(DEEP_BLOCKS), "n_tensors": len(expected)}


def deep_state_problems(state: Dict[str, torch.Tensor], *, path: str = "") -> Optional[str]:
    """Why a refine.* state dict is not the supported family, or None when it is.

    Checks the backbone layout the forward pass assumes: a DINOv3 ViT-L/16 with
    patch stride 8, 24 blocks, one cls token and four storage tokens.
    """
    layout = refine_layout(state, path=path)
    if layout is None:
        return "no refine.* tensors"
    return backbone_state_problems(state, layout, path=path, label="deep refiner")


#: Transformer blocks of the DINOv3 ViT-L/16 backbone both refined families use.
VITL_BLOCKS = 24


def backbone_state_problems(state: Dict[str, torch.Tensor], layout: Dict[str, Any], *,
                            path: str = "", label: str = "refiner") -> Optional[str]:
    """Backbone checks shared by every refined family (deep and shallow).

    The refined forward passes assume a DINOv3 ViT-L/16 with patch stride 8,
    24 blocks, one cls token and four storage tokens, whose token width equals
    the refiner's input width. Returns a message, or None when the layout fits.
    """
    where = path or "<state dict>"
    if "encoder.cls_token" not in state:
        return f"{where}: {label} needs a DINOv3 encoder (no encoder.cls_token)"
    feat_dim = int(state["encoder.patch_embed.proj.weight"].shape[0])
    if feat_dim != layout["token_dim"]:
        return (f"{where}: refiner token width {layout['token_dim']} differs from the "
                f"encoder width {feat_dim}")
    if feat_dim != 1024:
        return f"{where}: {label} requires the ViT-L encoder (1024 tokens, got {feat_dim})"
    if tuple(state["encoder.patch_embed.proj.weight"].shape[-2:]) != (16, 16):
        return f"{where}: patch projection is not 16x16"
    blocks = {k.split(".")[2] for k in state
              if k.startswith("encoder.blocks.") and len(k.split(".")) > 2}
    if len(blocks) != VITL_BLOCKS:
        return (f"{where}: {label} expects the {VITL_BLOCKS}-block ViT-L encoder "
                f"(captures {layout.get('capture_blocks')}), but the encoder has "
                f"{len(blocks)} blocks")
    if tuple(state["encoder.cls_token"].shape[1:2]) != (1,):
        return f"{where}: expected exactly one cls token"
    storage = state.get("encoder.storage_tokens")
    if storage is None or tuple(storage.shape[1:2]) != (4,):
        return f"{where}: expected exactly four storage tokens"
    w2 = state.get("W2")
    if w2 is None or int(w2.shape[1]) != layout["nout"]:
        return f"{where}: W2 does not describe {layout['nout']} output planes"
    return None


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------
@encoders.register("cellpose_dino_deep", aliases=("dino_deep", "cpdino_deep"),
                   family="cellpose", backbone="dino_vitl", model_family=DEEP_FAMILY)
class CellposeDINODeepEncoder(Encoder):
    """CPDINO backbone whose readout is refined by the R004 DeepRefiner."""

    name = "cellpose_dino_deep"
    family = "cellpose"
    backbone = "dino_vitl"
    net_bsize = 256
    bsize = 384   # cellpose uses a larger inference tile for dino backbones

    def __init__(self, nout: int = 3, **kwargs: Any):
        super().__init__(nout=nout, **kwargs)
        if self.nout != 3:
            raise ValueError(
                f"{self.name} predicts exactly 3 planes (refined family), "
                f"got nout={self.nout}")
        self.load_info: Dict[str, Any] = {}

    # -- skeleton --------------------------------------------------------
    def build(self, *, seed: int = 0, with_marker: bool = False) -> nn.Module:
        """Construct the fp32 skeleton on the CPU (no weights, no downloads).

        The caller replaces every tensor with a checkpoint; only key names and
        shapes matter. torch.random.fork_rng keeps the caller's RNG state.
        """
        if _CPDINO is None:
            raise RuntimeError(
                "the DeepRefiner family needs cellpose >= 4.2 with dinov3 installed "
                "(pip install dinov3)")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            if seed:
                torch.random.default_generator.manual_seed(int(seed))
            net = DeepRefinedCPDINO(model_name="vitl", ps=8, nout=3, bsize=self.net_bsize,
                                    dtype=torch.float32)
        net.refine = DeepRefiner(1024, net.nout).to(device="cpu", dtype=torch.float32)
        net.deep_ch = DEEP_CH
        if with_marker:
            net.register_buffer("omni_reconstruction", torch.tensor([1.0]))
        return net

    # -- weights ---------------------------------------------------------
    def load_weights(self, net: nn.Module, path: str, device: Any = None) -> list:
        """Strictly load a DeepRefiner checkpoint; returns [] (nothing is skipped)."""
        from ..checkpoints import load_deep_state_dict, load_state_dict
        state = load_state_dict(path, device="cpu")
        try:
            load_deep_state_dict(net, state, path=path)
        finally:
            del state
        return []

    def construct(self, init_from: Optional[str] = None,
                  state: Optional[Dict[str, torch.Tensor]] = None,
                  seed: int = 0) -> Tuple[nn.Module, list]:
        """Build the skeleton, strictly load every tensor, then move to device/bf16.

        Order matters and follows the reference inference route: strict load
        while the network is still fp32 on the CPU, then a single cast to the
        requested dtype/device (which rounds the float32-stored tensors to BF16
        exactly like the published evaluator did).
        """
        if init_from is None and state is None:
            raise ValueError(f"{self.name} needs a checkpoint (init_from=...) to build")
        from ..checkpoints import load_deep_state_dict, load_state_dict

        own_state = state
        if own_state is None:
            own_state = load_state_dict(str(init_from), device="cpu")
        try:
            net = self.build(seed=seed, with_marker=("omni_reconstruction" in own_state))
            info = load_deep_state_dict(net, own_state, path=str(init_from or "<state dict>"))
        finally:
            del own_state
        net = net.to(device=self.device, dtype=self.dtype)
        net.dtype = self.dtype           # cellpose feeds inputs in net.dtype
        net.eval()
        self.net = net
        self.load_info = info
        return net, []

    def describe(self) -> Dict[str, Any]:
        data = super().describe()
        data["refiner_channels"] = self.load_info.get("channels", DEEP_CH)
        data["capture_blocks"] = list(DEEP_BLOCKS)
        return data


__all__ = [
    "BODY_DILATIONS", "DECODER_SEED_OFFSET", "DEEP_BLOCKS", "DEEP_CH",
    "DEEP_FAMILY", "DEEP_GROUPS", "PREFIX_TOKENS", "REFINE_PREFIX",
    "VITL_BLOCKS", "CellposeDINODeepEncoder", "DeepRefinedCPDINO", "DeepRefiner",
    "backbone_state_problems", "deep_state_problems", "is_available", "refine_keys",
    "refine_layout",
]
