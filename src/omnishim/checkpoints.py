"""omnishim.checkpoints - Cellpose-4 checkpoint introspection and network building.

A checkpoint is a plain torch state dict saved by cellpose 4 (or by
omnishim.models.build_net). Four facts are needed to load one correctly:

* nout      = W2.shape[0] // ps**2, where W2 is the fixed pixel-shuffle matrix
              (3 channels for a plain cellpose/tier-1 head, 5 for a tier-2
              omnipose head that also predicts dist and bd),
* backbone  = DINOv3 (encoder.cls_token present) or SAM ViT-L otherwise,
* decoder   = which flow targets the weights were trained on. Omnipose
              (Eikonal) checkpoints carry a marker buffer, which survives
              net.save_model/load_state_dict and is ignored by stock cellpose,
* head      = plain readout, the R004 DeepRefiner ("finetune_deep") or the
              R003/R004 shallow refiner ("finetune_refine"). Both refined
              heads are recognized from their refine.* tensor names and need
              their own encoder (cellpose_dino_deep / cellpose_dino_shallow)
              plus a strict load: cellpose's own loader is strict=False and
              would drop the trained refinement.

Cellpose 3 and Omnipose U-Nets have no W2 and are told apart by their output head and stored
diameters; they load through omnishim.native. Anything else is rejected here with a clear message
instead of a cellpose stack trace.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from .core.errors import CheckpointError, ModelNotFoundError
from .core.types import (CELLPOSE4_FAMILIES, DEEP_FAMILY, REFINED_FAMILIES, SHALLOW_FAMILY,
                         TIER2_CHANNELS, ModelInfo)

logger = logging.getLogger("omnishim.checkpoints")

#: Marker buffer embedded in omni-trained checkpoints (value = tier).
OMNI_MARKER_KEY = "omni_reconstruction"

#: Encoder registry key of the DeepRefiner family (see omnishim.encoders.dino_deep).
DEEP_ENCODER = "cellpose_dino_deep"
#: Encoder registry key of the shallow refiner family (omnishim.encoders.dino_shallow).
SHALLOW_ENCODER = "cellpose_dino_shallow"
#: Refined family -> the only encoder that can load it.
REFINED_ENCODERS: Dict[str, str] = {DEEP_FAMILY: DEEP_ENCODER, SHALLOW_FAMILY: SHALLOW_ENCODER}
#: Parameter-name prefix of the R003/R004 refinement heads.
DEEP_REFINE_PREFIX = "refine."

#: Cellpose >= 4.2 exposes CPSAM/CPDINO in cellpose.vit; 4.0.x had only
#: cellpose.vit_sam.Transformer (CPSAM).
try:  # pragma: no cover - trivial import probe
    from cellpose.vit import CPSAM as _CPSAM_PROBE  # noqa: F401
    _CPDINO_PROBE = True
    CP_NEW_API = True
except ImportError:  # pragma: no cover - cellpose 4.0.x
    CP_NEW_API = False

#: backbone id -> encoder registry key
BACKBONE_ENCODERS: Dict[str, str] = {
    "sam_vitl": "cellpose_sam",
    "sam_vitb": "cellpose_sam",
    "dino_vitl": "cellpose_dino_vitl",
    "dino_vitb": "cellpose_dino_vitb",
}


# ---------------------------------------------------------------------------
# raw state dict helpers
# ---------------------------------------------------------------------------
def load_state_dict(path: str, device: Any = "cpu", mmap: bool = True) -> Dict[str, torch.Tensor]:
    """Load a checkpoint state dict (we use mmap for multi-GB files)."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        try:
            return torch.load(path, map_location=device, weights_only=True, mmap=mmap)
        except RuntimeError:
            if not mmap:
                raise
            # the older torch.save format cannot be memory-mapped
            return torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"could not read checkpoint {path}: {exc}") from exc


def backbone_from_state(state: Dict[str, torch.Tensor]) -> str:
    """Backbone id encoded in a state dict (mirrors cellpose.models.get_backbone)."""
    if "encoder.cls_token" in state:
        feat_dim = int(state["encoder.patch_embed.proj.weight"].shape[0])
        if feat_dim == 1024:
            return "dino_vitl"
        if feat_dim == 768:
            return "dino_vitb"
        return "dino_vitl"
    return "sam_vitl"


def nout_from_state(state: Dict[str, torch.Tensor]) -> Optional[int]:
    """Output channel count from the pixel-shuffle matrix shape."""
    w2 = state.get("W2")
    if w2 is None:
        return None
    ps = int(round(int(w2.shape[-1])))
    return int(w2.shape[0]) // (ps * ps)


def is_cellpose4_state(state: Dict[str, torch.Tensor]) -> bool:
    """True when the state dict matches the Cellpose-4 CPSAM/CPDINO layout."""
    return "W2" in state and any(k.startswith("encoder.") for k in state)


def has_refine_tensors(state: Dict[str, torch.Tensor]) -> bool:
    """True when the state dict carries an R003/R004 refinement head (refine.* params)."""
    return any(str(k).startswith(DEEP_REFINE_PREFIX) for k in state)


def refined_family_from_state(state: Dict[str, torch.Tensor]) -> Optional[str]:
    """Refined family named by the refine.* tensor keys, or None without a head.

    The shallow layout is recognized by refine.token_proj.* (and no deep-only
    tensors). Every other refine.* layout is attributed to the deep family, so
    an unknown or damaged head reaches the strict deep loader and fails loudly
    instead of being treated as a plain network.
    """
    if not has_refine_tensors(state):
        return None
    from .encoders.dino_shallow import is_shallow_state
    return SHALLOW_FAMILY if is_shallow_state(state) else DEEP_FAMILY


def refined_family_of_checkpoint(path: str) -> Optional[str]:
    """refined_family_from_state for a file (key probe; never raises)."""
    try:
        state = load_state_dict(path)
    except Exception as exc:  # unreadable file: let the real loader report it
        logger.debug("could not probe %s for refine tensors: %s", path, exc)
        return None
    return refined_family_from_state(state)


def is_deep_checkpoint(path: str) -> bool:
    """True when a file carries any refined head, deep or shallow (never raises).

    Kept under its historical name: callers use it to decide that a checkpoint
    must not reach a tolerant loader. refined_family_of_checkpoint() says which
    family it is. Cheap on the modern torch.save format (mmap), and no
    network/file access beyond the checkpoint itself.
    """
    return refined_family_of_checkpoint(path) is not None


def omni_flags_from_state(state: Dict[str, torch.Tensor], path: str,
                          nout: int) -> Tuple[bool, Optional[int]]:
    """(is_omni, tier) exactly as the Cellpose-4 branch of detect_checkpoint is rules."""
    tagged = OMNI_MARKER_KEY in state
    is_omni = tagged
    tier: Optional[int] = None
    if tagged:
        try:
            tier = int(state[OMNI_MARKER_KEY].reshape(-1)[0].item())
        except Exception:  # pragma: no cover - malformed marker
            tier = None
    if not is_omni and "omni" in os.path.basename(path).lower():
        # filename fallback for omni checkpoints saved before the marker existed
        is_omni = True
        tier = (nout - 2) if nout > 3 else 1
    if nout > 3 and not is_omni:
        # a >3-channel head only makes sense with omnipose auxiliary channels
        is_omni = True
        tier = nout - 2
    if is_omni and tier is None:
        tier = max(1, nout - 2)
    return bool(is_omni), tier


def deep_info_from_state(state: Dict[str, torch.Tensor], path: str) -> Optional[ModelInfo]:
    """Identity of a refined checkpoint (deep or shallow), else None.

    Name kept for backward compatibility; refined_info_from_state is an alias.
    The family is recognized from the tensor keys only: refine.token_proj.* is
    the R003/R004 shallow refiner (finetune_refine), anything else under
    refine.* must be the R004 DeepRefiner (finetune_deep). A refine.* layout
    that is not one of the supported ones raises instead of being dropped by a
    tolerant loader, so an unknown refinement head can never pass as a plain
    network.
    """
    family = refined_family_from_state(state)
    if family is None:
        return None
    if family == SHALLOW_FAMILY:
        from .encoders.dino_shallow import shallow_refine_layout as layout_of
        from .encoders.dino_shallow import shallow_state_problems as problems_of
        architecture = "cellpose4 dino_vitl + R003/R004 shallow refiner (finetune_refine)"
    else:
        from .encoders.dino_deep import deep_state_problems as problems_of
        from .encoders.dino_deep import refine_layout as layout_of
        architecture = "cellpose4 dino_vitl + R004 DeepRefiner (finetune_deep)"
    problems = problems_of(state, path=path)
    if problems is not None:
        raise CheckpointError(problems)
    layout = layout_of(state, path=path) or {}
    nout = int(layout.get("nout", 3))
    is_omni, tier = omni_flags_from_state(state, path, nout)
    extra: Dict[str, Any] = {
        "channels": list((TIER2_CHANNELS if nout >= 5 else ("flow_y", "flow_x", "cellprob"))),
        "refiner": layout,
        "refiner_parameters": int(sum(
            int(torch.as_tensor(v).numel()) for k, v in state.items()
            if str(k).startswith(DEEP_REFINE_PREFIX))),
        "architecture": architecture,
    }
    return ModelInfo(path=path, name=os.path.basename(path), family=family,
                     backbone="dino_vitl", nout=nout, tier=tier, is_omni=is_omni,
                     tagged=OMNI_MARKER_KEY in state, encoder=REFINED_ENCODERS[family],
                     decoder="omnipose" if is_omni else "cellpose",
                     size_bytes=os.path.getsize(path), extra=extra)


#: Clearer name for deep_info_from_state (it covers every refined family).
refined_info_from_state = deep_info_from_state


def unet_info_from_state(state: Dict[str, torch.Tensor], path: str) -> Optional[ModelInfo]:
    """Identity of a Cellpose 3 / Omnipose U-Net state dict, or None for anything else.

    Supported native checkpoints are residual, 2-D, four-stage [32,64,128,256] U-Nets.
    A four-channel head is Omnipose (flows, dist, bd). A three-channel head must store both
    Cellpose diameter buffers; otherwise its third plane is ambiguous and automatic loading
    refuses it. File names never decide the meaning of a plane.
    """
    head = state.get("output.2.weight")
    first = state.get("downsample.down.res_down_0.proj.1.weight")
    if head is None or first is None:
        return None
    if head.ndim != 4 or first.ndim != 4 or tuple(head.shape[1:]) != (32, 1, 1):
        raise CheckpointError(f"{path}: only 2-D residual U-Nets with 32-channel output features are supported")
    nout, nchan = int(head.shape[0]), int(first.shape[1])
    if nout not in (3, 4) or nchan < 1 or tuple(first.shape[2:]) != (1, 1):
        raise CheckpointError(f"{path}: unsupported U-Net head/input layout ({nout} outputs, {nchan} inputs)")
    name = os.path.basename(path)
    if nout == 3 and all(k in state for k in ("diam_mean", "diam_labels")):
        family, channels = "cellpose3", ("flow_y", "flow_x", "cellprob")
    elif nout == 4 and not any(k in state for k in ("diam_mean", "diam_labels")):
        family, channels = "omnipose", ("flow_y", "flow_x", "dist", "bd")
    else:
        raise CheckpointError(f"{path}: ambiguous native output layout; Cellpose 3 needs its diameter buffers, "
                              "and native Omnipose needs four output planes")
    for index, width in enumerate((32, 64, 128, 256)):
        key = f"downsample.down.res_down_{index}.proj.1.weight"
        weight = state.get(key)
        if weight is None or weight.ndim != 4 or weight.shape[0] != width:
            raise CheckpointError(f"{path}: unsupported or incomplete four-stage residual U-Net ({key})")
    extra: Dict[str, Any] = {"channels": list(channels), "nchan": nchan}
    for key in ("diam_mean", "diam_labels"):
        if key in state:
            extra[key] = float(state[key].reshape(-1)[0].item())
    return ModelInfo(path=path, name=name, family=family, backbone="unet", nout=nout,
                     is_omni=family == "omnipose",
                     encoder="unet_cellpose3" if family == "cellpose3" else "unet_omnipose",
                     decoder="cellpose3_native" if family == "cellpose3" else "omnipose_native",
                     size_bytes=os.path.getsize(path), extra=extra)


# ---------------------------------------------------------------------------
# checkpoint identity
# ---------------------------------------------------------------------------
def detect_checkpoint(path: str) -> ModelInfo:
    """Inspect a checkpoint (CPU, mmap) and return its identity.

    Raises
    ------
    CheckpointError
        When the file cannot be read or is not a Cellpose-4, Cellpose 3 or Omnipose network.
    """
    path = os.fspath(path)
    state = load_state_dict(path)
    if not is_cellpose4_state(state):
        unet = unet_info_from_state(state, path)
        if unet is not None:
            return unet
        raise CheckpointError(
            f"{path} is not a Cellpose-4 checkpoint (no W2/encoder weights) and not a "
            "Cellpose 3 or Omnipose U-Net.")
    deep = deep_info_from_state(state, path)
    if deep is not None:
        return deep
    nout = nout_from_state(state) or 3
    tagged = OMNI_MARKER_KEY in state
    is_omni, tier = omni_flags_from_state(state, path, nout)
    backbone = backbone_from_state(state)
    return ModelInfo(
        path=path,
        name=os.path.basename(path),
        family="cellpose4",
        backbone=backbone,
        nout=nout,
        tier=tier,
        is_omni=bool(is_omni),
        tagged=bool(tagged),
        encoder=BACKBONE_ENCODERS.get(backbone, "cellpose_sam"),
        decoder="omnipose" if is_omni else "cellpose",
        size_bytes=os.path.getsize(path),
        extra={"channels": list((TIER2_CHANNELS if nout >= 5 else ("flow_y", "flow_x", "cellprob")))},
    )


def inspect_checkpoint(path: str) -> ModelInfo:
    """Like detect_checkpoint but never raises: unsupported files get a row."""
    path = os.fspath(path)
    try:
        return detect_checkpoint(path)
    except CheckpointError as exc:
        state: Dict[str, torch.Tensor] = {}
        family = "unknown"
        try:
            state = load_state_dict(path, mmap=False)
            family = "legacy_cellpose3" if is_cellpose4_state(state) is False else "unknown"
        except Exception:
            family = "unknown"
        return ModelInfo(
            path=path,
            name=os.path.basename(path),
            family=family,
            size_bytes=os.path.getsize(path) if os.path.isfile(path) else 0,
            extra={"error": str(exc)},
        )


def tag_checkpoint(path: str, tier: int = 1) -> bool:
    """Embed the omni marker into a saved CP4 checkpoint (in place).

    Returns True when the marker was added, False when it was already there.
    """
    sd = torch.load(os.fspath(path), map_location="cpu", weights_only=True)
    if OMNI_MARKER_KEY in sd:
        return False
    sd[OMNI_MARKER_KEY] = torch.tensor([float(tier)])
    torch.save(sd, os.fspath(path))
    return True


# ---------------------------------------------------------------------------
# network building
# ---------------------------------------------------------------------------
def load_backbone_into_net(net: torch.nn.Module, path: str, device: Any = None) -> List[str]:
    """Load a checkpoint into net, skipping keys that do not fit.

    Readout layers (out.*, W2) legitimately differ when nout differs, and
    class/storage tokens differ across backbones; everything else must load.
    Returns the list of skipped keys.
    """
    state = torch.load(os.fspath(path), map_location=device or "cpu", weights_only=True)
    keys = list(state.keys())
    if keys and keys[0][:7] == "module.":
        state = {k[7:]: v for k, v in state.items()}
    state = {k: v for k, v in state.items() if k != OMNI_MARKER_KEY}
    own = net.state_dict()
    skipped = [k for k, v in state.items()
               if k not in own or own[k].shape != v.shape]
    refinement = [k for k in skipped if str(k).startswith(DEEP_REFINE_PREFIX)]
    if refinement:
        raise CheckpointError(
            f"{path}: this checkpoint carries a refinement head ({refinement[0]}, "
            f"{len(refinement)} tensors) that the network being built does not have. "
            f"Loading it here would silently drop the trained head; use the "
            f"{DEEP_ENCODER!r} or {SHALLOW_ENCODER!r} encoder (or "
            f"Segmenter.from_checkpoint, which selects the right one).")
    state = {k: v for k, v in state.items() if k not in skipped}
    net.load_state_dict(state, strict=False)
    return skipped


def load_deep_state_dict(net: torch.nn.Module, state: Dict[str, torch.Tensor],
                         *, path: str = "", verify: bool = True) -> Dict[str, Any]:
    """Load every tensor of a refined (deep or shallow) checkpoint into net, or raise.

    A refined checkpoint is not a superset of a plain network: the refinement head
    is part of the forward pass, so tolerating a mismatch would produce wrong
    masks instead of an error. This loader therefore requires

    * identical key sets (missing and unexpected keys both fail),
    * identical shapes,
    * strict=True loading,
    * every tensor equal to the stored value afterwards, and
    * a *trained* head (refine.last is not the zero initialization and at least
      one refine tensor differs from a freshly initialized one).

    Parameters
    ----------
    net:
        Rebuilt refined network (fp32 skeleton from the deep or shallow encoder).
    state:
        State dict read from the checkpoint.
    path:
        Source path, used in error messages only.
    verify:
        Compare every loaded tensor with the checkpoint afterwards (default).
    """
    where = path or "<state dict>"
    if not isinstance(state, dict) or not state:
        raise CheckpointError(f"{where}: not a state dict")
    keys = list(state.keys())
    if keys and str(keys[0])[:7] == "module.":
        state = {str(k)[7:]: v for k, v in state.items()}
    for key, value in state.items():
        if not torch.is_tensor(value):
            raise CheckpointError(f"{where}: {key} is not a tensor ({type(value).__name__})")
    own = net.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    if missing or unexpected:
        raise CheckpointError(
            f"{where}: checkpoint does not fit the refined network "
            f"(missing={missing[:6]}, unexpected={unexpected[:6]})")
    wrong = sorted(k for k, v in own.items() if tuple(state[k].shape) != tuple(v.shape))
    if wrong:
        raise CheckpointError(
            f"{where}: shape mismatch: "
            + ", ".join(f"{k}{tuple(state[k].shape)}!={tuple(own[k].shape)}" for k in wrong[:6]))
    # remembered before the load so an untrained head can be spotted
    fresh = {k: v.detach().cpu().clone() for k, v in own.items()
             if str(k).startswith(DEEP_REFINE_PREFIX)}
    net.load_state_dict({str(k): v for k, v in state.items()}, strict=True)
    after = net.state_dict()
    changed = 0
    for key, value in state.items():
        loaded = after[str(key)]
        if verify and not torch.equal(loaded.detach().cpu().to(value.dtype).float(),
                                      value.detach().cpu().float()):
            raise CheckpointError(f"{where}: tensor did not load exactly: {key}")
        if str(key) in fresh:
            changed += int(not torch.equal(fresh[str(key)].to(loaded.dtype), loaded.detach().cpu()))
    last = after.get(DEEP_REFINE_PREFIX + "last.weight")
    if last is None:
        raise CheckpointError(f"{where}: no refinement output layer after loading")
    if not bool(torch.count_nonzero(last.detach())):
        raise CheckpointError(
            f"{where}: refine.last.weight is still the zero initialization, so this is "
            "not a trained refined (deep or shallow) checkpoint")
    if fresh and not changed:
        raise CheckpointError(
            f"{where}: every refinement tensor equals a freshly initialized head")
    return {"path": os.fspath(path) if path else "", "n_tensors": len(state),
            "n_refine": len(fresh), "n_refine_changed_from_init": changed,
            "strict": True, "verified_equal": bool(verify)}


def encoder_key_for_backbone(backbone: str) -> str:
    """Map a backbone id onto the registered encoder implementing it."""
    if backbone in BACKBONE_ENCODERS:
        return BACKBONE_ENCODERS[backbone]
    if backbone.startswith("dino"):
        return "cellpose_dino_vitl"
    return "cellpose_sam"


def build_net(nout: int = 3, backbone: str = "sam_vitl", init_from: str = "cpsam",
              device: Any = None, use_bfloat16: bool = True,
              mark_omni: bool = True) -> Tuple[torch.nn.Module, List[str]]:
    """Construct a CPSAM/CPDINO network with a custom output channel count.

    Parameters
    ----------
    nout:
        3 for a tier-1 head (flowY, flowX, cellprob) or 5 for tier 2
        (adds bd and dist in front of the flows).
    backbone:
        "sam_vitl" (CPSAM family) or "dino_vitl"/"dino_vitb" (CPDINO).
    init_from:
        checkpoint (or cellpose zoo name) to initialise from; layers whose
        shape depends on nout are re-initialised.
    mark_omni:
        Register the reconstruction marker so the saved checkpoint is
        dispatched to the omnipose decoder later. Keep True for Eikonal
        targets, False for cellpose heat-flow targets.
    """
    from . import encoders as encoder_pkg   # noqa: F401  (registers the encoders)
    from .core.registry import encoders as encoder_registry

    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    device = torch.device(str(device))
    dtype = torch.bfloat16 if use_bfloat16 else torch.float32

    key = encoder_key_for_backbone(backbone)
    encoder = encoder_registry.create(key, nout=nout, dtype=dtype, device=device,
                                      backbone=backbone)
    net, skipped = encoder.construct(init_from=resolve_model_path(init_from))
    if mark_omni:
        tier = 1 if nout == 3 else max(1, nout - 2)
        net.register_buffer(OMNI_MARKER_KEY, torch.tensor([float(tier)]))
    return net, skipped


def resolve_model_path(name_or_path: str) -> str:
    """Resolve a filesystem path, an omnishim model name or a cellpose zoo name."""
    path = os.fspath(name_or_path)
    if os.path.exists(path):
        return path
    base = os.path.basename(path.rstrip("/\\"))
    try:
        from .catalog import find_model
        return str(find_model(base))
    except Exception:
        pass
    if CP_NEW_API:
        from cellpose.models import cache_model_path
        return cache_model_path(base)
    from cellpose.models import MODEL_DIR  # pragma: no cover - cellpose 4.0.x
    if base == "cpsam":
        from cellpose.models import cache_CPSAM_model_path
        cache_CPSAM_model_path()
    return os.path.join(str(MODEL_DIR), base)


def describe_checkpoint(path: str) -> Dict[str, Any]:
    """Human-readable identity dict (never raises)."""
    return inspect_checkpoint(path).as_dict()


def save_checkpoint(net: torch.nn.Module, path: str, tier: Optional[int] = None) -> str:
    """Save a network's state dict, optionally embedding the omni marker."""
    state = {k: v for k, v in net.state_dict().items()}
    if tier is not None:
        state[OMNI_MARKER_KEY] = torch.tensor([float(tier)])
    torch.save(state, os.fspath(path))
    return os.fspath(path)


__all__ = [
    "BACKBONE_ENCODERS", "CELLPOSE4_FAMILIES", "CP_NEW_API", "DEEP_ENCODER",
    "DEEP_FAMILY", "DEEP_REFINE_PREFIX", "OMNI_MARKER_KEY", "REFINED_ENCODERS",
    "REFINED_FAMILIES", "SHALLOW_ENCODER", "SHALLOW_FAMILY", "TIER2_CHANNELS",
    "CheckpointError", "ModelNotFoundError",
    "backbone_from_state", "build_net", "deep_info_from_state", "describe_checkpoint",
    "detect_checkpoint", "encoder_key_for_backbone", "has_refine_tensors",
    "inspect_checkpoint", "is_cellpose4_state", "is_deep_checkpoint",
    "load_backbone_into_net", "load_deep_state_dict", "load_state_dict",
    "nout_from_state", "omni_flags_from_state", "refined_family_from_state",
    "refined_family_of_checkpoint", "refined_info_from_state", "resolve_model_path",
    "save_checkpoint", "tag_checkpoint",
]
