# Architecture

## One pipeline, two swappable halves

```text
                    +---------------------+      +----------------------+
  image (H x W) --> |  ENCODER            | ---> |  DECODER             | --> mask (H x W) int32
                    |  image -> planes    |      |  planes -> instances  |
                    +---------------------+      +----------------------+
                       cellpose_sam                omnipose   (Eikonal)
                       cellpose_dino_vitl          cellpose   (heat flow)
                       cellpose_dino_vitb          <your decoder>
```

Planes are the contract between the halves:

| plane | shape | meaning |
|---|---|---|
| `flow_y`, `flow_x` | (2, Ly, Lx) | unit flow vectors; magnitude x5 is a training-loss convention only |
| `cellprob` | (Ly, Lx) | foreground logits |
| `dist` | (Ly, Lx) | signed-ish distance field (tier 2 checkpoints only) |
| `bd` | (Ly, Lx) | boundary field (tier 2 checkpoints only) |

Encoders always emit `(batch, ...)`-stacked planes; the pipeline slices one image at a
time before reconstruction, matching cellpose's own per-image loop.

## Module map

| module | role |
|---|---|
| `omnishim.__init__` | lazy package exports (`import omnishim` does not import torch) |
| `omnishim.core.types` | `ModelInfo`, `DecoderOutput`, `SegmentationOutput`, channel layout constants |
| `omnishim.core.registry` | `Registry`; `encoders` / `decoders` instances; entry-point plugin loading |
| `omnishim.core.errors` | `OmnishimError`, `CheckpointError`, `ModelNotFoundError`, `UnknownComponentError` |
| `omnishim.checkpoints` | state-dict introspection, omni marker, `build_net`, path resolution |
| `omnishim.catalog` | model directory discovery, listing, name resolution, user config |
| `omnishim.encoders.*` | `Encoder` base class + SAM/DINO implementations |
| `omnishim.decoders.*` | `Decoder` base class + `ReconstructContext`, omnipose and cellpose decoders |
| `omnishim.pipeline` | `Segmenter`: checkpoint -> encoder+decoder -> `eval()` |
| `omnishim.models` | `OmniCellposeModel` (CellposeModel subclass) + legacy re-exports |
| `omnishim.compat.*` | engines, MoMa_cellPose wrapper, legacy import surface |
| `omnishim.viewer.*` | napari application (no import-time GUI side effects) |
| `omnishim.cli` | `omnishim` command line |
| `omnishim.utils/fields/affinity/flows/steps/masks/targets/augment` | vendored Omnipose numerics |
| `omnishim.flowgen` | offline Eikonal flow-target generation (`<stem>_flows.tif`) for cellpose training |
| `omnishim.masks.compute_masks` | the Eikonal reconstruction itself (what the omnipose decoder calls) |

## Contracts

### Encoder (`omnishim.encoders.base.Encoder`)

```python
class Encoder:
    name: ClassVar[str]              # registry key
    family: ClassVar[str]            # "cellpose"
    backbone: ClassVar[str]          # "sam_vitl" | "dino_vitl" | "dino_vitb"
    bsize: ClassVar[int]             # inference tile size for run_net

    def __init__(self, nout=3, *, dtype=torch.bfloat16, device=None, backbone=None)
    def build(self) -> nn.Module
    def load_weights(self, net, path, device=None) -> list[str]   # skipped keys
    def construct(self, init_from=None) -> (net, skipped)
    def split_output(self, yf) -> {"flows", "cellprob", ["dist", "bd"]}
```

`build()` must return a network on `self.device`; `load_weights()` tolerates
shape mismatches in the readout (that is how `nout=5` heads are built from a
`nout=3` checkpoint).

### Decoder (`omnishim.decoders.base.Decoder`)

```python
class Decoder:
    name, family, tiers, requires_dist, default_params
    def __init__(self, **params)
    def reconstruct(self, planes: dict, ctx: ReconstructContext) -> DecoderOutput
    def with_params(self, **params) -> Decoder      # copy, never mutates the original
```

`ReconstructContext` carries the per-call knobs: `cellprob_threshold`,
`flow_threshold`, `niter`, `min_size`, `max_size`, `nclasses`,
`tier`, `device`. Reusable settings live in `self.params`.

### Segmenter

`from_checkpoint()` runs this decision table:

| checkpoint property | outcome |
|---|---|
| `family != "cellpose4"` (CP3 weights) | `CheckpointError` with a conversion hint |
| `backbone` = `sam_vitl` | encoder `cellpose_sam` |
| `backbone` = `dino_vitl/dino_vitb` | encoder `cellpose_dino_vitl/vitb` |
| omni marker / name hint / nout > 3 | decoder `omnipose` |
| no marker | decoder `cellpose` |
| `nout` >= 5 | tier-2 planes (`dist`, `bd`) + tier-2 reconstruction |

An explicit `decoder=` / `encoder=` argument overrides the table.

## Design notes and gotchas

1. **Cellpose 4 `eval()` returns three values**, `(masks, flows, styles)` - the
   `diams` of cellpose 3 is gone. `SegmentationOutput` unpacks as four (with
   `diams=None`) so old unpacking code keeps working; `Segmenter` accepts either.

2. **`niter` means different things.** Cellpose dynamics integrate a fixed
   `200/rescale` steps; omnipose estimates the step count from the object width
   (the `dist` field) unless told otherwise. `Segmenter` maps the generic
   `niter` to `omni_niter` for omnipose decoders (the same mapping
   `MoMa_CPM.eval_images` performs) and leaves `None` alone so the width-based
   estimate is used.

3. **The omni marker is a buffer, not metadata.** `omnishim.checkpoints.tag_checkpoint`
   inserts `omni_reconstruction = tier` into the state dict. It survives
   `save_model`/`load_state_dict`, is invisible to stock cellpose (strict=False) and
   lets `detect_checkpoint` dispatch without a sidecar file.

4. **Tier semantics.** `nout = 2 + tier`: tier 1 predicts flows+cellprob and derives a
   distance field by EDT of the hysteresis foreground; tier 2 predicts `dist`/`bd`
   directly. `omnipose` declares `tiers=(1,2,3)`; `cellpose` declares `(1,)`
   and the pipeline warns (but proceeds) on a mismatch.

5. **`foreground` ablation.** On tier-2 checkpoints the omnipose decoder can take its
   hysteresis seed from the predicted `dist` (default, paper-faithful) or from
   `cellprob` (`OmniposeDecoder(foreground="cellprob")`), which is how the two
   foreground sources can be compared without touching the network.

6. **Decoder swap is meaningful, not cosmetic.** Eikonal-trained weights reconstructed
   with cellpose dynamics collapse (recall 0.032 vs 1.000 on labelled crops). The
   framework exists so that experiment is one keyword away, not so both decoders are
   interchangeable in quality.

7. **CPU/GPU.** `Segmenter.from_checkpoint(path, gpu=None)` uses CUDA when available.
   `release()` drops the model and empties the cache; `OmniCellposeModel` supports
   2D only (3D/stitching raise `NotImplementedError`).

8. **Import cost.** `import omnishim` is cheap: torch/cellpose are imported by the
   registry's lazy built-in loader the first time an encoder or decoder name is
   actually needed, which keeps the CLI responsive.

## Validation

`tests/unit` covers the numerics (26 tests, ported from the reference project),
checkpoint/catalog/pipeline/decoder contracts. `tests/integration/test_weights_matrix.py`
(`-m weights`) loads real checkpoints, checks the detected tier, runs inference and
asserts ground-truth recall >= 0.9 on labelled crops when `OMNISHIM_TEST_DATA` is
available.
