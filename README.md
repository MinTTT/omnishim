# omnishim

Standalone 2-D cell segmentation for **native Cellpose 3 and Omnipose U-Nets** as
well as **Cellpose 4** DINO/SAM networks, with a pluggable **encoder / decoder**
architecture.

`omnishim` was extracted from the Moma_cellPose mother-machine
image pipeline so the segmentation machinery can be installed, tested and reused on
its own. It keeps the exact import surface of the vendored copy it replaces
(`omnishim.models`, `omnishim.flows`, `omnishim.masks`, ...), so an existing
Moma_cellPose environment keeps working after an editable install.

## Why

A network trained on **Eikonal flows** puts its sinks on the medial axis instead of a
single point per cell. Cellpose's heat-flow dynamics then fragment long filamentous
bacteria. Omnipose reconstruction (hysteresis foreground, divergence rescaling,
suppressed Euler integration, skeleton/DBSCAN clustering, flow-error QC) keeps them
whole. Measured on labelled mother-machine crops in this environment:

| encoder + decoder | masks matched | ground truth | recall |
|---|---|---|---|
| sam + **omnipose** | 31 | 31 | **1.000** |
| dino + **omnipose** | 31 | 31 | **1.000** |
| dino tier-2 + **omnipose** | 30 | 31 | 0.968 |
| sam + cellpose (cellpose-trained weights) | 30 | 31 | 0.968 |
| sam + **cellpose** (Eikonal weights) | 1 | 31 | 0.032 |

The last row is the point: same weights, wrong decoder, almost everything lost.

## Install

```powershell
# into the existing Moma_cellpose environment (cellpose 4.2.1.1 already there)
G:\miniconda3\envs\Moma_cellpose\python.exe -m pip install -e . --no-build-isolation

# or a normal install, for anyone who only wants the package
python -m pip install .
```

Requirements: Python >= 3.10, `cellpose>=4.2` (with `dinov3` for the DINOv3
backbone), `torch`, `numpy`, `scipy`, `scikit-image`, `fastremap`,
`numba`. The viewer needs `napari` + `magicgui` + a Qt binding
(`pip install "omnishim[viewer]"`).

## Quick start

```python
from omnishim import Segmenter

seg = Segmenter.from_checkpoint("sam_omnipose_dev_20260904_s20260904")
out = seg.eval(image, diameter=30, flow_threshold=0.4, cellprob_threshold=0.0)
masks = out.mask            # int32 label image, 0 = background
aux = out.aux[0]            # reconstruction diagnostics: dist, bd, iscell, bounds
```

`Segmenter.from_checkpoint` reads the checkpoint and picks the encoder and decoder the
weights were trained for: DINOv3 or SAM ViT-L backbone, Cellpose heat-flow or Omnipose
Eikonal targets, tier-1 (3 output channels) or tier-2 (5 channels, adds `dist`/`bd`).
It also loads native Cellpose 3 and Omnipose U-Nets, including fine-tuned weights:

```python
cp3 = Segmenter.from_checkpoint("baselines/cellpose3/bact_phase_cp3")
omni = Segmenter.from_checkpoint("baselines/finetuned/omni_finetuned_r002_epoch250")
masks = cp3.predict(image, diameter=30)   # native adapters are 2-D only
```

Native inference is 2-D; 3-D and stitching raise a clear error. Model names are
resolved against the catalog, and a missing absolute path is never retried as a
basename elsewhere.

### Find the weights

The catalog discovers checkpoints in `OMNISHIM_MODEL_DIRS` (`os.pathsep`-separated),
then `~/.omnishim/config.toml`, then conventional folders such as `./CPModels`:

```powershell
$env:OMNISHIM_MODEL_DIRS = "G:\python_code\Moma_cellPose\CPModels"
omnishim models add-dir "G:\python_code\Moma_cellPose\CPModels"   # persist it
omnishim models list --inspect
omnishim info sam_omnipose_dev_20260904_s20260904
```

```text
name                                          family     encoder            decoder            nout tier
sam_omnipose_dev_20260904_s20260904           cellpose4  cellpose_sam       omnipose              3    1
dino_omnipose_v3_20260912_s20260904           cellpose4  cellpose_dino_vitl omnipose              3    1
dino_omnipose_t2_dev_20260905_...             cellpose4  cellpose_dino_vitl omnipose              5    3
sam_cellpose_dev_20260904_...                 cellpose4  cellpose_sam       cellpose              3    -
baselines/cellpose3/bact_phase_cp3           cellpose3       unet_cellpose3     cellpose3_native      3    -
baselines/omnipose/bact_phase_omnitorch_0     omnipose        unet_omnipose      omnipose_native       4    -
```

A checkpoint carrying an R004 refinement head (`refine.*` tensors) is
reported as family `cellpose4_deep` and loaded by the `cellpose_dino_deep`
encoder, which rebuilds the DeepRefiner skeleton from the key layout and loads
every tensor strictly (no public DINOv3 file, no network). Its evaluation
parameters are matched to the model (diameter 30, min_size 15) rather than the
legacy channel defaults. See [docs/MODELS.md](docs/MODELS.md).

Native baselines live up to three levels below the model root
(`baselines/cellpose3/`, `baselines/omnipose/`, `baselines/finetuned/`). Their
U-Net family comes from the checkpoint or an explicit name convention, never from
file size. `omnishim models list --inspect` shows the exact metadata.

See [docs/native_models.md](docs/native_models.md) for the complete family matrix,
paths vs. catalog names, shared parameters and current parity limitations.

## The encode/decode framework

```text
image -> [ encoder ] -> planes (flow_y, flow_x, cellprob [, dist, bd])
                     -> [ decoder ] -> instance mask
```

Swap either half without touching the other:

```python
from omnishim import Segmenter

Segmenter.from_checkpoint(path, decoder="omnipose")   # Eikonal reconstruction
Segmenter.from_checkpoint(path, decoder="cellpose")   # heat-flow dynamics
Segmenter.from_checkpoint(path, encoder="cellpose_dino_vitl")
Segmenter.from_checkpoint(path, nout=5)               # rebuild a tier-2 head
```

List what is registered:

```powershell
omnishim encoders
omnishim decoders
```

### Adding an encoder

```python
from omnishim.core.registry import encoders
from omnishim.encoders.base import Encoder

@encoders.register("my_backbone", family="cellpose", backbone="sam_vitl")
class MyEncoder(Encoder):
    bsize = 256

    def build(self):
        net = MyNet(nout=self.nout)
        return net.to(self.device)
```

`split_output()` defaults to the Cellpose-4 layout (`[-3:-1]` = flows,
`[-1]` = cellprob, `[0:2]` = bd/dist for nout >= 5); override it if your network
orders channels differently.

### Adding a decoder

```python
from omnishim.core.registry import decoders
from omnishim.decoders.base import Decoder

@decoders.register("watershed", family="omnipose", tiers=(1,))
class WatershedDecoder(Decoder):
    def reconstruct(self, planes, ctx):   # planes: flows/cellprob/[dist,bd]
        ...                               # ctx: thresholds, niter, sizes, device
        return DecoderOutput(masks=masks)
```

Third-party packages can also expose components through the `omnishim.encoders` and
`omnishim.decoders` entry-point groups (entry-point name = component name).

## Viewer

![The omnishim napari viewer with dino_omnipose_v3 masks on a 2048 x 2048 agar-pad image](docs/images/viewer.png)

*`dino_omnipose_v3` (DINOv3 encoder + Omnipose decoder) on an agar-pad image: 100 objects in about 3 s on GPU.*

```powershell
omnishim-viewer --images-dir G:\path\to\images --models-dir G:\path\to\CPModels
# or
omnishim viewer
```

A napari application: browse an image folder, edit masks with the paint tool, save
them as `<stem>_masks.tif`, and segment the current image with any checkpoint in the
catalog. The engine selector offers `Auto`, `cellpose`, `omnipose`,
`cellpose3_native` and `omnipose_native`; Auto follows checkpoint metadata. Load and
inference failures are shown instead of silently swapping in another model.

`--model NAME_OR_PATH` preselects a catalog entry or an external checkpoint, and
`--diameter`, `--cellprob-threshold`, `--flow-threshold` and `--niter` set the
shared inference parameters (`--niter 0` = automatic). Keys: `n` new mask, `r` run
model, `s` save, arrow keys browse.

## Command line

```text
omnishim models list [--dir DIR] [--inspect] [--json]
omnishim models add-dir DIR
omnishim models dirs
omnishim info CHECKPOINT
omnishim encoders | decoders
omnishim predict IMAGE -m MODEL [-o mask.tif] [--decoder auto|omnipose|cellpose]
                 [--diameter D] [--cellprob-threshold T] [--flow-threshold T] [--niter N] [--cpu]
omnishim viewer [--images-dir DIR] [--models-dir DIR] [--model NAME] [--engine ENGINE]
omnishim data manifest DIR -o all.csv [--split 0.8 0.1 0.1] [--hash]
omnishim data verify MANIFEST
omnishim train --family FAMILY --train SOURCE --out DIR [--weights W] [--valid SOURCE]
omnishim train --list-families
omnishim select RUN_DIR --valid SOURCE
```

`omnishim --help` and each subcommand's `--help` describe the choices. Errors are
reported without a traceback and with a nonzero exit status. `--gpu` on `predict`
is a historical boolean (`1` = CUDA, `0` = CPU), not a device index; use
`CUDA_VISIBLE_DEVICES` to choose a physical GPU.

## Using it from Moma_cellPose

The package keeps the vendored import surface, so Moma_cellPose code that does
`from omnishim.models import OmniCellposeModel` or
`from omnishim.flows import masks_to_flows` resolves against the installed package.
`omnishim.compat.MoMaCellposeEngine` additionally reproduces the model-management half
of `MoMa_CPM` (`load_models` / `release_models` / `eval_images` /
`describe_models`). See [docs/MOMA_COMPAT.md](docs/MOMA_COMPAT.md).

Note: a local `omnishim/` folder inside the Moma_cellPose repository shadows the
installed package while you run from that repository root - that is normal Python
path order, not a bug.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - module map, data flow, design notes
- [docs/MODELS.md](docs/MODELS.md) - checkpoint format, catalog, which weights do what
- [docs/MOMA_COMPAT.md](docs/MOMA_COMPAT.md) - drop-in usage inside Moma_cellPose
- [docs/PORT_SPEC.md](docs/PORT_SPEC.md) - the internal interface contract the port was built against
- [docs/native_models.md](docs/native_models.md) - native CP3/Omnipose and CP4 usage, training CLI, verification and limitations

## Tests

```powershell
cd G:\python_code\omnishim
G:\miniconda3\envs\Moma_cellpose\python.exe -m pytest tests -q
# real checkpoints (slow, GPU or CPU):
$env:OMNISHIM_MODEL_DIRS = "G:\python_code\Moma_cellPose\CPModels"
G:\miniconda3\envs\Moma_cellpose\python.exe -m pytest tests -q -m weights
# headless native/CP4 viewer inference matrix (defaults to CPU):
G:\miniconda3\envs\Moma_cellpose\python.exe -m pytest tests/integration/test_native_viewer.py -q -s
```

Markers: `slow`, `gpu`, `weights` (needs `OMNISHIM_MODEL_DIRS`),
`viewer` (needs napari). The default selection is CPU-only and offline.

## Credits and license

BSD 3-Clause. The Eikonal flow machinery is adapted from
[Omnipose](https://github.com/kevinjohncutler/omnipose) (Kevin J. Cutler and
contributors). Networks, tile inference, checkpoint format and the model zoo come
from [Cellpose](https://github.com/MouseLand/cellpose) (Stringer et al.), with the
DINOv3 backbone from Meta AI.
