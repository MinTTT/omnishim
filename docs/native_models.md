# Native Cellpose 3, Omnipose and Cellpose 4 models

This page covers the user-facing path for **2-D inference** with the model families
omnishim can load: Cellpose 3 U-Nets, native Omnipose U-Nets, fine-tuned weights
from either family, and Cellpose 4 DINO/SAM networks. It also documents the shared
training CLI and the mask viewer's model handling.

> Scope: native inference is **2-D only** in this release. Native 3-D and
> stitching calls raise a clear error rather than producing a partial result.
> Loading is selected from checkpoint metadata, not from the file name.

## Model families and compatible commands

| family | examples in the local CPModels tree | decoder selected by Auto |
|---|---|---|
| Cellpose 3 U-Net | baselines/cellpose3/bact_phase_cp3, baselines/cellpose3/cyto3 | cellpose3_native |
| native Omnipose U-Net | baselines/omnipose/bact_phase_omnitorch_0 | omnipose_native |
| fine-tuned Cellpose 3 | baselines/finetuned/cp3_finetuned_r002_epoch250 | cellpose3_native |
| fine-tuned Omnipose | baselines/finetuned/omni_finetuned_r002_epoch250 | omnipose_native |
| Cellpose 4 DINO | models/dino_omnipose_v4_cellsegall_20261031_s20260904_best | omnipose |
| Cellpose 4 SAM | models/sam_omnipose_dev_20260904_s20260904_best | omnipose |

These are catalog names from the author's local checkpoint tree; omnishim does not
ship the weights. A model name is accepted anywhere a checkpoint is accepted.

### Paths and catalog names

- An existing file path is always used directly.
- A relative catalog name such as baselines/cellpose3/cyto3 selects exactly that file.
- A bare basename such as cyto3 is accepted only when it is unique in the search
  path. If two folders contain it, the error lists both candidates and asks for the
  relative name or an absolute path.
- A missing **absolute** path is reported as a missing file. It is not silently
  retried as a basename somewhere else in the catalog.
- Listing walks up to three levels below each model directory, so
  baselines/cellpose3/ and baselines/finetuned/ appear next to models/.
- U-Net families are recognised by explicit name conventions (for example cp3,
  cellpose3, omnitorch, omni_finetuned), **not by file size**. A small SAM
  checkpoint is still a SAM checkpoint.

Use --inspect when the distinction matters: it opens the checkpoint and reports
the actual family, backbone, decoder, nout and tier. `omnishim info MODEL` prints
the complete metadata as JSON.

```powershell
$env:OMNISHIM_MODEL_DIRS = "G:\python_code\Moma_cellPose\CPModels"
omnishim models list --inspect
omnishim info baselines/cellpose3/cyto3
```

## Command-line inference

```powershell
# Native Cellpose 3, model default diameter
omnishim predict crop.tif -m baselines/cellpose3/cyto3 -o masks.tif --cpu

# cyto3 has size_cyto3.npy beside it: diameter 0 estimates the size
omnishim predict crop.tif -m baselines/cellpose3/cyto3 --diameter 0

# Native Omnipose, automatic iteration count
omnishim predict crop.tif -m baselines/omnipose/bact_phase_omnitorch_0 --niter 0

# Fine-tuned weights are ordinary catalog entries
omnishim predict crop.tif -m baselines/finetuned/omni_finetuned_r002_epoch250

# Cellpose 4 DINO/SAM: Auto uses the checkpoint's own decoder
omnishim predict crop.tif -m models/dino_omnipose_v4_cellsegall_20261031_s20260904_best
```

--gpu 1 and --gpu 0 are a historical **boolean** switch, not a GPU index.
Select a physical device with CUDA_VISIBLE_DEVICES and use --cpu to force CPU.
Thresholds and iterations are shared across families; see the table below.

## Mask viewer

```powershell
omnishim-viewer --images-dir G:\path\to\images --models-dir G:\path\to\CPModels --model baselines/cellpose3/bact_phase_cp3 --engine Auto --cpu
# equivalent:
omnishim viewer --images-dir G:\path\to\images --models-dir G:\path\to\CPModels --model baselines/cellpose3/bact_phase_cp3 --engine Auto --cpu
```

The engine selector offers Auto, cellpose, omnipose, cellpose3_native and
omnipose_native. **Auto** follows the checkpoint. An explicit engine forces that
reconstruction and is never silently replaced. If loading or inference fails,
the status line and terminal show the original error; the current mask is not
overwritten.

--model preselects a checkpoint even when it is outside --models-dir; click
**Load Model** to load it. When an omnipose model is loaded, its automatic iteration
count is niter=0; an explicit --niter value is preserved.

### Different parameters per model

Models often need different settings. Change what the viewer shows from a script:

```python
from omnishim.viewer import ViewerConfig, build_viewer

app = build_viewer(ViewerConfig(images_dir="cells_mask"))
app.set_model_params(diameter=25, cellprob_threshold=-1, flow_threshold=0)  # others unchanged
app.get_model_params()
```

A bad value raises ValueError and changes nothing. The next **Run Model** uses the new
values; masks already shown are not recomputed. Diameter and Flow keep 6 decimals.

To set them automatically when a model is loaded, pass a JSON file. A key is a checkpoint
file name or path, and models that are not listed keep the values currently shown:

```json
{
  "cp3_finetuned_r002_epoch250": {"diameter": 30.016305923461914, "flow_threshold": 0.4},
  "dino_omnipose_v4_cellsegall_20261031_s20260904_best": {"diameter": 30, "niter": 0}
}
```

```powershell
omnishim-viewer --images-dir G:\path\to\images --model-params G:\path\to\model_params.json
```

These values replace the ones from --diameter, --flow and similar flags when that model is
loaded. You can still edit the fields afterwards.

### Headless inference

The same loader and LoadedModel.segment path used by the viewer can be checked
without Qt:

```python
import numpy as np
from omnishim.viewer import load_segmentation_model

image = np.asarray(...)                    # one 2-D grayscale array
loaded = load_segmentation_model(
    "baselines/cellpose3/cyto3", engine="Auto", gpu=False)
try:
    masks = loaded.segment(image, diameter=0, cellprob_threshold=0.0,
                           flow_threshold=0.4, niter=0)
finally:
    loaded.release()
```

load_segmentation_model is exported from omnishim.viewer, together with
LoadedModel. It resolves catalog names, reports a missing or incompatible model,
and returns masks with the same shape as the image.

## Shared inference parameters

| parameter | Cellpose 3 native | native Omnipose | Cellpose 4 DINO/SAM |
|---|---|---|---|
| diameter | positive rescales; omitted uses checkpoint default; 0 uses size_<name>.npy when present | positive rescales; omitted leaves the model default | model default when omitted |
| niter | 0 uses Cellpose's automatic rule | 0 means automatic (width-based estimate) | 0 uses Cellpose 4's automatic rule |
| cellprob_threshold | foreground threshold | forwarded as Omnipose's mask/distance threshold | foreground threshold |
| flow_threshold | flow-error rejection | flow-error rejection | flow-error rejection |

All four values reach the model through LoadedModel.segment. Negative iterations,
non-finite thresholds, non-2-D images and mask/image shape mismatches are rejected
before a mask is installed.

## Data and training commands

```powershell
# Pair images and masks into a group-splittable manifest
omnishim data manifest G:\path\to\dataset -o dataset.csv --hash --split 0.8 0.1 0.1

# Verify files against the manifest (nonzero exit on drift)
omnishim data verify dataset.csv

# Discover every training family and its recipe
omnishim train --list-families

# Resolve data, weights and recipe without starting training
omnishim train --family cellpose3 --train dataset.csv --valid dataset.csv --weights baselines/cellpose3/bact_phase_cp3 --out runs\cp3_smoke --dry-run

# Train, then score *_epoch_N checkpoints on the validation split
omnishim train --family cellpose3 --train dataset.csv --out runs\cp3 --weights baselines/cellpose3/cyto3 --select-best --device cuda:0
```

Families are cellpose3, omnipose, dino_omni, sam_omni, dino_cellpose and
sam_cellpose. CP3 and CP4 recipes require --weights; Omnipose may train from
scratch. --weights accepts a catalog name as well as a path. --dry-run validates
the split, weight lookup and every --set KEY=VALUE override before a run starts.
--select-best requires a nonempty validation set and applies to runs whose
checkpoints are named *_epoch_<n> (the CP3/Omnipose trainers).

The data module accepts folders or CSV manifests. It verifies image/mask hashes, snapshots the
bytes used by each run, rejects ambiguous pairings and invalid labels, and prevents samples,
physical files or groups crossing train/validation splits. Folder grouping strips frame tokens
by default; provide --group-regex when your naming convention differs.

Use --set KEY=VALUE to override a listed recipe. Both native trainers use their original
augmentation, targets, losses and optimizers. Native training uses the upstream two-channel,
2-D recipe; incompatible or incomplete starting weights are rejected. SAM requires bsize=256.
Omnipose follows its no-rescaling recipe and has no native validation-loss curve; --select-best
compares saved checkpoints by validation AP. DINO/SAM Eikonal training uses fixed-draw validation
and early stopping from the v4 workflow. All six families completed short real training runs;
these establish implementation correctness, not convergence or benchmark accuracy.

## Verified headless matrix

The integration test tests/integration/test_native_viewer.py ran once on GPU0 with
a 64 x 64 synthetic crop and loaded each model through load_segmentation_model and
LoadedModel.segment:

- native Cellpose 3 bact_phase_cp3;
- native Cellpose 3 cyto3 with diameter=0 and its size model;
- native Omnipose bact_phase_omnitorch_0;
- fine-tuned cp3_finetuned_r002_epoch250;
- fine-tuned omni_finetuned_r002_epoch250;
- Cellpose 4 DINO dino_omnipose_v4_cellsegall_*;
- Cellpose 4 SAM sam_omnipose_dev_*.

All seven cases loaded, inferred, returned an integer mask with the image shape,
and preserved the process-wide float32 matmul precision. This is an
interface/inference smoke test, **not** an accuracy or parity claim.

To repeat it:

```powershell
$env:OMNISHIM_MODEL_DIRS = "G:\python_code\Moma_cellPose\CPModels"
$env:OMNISHIM_VIEWER_TEST_GPU = "1"
$env:CUDA_VISIBLE_DEVICES = "0"
G:\miniconda3\envs\Moma_cellpose\python.exe -m pytest tests/integration/test_native_viewer.py -q -s
```

## Known limitations and parity status

- **2-D only.** Native adapters raise for 3-D or stitching; the viewer is a 2-D
  image/mask tool.
- **No silent fallback.** A native-load failure, or a failure of an explicitly
  requested decoder, is not retried with a stock Cellpose 4 model. The only
  compatibility loaders retained are for an inspected Cellpose 4 checkpoint and
  its own decoder.
- **Native inference parity passed:** eight arms × 229 images = **1,832/1,832 exact masks**
  against original packages on the same RTX 5090. This covers CP3 defaults, tuned settings,
  changed diameter, cyto3 size model, both fine-tuned checkpoints and Omnipose diameter changes.
  All 96 saved-plane comparisons and 96 decoder-only comparisons matched. CP3 temporarily uses
  highest matmul precision and restores the caller's policy; Segmenter serializes around it.
- **Training parity:** CP3 and deterministic Omnipose matched original batches, targets, losses,
  gradients, optimizer state and final weights in three-epoch fixtures. DINO/SAM Eikonal matched
  original batches, losses and each weight update in two-epoch fixtures; SAM gradient norms
  differed by at most 2.1e-11 because upstream CUDA interpolation backward is nondeterministic.
  Both stock heat-flow trainers completed two-epoch runs.
- **Omnipose geometry:** resample=False is explicitly unsupported. Masks preserve original shape,
  correcting upstream rounding differences of at most two pixels at bottom/right. Flow and
  diagnostic planes retain upstream geometry.
- **Native layouts:** residual four-stage 2-D U-Nets, CP3 three-plane head with diameter buffers,
  or Omnipose four-plane head. Ambiguous files and other U-Net architectures are rejected.
- The verified matrix is a smoke test. It does not assert object counts, recall or
  scientific equivalence.
- Cellpose 4 SAM is available when the installed Cellpose provides its SAM
  encoder; otherwise loading reports the dependency error.
