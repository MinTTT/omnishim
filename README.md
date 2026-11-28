<div align="center">

# omnishim

**Foundation-model features. Shape-aware reconstruction. One segmentation API.**

2-D bacterial cell segmentation for mother-machine and agar-pad microscopy.

[![Python ≥ 3.10](https://img.shields.io/badge/Python-%E2%89%A5%203.10-3776AB)](<pyproject.toml>)
[![Version 0.6.0](https://img.shields.io/badge/Version-0.6.0-2a9d8f)](<pyproject.toml>)
[![BSD 3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-264653)](<LICENSE>)

[Why omnishim?](#why-omnishim) · [Benchmark](#benchmark) · [Quick start](#quick-start) · [Framework](#the-framework) · [Viewer](#viewer) · [Documentation](#documentation)

</div>

---

## Why omnishim?

**omnishim combines a fine-tuned DINOv3 ViT-L/16, multi-depth residual refinement,
and Omnipose Eikonal reconstruction.** Use the recommended deep cell model for
mother-machine crops and agar-pad fields—or bring your own checkpoint.

| Advantage | What it gives you |
|---|---|
| **Long cells stay whole** | Flow sinks sit along each cell's medial axis instead of a single point, so elongated bacteria are not cut in two. Of the longest annotated cells, omnishim fragmented or lost 2 of 18; fine-tuned Cellpose 3, 8. |
| **Foundation-model features + local detail** | Features from transformer blocks 6, 12, 18 and 24 feed a convolutional refiner alongside the image and tile predictions. |
| **Sharp masks, not just detections** | At IoU 0.90 — a boundary-precision threshold — mean AP is 0.787, against 0.746 for fine-tuned Cellpose 3 and 0.719 for fine-tuned Omnipose. |
| **One API, multiple model families** | Run refined DINOv3, Cellpose 4 SAM/DINOv3, and native Cellpose 3 or Omnipose U-Nets through `Segmenter`. |
| **Reliable checkpoint handling** | Tensor-based family detection, strict refined-head loading, hash-verified installation and versioned aliases with rollback history. |
| **From inference to annotation** | Python API, command-line prediction and a napari mask editor, with compatibility for [Moma_cellPose](https://github.com/MinTTT/Moma_cellPose). |

## Benchmark

**One cell model versus the bacterial baselines, measured the same way.** Every model below
was re-predicted by `omnishim` on the same **277 mother-machine validation images**
(2,085 annotated cells) and scored by one matcher, so the comparison no longer mixes
scoring implementations. The omnishim row is the registered deep cell model, R005.

![Mean average precision against the IoU threshold for five models. Omnishim deep (R005) and the two fine-tuned baselines stay near 0.9 up to an IoU of about 0.75; above that omnishim stays highest, reaching 0.787 at IoU 0.90 against 0.746 for fine-tuned Cellpose 3 and 0.719 for fine-tuned Omnipose. The published Cellpose 3 and Omnipose weights fall to 0.189 and 0.080 at IoU 0.90.](<docs/images/ap_by_iou.png>)

| Model | Fine-tuned on this dataset | AP@0.50 | AP@0.75 | AP@0.90 | Mean AP | Split or partial | Missed |
|---|:---:|---:|---:|---:|---:|---:|---:|
| **omnishim deep — R005** | yes | **0.927** | 0.890 | **0.787** | **0.868** | **3.0 %** | 2.2 % |
| Cellpose 3 `bact_phase` | yes | 0.921 | **0.893** | 0.746 | 0.853 | 3.1 % | 1.8 % |
| Omnipose `bact_phase` | yes | 0.917 | 0.881 | 0.719 | 0.839 | 3.5 % | **0.1 %** |
| Cellpose 3 `bact_phase`, published¹ | – | 0.740 | 0.695 | 0.189 | 0.541 | 4.3 % | 10.2 % |
| Omnipose `bact_phase`, published¹ | – | 0.516 | 0.327 | 0.080 | 0.308 | 26.2 % | 3.5 % |

**Reading the curve.** All three fine-tuned models agree to within a point up to IoU 0.75,
where detection is what matters. They separate as the threshold tightens: at IoU 0.90
omnishim is **+4.1 points** above fine-tuned Cellpose 3 and **+6.8 points** above fine-tuned
Omnipose. The published bacterial weights collapse early, to 0.19 and 0.08 at IoU 0.90.

¹ Published weights use their recorded validation-selected settings (Cellpose 3:
`cellprob_threshold=-4`).

### The advantage: long cells stay whole

Long, filamentous bacteria are where segmentation usually fails, because a flow field with a
single sink per cell cuts them in two.

![Two long mother-machine cells, each shown as a horizontal strip with every predicted mask in its own colour. A, a 225-pixel cell: omnishim covers it with one mask, while fine-tuned Cellpose 3 and fine-tuned Omnipose each cut it into two pieces (red and yellow). B, a 255-pixel cell: omnishim and fine-tuned Omnipose each cover it with one mask, while fine-tuned Cellpose 3 produces no mask on it at all.](<docs/images/long_cell_examples.png>)

Each predicted mask gets its own colour, so a cut cell shows up as two colours. Across all
116 annotated cells of at least 80 px, omnishim keeps a cell whole where fine-tuned Cellpose 3
splits or misses it **10** times (the reverse happens once), and where fine-tuned Omnipose
fails **7** times (the reverse twice). The two cells shown are the longest of those cases, so
they were picked for their outcome; they are not a random sample.

The chart below generalises this. Each annotated cell is classified from its overlap with the
prediction (split into ≥2 pieces, only partly covered, or missed entirely) and grouped by
annotated length.

![Two panels. Left, share of annotated cells that are split or only partly segmented, against cell length bins from 0-30 to 120+ pixels. All models rise with length; at 120+ pixels omnishim is 5.6 %, fine-tuned Cellpose 3 27.8 %, fine-tuned Omnipose 22.2 %, published Omnipose 61.1 % and published Cellpose 3 11.1 %. Right, share missed entirely; at 120+ pixels published Cellpose 3 loses 88.9 %, fine-tuned Cellpose 3 16.7 %, omnishim 5.6 % and fine-tuned Omnipose 0 %.](<docs/images/long_cells.png>)

**For the longest annotated cells (≥120 px, n = 18):** omnishim split or lost **2** of them,
fine-tuned Cellpose 3 **8**, fine-tuned Omnipose **4**, and the published Cellpose 3 weights
**16**. In the 80–120 px band (n = 98) omnishim fragments 11.2 % of cells with no misses,
against 13.3 % with one miss for fine-tuned Cellpose 3.

**The trade-off, stated plainly.** omnishim is not better everywhere: it misses more of the
smallest cells — 10.3 % of cells under 30 px, against 5.4 % for fine-tuned Cellpose 3 and
0.5 % for fine-tuned Omnipose — and in the 60–80 px band it splits slightly more (18.8 %
against 16.5 %). Its advantage is concentrated in the long cells and at strict overlap.

> **Evidence scope:** validation images, reused for checkpoint selection, so scores are
> optimistic estimates rather than held-out performance. One selected checkpoint per model,
> no uncertainty intervals, one training run each. The rows differ in initialization,
> training targets, loss and budget (100 epochs for omnishim, 300 for the baselines), so this
> is not an architecture-only comparison. Baselines were re-predicted through omnishim's
> native adapters, which are documented as not bit-identical to the original packages.

<details>
<summary><b>Method, settings and provenance</b></summary>

- **Metric.** AP at an IoU threshold is `TP / (TP + FP + FN)` per image, averaged over the
  271 images that contain cells. Mean AP averages AP@0.50, AP@0.75 and AP@0.90; the curve
  above reports nine thresholds from 0.50 to 0.90. This is the Cellpose-style detection
  score, **not COCO AP**.
- **Cells.** Split: at least two predictions each cover ≥20 % of the annotated cell. Partial:
  the largest overlap covers 20–70 % with ≥80 % purity. Missed: no prediction covers 20 %.
  Rates are pooled over annotated cells, not image means.
- **Inference.** One runtime, one matcher, diameter 30, flow threshold 0.4, minimum size 15,
  probability threshold 0 for every model except the published Cellpose 3 (`-4`). Declared
  deviation: the fine-tuned Cellpose 3 used its checkpoint's label-mean diameter in the
  original study; here it uses 30 px like every model, so these numbers are a uniform
  re-measurement, not a reproduction of the earlier tables.
- **Population.** 277 images of the current annotation snapshot. The older 274-image
  manifest cannot be scored end to end: nine of its files no longer exist on the lab storage.
- **Reproduce.** Score tables in `docs/images/ap_by_threshold.csv` and
  `docs/images/length_integrity.csv`; the figures come from
  `python -I tools/make_readme_figures.py`.

</details>

### Agar-pad validation — the same R005 model

| Validation fields | Annotated cells | AP@0.50 | AP@0.75 | AP@0.90 | Mean AP |
|---:|---:|---:|---:|---:|---:|
| 6 | 607 | 0.955 | 0.922 | 0.832 | **0.903** |

The baselines were **not evaluated on agar pads**, so this is a capability result, not a
cross-model comparison; it also comes from the earlier selection study, not from the uniform
re-measurement above.

<details>
<summary><b>Selection, weights and limitations</b></summary>

- R005 was trained for 100 epochs and selected from nine checkpoints by the equal-weight mean
  of mother-machine and agar-pad validation mean AP. Each fine-tuned baseline used its own
  package recipe for 300 epochs and selected one of 12 checkpoints.
- The agar-pad estimate rests on six fields from one experiment and has no held-out test.
- Group-disjoint splits are not experiment-disjoint, and annotation conventions changed
  between rounds.
- The [benchmark notes](<docs/BENCHMARK.md>) record identities, matcher, settings and
  limitations; [R007 methods](<tests/model_training/dino_omnipose_cellseg_all/METHODS_DINO_OMNIPOSE_CELLSEG_ALL_R007.md>)
  hold the protocol for the uniform re-measurement (local, not published).

</details>

## Quick start

### 1. Install

```bash
git clone https://github.com/MinTTT/omnishim.git
cd omnishim
python -m pip install -e .
# DINOv3 backbone code (required for the recommended deep model):
python -m pip install "git+https://github.com/facebookresearch/dinov3.git@6876159a11b4df116f30f667f8c9888617df0751"
# Optional napari viewer:
python -m pip install -e ".[viewer]"
```

Requires **Python ≥ 3.10** and `cellpose>=4.2,<5`. Install the `dinov3` package
when using DINOv3 backbones. Core dependencies are installed automatically;
see [package metadata](<pyproject.toml>). The optional `[native]` extra adds
Omnipose accelerators; built-in fallbacks are available.

### 2. Register your weights

**Research weights are not distributed through this repository or automatically downloaded.**
Use a checkpoint you already have, or obtain one separately from the project maintainers.
Register the containing folder:

```bash
omnishim models add-dir /path/to/CPModels
omnishim models list --inspect
omnishim models aliases --verify
```

The alias below must exist in your model folder. Without alias metadata, pass your
checkpoint's full path instead. The [benchmark notes](<docs/BENCHMARK.md#which-model-is-featured>)
pin the exact R005 filename and hash; see [model setup](<docs/MODELS.md#stable-aliases-and-updating-weights>).

### 3. Segment

```python
from cellpose import io
from omnishim import Segmenter

image = io.imread("image.tif")
seg = Segmenter.from_checkpoint("dino_omnipose_cell_deep")
out = seg.eval(
    image, diameter=30, cellprob_threshold=0.0,
    flow_threshold=0.4, min_size=15,
)
masks = out.mask  # integer instance labels; 0 = background
seg.release()
```

Or from the terminal:

```bash
omnishim predict image.tif -m dino_omnipose_cell_deep --diameter 30 -o image_masks.tif
# Add --cpu to run without CUDA.
```

CUDA is used when available. `--gpu` is a legacy boolean (`1` = CUDA, `0` = CPU),
not a device index; select a physical GPU with `CUDA_VISIBLE_DEVICES`.

## The framework

```text
Image → Encoder + learned head → Flow / foreground planes → Mask decoder → Instances
```

The recommended deep model uses the following paths:

![Architecture of the omnishim deep cell model: a DINOv3 ViT-L/16 encoder with feature taps at blocks 6, 12, 18 and 24 feeding a four-projection refiner with a 128-channel residual body, combined with a tile head into flow and foreground planes, then reconstructed by the Omnipose Eikonal decoder into int32 instance masks.](<docs/images/architecture.png>)

**The learned refiner is part of the encoder's image-to-planes path.** The mask decoder
is a separate reconstruction algorithm. Automatic loading follows the checkpoint's
family and reconstruction metadata; explicit overrides are for compatible experiments,
not a guarantee that arbitrary encoder/decoder pairs will work.

| Encoders | Mask decoders |
|---|---|
| Refined DINOv3: deep and shallow | Omnipose Eikonal reconstruction |
| Cellpose 4: SAM, DINOv3 ViT-L / ViT-B | Cellpose heat-flow dynamics |
| Native Cellpose 3 / Omnipose U-Nets | Native reconstruction adapters |

Native adapters are **2-D only**; unsupported 3-D or stitching requests fail explicitly.
Details and extension contracts are in [the architecture guide](<docs/ARCHITECTURE.md>)
and [native model guide](<docs/native_models.md>).

## Viewer

![omnishim's napari viewer displaying an agar-pad image and instance masks from a DINOv3 + Omnipose model. This screenshot illustrates the interface, not the R005 benchmark.](<docs/images/viewer.png>)

```bash
omnishim-viewer --images-dir path/to/images --models-dir path/to/CPModels --model dino_omnipose_cell_deep
```

Browse images, run a catalogued model, paint or correct masks, and save labels as
`<stem>_masks.tif`. **Auto** follows checkpoint metadata; loading and inference errors
are shown rather than silently substituting another model.

**Shortcuts:** `r` run · `n` new mask · `s` save · arrow keys browse.

<details>
<summary><b>More command-line tools</b></summary>

```text
omnishim info CHECKPOINT
omnishim encoders
omnishim decoders
omnishim models install SOURCE --name NAME --dir DIR --sha256 HEX --card CARD.json
omnishim data manifest DIR -o all.csv --hash
omnishim data verify MANIFEST
omnishim train --list-families
omnishim train --family FAMILY --train SOURCE --out DIR --valid SOURCE
omnishim select RUN_DIR --valid SOURCE
```

Use `omnishim --help` or a subcommand's `--help` for options. Versioned weights are
immutable; changing an alias is a separate, deliberate operation with a recorded reason.
For reproducible experiments, pin the versioned checkpoint rather than a moving alias.

</details>

## Documentation

| Guide | Start here for… |
|---|---|
| [Models](<docs/MODELS.md>) | Weight discovery, checkpoint formats, aliases and release records |
| [Benchmark notes](<docs/BENCHMARK.md>) | Comparison provenance, settings and scientific limitations |
| [Architecture](<docs/ARCHITECTURE.md>) | Component contracts and encoder/decoder extension points |
| [Native models](<docs/native_models.md>) | Cellpose 3 / Omnipose adapters, training and parity limits |
| [Moma compatibility](<docs/MOMA_COMPAT.md>) | Drop-in integration with the mother-machine pipeline |
| [Channel integration](<docs/CHANNEL_DEEP_INTEGRATION.md>) | Deep channel / side-groove model integration |

omnishim was extracted from [Moma_cellPose](https://github.com/MinTTT/Moma_cellPose)
and retains its legacy module imports. A local vendored `omnishim/` in that project
can shadow the installed package; see [compatibility notes](<docs/MOMA_COMPAT.md>).

<details>
<summary><b>Development and tests</b></summary>

The local pytest suite is not included in the public checkout. Where it is available:

```bash
python -m pytest tests -q
python -m pytest tests -q -m weights  # requires configured real checkpoints
```

The default suite is CPU-only and offline. Additional markers: `slow`, `gpu`,
`weights`, `viewer`. The documentation chart generator requires Matplotlib and runs
without loading models: `python -I tools/make_readme_figure.py`.

</details>

## Credits & license

omnishim is [BSD 3-Clause licensed](<LICENSE>). It builds on
[Cellpose](https://github.com/MouseLand/cellpose),
[Omnipose](https://github.com/kevinjohncutler/omnipose) and
[Meta's DINOv3](https://github.com/facebookresearch/dinov3).
Vendored sources retain their [upstream licenses](<src/omnishim/native/LICENSES/>);
model weights and backbones may have separate license terms.
