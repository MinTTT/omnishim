# Models

The package does not ship weights. It reads ordinary Cellpose-4 checkpoints from the
directories you point it at - for the Moma_cellPose setup that is its `CPModels`
folder, which holds ~56 files (2x 26 MB legacy Cellpose-3 models and 54 Cellpose-4
networks of 0.6-1.2 GB).

## What a checkpoint is

A plain `torch.save` of a state dict. Everything needed for dispatch is inside it:

| key | meaning |
|---|---|
| `W2` | fixed pixel-shuffle matrix, `(nout*ps*ps, nout, ps, ps)`; `nout = W2.shape[0] / ps**2` |
| `encoder.*` | backbone weights; `encoder.cls_token` marks DINOv3 (feature dim 1024 = ViT-L, 768 = ViT-B), otherwise SAM ViT-L |
| `out.*` | readout conv (shape depends on nout) |
| `omni_reconstruction` | optional marker buffer: the weights were trained on Eikonal (omnipose) flow targets; value = tier |

`omnishim.checkpoints.detect_checkpoint(path)` turns that into a `ModelInfo`:

```python
ModelInfo(path=..., name=..., family="cellpose4", backbone="dino_vitl", nout=5,
          tier=3, is_omni=True, tagged=True, encoder="cellpose_dino_vitl",
          decoder="omnipose", size_bytes=...)
```

`inspect_checkpoint()` is the never-raising variant used by listings: unreadable or
Cellpose-3 files come back with `family="legacy_cellpose3"` and the reason in
`extra["error"]` instead of an exception.

## Naming convention

`<encoder>_<decoder>_<version>_<date>`, for example
`dino_omnipose_v3_20260912_s20260904` (DINOv3 backbone, Eikonal targets) or
`sam_cellpose_dev_20260904_s20260904` (SAM backbone, cellpose heat-flow targets).

Names are **hints only** - several checkpoints are dino-backed without saying so, and
`cellpose_cells_20250626` is 1.13 GB (fp32) while its siblings are 0.6 GB (bf16).
Use `omnishim models list --inspect` (or `inspect_checkpoint`) for the truth;
`list_models(inspect=False)` only fills encoder/decoder from the filename.

## Contents of the Moma_cellPose CPModels folder

`family` is empty for Cellpose-4 networks. Files under `models/` are the
`train_seg` outputs; the top level holds the older hand-placed checkpoints.

| name | encoder | decoder | nout | tier | size (GB) |
|---|---|---|---|---|---|
| `cellpose_cells_20250626` | cellpose_sam | cellpose | 3 | - | 1.13 |
| `cellpose_cells_20250715` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `cellpose_cells_20250716` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `cellpose_cells_20250716-2` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `cellpose_cells_20260524_v1` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `cellpose_cells_20260525` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `cellpose_cells_20260525` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `cellpose_cells_20260525_best` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `cellpose_sideGrooves_20250708-2` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `cellpose_sideGrooves_20250716` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `CP_20240722_channel_3` | legacy_cellpose3 | - | - | - | 0.02 |
| `CP_20240722_channel_4` | legacy_cellpose3 | - | - | - | 0.02 |
| `cpbase_cells_dev_20260816` | cellpose_sam | cellpose | 3 | - | 1.13 |
| `cpbase_cells_dev_20260816_best` | cellpose_sam | cellpose | 3 | - | 1.13 |
| `CPModel_cells_20240731_v3` | legacy_cellpose3 | - | - | - | 0.02 |
| `CPModel_cells_20240803_v1` | legacy_cellpose3 | - | - | - | 0.02 |
| `CPModel_cells_20240917_v1` | legacy_cellpose3 | - | - | - | 0.02 |
| `CPModel_cells_20240924_v1` | legacy_cellpose3 | - | - | - | 0.02 |
| `CPModel_cells_20240925_v1` | legacy_cellpose3 | - | - | - | 0.02 |
| `CPModel_cells_20240925_v2` | legacy_cellpose3 | - | - | - | 0.02 |
| `CPModel_cells_20240925_v3` | legacy_cellpose3 | - | - | - | 0.02 |
| `CPModel_cells_20240925_v4` | legacy_cellpose3 | - | - | - | 0.02 |
| `CPModel_cells_20240925_v5` | legacy_cellpose3 | - | - | - | 0.02 |
| `cpsam` | cellpose_sam | cellpose | 3 | - | 1.15 |
| `dino_cellpose_dev_20260904_s20260904` | cellpose_dino_vitl | cellpose | 3 | - | 1.13 |
| `dino_cellpose_dev_20260904_s20260904_best` | cellpose_dino_vitl | cellpose | 3 | - | 1.13 |
| `dino_cellpose_v2_20260912_s20260904` | cellpose_dino_vitl | cellpose | 3 | - | 1.13 |
| `dino_cellpose_v2_20260912_s20260904_best` | cellpose_dino_vitl | cellpose | 3 | - | 1.13 |
| `dino_omnipose_dev_20260904_s20260904` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `dino_omnipose_dev_20260904_s20260904_best` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `dino_omnipose_t21_dev_20260905_s20260904` | cellpose_dino_vitl | omnipose | 5 | 3 | 1.13 |
| `dino_omnipose_t21_dev_20260905_s20260904_best` | cellpose_dino_vitl | omnipose | 5 | 3 | 1.13 |
| `dino_omnipose_t2_dev_20260905_s20260904` | cellpose_dino_vitl | omnipose | 5 | 3 | 1.13 |
| `dino_omnipose_t2_dev_20260905_s20260904_best` | cellpose_dino_vitl | omnipose | 5 | 3 | 1.13 |
| `dino_omnipose_v2_20260912_s20260904_best_heatcorrupt` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `dino_omnipose_v2_20260912_s20260904_heatcorrupt` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `dino_omnipose_v3_20260912_s20260904` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `dino_omnipose_v3_20260912_s20260904_best` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `dino_omnipose_v3_ft20260922_221558_s20260904` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `dino_omnipose_v3_ft20260922_221558_s20260904_best` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `dino_omnipose_v3_ft20260923_000136_s20260904_best` | cellpose_dino_vitl | omnipose | 3 | 1 | 1.13 |
| `finetuned_model_GUV` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `omni_cells_dev_20260816` | cellpose_sam | omnipose | 3 | 1 | 1.13 |
| `omni_cells_dev_20260816_best` | cellpose_sam | omnipose | 3 | 1 | 1.13 |
| `sam_cellpose_dev_20260904_s20260904` | cellpose_sam | cellpose | 3 | - | 1.13 |
| `sam_cellpose_dev_20260904_s20260904_best` | cellpose_sam | cellpose | 3 | - | 1.13 |
| `sam_omnipose_dev_20260904_s20260904` | cellpose_sam | omnipose | 3 | 1 | 1.13 |
| `sam_omnipose_dev_20260904_s20260904_best` | cellpose_sam | omnipose | 3 | 1 | 1.13 |
| `sam_omnipose_t21_dev_20260905_s20260904` | cellpose_sam | omnipose | 5 | 3 | 1.14 |
| `sam_omnipose_t21_dev_20260905_s20260904_best` | cellpose_sam | omnipose | 5 | 3 | 1.14 |
| `sam_omnipose_t2_dev_20260905_s20260904` | cellpose_sam | omnipose | 5 | 3 | 1.14 |
| `sam_omnipose_t2_dev_20260905_s20260904_best` | cellpose_sam | omnipose | 5 | 3 | 1.14 |
| `SideGrooves_CPM_20260701` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `SideGrooves_CPM_20260701_best` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `SideGrooves_CPM_20260702` | cellpose_sam | cellpose | 3 | - | 0.57 |
| `SideGrooves_CPM_20260702_best` | cellpose_sam | cellpose | 3 | - | 0.57 |

The nine `CPModel_*` / `CP_*` files (26 MB each) are Cellpose-3 models. They are
listed but rejected with an explicit message - Cellpose 4 changed the architecture, so
they need retraining (or conversion) before they can be used here.

## The Fine-tuned Deep family (`cellpose4_deep`)

A checkpoint whose state dict carries an R004 refinement head (`refine.*`
tensors: four 1024->128 token projections, a fusion block, a 128-channel
dilated body and a 3-plane output conv) is not a plain Cellpose-4 network.
cellpose's own loader is `strict=False` and would silently drop those tensors,
so omnishim identifies the family from the **tensor keys** and loads it with its
own encoder:

```python
from omnishim.checkpoints import detect_checkpoint
from omnishim.catalog import find_model
info = detect_checkpoint(str(find_model("dino_omnipose_channel_deep_r001_20261108_s20260904")))
info.family     # 'cellpose4_deep'
info.encoder    # 'cellpose_dino_deep'
info.decoder    # 'omnipose'  (the marker buffer is present)
info.extra["refiner"]  # {'nout': 3, 'token_dim': 1024, 'channels': 128,
                       #  'capture_blocks': [6, 12, 18, 24], 'n_tensors': 30}
```

`cellpose_dino_deep` rebuilds the exact state-dict layout (a CPDINO ViT-L/16
with patch stride 8 plus the `DeepRefiner`) **without** the 1.2 GB public DINOv3
file and without network access, then loads every tensor strictly
(`omnishim.checkpoints.load_deep_state_dict`): identical key sets, identical
shapes, `strict=True`, every tensor verified equal afterwards, and the head must
be trained (non-zero `refine.last`). A missing, unexpected or reshaped tensor, or
any other `refine.*` layout, raises `CheckpointError` instead of loading a
half-network. The forward pass is the evaluation branch of the training forward
(no layer-dropout, patch projection read through `.data`), and the network is
inference-only.

`Segmenter.from_checkpoint`, `OmniCellposeModel(pretrained_model=...)` and
`omnishim.compat.moma.MoMaCellposeEngine` all load it with the Omnipose decoder;
on CUDA the network runs in BF16 like the published evaluator.

Model-matched channel parameters: `MoMaCellposeEngine.eval_channel_params`
resolves this family to diameter 30, cellprob_threshold 0, flow_threshold 0.4 and
min_size 15; every other channel checkpoint keeps `DEFAULT_CHANNEL_PARAMS`
(diameter 60, min_size 1000) when no parameters were passed. A non-empty explicit
dict is used as-is and always wins. An empty dict gets matched defaults only for
the deep family; legacy empty-dict paths retain the empty dict unchanged.

## Choosing weights

| goal | use |
|---|---|
| segment cells in mother-machine crops | `sam_omnipose_*` or `dino_omnipose_*` |
| best long-cell / filament behaviour | `dino_omnipose_v3_*` (tier 1) |
| tier-2 (predicted dist/bd) | `*_omnipose_t2_*`, `*_omnipose_t21_*` |
| reproduce a cellpose-only baseline | `sam_cellpose_*`, `cellpose_cells_*` |
| detect microfluidic channels / side grooves | `dino_omnipose_channel_deep_r001_20261108_s20260904` (default in moma_pipeline); legacy `cellpose_sideGrooves_*` for rollback |

`*_best` suffixes are training-time best-validation snapshots; they load identically.

## Search path and configuration

Model directories, in priority order:

1. the `models_dir=` argument (or `--dir` / `--models-dir`),
2. `OMNISHIM_MODEL_DIRS` (`os.pathsep`-separated),
3. `model_dirs` in `~/.omnishim/config.toml` (override the file with `OMNISHIM_CONFIG`),
4. conventional folders: `./CPModels`, `./models`, `../Moma_cellPose/CPModels`,
   `~/CPModels`, `~/.omnishim/models`.

Each directory is also searched one level down (`models/…`), so pointing at
`CPModels` finds both layouts.

```powershell
# persist a directory (writes ~/.omnishim/config.toml)
omnishim models add-dir "G:\python_code\Moma_cellPose\CPModels"
# or, per shell session
$env:OMNISHIM_MODEL_DIRS = "G:\python_code\Moma_cellPose\CPModels"
```

Name resolution: an existing path wins; otherwise the file name (or its
`models/…` relative name) is matched in the directories above, first match wins.

## Tagging a checkpoint you trained yourself

If you trained with Eikonal targets via `omnishim.targets` (or the reference project's
`omni_train_model.py`), tag the saved state dict so automatic dispatch picks the omnipose
decoder even when the file name says nothing:

```python
from omnishim.checkpoints import tag_checkpoint
tag_checkpoint("CPModels/my_new_model", tier=1)          # in place, idempotent
# or, when saving from a live network:
from omnishim.checkpoints import save_checkpoint
save_checkpoint(net, "CPModels/my_new_model", tier=1)
```

`build_net(..., mark_omni=True)` does this automatically for networks it creates.

## Building a network with a different channel count

```python
from omnishim.checkpoints import build_net

net, skipped = build_net(nout=5, backbone="dino_vitl",
                         init_from="CPModels/models/dino_omnipose_v3_20260912_s20260904")
# skipped = ["W2", "out.weight"] - the readout is re-initialised, the encoder is reused
```

## Memory notes

* Weights load as bfloat16 by default (`use_bfloat16=False` for fp32), so a 1.13 GB
  file occupies ~0.6 GB of RAM/VRAM.
* `detect_checkpoint` mmaps the file: it is safe to inspect a folder of
  multi-gigabyte checkpoints (56 files in ~4 s here) but the pages are cached by the OS.
* Model loading and release are explicit: `Segmenter.release()` /
  `MoMaCPM.release_models()`. The Moma pipeline needs this on consumer GPUs.
