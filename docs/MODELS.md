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

Released research checkpoints use the longer form
`<encoder>_<decoder>_<task>_<arm>_<round>[_<variant>]_<date>_s<seed>`, for example
`dino_omnipose_cell_deep_r005_mm2048agar34_20261115_s20260904`: task `cell` or `channel`,
arm `deep` or `shallow`, round `r004`/`r005`, variant = the training population
(`n2048` mother-machine images; `mm2048agar34` = 2,048 mother-machine + 34 agar-pad
FOVs), the selection date (Asia/Singapore) and the training seed. Versioned files are never
overwritten; a **stable alias** (`dino_omnipose_cell_deep`) points at the current
version (see [Stable aliases and updating weights](#stable-aliases-and-updating-weights)).
Epoch, precision, scores and release status are kept out of names; they live in the
`<name>.model_card.json` sidecar.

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
| `models/dino_omnipose_cell_deep_r006_mm2071agar55_20261119_s20260904` | cellpose_dino_deep | omnipose | 3 | 1 | 0.61 |
| `models/dino_omnipose_cell_deep_r005_mm2048agar34_20261115_s20260904` | cellpose_dino_deep | omnipose | 3 | 1 | 0.61 |
| `models/dino_omnipose_cell_deep_r004_n2048_20261107_s20260904` | cellpose_dino_deep | omnipose | 3 | 1 | 0.61 |
| `models/dino_omnipose_cell_shallow_r004_n2048_20261107_s20260904` | cellpose_dino_shallow | omnipose | 3 | 1 | 0.61 |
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

## Refined families (`cellpose4_deep`, `cellpose4_shallow`)

A checkpoint whose state dict carries an R003/R004 refinement head (`refine.*`
tensors) is not a plain Cellpose-4 network. cellpose's own loader is
`strict=False` and would silently drop those tensors, so omnishim identifies the
family from the **tensor keys** (never the file name) and loads it with its own
encoder:

| family | refine.* keys | head | encoder |
|---|---|---|---|
| `cellpose4_deep` (R004 `finetune_deep`) | `token_projs.0-3`, `fuse.*`, `body.*`, `last.*` (30 tensors) | blocks 6/12/18/24 -> 4 x 1024->128, fusion, 128-ch dilated body | `cellpose_dino_deep` |
| `cellpose4_shallow` (R003/R004 `finetune_refine`) | `token_proj`, `body.*`, `last.*` (20 tensors) | block 24 -> 1024->48, 48-ch dilated body | `cellpose_dino_shallow` |

Both refine the final-token tile output (`tile + refine(...)`) of a DINOv3
ViT-L/16 with patch stride 8, and both predict flow_y, flow_x, cellprob with the
Omnipose marker. Any other `refine.*` layout, including a mix of shallow and deep
names, raises `CheckpointError`.

### Fine-tuned Deep (`cellpose4_deep`)

Four 1024->128 token projections, a fusion block, a 128-channel dilated body and
a 3-plane output conv:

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
resolves both refined families to diameter 30, cellprob_threshold 0,
flow_threshold 0.4 and min_size 15; every other channel checkpoint keeps
`DEFAULT_CHANNEL_PARAMS` (diameter 60, min_size 1000) when no parameters were
passed. A non-empty explicit dict is used as-is and always wins. An empty dict
gets matched defaults only for the refined families; legacy empty-dict paths
retain the empty dict unchanged.

### Fine-tuned shallow (`cellpose4_shallow`)

`cellpose_dino_shallow` (`omnishim/encoders/dino_shallow.py`) rebuilds the R003
refiner with its original parameter names (`ShallowRefiner` = the research
`arms_r004.Refiner`): the final normalized token map of block 24 goes through a
1024->48 Conv1x1, is upsampled bilinearly and concatenated with raw channel 0 and
the 3 tile planes, then four Conv3x3 + GroupNorm(8) + GELU layers (dilations
1, 2, 4, 1) and a 3-plane Conv1x1. Loading is the same strict route as the deep
family (`load_deep_state_dict`: identical keys and shapes, every tensor verified,
trained head required), the forward is the eval branch of the R004
`forward_finetune`, and the network is inference-only.

```python
info = detect_checkpoint(str(find_model("dino_omnipose_cell_shallow")))
info.family     # 'cellpose4_shallow'
info.encoder    # 'cellpose_dino_shallow'
info.extra["refiner"]  # {'nout': 3, 'token_dim': 1024, 'channels': 48,
                       #  'capture_blocks': [24], 'n_tensors': 20}
```

Verification (2026-11-15, RTX 5090, torch 2.8): for both installed R004 cell
models, the omnishim network and the research route (`CPDINO` +
`arms_finetune.apply_arm` + `strict_load_arm`) give bit-identical outputs
(max |difference| 0.0) and identical masks on all 274 pinned R004 validation
images. Evidence: `tests/model_training/dino_omnipose_cellseg_all/runs/r004_install/`.

## R004 cell models (installed 2026-11-15)

One checkpoint per architecture, from the 2,048-image R004 runs
(`REPORT_R004.md`, 4.3.0/4.4.0). For each arm, the seed with the higher selected
validation VALID_MAP was installed; the epoch is the one selected in that run.

| stable alias | versioned file (in `CPModels/models/`) | family | SHA-256 | run, epoch | VALID_MAP (AP50 / AP75 / AP90) |
|---|---|---|---|---|---|
| `dino_omnipose_cell_deep` (**until 2026-11-17**, now R005) | `dino_omnipose_cell_deep_r004_n2048_20261107_s20260904` | cellpose4_deep | `708cd2860724984ef69e002207d0cd54763855aac7ebb7fd157491ce4edc9835` | finetune2048bf16_deep_s20260904, 79 | 0.8887 (0.9477 / 0.9173 / 0.8010) |
| `dino_omnipose_cell_shallow` | `dino_omnipose_cell_shallow_r004_n2048_20261107_s20260904` | cellpose4_shallow | `14ceef69cab119deaf6b6dee29da80b4e13ce271b983e9c81f77ee761a5874a4` | finetune2048bf16_refine_s20260904, 79 | 0.8773 (0.9300 / 0.9022 / 0.7995) |

Not chosen: deep seed 20260905 (epoch 39, 0.8843) and shallow seed 20260905
(epoch 99, 0.8752). Recomputed on this workstation, VALID_MAP is 0.8886 (deep)
and 0.8755 (shallow); the research route gives the same values here, so the
differences from the server records come from GPU/torch numerics.

Status: **provisional, not a pipeline default.** The scores are
selected-validation estimates (the same 274 images chose the epoch, the seed and
report the score); no held-out test has been run. Each file has a
`<name>.model_card.json` (provenance, recipe, selection, verification,
limitations) and a `<name>.NOTES.md`. Evaluation parameters: diameter 30,
cellprob_threshold 0, flow_threshold 0.4, min_size 15.

```python
from omnishim import Segmenter
seg = Segmenter.from_checkpoint("dino_omnipose_cell_deep")   # follows the alias
out = seg.eval(image, diameter=30, flow_threshold=0.4, cellprob_threshold=0.0, min_size=15)
```

## R005 cell model (installed 2026-11-16, alias switched 2026-11-17)

One run (`r005_finetune_deep_agar8_s20260904`) reused the R004 4.3.0 fine-tuned Deep recipe
and added the new agar-pad annotations: the 2,048 mother-machine images plus 34 agar-pad FOVs
(AD Ala 14 / Glu 14 / glutamine 2, MZX 4), each agar-pad image drawn 8× per epoch (11.7 % of
2,320 draws). The epoch was selected by the equal-weight mean of the mother-machine (274
images) and agar-pad (6 FOVs) validation mean AP. Details: `REPORT_R005.md` and method 5.0.0
in `METHODS_DINO_OMNIPOSE_CELLSEG_ALL.md`.

| stable alias | versioned file (in `CPModels/models/`) | family | SHA-256 | run, epoch | mother-machine VALID_MAP | agar-pad VALID_MAP |
|---|---|---|---|---|---|---|
| `dino_omnipose_cell_deep` | `dino_omnipose_cell_deep_r005_mm2048agar34_20261115_s20260904` | cellpose4_deep | `db740fda41c354256c8d341c749c660b7548e0e5543a09c9007b91423bcd067f` | r005_finetune_deep_agar8_s20260904, 79 | 0.8820 (0.9381 / 0.9100 / 0.7981) | 0.9032 (0.9553 / 0.9222 / 0.8320) |

**This is the weight selected and registered in R005** (user decision 2026-11-17).
Compared with the R004 deep model it replaces:

| validation population | R004 deep | R005 (alias) | change |
|---|---:|---:|---:|
| agar pad, 6 FOVs, mean AP | 0.0799 | **0.9032** | +0.8232 |
| agar pad, missed cells | 73.8 % | **1.2 %** | −72.7 pts |
| mother machine, 274 images, mean AP | 0.8887 | 0.8820 | −0.0066 |

The agar-pad gain is 6 of 6 FOVs better at AP50/AP75/AP90. The mother-machine change is
concentrated in 31 of 263 nonempty images (11 better, 20 worse, 232 unchanged at AP50) and is
about the size of the R004 arm's own two-seed spread (0.0044), so it is not a measured
penalty. Use the R004 file by name for mother-machine-only work if you prefer its score.

Status: **validation-selected, no held-out test.** The same 274 + 6 validation images chose
the epoch and report the score; the 6 agar-pad test FOVs have not been predicted. The file has
a `.model_card.json` (provenance, population, selection, verification, limitations) and a
`.NOTES.md`. Verified on this workstation: omnishim and the research route give identical masks
on all 274 + 6 validation images; foreground IoU 0.940 / 0.930 on two agar-pad FOVs and 0.984
on a mother-machine full FOV. Evaluation parameters as for R004: diameter 30,
cellprob_threshold 0, flow_threshold 0.4, min_size 15.

To roll back to the R004 deep model (still on disk, nothing is deleted):

```powershell
omnishim models alias dino_omnipose_cell_deep dino_omnipose_cell_deep_r004_n2048_20261107_s20260904 --reason "rollback to R004"
```

## R006 cell model (installed 2026-11-20)

Use the versioned name `dino_omnipose_cell_deep_r006_mm2071agar55_20261119_s20260904` for the deep model trained on the November 19 annotation snapshot. Its SHA-256 is `71411e3866f84590c30104d357b8de06208931ea4e83b71d5625b256f862e89b`.

Epoch 69 (zero-based) had the highest equal-weight validation score, 0.8928. On the same images, mean AP went from 0.8690 with R005 to 0.8675 with R006 for the mother machine (-0.0014), and from 0.9032 to 0.9181 for agar pads (+0.0149).

Local verification matched the research loader on all 277 mother-machine images and six agar-pad fields. All reported scores use validation data.

## Stable aliases and updating weights

Versioned checkpoint files are immutable. `omnishim_aliases.json`, next to the
files it points at, maps stable names to the current version and records the
SHA-256, size, family and a reason for each change, plus the full history of
earlier targets. `find_model` (and so `Segmenter.from_checkpoint`, the CLI, the
viewer's `--model` and the MoMa engine when given a name) follows an alias only
when no checkpoint file of that name exists in the same model directory. If an
alias target is missing or has changed size, loading fails instead of resolving
to something else.

How R005 was registered (a future round does the same with its own name):

```powershell
# 1. copy the selected checkpoint to a staging folder outside CPModels (e.g. scp from the server)
# 2. verified install under a new versioned name (alias added separately in step 3, after review)
omnishim models install D:\staging\finetune_deep_epoch_79 `
    --name dino_omnipose_cell_deep_r005_mm2048agar34_20261115_s20260904 `
    --dir G:\python_code\Moma_cellPose\CPModels\models `
    --sha256 db740fda41c354256c8d341c749c660b7548e0e5543a09c9007b91423bcd067f `
    --card D:\staging\model_card.json
# 3. register the round's best weight: repoint the stable alias (history is kept)
omnishim models alias dino_omnipose_cell_deep dino_omnipose_cell_deep_r005_mm2048agar34_20261115_s20260904 `
    --reason "R005 agar-pad round: best weight of the round"
# 4. check
omnishim models aliases --verify
```

`install` copies to `<name>.partial`, hashes and compares it, checks that omnishim
can load it, then renames. It never overwrites an existing file. To roll back,
repoint the alias; both files stay on disk:

```powershell
omnishim models alias dino_omnipose_cell_deep dino_omnipose_cell_deep_r004_n2048_20261107_s20260904 --reason "rollback"
```

Python API: `omnishim.model_store.install_model`, `set_alias`, `list_aliases`,
`verify_aliases`, `resolve_alias`. Code that pins a versioned name or full path
(for example the `moma_pipeline` defaults, decision D3) is unaffected by alias
changes. Pass the alias name instead to follow updates automatically.

## Choosing weights

| goal | use |
|---|---|
| segment cells in mother-machine crops | `sam_omnipose_*` or `dino_omnipose_*` |
| best long-cell / filament behaviour | `dino_omnipose_v3_*` (tier 1) |
| agar pads / sparse colonies of rods (validation only, no held-out test yet) | `dino_omnipose_cell_deep` (alias → R005 `mm2048agar34` model) |
| revised mother-machine masks and additional CP agar-pad training data | `dino_omnipose_cell_deep_r006_mm2071agar55_20261119_s20260904` |
| mother machine, R004 scores | `dino_omnipose_cell_deep_r004_n2048_20261107_s20260904` (previous alias target, kept on disk) |
| R004 provisional cell candidates (validation only, no held-out test yet) | `dino_omnipose_cell_shallow` alias; the deep alias now points at R005 |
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
