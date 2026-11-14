# Using the installed omnishim from Moma_cellPose

This page explains how to switch the Moma_cellPose conda env from the vendored
`Moma_cellPose/omnishim/` folder to the installed omnishim package
(`G:\python_code\omnishim`), and how `MoMa_CPM` maps onto
`omnishim.compat.MoMaCellposeEngine`.

Nothing here requires editing Moma_cellPose. Old import sites
(`from omnishim.models import OmniCellposeModel, detect_checkpoint`, ...) keep
working unchanged once the installed package wins on `sys.path`.

## 1. Install (already done in this env)

```powershell
cd G:\python_code\omnishim
G:\miniconda3\envs\Moma_cellpose\python.exe -m pip install -e . --no-build-isolation --no-deps
```

`--no-deps` keeps the env's cellpose 4.2.1.1 / torch 2.8 CUDA build untouched.
`--no-build-isolation` uses the env's setuptools instead of downloading one.
The install is editable, so edits under `src/omnishim` take effect without
reinstalling.

Check it:

```powershell
G:\miniconda3\envs\Moma_cellpose\python.exe -c "from omnishim.compat import check_moma_imports; print(check_moma_imports())"
```

You want `'ok': True`, `'missing': {}`, `'shadowed': False`, and an `origin`
under `G:\python_code\omnishim\src\omnishim`. Run it from the directory your
Moma scripts start in (see the next section).

## 2. The local `omnishim/` folder shadows the installed package

Python puts the script's directory (for `python Moma_CPM_FOV.py`) or the
current directory (for `python -c`, `-m`, the REPL, Jupyter) **first** on
`sys.path`. Site-packages and the editable-install finder come later. So when
you run anything from `G:\python_code\Moma_cellPose`, `import omnishim` picks
up `Moma_cellPose\omnishim\__init__.py`, the old vendored copy:

```text
PS G:\python_code\Moma_cellPose> python -c "import omnishim; print(omnishim.__file__)"
G:\python_code\Moma_cellPose\omnishim\__init__.py
PS G:\python_code\Moma_cellPose> python -c "import omnishim.compat"
ModuleNotFoundError: No module named 'omnishim.compat'
```

There are two ways to fix it:

| Option | How | Trade-off |
|---|---|---|
| **A. Rename the local folder** (recommended once you have validated the package) | `Rename-Item omnishim omnishim_vendored` in Moma_cellPose | Every Moma script now uses the installed package, from any cwd. Easy to undo. Old `tests/omnishim` tests then run against the package too. |
| **B. Run from another cwd** | Keep the folder. Start your scripts from elsewhere, e.g. `cd G:\python_code; python Moma_cellPose\Moma_CPM_FOV.py` | No change to Moma_cellPose, but this does **not** help when running `python Moma_CPM_FOV.py` itself, because the script's own directory always goes on `sys.path`. B only works for code that imports Moma modules from outside the repo (notebooks, a driver script in another folder, `pytest` from another rootdir). |

Inside a process you can always check with `omnishim.__file__` or
`check_moma_imports()["shadowed"]`.

## 3. Pointing the model catalog at CPModels

Checkpoint names (e.g. `cellpose_cells_20250716`) resolve through
`omnishim.catalog`. It searches, in this order: an explicit `models_dir=`
argument, then `OMNISHIM_MODEL_DIRS`, then `~/.omnishim/config.toml`, then
`./CPModels`, `./models`, `../Moma_cellPose/CPModels`, and `~/CPModels`.

Persistent setting (writes `~/.omnishim/config.toml`):

```powershell
omnishim models add-dir G:\python_code\Moma_cellPose\CPModels
```

Per-session or per-env setting:

```powershell
$env:OMNISHIM_MODEL_DIRS = "G:\python_code\Moma_cellPose\CPModels"
# or permanently for the conda env:
conda env config vars set -n Moma_cellpose OMNISHIM_MODEL_DIRS=G:\python_code\Moma_cellPose\CPModels
```

`OMNISHIM_MODEL_DIRS` takes several directories separated by `;`, and their
`models/` subfolders are searched too. Explicit file paths such as
`./CPModels/cellpose_cells_20250716` always work without any catalog setup.

## 4. MoMa_CPM -> MoMaCellposeEngine

`MoMaCellposeEngine` is the model-management half of `MoMa_CPM`, with the same
constructor, attributes, methods, dispatch rules, log lines, and locks. The cell
model is loaded through `omnishim.pipeline.Segmenter.from_checkpoint`, so the
checkpoint's own encoder and decoder pair is used.

```python
# before (Moma_CPM_FOV.py)                     # after
from Moma_CPM_FOV import MoMa_CPM               from omnishim.compat import MoMaCellposeEngine

cpm = MoMa_CPM(                                 cpm = MoMaCellposeEngine(
    cell_model_path=CPM_CELL_PATH,                  cell_model_path=CPM_CELL_PATH,
    channel_model_path=CPM_CHANNEL_PATH,            channel_model_path=CPM_CHANNEL_PATH,
    cell_model_params=cell_params,                  cell_model_params=cell_params,
    channel_model_params=channel_params,            channel_model_params=channel_params,
    log_recorder=log_recorder,                      log_recorder=log_recorder,
    cell_model_engine='auto')                       cell_model_engine='auto')   # + gpu=None

cpm.load_models('all')                          cpm.load_models('all')
masks, flows, styles = cpm.eval_images(         masks, flows, styles = cpm.eval_images(
    imgs, model='cell')                             imgs, model='cell')
cpm.describe_models()                           cpm.describe_models()
cpm.release_models('all')                       cpm.release_models('all')
```

### API

| Member | Behaviour |
|---|---|
| `MoMaCellposeEngine(cell_model_path=None, channel_model_path=None, cell_model_params=None, channel_model_params=None, cell_model_engine='auto', log_recorder=None, *, gpu=None)` | Same arguments as `MoMa_CPM`. MoMa's positional order `(..., log_recorder, cell_model_engine)` is also accepted. `gpu=None` uses CUDA when available, like `GPU_USED`. |
| `cell_model_path=None` / `channel_model_path=None` | Resolved lazily via `omnishim.catalog.find_model('cellpose_cells_20250716')` / `('cellpose_sideGrooves_20250708-2')`, MoMa's defaults. Loading raises `ModelNotFoundError` with instructions if they are not found. No paths are hardcoded. |
| `cell_model`, `channel_model` | The underlying cellpose `CellposeModel` / omnishim `OmniCellposeModel`, so `cpm.cell_model.eval(...)` keeps working. |
| `cell_segmenter`, `channel_segmenter` | The `omnishim.Segmenter` around each model. |
| `cell_model_engine` | Requested engine after normalisation (`'omnipose'` becomes `'omnishim'`). Anything else raises `ValueError`. |
| `cell_model_engine_resolved`, `cell_model_checkpoint_info` | Same dict keys as MoMa (`engine, is_omni, tier, nout, backbone, checkpoint_path[, detection_error]`), plus `resolved_path`. |
| `cell_model_info` | The full `ModelInfo` of the cell checkpoint. |
| `eval_cell_params`, `eval_channel_params` | MoMa defaults when `None`. Used as-is and never mutated. |
| `load_models('channel'|'cell'|'all')` | No-op when already loaded. Cell inspection is cached per path across release/reload. |
| `release_models('channel'|'cell'|'all')` | Deletes the model and calls `torch.cuda.empty_cache()`. Idempotent. Waits for a running cell eval. |
| `eval_images(imgs, model='channel'|'cell')` | Loads lazily. Cell evals are serialised with a `threading.Lock`. Returns the model's eval result: **cellpose 4 gives `(masks, flows, styles)`, three values, with no `diams`**. |
| `describe_models()` | MoMa's keys plus `cell_model_detection_error`, `cell_model_loaded`, `channel_model_loaded`, and `cell_model_class`. |

Log lines are `"<YYYY-mm-dd HH:MM:SS> MoMa_CPM -> ..."` (`get_time_now()`
format), written with `log_recorder.write_log(line)` when a recorder is given
and `print()` otherwise. Moma's `LogRecorder` works as-is.

### Engine dispatch (`omnishim.compat.resolve_engine`)

| requested | checkpoint inspection (`detect_checkpoint`) | resolved engine |
|---|---|---|
| `cellpose` | not performed | cellpose |
| `auto` | succeeds | omnishim if `info.is_omni`, else cellpose |
| `auto` | raises | cellpose (`detection_error` recorded) |
| `omnishim` / `omnipose` | succeeds | omnishim, with nout/tier from the checkpoint |
| `omnishim` / `omnipose` | raises | omnishim with `nout=3` (`detection_error` recorded) |

The engine maps to the Segmenter decoder as `cellpose` -> `"cellpose"` and
`omnishim` -> `"omnipose"`. A checkpoint that cannot be inspected is
refused by `Segmenter.from_checkpoint`. In that case the engine builds
`OmniCellposeModel` / `CellposeModel` directly, as MoMa_CPM did, and lets
cellpose's loader decide.

### Eval-kwarg mapping (cell model)

| `eval_cell_params` | cellpose engine receives | omnishim engine receives |
|---|---|---|
| `niter=400` | `niter=400` | `omni_niter=400` (`niter` removed) |
| `niter=400, omni_niter=125` | both, unchanged | `omni_niter=125` |
| `niter=400, omni_niter=None` | both, unchanged | `omni_niter=None` (decoder estimates) |
| `niter=None` | `niter=None` | nothing (decoder estimates) |
| `omni_mask_threshold`, `omni_cluster`, `omni_eps`, ... | passed through (CellposeModel would reject them, so keep omni_* keys out of cellpose params) | passed through to the omnipose decoder |
| `diameter`, `cellprob_threshold`, `flow_threshold`, `min_size`, ... | unchanged | unchanged |

"omnishim engine" means `cell_model_engine_resolved == 'omnishim'` or a loaded
`OmniCellposeModel` (`omnishim.compat.is_omnishim_model`). Channel models are
always plain cellpose and get `eval_channel_params` unchanged.

### Legacy imports

`omnishim.compat.legacy` re-exports `OmniCellposeModel, detect_checkpoint,
tag_checkpoint, build_net, load_backbone_into_net, resolve_model_path,
CP_NEW_API, OMNI_MARKER_KEY, TIER2_CHANNELS`. These are the same objects as in
`omnishim.models`. `detect_checkpoint` (and `legacy_detect`) now returns a
frozen `ModelInfo` instead of a `SimpleNamespace`. `.is_omni/.tier/.nout/.backbone`
read exactly as before. Code that assigned attributes on the result needs
`dataclasses.replace(info, ...)` or `info.as_dict()`.

`check_moma_imports()` checks the 23 symbols Moma_cellPose imports from
omnishim (`omnishim.models`, `.augment`, `.targets`, `.flows`, `.utils`,
`.masks`, `.fields`, and the module imports `from omnishim import fields, flows,
masks, utils`). `scan_moma_imports(root)` regenerates that list from a source
tree.

## 5. What is NOT provided

omnishim covers models, segmentation, and checkpoints only. These stay in
Moma_cellPose and are not reimplemented:

- the FOV pipeline in `Moma_CPM_FOV.py`: image reading, drift correction,
  chamber/channel box detection, `determine_channel_direction`, filled-channel
  filtering, and the worker threads themselves
- cell morphology (`cell_coord_utility.Cell`, contours, spine length, widths)
  and fluorescence quantification
- exports (`export_cells_to_dataframe`, pickles, CSVs) and `LogRecorder`
  (accepted, not provided)
- training scripts (`omni_train_model.py`, `omni_flowgen.py`). Their
  `omnishim.*` imports resolve, but the scripts themselves are not part of the
  package.

So the migration means: keep `Moma_CPM_FOV.py`, and either keep `MoMa_CPM` (it
already imports `omnishim.models` and works against the installed package once
the local folder no longer shadows it), or replace its model half with
`MoMaCellposeEngine`.
