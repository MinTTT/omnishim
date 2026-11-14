# Fine-tuned Deep channel-model integration — task-3

**Status:** adopted in moma_pipeline; G1–G4 validated within the scope stated
below. Source is frozen throughout R002 smoke/train/select/test. Work dates:
2026-11-13/14, Asia/Singapore. This is engineering equivalence/regression
validation, not a new training or biological-analysis round.

## Installed model and loading route

- Weights: [dino_omnipose_channel_deep_r001_20261108_s20260904](<G:/python_code/Moma_cellPose/CPModels/models/dino_omnipose_channel_deep_r001_20261108_s20260904>),
  **612,272,029 bytes**. Source and installed SHA-256 both
  **ec4ec9e582cef7cc54fa1b479771973f916936708a09f6e62435a6cce2d36b89**.
- [Model card](<G:/python_code/Moma_cellPose/CPModels/models/dino_omnipose_channel_deep_r001_20261108_s20260904.model_card.json>)
  copied byte-identically beside the weights (8,744 bytes). Its historical
  loader section is preserved, not rewritten: current library support is
  documented here and in [MODELS](<MODELS.md>).
- Architecture port: [dino_deep](<../src/omnishim/encoders/dino_deep.py>),
  CPDINO ViT-L/16 ps8/pad4; normalized block6/12/18/24 token maps; four1024→128
  projections, fusion, 128-channel dilated body (1/2/4/1, GN8/GELU), 3-plane
  residual added to final-token tile. No runtime imports from research records.
- Tensor-key identity: family **cellpose4_deep**, encoder
  **cellpose_dino_deep**, decoder **omnipose**, nout3/tier1. The 30 refinement
  tensors contain **1,711,363 parameters**. Strict CPU-fp32 load checks identical
  keys/shapes and all loaded values; then the network moves to CUDA/BF16.
  **404/404 tensors loaded**, no skipped tensors; no public DINOv3 file or network
  required. Tested via Segmenter, direct OmniCellposeModel (reference wrapper)
  and MoMaCellposeEngine.
- Pre-change scan: CPModels recursive plus catalog F:/CPModels: 132 total files,
  126 torch checkpoints +2 safetensors (4 metadata/size files skipped), no read
  errors, **zero refine.* layouts**. Thus the unknown-refinement refusal does
  not newly reject an existing deployed/catalog checkpoint.

## G1 — full R001 equivalence (before default switch)

All63 canonical test images and GT files SHA-256 verified; each stored reference
TIFF verified against masks.sha256.csv. Library route:
Segmenter.from_checkpoint(installed_weights,gpu=True), params30/0/0.4/15, GPU
pinned to the RTX5090 UUID before torch import.

| Measure | Result |
|---|---:|
| Identical int32 mask arrays (identical pixel-label bytes) | **63/63** |
| Per-image AP50/AP90 vs stored reference | **1.0 /1.0 on every image** |
| AP50/AP75/AP90 vs GT | 0.9987301587 /0.9987301587 /0.9711905428 |
| TEST_MAP vs GT | **0.9895502867412146** |
| Delta from published TEST_MAP | **0.0** |
| Predicted /GT channel counts | 1587 /1589 |
| Model load; total prediction time; mean/image | 4.10s;124.64s;1.98s |
| Actual inference bsize (library, all63 run_net calls) | **384px** |
| Actual reference DeepPredictor bsize (one verified image) | **384px** |

Pass criteria: every AP50≥0.99 and TEST_MAP within±0.002 of0.98955: **PASS**.
Reference-route one-image mask also exactly equals the stored mask. Training
crops are256px; the earlier claim of256px inference tiles was incorrect.

Evidence: [summary](<evidence/channel_deep_integration/g1_summary.json>),
[all63 per-image AP50/AP90 rows](<evidence/channel_deep_integration/g1_per_image.csv>),
[reference bsize](<evidence/channel_deep_integration/reference_bsize.json>),
[script](<evidence/channel_deep_integration/g1_library.py>).

## G2 — real MomaFOV object, channel detection and crop boxes

Real first frames copied byte-identically to an allowed Moma_pipeline gate
folder; source paths/hashes recorded. Executed the actual
MomaFOV.detect_and_crop_channels(channel_mask_save=False), including real cell
inference for cell-filled-channel selection. **No engine or params passed to
the new MomaFOV**: it creates its own engine, passing{} as historically.

The actual channel-eval call received30/0/0.4/15 with source
family:cellpose4_deep. The rollback object had its engine's channel path changed
to the legacy checkpoint before any resolution/load; it received{} unchanged
(source explicit(empty)), exactly the pre-change own-engine path. This legacy
path therefore uses stock Cellpose effective defaults (diameter=None/native
scale, cellprob0, flow0.4, min_size15), **not** the CLI engine's60/1000 defaults.
That pre-existing distinction is deliberately preserved.

| Real FOV first frame | New boxes→filled | Legacy boxes→filled | New/legacy seconds | New-vs-legacy box L∞ median/max |
|---|---:|---:|---:|---:|
| SeqA_SpotDet/fov_0, bf_t_0 |25→10|25→10|10.70/7.31|1/3px (25 pairs)|
| DataFromTiE/fov_0, t0 |27→5|27→5|9.10/6.76|2/5px (27 pairs)|

On the first3 R001 test images, ran the same channel geometry/direction/border
filtering method for the predicted mask and again with GT as the channel mask.
Cell inference alone was replaced with two labels per crop to avoid introducing
cell-fill exclusions into the geometry comparison. These three images are
frames from one FOV, hence dependent examples, not independent replicates.

| Image stem | Pred/GT boxes | IoU≥0.5 paired boxes | L∞ median/max |
|---|---:|---:|---:|
| fov_0_BF_t_5 |27/27|27|2/5px|
| fov_0_bf_t_128 |24/25|24|2/5px|
| fov_0_bf_t_131 |27/27|27|2/11px|

One missing predicted channel on fov_0_bf_t_128 agrees with G1 (AP50=0.96 on GT).
The11px outlier is reported, not hidden. Full crop coordinates, box-pair deltas,
actual call kwargs, directions, hashes and run times:
[G2 summary](<evidence/channel_deep_integration/g2_summary.json>) and
[executed harness](<evidence/channel_deep_integration/g2.py>).
No full time-series DT/export CLI was run in this integration gate.

## G3 — legacy and test-suite regression

Legacy checkpoint cellpose_sideGrooves_20250708-2 still loads through
MoMaCellposeEngine as cellpose.models.CellposeModel, decoder cellpose. With no
params it receives exactly60/0/0.4/1000 and predicts25 channels on the2048² SeqA
frame (load2.48s, eval1.64s). Deep through the same manager predicts25 channels
(load3.28s, eval3.29s) with30/0/0.4/15.

Actual legacy masks on SeqA and TiE, each with the no-params60/1000 path and the
own-engine{} path: **4/4 mask arrays byte-identical current vs snapshot**.
Counts25/27 both paths. [Legacy parity](<evidence/channel_deep_integration/legacy_parity.json>)
and [real loader evidence](<evidence/channel_deep_integration/g3_legacy.json>).

| CPU suite | Current | Pre-change snapshot |
|---|---:|---:|
| omnishim tests/ (excluding tests/model_training) |**252passed,23skipped**,61.25s|237passed,23skipped,60.93s|
| Moma_pipeline tests/ |**30passed**,6.29s|30passed,6.27s|
| New deep CPU contract tests alone |**15passed**,4.38s|not present|

All four suites exit0; no pre-existing failures. OMNISHIM_MODEL_DIRS empty,
CUDA hidden, Qt offscreen:23 real-weight/research-training-dependent tests skip
identically before/after. This is not a full checkpoint matrix inference run.
JUnit XML/logs are in [the evidence folder](<evidence/channel_deep_integration/>).

[Before](<evidence/channel_deep_integration/matrix_before.json>)/
[after](<evidence/channel_deep_integration/matrix_after.json>) parameter matrices:
legacy direct manager, rollback facade, explicit dict and{} paths all unchanged;
only deep unspecified/empty paths gain matched defaults. Non-empty explicit dicts
win unchanged for both families. Existing call-site audit: CLI fov/nd2 wrappers
share add_dt_pipeline_args and pass no channel params; viewer is a cell
re-segmentation widget with explicit diameter30/cellprob0/flow0.4 and no channel
manager; MomaFOV{} behavior retained for legacy. No unreviewed channel60/1000
hardcode remains in the facade.

## G4 — lazy imports

Fresh subprocess imports of moma_pipeline, moma_pipeline.models and
moma_pipeline.models.engine each exit0 and import **no torch/cellpose modules**.
Also checked defaults, omnishim.compat and omnishim.compat.moma: no forbidden
heavy modules. [G4 evidence](<evidence/channel_deep_integration/g4.json>).

## Rollback and changed files

moma_pipeline DEFAULT_CHANNEL_MODEL_PATH points at the installed deep weights.
CLI rollback: --channel_model_path <CPModels>/cellpose_sideGrooves_20250708-2.
CLI engine recovers the old model and60/0/0.4/1000; the historical MomaFOV own
engine{} path stays{} for a legacy path. Explicit non-empty params are unchanged.

New/modified code: encoder port; checkpoint identity/strict loader; Omni model,
Segmenter and CLI family handling; compat manager deep channel dispatch and
params; Moma_pipeline defaults/engine/lazy export/CLI help and provenance print.
No decoders, mask reconstruction, native adapters or training-path sources
modified; nothing in tests/model_training edited. New
[CPU tests](<../tests/test_deep_channel.py>) and updates to
[MODELS](<MODELS.md>), [omnishim README](<../README.md>) and
[moma_pipeline README](<G:/python_code/Moma_pipeline/README.md>).

Full file list/line deltas and unified diff against snapshot_20261113:
[diff JSON](<evidence/channel_deep_integration/source_diff.json>) and
[patch](<evidence/channel_deep_integration/source_diff.patch>). Snapshot does not
contain omnishim README.md, so its diff is not a reliable before/after baseline;
only the deep-family paragraph was added in this task, not the whole README.
Moma_pipeline gate copies/export logs remain under scripts_dev/integration_channel_gate.

## Limitations and honest reconciliation

**RNG caveat:** CPDINO skeleton construction is inside fork_rng, DeepRefiner
construction is outside it, so refiner init advances caller CPU RNG. Earlier
"entire caller RNG untouched" design/docstring wording was wrong; Lead accepted
correction after the R002 source freeze, not during it. G1 masks are unaffected
and all loaded weights match. See [known limitations](<evidence/channel_deep_integration/KNOWN_LIMITATIONS.md>).
The module is inference-only. GPU masks were compared as int32 arrays, not newly
serialized TIFF files. Two real first-frame FOV checks and dependent same-FOV
GT examples do not establish generalization to new chips. Timings are descriptive
and may share GPU with R002 training; no speed benchmark or significance claim.

Superseded G2 harness attempt accidentally omitted legacy=True, so the first
"legacy" result ran the new model too. It was detected from recorded model
paths, corrected in the same harness, and all canonical G2 outputs overwritten
by the correct run. No superseded numbers are used here. File read/edit tools
hung intermittently; fallbacks used asserts/read-before-write and final scoped
text diff. A broad checksum diff was cancelled because it inadvertently included
large research weights; no data mutation resulted. No src edits after freeze.
