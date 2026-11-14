# Channel-model integration evidence (2026-11-13/14)

Gate evidence for adopting the Fine-tuned Deep channel model
(`CPModels/models/dino_omnipose_channel_deep_r001_20261108_s20260904`, SHA-256
`ec4ec9e582cef7cc54fa1b479771973f916936708a09f6e62435a6cce2d36b89`).

| file | gate | contents |
|---|---|---|
| `g1_summary.json`, `g1_per_image.csv`, `g1_library.log`, `g1_library.py` | G1 | library route vs stored R001 reference masks, 63 test images |
| `reference_bsize.json`, `reference_bsize.py` | G1 (c) | measured inference tile of the reference `evaluate_channels.DeepPredictor` route |
| `g2_summary.json` | G2 | real `MomaFOV.detect_and_crop_channels` runs: deep default vs legacy rollback, plus 3 test images vs GT-derived boxes |
| `g3_legacy.json`, `g3.log` | G3 | legacy `cellpose_sideGrooves_20250708-2` through `MoMaCellposeEngine` |
| `omni_current.xml`, `moma_current.xml` | G3 | pytest after the change |
| `omni_snapshot.xml`, `moma_snapshot.xml` | G3 | pytest on the pre-change snapshot (baseline) |
| `deep_tests.xml`, `deep_tests.log` | tests | new `tests/test_deep_channel.py` (15 tests) |
| `matrix_before.json`, `matrix_after.json`, `param_matrix.py` | G3 | effective channel eval params on every call path, before vs after |
| `g4.json`, `g4.py` | G4 | lazy-import proof |
| `refine_scan.json` | condition (b) | every checkpoint under CPModels/catalog scanned for `refine.*` tensors |

All runs used the RTX 5090 only (pinned by UUID before torch import) and read the
hash-pinned research scripts read-only (`python -B`, no bytecode written).
