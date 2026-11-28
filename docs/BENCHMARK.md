# Cell-model benchmark notes

These notes document the **uniform-runtime validation benchmark** shown in the
[README](<../README.md#benchmark>). All five model settings were re-predicted by
`omnishim` on the same images and scored with one matcher (round R007), so the AP values
and long-cell outcomes are directly comparable. No test population was read, no model
was trained or tuned, and no alias was changed.

## Which model is featured?

| Identity | Value |
|---|---|
| Alias | `dino_omnipose_cell_deep` |
| Versioned checkpoint | `dino_omnipose_cell_deep_r005_mm2048agar34_20261115_s20260904` |
| Family / reconstruction | `cellpose4_deep` / Omnipose |
| Checkpoint SHA-256 | `db740fda41c354256c8d341c749c660b7548e0e5543a09c9007b91423bcd067f` |
| Training | 2,048 mother-machine images + 34 agar-pad fields (each drawn 8× per epoch) |
| Selection | Highest equal-weight mean of mother-machine and agar-pad validation mean AP, nine candidates |

“Recommended” means the registered cross-domain model, **not** a claim that it wins every
metric. It is the best of the four models here at IoU 0.90 and in mean AP; fine-tuned
Cellpose 3 is marginally ahead at IoU 0.75, and fine-tuned Omnipose misses fewer cells
overall but fragments long ones more.

R006 is not in the benchmark: it uses a revised validation population, and its comparison
was against its own warm start, not against the bacterial baselines.

## Population, inference and metric

- **Population:** 277 validation images from the current annotation snapshot
  (`runs/r006_inputs/mm_valid.csv`, SHA-256 `947ccb40…`), 271 with cells, 2,085 annotated
  cells. The older 274-image manifest cannot be scored end to end because nine of its files
  no longer exist on lab storage.
- **Inference:** one process, `omnishim.Segmenter`, CUDA (RTX 5090), diameter 30,
  flow threshold 0.4, minimum size 15, probability threshold 0 except published Cellpose 3
  (`-4`, its recorded validation-selected value). **Declared deviation:** fine-tuned
  Cellpose 3 used its checkpoint label-mean diameter in R002; here it uses 30 px like every
  model, so this is a uniform re-measurement, not a reproduction of R002.
- **AP at τ:** per-image `TP/(TP+FP+FN)` with threshold-qualified maximum-cardinality
  matching (the registered R002 2.0.0 matcher), averaged over images with cells. Reported
  at nine thresholds, 0.50–0.90. Not COCO AP.
- **Cell outcome:** split (≥2 predictions each covering ≥20 %), partial (largest overlap
  20–70 % with ≥80 % purity) or missed (no prediction covers 20 %), pooled over annotated
  cells and binned by annotated major-axis length (0–30, 30–45, 45–60, 60–80, 80–120,
  ≥120 px).

## Results

| Model | AP@0.50 | AP@0.75 | AP@0.90 | Mean AP | Split or partial | Missed |
|---|---:|---:|---:|---:|---:|---:|
| omnishim deep (R005) | 0.927 | 0.890 | 0.787 | 0.868 | 3.03 % | 2.23 % |
| Cellpose 3 fine-tuned | 0.921 | 0.893 | 0.746 | 0.853 | 3.14 % | 1.75 % |
| Omnipose fine-tuned | 0.917 | 0.881 | 0.719 | 0.839 | 3.51 % | 0.11 % |
| Cellpose 3 published | 0.740 | 0.695 | 0.189 | 0.541 | 4.31 % | 10.21 % |
| Omnipose published | 0.516 | 0.327 | 0.080 | 0.308 | 26.21 % | 3.51 % |

Long cells (≥120 px, n = 18): 1 of 18 split and 1 missed for omnishim; 5 split and 3 missed
for fine-tuned Cellpose 3; 4 split and 0 missed for fine-tuned Omnipose; 2 split and 16
missed for published Cellpose 3; 11 split and 6 missed for published Omnipose.

Trade-off: omnishim misses more cells under 30 px (10.3 %, against 5.4 % for fine-tuned
Cellpose 3 and 0.5 % for fine-tuned Omnipose) and splits slightly more in the 60–80 px band
(18.8 % against 16.5 %).

## Provenance

| Artifact | Path |
|---|---|
| Protocol (local, not published) | `tests/model_training/dino_omnipose_cellseg_all/METHODS_DINO_OMNIPOSE_CELLSEG_ALL_R007.md` |
| Scores and per-cell tables (local) | `runs/r007_eval/{ap_by_threshold,per_image_metrics,per_cell_metrics,length_integrity}.csv`, `summary.json` |
| Published AP table | [ap_by_threshold.csv](<images/ap_by_threshold.csv>) |
| Published length table | [length_integrity.csv](<images/length_integrity.csv>) |
| Figure generator | [tools/make_readme_figures.py](<../tools/make_readme_figures.py>) |
| Baselines' original selection records | R002 `cp3`/`omni` `selected.json`, `checkpoint_scores.csv`, `tune/*_grid.csv` (local) |

Checkpoint SHA-256 values are recorded in `runs/r007_eval/summary.json`; the baseline
matcher differences that limited the earlier README table no longer apply, because every
row now comes from one matcher.

## Figure contract

- [ap_by_iou.png](<images/ap_by_iou.png>): mean AP against IoU threshold, five lines with
  distinct colour **and** marker, shared 0–1 axis, no uncertainty band (none was estimated).
- [long_cells.png](<images/long_cells.png>): two panels (split or partial; missed), x-axis
  bins annotated with their cell counts, so sparse long bins are visible.
- [long_cell_examples.png](<images/long_cell_examples.png>): two single-cell examples, each
  shown as annotation, R005, fine-tuned Cellpose 3 and fine-tuned Omnipose. Every predicted
  instance is filled in its own colour, and the annotated cell is a dashed outline on every
  strip. The verdict above each strip refers to that one cell. **Selection rule (declared,
  outcome-selected):** among annotated cells ≥80 px that R005 segments whole, A is the
  longest cell split by both fine-tuned baselines (validation cell
  `cell_seg_train_data_6__fov_82_bf_t_40_channel_2`, label 5, 225 px). B is the longest
  cell missed by a fine-tuned baseline (`…20260527_130902_fov_12_channel_7_t_102`, label 1,
  255 px). Context over all 116 cells ≥80 px: R005 whole where the baseline fails 10× against
  fine-tuned Cellpose 3 (reverse 1×) and 7× against fine-tuned Omnipose (reverse 2×).
  Crops are rotated 90° and share one pixel scale. The generator checks that every saved mask
  reproduces the scored per-cell outcome before drawing.

All figures: Arial 14 pt with DejaVu Sans fallback, 1 pt outlines, opaque white background,
300 dpi PNG plus editable SVG. The architecture schematic and the two benchmark figures use
recorded geometry exceptions (wide web layout rather than square 55 mm frames).

Figure design and integrity checks used Scientific Agent Skills guidance:
Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026).
[*Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*](https://doi.org/10.48550/arXiv.2609.00065).
This acknowledges documentation assistance, not a segmentation-model dependency.

## Interpretation limits

- Validation images were used for checkpoint selection, so all scores are optimistic;
  **no held-out result is claimed**.
- One selected checkpoint per model and one training run each; no intervals, significance,
  equivalence or speedup claims.
- The baselines were re-predicted through omnishim's native adapters, documented as not
  bit-identical to the original packages; these are uniform-runtime numbers.
- Training populations, recipes and budgets differ (100 epochs for omnishim, 300 for the
  baselines), so the comparison is not architecture-only.
- The ≥120 px bin holds 18 cells; the 80–120 px bin 98. Long-cell percentages are
  descriptive, and the 60–80 px band shows omnishim slightly behind fine-tuned Cellpose 3.