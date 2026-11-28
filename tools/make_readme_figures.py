"""README figures: model architecture, AP-versus-IoU, and long-cell integrity.

    python -I -B tools/make_readme_figures.py              # all figures that have data
    python -I -B tools/make_readme_figures.py architecture # one figure

Data-free figure: the architecture schematic is drawn from the implemented model
(docs/MODELS.md, src/omnishim/encoders/dino_deep.py). The two benchmark figures read
only the recorded tables under docs/images/, never lab datasets or held-out populations.

Workspace plotting defaults (scientific-analysis-loop) apply: Arial 14 pt with a
DejaVu Sans fallback, 1 pt strokes, outward 5.2 pt ticks, opaque white, 300 dpi PNG
plus editable-text SVG. Recorded geometry exceptions are listed per figure in the
manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
INK = "#252b32"
TEAL = "#2a9d8f"
ORANGE = "#f4a261"
GREY = "#8a949c"
STYLE = {
    "r005": dict(color=TEAL, marker="o", label="omnishim deep (R005)"),
    "cp3_ft": dict(color=ORANGE, marker="s", label="Cellpose 3 · fine-tuned"),
    "omni_ft": dict(color="#8e4585", marker="D", label="Omnipose · fine-tuned"),
    "cp3_pub": dict(color="#9aa3ab", marker="^", label="Cellpose 3 · published"),
    "omni_pub": dict(color="#c9a227", marker="v", label="Omnipose · published"),
}


def _rc():
    return {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "axes.linewidth": 1, "axes.spines.top": True, "axes.spines.right": True,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 5.2, "ytick.major.size": 5.2,
        "xtick.major.width": 1, "ytick.major.width": 1,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "axes.grid": False, "legend.frameon": False, "svg.fonttype": "none",
        "savefig.facecolor": "white", "savefig.transparent": False,
    }


# --------------------------------------------------------------------------- architecture
def _box(ax, x, y, w, h, text, *, face, edge=INK, lw=1.0, size=9.0, weight="normal", radius=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                linewidth=lw, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=INK, weight=weight, zorder=3, linespacing=1.35)


def _arrow(ax, start, end, *, style="-|>", color=INK, lw=1.0, ls="-", rad=0.0, z=1):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=9, color=color,
                                 linewidth=lw, linestyle=ls, shrinkA=1.5, shrinkB=1.5,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


def _brace(ax, x0, x1, y, text):
    ax.annotate("", xy=(x0, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3", color=GREY, lw=0.9))
    ax.text((x0 + x1) / 2, y - 2.6, text, ha="center", va="top", fontsize=8.2, color=GREY)


def figure_architecture() -> Path:
    """Layered schematic: encoder taps -> refiner -> planes -> decoder.

    Geometry: 196 x 116 mm canvas in millimetre data units. Every box is sized from
    its longest label (about 1.5 mm per character at 8.4 pt) so text never overflows;
    the sum node sits in a reserved right margin.
    """
    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=(196 / 25.4, 102 / 25.4))
        ax.set_xlim(0, 196)
        ax.set_ylim(0, 102)
        ax.axis("off")
        fig.subplots_adjust(left=0.006, right=0.994, bottom=0.006, top=0.994)

        enc_face, ref_face, dec_face = "#dce9f5", "#d6efe9", "#fbe4cf"
        ax.text(2, 101.4, "omnishim deep cell model: encoder → planes → decoder",
                fontsize=13.5, weight="bold", color=INK, va="top")
        ax.text(2, 96.0,
                "DINOv3 ViT-L/16 with a four-depth residual refiner, reconstructed by the Omnipose Eikonal decoder",
                fontsize=9.2, color=GREY, va="top")

        # --- band 1: encoder -------------------------------------------------
        _box(ax, 2, 72, 21, 17, "microscopy\nimage", face="#f2f4f6", size=8.4)
        _box(ax, 27, 72, 25, 17, "patch embed\n16×16 · stride 8", face=enc_face, size=8.4)
        _box(ax, 56, 72, 60, 17, "DINOv3 ViT-L/16\n24 blocks · fine-tuned", face=enc_face,
             size=8.8, weight="bold")
        _box(ax, 145, 72, 45, 17, "tile head\n8×8 pixel shuffle", face=enc_face, size=8.4)
        _arrow(ax, (23, 80.5), (27, 80.5))
        _arrow(ax, (52, 80.5), (56, 80.5))
        _arrow(ax, (116, 80.5), (145, 80.5))

        # --- band 2: refiner --------------------------------------------------
        _box(ax, 2, 54, 42, 12, "4 × 1×1 token proj\n1024 → 128", face=ref_face, size=8.4)
        _box(ax, 48, 54, 32, 12, "fuse tokens\n512 → 128", face=ref_face, size=8.4)
        _arrow(ax, (44, 60), (48, 60))
        _box(ax, 84, 54, 22, 12, "upsample", face=ref_face, size=8.4)
        _arrow(ax, (80, 60), (84, 60))
        _box(ax, 110, 52, 76, 16,
             "128-ch residual body\n4 × 3×3 conv · dilations 1,2,4,1\n+ raw image · + tile output",
             face=ref_face, size=8.2)
        _arrow(ax, (106, 60), (110, 60))
        # feature taps: one elbow from the encoder into the projections
        ax.plot([60, 60], [72, 69], color=TEAL, lw=1.8)
        ax.plot([40, 60], [69, 69], color=TEAL, lw=1.8)
        _arrow(ax, (40, 69), (40, 66.2), lw=1.4, color=TEAL)
        ax.text(61.5, 69.6, "feature taps: blocks 6, 12, 18, 24", fontsize=7.8, color=TEAL,
                va="bottom")

        # --- combination node and output planes -------------------------------
        ax.add_patch(plt.Circle((148, 47), 2.6, facecolor="white", edgecolor=INK, linewidth=1,
                                zorder=4))
        ax.text(148, 47, "+", ha="center", va="center", fontsize=10, color=INK, zorder=5)
        _arrow(ax, (148, 52), (148, 49.8))
        ax.plot([190, 193], [80.5, 80.5], color=GREY, lw=1.0, ls=(0, (4, 2.5)))
        ax.plot([193, 193], [80.5, 47], color=GREY, lw=1.0, ls=(0, (4, 2.5)))
        _arrow(ax, (193, 47), (150.8, 47), ls=(0, (4, 2.5)), color=GREY, lw=1.0, style="-")
        _box(ax, 110, 28, 76, 14, "3 planes: flow y · flow x · cellprob",
             face="#f2f4f6", size=8.4)
        _arrow(ax, (148, 44.4), (148, 42.2))

        # --- band 4: decoder and masks ---------------------------------------
        _box(ax, 66, 12, 40, 16, "Omnipose\nEikonal decoder", face=dec_face, size=8.8,
             weight="bold")
        ax.plot([110, 86], [35, 35], color=INK, lw=1)
        _arrow(ax, (86, 35), (86, 28.2))
        _box(ax, 2, 12, 40, 16, "instance masks\nint32 labels", face="#f2f4f6", size=8.4)
        _arrow(ax, (66, 20), (42, 20))
        ax.text(150, 20,
                "hysteresis foreground · divergence rescaling\nsuppressed Euler integration · flow-error QC",
                fontsize=7.8, color=GREY, ha="center", va="center", linespacing=1.5)

        # --- legend -----------------------------------------------------------
        y = 2.0
        items = ((2, enc_face, "encoder"), (36, ref_face, "learned refiner"),
                 (78, dec_face, "Eikonal decoder"))
        for x, face, label in items:
            ax.add_patch(FancyBboxPatch((x, y), 6, 4.6, boxstyle="round,pad=0,rounding_size=1.1",
                                        linewidth=1, edgecolor=INK, facecolor=face))
            ax.text(x + 8.4, y + 2.3, label, fontsize=8.2, va="center", color=INK)
        ax.plot([124, 133], [y + 2.3, y + 2.3], color=TEAL, lw=1.8)
        ax.text(135, y + 2.3, "feature tap", fontsize=8.2, va="center", color=INK)
        ax.plot([168, 177], [y + 2.3, y + 2.3], color=GREY, lw=1.0, ls=(0, (4, 2.5)))
        ax.text(179, y + 2.3, "tile branch", fontsize=8.2, va="center", color=INK)

        out = IMAGES / "architecture"
        for ext in ("png", "svg"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
        plt.close(fig)
    return out.with_suffix(".png")


# --------------------------------------------------------------------------- data figures
def _read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def figure_ap_curve() -> Path | None:
    source = IMAGES / "ap_by_threshold.csv"
    if not source.exists():
        print("skip ap_by_iou: no data table yet")
        return None
    rows = _read(source)
    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=(95 / 25.4, 92 / 25.4))
        fig.subplots_adjust(left=0.19, right=0.97, bottom=0.16, top=0.86)
        for key, style in STYLE.items():
            points = sorted((float(r["iou"]), float(r["ap"])) for r in rows if r["model"] == key)
            if not points:
                continue
            xs, ys = zip(*points)
            ax.plot(xs, ys, color=style["color"], marker=style["marker"], markersize=3.4,
                    linewidth=1.4, markeredgewidth=1, label=style["label"], zorder=3,
                    markeredgecolor="white")
        ax.set_xlim(0.48, 0.92)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9], ["0.50", "0.60", "0.70", "0.80", "0.90"])
        ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
        ax.set_xlabel("IoU threshold τ")
        ax.set_ylabel("Mean AP (τ)")
        ax.grid(axis="y", color="#e4e8ec", linewidth=0.5, zorder=0)
        ax.legend(loc="lower left", fontsize=8.2, handlelength=1.6, borderaxespad=0.2,
                  labelspacing=0.3)
        fig.text(0.02, 0.975, "Average precision vs overlap threshold",
                 fontsize=11.8, weight="bold", va="top")
        fig.text(0.02, 0.928, "277 validation images · 2,085 annotated cells",
                 fontsize=8.6, color=GREY, va="top")
        out = IMAGES / "ap_by_iou"
        for ext in ("png", "svg"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
        plt.close(fig)
    return out.with_suffix(".png")


def figure_long_cells() -> Path | None:
    source = IMAGES / "length_integrity.csv"
    if not source.exists():
        print("skip long cells: no data table yet")
        return None
    rows = _read(source)
    # length_bin is written as "[0,30)", "[120,inf)"
    def short(label: str) -> str:
        inside = label.strip("[]()").split(",")
        return f"{inside[0]}-{inside[1]}" if inside[1] != "inf" else f"{inside[0]}+"
    bins = ["0-30", "30-45", "45-60", "60-80", "80-120", "120+"]
    n_cells = {}
    for row in rows:
        n_cells[short(row["length_bin"])] = int(row["n_gt_cells"])

    def rate(row, field):
        total = float(row["n_gt_cells"])
        return 100.0 * float(row[field]) / total if total else float("nan")

    with plt.rc_context(_rc()):
        fig, axes = plt.subplots(1, 2, figsize=(185 / 25.4, 92 / 25.4), sharey=True)
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.80, wspace=0.10)
        for ax, field, title in ((axes[0], "split_partial_gt", "Split or partial"),
                                 (axes[1], "missed_gt", "Missed entirely")):
            for key, style in STYLE.items():
                points = []
                for name in bins:
                    match = [r for r in rows if r["model_id"] == key and short(r["length_bin"]) == name]
                    if match:
                        points.append((bins.index(name), rate(match[0], field)))
                if points:
                    xs, ys = zip(*points)
                    ax.plot(xs, ys, color=style["color"], marker=style["marker"], markersize=3.2,
                            linewidth=1.4, markeredgewidth=1, markeredgecolor="white",
                            label=style["label"], zorder=3)
            ax.set_xticks(range(len(bins)), [f"{b}\n(n={n_cells.get(b, 0)})" for b in bins],
                          rotation=0, fontsize=8.4)
            ax.set_title(title, fontsize=12, loc="left", pad=6)
            ax.grid(axis="y", color="#e4e8ec", linewidth=0.5, zorder=0)
            ax.set_xlim(-0.4, len(bins) - 0.6)
            if ax is axes[0]:
                ax.set_xlabel("annotated cell length (px)")
        axes[0].set_ylabel("annotated cells (%)")
        axes[0].set_ylim(0, None)
        axes[0].legend(loc="upper left", fontsize=7.8, handlelength=1.5, borderaxespad=0.2,
                       labelspacing=0.28)
        fig.text(0.012, 0.965, "Where long cells are lost",
                 fontsize=12.5, weight="bold", va="top")
        fig.text(0.012, 0.905,
                 "Per-cell outcome by annotated major-axis length, pooled over the 277 validation images; "
                 "bins give the number of annotated cells.",
                 fontsize=8.6, color=GREY, va="top")
        out = IMAGES / "long_cells"
        for ext in ("png", "svg"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
        plt.close(fig)
    return out.with_suffix(".png")


EXAMPLE_MODELS = (("r005", "omnishim deep (R005)"), ("cp3_ft", "Cellpose 3 · fine-tuned"),
                  ("omni_ft", "Omnipose · fine-tuned"))
LONG_PX = 80.0          # long-cell threshold for example selection (annotated major axis)
WHOLE, PIECES, OTHER = "#2a9d8f", ("#e63946", "#ffb703", "#3a86ff", "#8e4585"), "#b8c0c6"


def _cell_outcomes(cells_path: Path):
    """{(sample, gt_label): {model: row}} from the R007 per-cell table."""
    table: dict[tuple[str, int], dict[str, dict]] = {}
    for row in _read(cells_path):
        table.setdefault((row["sample_id"], int(row["gt_label"])), {})[row["model"]] = row
    return table


def _failed(row: dict) -> bool:
    return any(int(row[k]) for k in ("split_detected", "partial_detected", "missed_cell"))


def select_long_cell_examples(cells_path: Path) -> dict:
    """Declared, deterministic rule (outcome-selected; disclosed on the figure).

    Pool: annotated cells >= LONG_PX that R005 segments whole (no split, partial or miss).
    A, fragmentation: the longest pooled cell split by *both* fine-tuned baselines
       (fallback: split by fine-tuned Cellpose 3).
    B, loss: the longest pooled cell missed entirely by a fine-tuned baseline.
    Also returns, per baseline, how many long cells each model keeps whole while the
    other fails, so the figure can state the reverse cases too.
    """
    table = _cell_outcomes(cells_path)
    long_cells = {k: v for k, v in table.items()
                  if float(v["r005"]["major_axis_length_px"]) >= LONG_PX}
    pool = [(float(v["r005"]["major_axis_length_px"]), k) for k, v in long_cells.items()
            if not _failed(v["r005"])]
    pool.sort(reverse=True)

    def first(pred):
        return next((k for _, k in pool if pred(table[k])), None)

    frag = (first(lambda v: int(v["cp3_ft"]["split_detected"]) and int(v["omni_ft"]["split_detected"]))
            or first(lambda v: int(v["cp3_ft"]["split_detected"])))
    lost = first(lambda v: int(v["cp3_ft"]["missed_cell"]) or int(v["omni_ft"]["missed_cell"]))
    counts = {}
    for base in ("cp3_ft", "omni_ft"):
        counts[base] = {
            "omnishim_whole_baseline_failed": sum(1 for v in long_cells.values()
                                                  if not _failed(v["r005"]) and _failed(v[base])),
            "baseline_whole_omnishim_failed": sum(1 for v in long_cells.values()
                                                  if _failed(v["r005"]) and not _failed(v[base])),
        }
    return {"fragmented": frag, "lost": lost, "n_long": len(long_cells), "counts": counts,
            "table": table}


def figure_examples() -> Path | None:
    """Per-cell view of two long cells: fragmented and lost by the fine-tuned baselines."""
    import numpy as np
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from skimage.measure import find_contours
    from skimage.segmentation import find_boundaries

    eval_dir = ROOT / "tests/model_training/dino_omnipose_cellseg_all/runs/r007_eval"
    cells_path = eval_dir / "per_cell_metrics.csv"
    manifest = ROOT / "tests/model_training/dino_omnipose_cellseg_all/runs/r006_inputs/mm_valid.csv"
    if not cells_path.exists():
        print("skip examples: R007 per-cell table absent")
        return None
    chosen = select_long_cell_examples(cells_path)
    if not (chosen["fragmented"] and chosen["lost"]):
        print("skip examples: selection rule found no qualifying cell")
        return None
    paths = {row["sample_id"]: row for row in _read(manifest)}

    def load(sample, column):
        from cellpose import io
        return np.squeeze(np.asarray(io.imread(paths[sample][column])))

    def prepare(key):
        """Crop around one annotated cell, rotated so the cell runs left to right."""
        sample, label = key
        image = load(sample, "image_path").astype(np.float32)
        gt = load(sample, "mask_path").astype(np.int32)
        target = gt == label
        rows_, cols_ = np.nonzero(target)
        pad = 12
        y0, y1 = max(0, rows_.min() - pad), min(gt.shape[0], rows_.max() + pad + 1)
        x0, x1 = max(0, cols_.min() - pad), min(gt.shape[1], cols_.max() + pad + 1)
        crop = (slice(y0, y1), slice(x0, x1))
        rotate = (y1 - y0) > (x1 - x0)
        turn = (lambda a: np.rot90(a, 1)) if rotate else (lambda a: a)
        out = {"image": turn(image[crop]), "gt": turn(gt[crop]), "target": turn(target[crop]),
               "pred": {}, "verdict": {}}
        area = int(target.sum())
        for model, _ in EXAMPLE_MODELS:
            pred = np.squeeze(load_mask(eval_dir, model, sample)).astype(np.int32)
            if pred.shape != gt.shape:
                raise ValueError(f"{model} {sample}: prediction shape {pred.shape} != {gt.shape}")
            ids, inter = np.unique(pred[target], return_counts=True)
            cover = {int(i): n / area for i, n in zip(ids, inter) if i > 0}
            pieces = sorted((i for i, c in cover.items() if c >= 0.20), key=lambda i: -cover[i])
            row = chosen["table"][key][model]
            # the saved mask must reproduce the scored per-cell outcome
            if bool(int(row["split_detected"])) != (len(pieces) >= 2) or \
               bool(int(row["missed_cell"])) != (not pieces):
                raise ValueError(f"{model} {sample}/{label}: saved mask disagrees with per-cell table")
            out["pred"][model] = (turn(pred[crop]), pieces)
            if not pieces:
                out["verdict"][model] = ("missed: no mask on this cell", PIECES[0])
            elif len(pieces) >= 2:
                out["verdict"][model] = (f"split into {len(pieces)} pieces", PIECES[0])
            elif _failed(row):
                out["verdict"][model] = ("only partly covered", PIECES[0])
            else:
                out["verdict"][model] = ("one mask: whole", WHOLE)
        out["length"] = float(chosen["table"][key]["r005"]["major_axis_length_px"])
        return out

    def overlay(ax, labels, colours, alpha):
        rgba = np.zeros(labels.shape + (4,))
        for value, colour in colours.items():
            rgba[labels == value] = (*matplotlib.colors.to_rgb(colour), alpha)
        ax.imshow(rgba, interpolation="nearest")
        edge = np.zeros(labels.shape + (4,))
        edge[find_boundaries(labels, mode="inner") & (labels > 0)] = (1, 1, 1, 0.9)
        ax.imshow(edge, interpolation="nearest")

    def target_outline(ax, target):
        for contour in find_contours(target.astype(float), 0.5):
            ax.plot(contour[:, 1], contour[:, 0], color="white", lw=0.9, ls=(0, (2.5, 1.6)))

    examples = [("A · fragmented", prepare(chosen["fragmented"])),
                ("B · lost", prepare(chosen["lost"]))]
    # equal row heights + width ratio = crop aspect -> both columns share one pixel scale
    height = max(ex["image"].shape[0] for _, ex in examples)
    for _, ex in examples:
        short = height - ex["image"].shape[0]
        if short:                                   # pad the thinner crop with background
            pad = ((short // 2, short - short // 2), (0, 0))
            ex["image"] = np.pad(ex["image"], pad, mode="edge")
            ex["gt"] = np.pad(ex["gt"], pad)
            ex["target"] = np.pad(ex["target"], pad)
            ex["pred"] = {m: (np.pad(p, pad), k) for m, (p, k) in ex["pred"].items()}
    widths = [ex["image"].shape[1] for _, ex in examples]
    n_rows = 1 + len(EXAMPLE_MODELS)
    row_names = ["annotation"] + [name for _, name in EXAMPLE_MODELS]

    with plt.rc_context(_rc()):
        fig = plt.figure(figsize=(186 / 25.4, 108 / 25.4))
        grid = GridSpec(n_rows, 2, figure=fig, width_ratios=widths, left=0.205, right=0.988,
                        top=0.775, bottom=0.10, wspace=0.04, hspace=0.55)
        for col, (header, ex) in enumerate(examples):
            lo, hi = np.percentile(ex["image"], (1, 99))
            for row in range(n_rows):
                ax = fig.add_subplot(grid[row, col])
                ax.imshow(ex["image"], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest",
                          aspect="equal")
                ax.apply_aspect()
                ax.set_xticks([])
                ax.set_yticks([])
                for side in ax.spines.values():
                    side.set_linewidth(0.6)
                if row == 0:
                    gt = ex["gt"]
                    colours = {int(v): OTHER for v in np.unique(gt) if v > 0}
                    colours.update({int(v): WHOLE for v in np.unique(gt[ex["target"]]) if v > 0})
                    overlay(ax, gt, colours, 0.45)
                    ax.set_title(f"one annotated cell, {ex['length']:.0f} px long", loc="left",
                                 fontsize=8.4, pad=2.5, color=GREY)
                    box = ax.get_position()
                    fig.text(box.x0, box.y1 + 0.045, header, fontsize=10.5, weight="bold",
                             va="bottom", ha="left")
                else:
                    model, _ = EXAMPLE_MODELS[row - 1]
                    pred, pieces = ex["pred"][model]
                    colours = {int(v): OTHER for v in np.unique(pred) if v > 0}
                    if len(pieces) == 1:
                        colours[pieces[0]] = WHOLE
                    else:
                        for i, piece in enumerate(pieces):
                            colours[piece] = PIECES[i % len(PIECES)]
                    overlay(ax, pred, colours, 0.55)
                    text, colour = ex["verdict"][model]
                    ax.set_title(text, loc="left", fontsize=8.6, pad=2.5, color=colour,
                                 weight="bold")
                target_outline(ax, ex["target"])
                if col == 0:
                    box = ax.get_position()
                    fig.text(0.012, (box.y0 + box.y1) / 2, row_names[row], fontsize=9.2,
                             va="center", ha="left", weight="bold" if row == 1 else "normal")

        handles = [Patch(fc=WHOLE, ec="none", alpha=0.7, label="one mask covers the cell"),
                   Patch(fc=PIECES[0], ec="none", alpha=0.7, label="fragment 1"),
                   Patch(fc=PIECES[1], ec="none", alpha=0.7, label="fragment 2"),
                   Patch(fc=OTHER, ec="none", alpha=0.7, label="other cells"),
                   Line2D([], [], color="#555555", lw=1.0, ls=(0, (2.5, 1.6)),
                          label="annotated cell outline")]
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.2, frameon=False,
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.6)
        c3, om = chosen["counts"]["cp3_ft"], chosen["counts"]["omni_ft"]
        fig.text(0.012, 0.975, "Long cells: one mask from omnishim, fragments or nothing from the baselines",
                 fontsize=11.6, weight="bold", va="top")
        fig.text(0.012, 0.922,
                 f"{chosen['n_long']} cells ≥{LONG_PX:.0f} px: omnishim whole where the baseline fails "
                 f"{c3['omnishim_whole_baseline_failed']}× vs Cellpose 3 "
                 f"(reverse {c3['baseline_whole_omnishim_failed']}×), "
                 f"{om['omnishim_whole_baseline_failed']}× vs Omnipose "
                 f"(reverse {om['baseline_whole_omnishim_failed']}×).",
                 fontsize=8.3, color=GREY, va="top")
        fig.text(0.012, 0.882,
                 "Shown: the longest such fragmented (A) and lost (B) cell; outcome-selected. "
                 "Crops rotated 90°, same pixel scale.",
                 fontsize=8.3, color=GREY, va="top")
        out = IMAGES / "long_cell_examples"
        for ext in ("png", "svg"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
        plt.close(fig)
    print(json.dumps({"fragmented": list(chosen["fragmented"]), "lost": list(chosen["lost"]),
                      "n_long": chosen["n_long"], "counts": chosen["counts"]}))
    return out.with_suffix(".png")


def load_mask(eval_dir: Path, model: str, sample: str):
    import numpy as np
    import tifffile
    return np.asarray(tifffile.imread(eval_dir / "masks" / model / f"{sample}.tif"))


FIGURES = {"architecture": figure_architecture, "ap": figure_ap_curve,
           "long": figure_long_cells, "examples": figure_examples}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", choices=sorted(FIGURES) + [[]], default=[])
    args = parser.parse_args()
    names = args.names or list(FIGURES)
    written = {}
    for name in names:
        path = FIGURES[name]()
        if path is not None:
            written[name] = path.relative_to(ROOT).as_posix()
    print(json.dumps(written, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())