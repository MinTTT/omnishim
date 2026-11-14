
"""G1: library-route equivalence on the 63 R001 test images.

Read-only use of the hash-pinned research framework (sys.dont_write_bytecode, python -B).
Writes evidence only under OUT (scratchpad), never under tests/model_training.
"""
import sys, os, json, csv, time, hashlib
sys.dont_write_bytecode = True
SCRIPTS = r"G:/python_code/omnishim/tests/model_training/dino_omnipose_channelseg/scripts/r001"
OUT = r"C:/Users/pan_c/AppData/Local/Temp/claude/af0484278e977e19/2dd36918-d3c5-4659-9e48-ac403c5cf93b/scratchpad/g1"
sys.path.insert(0, SCRIPTS)
import framework as fw

fw.pin_gpu()                      # restrict to the RTX 5090 before torch is imported
import numpy as np
import torch
import tifffile

CKPT = r"G:/python_code/Moma_cellPose/CPModels/models/dino_omnipose_channel_deep_r001_20261108_s20260904"
STORED = fw.TEST_ROOT / fw.SELECTED_MODEL_ID
MASK_DIR = STORED / "masks"
PARAMS = dict(fw.PARAMS)
os.makedirs(OUT, exist_ok=True)

# ---- 1. inputs: manifest guards + SHA-256 of every image and GT mask
rows = fw.read_manifest("test")
print("test rows:", len(rows), flush=True)
fw.verify_files(rows)
print("image/mask SHA-256 verified for", len(rows), "rows", flush=True)
flips = fw.audit_flips([r["sample_id"] for r in rows])

# ---- 2. stored reference masks: verify the recorded index first
index_rows = {}
with (STORED / "masks.sha256.csv").open(newline="", encoding="utf-8") as fh:
    for record in csv.DictReader(fh):
        index_rows[record["sample_id"]] = record["sha256"]
print("index rows:", len(index_rows), flush=True)
stored = {}
for row in rows:
    sid = row["sample_id"]
    path = MASK_DIR / (sid + ".tif")
    digest = fw.sha256(path)
    fw.require(index_rows.get(sid) == digest, "stored mask differs from masks.sha256.csv: " + sid)
    stored[sid] = np.asarray(tifffile.imread(str(path))).astype(np.int32)
print("stored masks verified against masks.sha256.csv:", len(stored), flush=True)

# ---- 3. library route: Segmenter.from_checkpoint on the installed weights
from omnishim.pipeline import Segmenter
import cellpose.models as cp_models
import cellpose.core as cp_core
recorded = []
class RunNetRecorder:
    def __init__(self, inner): self.inner, self.calls = inner, []
    def __call__(self, net, *a, **kw):
        self.calls.append({"bsize": kw.get("bsize"), "tile_overlap": kw.get("tile_overlap"),
                           "batch_size": kw.get("batch_size"), "augment": kw.get("augment")})
        return self.inner(net, *a, **kw)
cp_models.run_net = RunNetRecorder(cp_models.run_net)
cp_core.run_net = RunNetRecorder(cp_core.run_net)

started = time.perf_counter()
seg = Segmenter.from_checkpoint(CKPT, gpu=True)
load_seconds = time.perf_counter() - started
print("loaded:", seg, "in %.2fs" % load_seconds, flush=True)
print("net:", type(seg.model.net).__name__, seg.model.net.dtype, "device", seg.model.net.device, flush=True)

# ---- 4. predict + compare
from cellpose import io
predicted, per_image, identical, runtimes = {}, [], 0, {}
for number, (row, flip) in enumerate(zip(rows, [flips[r["sample_id"]] for r in rows]), start=1):
    sid = row["sample_id"]
    image = io.imread(row["image_path"])
    tic = time.perf_counter()
    with torch.inference_mode():
        mask = np.squeeze(np.asarray(seg.eval(image, **PARAMS).masks)).astype(np.int32)
    runtimes[sid] = time.perf_counter() - tic
    ref = stored[sid]
    fw.require(mask.shape == ref.shape, "shape mismatch: " + sid)
    same = bool(np.array_equal(mask, ref))
    identical += int(same)
    predicted[sid] = mask
    record, _ = fw.score_image(ref, mask, flip, sid)   # library mask vs STORED mask
    gt_row, _ = fw.score_image(fw.read_gt(row["mask_path"]), mask, flip, sid)  # vs ground truth
    per_image.append({"sample_id": sid, "identical": int(same),
                      "ap50_vs_stored": record["ap50"], "ap75_vs_stored": record["ap75"],
                      "ap90_vs_stored": record["ap90"],
                      "n_stored": record["n_gt_channels"], "n_library": record["n_pred_channels"],
                      "ap50_vs_gt": gt_row["ap50"], "ap75_vs_gt": gt_row["ap75"],
                      "ap90_vs_gt": gt_row["ap90"],
                      "n_gt": gt_row["n_gt_channels"], "n_pred": gt_row["n_pred_channels"],
                      "seconds": runtimes[sid]})
    if number % 10 == 0 or number == len(rows):
        print("  %d/%d identical=%d last=%.2fs" % (number, len(rows), identical, runtimes[sid]), flush=True)

# ---- 5. aggregates
_gt_rows, gt_pairs = [], []
for row, flip in zip(rows, [flips[r["sample_id"]] for r in rows]):
    sid = row["sample_id"]
    record, pairs = fw.score_image(fw.read_gt(row["mask_path"]), predicted[sid], flip, sid)
    _gt_rows.append(record); gt_pairs.extend(pairs)
summary_gt = fw.summarize(_gt_rows, gt_pairs)

min_ap50 = min(r["ap50_vs_stored"] for r in per_image)
min_ap90 = min(r["ap90_vs_stored"] for r in per_image)
result = {
    "checkpoint": CKPT,
    "checkpoint_sha256": fw.sha256(CKPT),
    "n_images": len(rows),
    "identical_masks": identical,
    "min_ap50_vs_stored": min_ap50,
    "mean_ap50_vs_stored": float(np.mean([r["ap50_vs_stored"] for r in per_image])),
    "min_ap90_vs_stored": min_ap90,
    "mean_ap90_vs_stored": float(np.mean([r["ap90_vs_stored"] for r in per_image])),
    "test_map_vs_gt": summary_gt["map"],
    "ap50_vs_gt": summary_gt["ap50"], "ap75_vs_gt": summary_gt["ap75"], "ap90_vs_gt": summary_gt["ap90"],
    "published_test_map": 0.9895502867412146,
    "test_map_delta": summary_gt["map"] - 0.9895502867412146,
    "count_ratio_vs_gt": summary_gt["channel_count_ratio"],
    "n_pred_vs_gt": summary_gt["n_pred_channels"], "n_gt": summary_gt["n_gt_channels"],
    "load_seconds": load_seconds,
    "mean_seconds_per_image": float(np.mean(list(runtimes.values()))),
    "total_predict_seconds": float(sum(runtimes.values())),
    "eval_params": PARAMS,
    "gpu": torch.cuda.get_device_name(0),
    "run_net_calls": cp_models.run_net.calls[:3],
    "run_net_bsize_values": sorted({c["bsize"] for c in cp_models.run_net.calls}),
    "n_run_net_calls": len(cp_models.run_net.calls),
}
with open(os.path.join(OUT, "g1_summary.json"), "w", encoding="utf-8") as fh:
    json.dump({"summary": result, "per_image_count": len(per_image)}, fh, indent=2, default=str)
with open(os.path.join(OUT, "g1_per_image.csv"), "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(per_image[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(per_image)
print(json.dumps(result, indent=1, default=str), flush=True)
gate = (identical == len(rows)) and (min_ap50 >= 0.99) and abs(result["test_map_delta"]) <= 0.002
print("G1 PASS" if gate else "G1 FAIL", flush=True)
