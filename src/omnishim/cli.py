"""omnishim.cli - command line interface.

    omnishim models list [--dir DIR] [--inspect]
    omnishim models add-dir DIR
    omnishim models dirs
    omnishim models aliases [--verify] [--json]
    omnishim models alias ALIAS TARGET [--reason TEXT]
    omnishim models install SOURCE --name NAME --dir DIR [--sha256 HEX] [--alias ALIAS] [--card CARD.json]
    omnishim info CHECKPOINT
    omnishim encoders | decoders
    omnishim predict IMAGE --model NAME [-o OUT.tif] [--diameter D] [--decoder NAME]
    omnishim viewer [--images-dir DIR] [--models-dir DIR]
    omnishim data manifest DIR -o all.csv [--split 0.8 0.1 0.1] [--hash]
    omnishim data verify MANIFEST
    omnishim train --family FAMILY --train SOURCE --out DIR [--weights W] [--valid SOURCE] [--set KEY=VALUE]
    omnishim train --list-families
    omnishim select RUN_DIR --valid SOURCE
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, List, Optional


def _cmd_models_list(args: argparse.Namespace) -> int:
    from .catalog import list_models, model_table
    models = list_models(models_dir=args.dir, inspect=args.inspect)
    if args.json:
        print(json.dumps([m.as_dict() for m in models], indent=2))
    else:
        print(model_table(models))
    return 0


def _cmd_models_add_dir(args: argparse.Namespace) -> int:
    from .catalog import add_model_dir
    path = add_model_dir(args.path)
    print(f"added model directory: {path}")
    return 0


def _cmd_models_aliases(args: argparse.Namespace) -> int:
    from .model_store import list_aliases, verify_aliases
    rows = list_aliases(args.dir)
    checks = {r["alias"]: r for r in verify_aliases(args.dir)} if args.verify else {}
    if args.json:
        for row in rows:
            if row["alias"] in checks:
                row["verify"] = checks[row["alias"]]
        print(json.dumps(rows, indent=2))
    elif not rows:
        print("(no aliases defined)")
    else:
        for row in rows:
            state = ""
            if args.verify:
                check = checks.get(row["alias"], {})
                state = "  OK" if check.get("ok") else f"  FAILED: {check.get('problem')}"
            shadow = "  (shadowed)" if row.get("shadowed") else ""
            print(f"{row['alias']:32s} -> {row['target']}  [{row.get('family', '-')}, "
                  f"sha256 {str(row.get('sha256', ''))[:12]}, {len(row.get('history', []))} "
                  f"previous]{state}{shadow}")
    return 0 if all(c.get("ok") for c in checks.values()) else 1


def _cmd_models_alias(args: argparse.Namespace) -> int:
    from .model_store import set_alias
    entry = set_alias(args.alias, args.target, reason=args.reason or "", models_dir=args.dir)
    print(f"{args.alias} -> {entry['target']} (sha256 {entry['sha256'][:12]}, "
          f"{len(entry.get('history', []))} previous target(s) kept in history)")
    return 0


def _cmd_models_install(args: argparse.Namespace) -> int:
    from .model_store import install_model
    record = install_model(args.source, args.name, args.dir, expected_sha256=args.sha256,
                           alias=args.alias, card=args.card, reason=args.reason or "")
    print(json.dumps({k: v for k, v in record.items() if k != "alias"}, indent=2))
    if args.alias:
        print(f"alias {args.alias} -> {args.name}")
    return 0


def _cmd_models_dirs(args: argparse.Namespace) -> int:
    from .catalog import config_path, discover_model_dirs
    for path in discover_model_dirs():
        print(path)
    print(f"(config file: {config_path()})", file=sys.stderr)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    from .checkpoints import inspect_checkpoint
    from .catalog import find_model
    path = find_model(args.checkpoint)
    info = inspect_checkpoint(str(path))
    print(json.dumps(info.as_dict(), indent=2))
    from .core.types import CELLPOSE4_FAMILIES
    return 0 if info.family in (*CELLPOSE4_FAMILIES, "cellpose3", "omnipose") else 1


def _cmd_registry(args: argparse.Namespace, kind: str) -> int:
    from .core.registry import decoders, encoders
    registry = encoders if kind == "encoders" else decoders
    payload = registry.describe()
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    for entry in payload:
        extras = ", ".join(f"{k}={v}" for k, v in entry.items() if k != "name")
        print(f"{entry['name']:24s} {extras}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    import numpy as np
    from skimage import io

    from .pipeline import Segmenter
    from .viewer.app import LoadedModel

    # The shared viewer wrapper validates the 2D input and maps niter=0 to
    # each reconstruction algorithm's automatic rule.
    image = io.imread(args.image)
    if image.ndim != 2:
        raise ValueError(f"predict expects one 2D grayscale image; got shape {image.shape}")
    seg = Segmenter.from_checkpoint(args.model, decoder=args.decoder,
                                    gpu=None if args.gpu is None else bool(args.gpu))
    try:
        actual_decoder = str(getattr(seg.info, "decoder", "") or "cellpose")
        loaded = LoadedModel(seg, "segmenter", actual_decoder, args.model, seg.info)
        masks = loaded.segment(image, diameter=args.diameter, cellprob_threshold=args.cellprob_threshold,
                               flow_threshold=args.flow_threshold, niter=args.niter)
        print(f"segmented {len(np.unique(masks[masks > 0]))} objects with {seg!r}")
        if args.output:
            dtype = "uint16" if masks.max(initial=0) <= 65535 else "uint32"
            if dtype == "uint32" and not args.output.lower().endswith((".tif", ".tiff")):
                raise ValueError("more than 65535 labels: use a .tif/.tiff output to preserve every label")
            io.imsave(args.output, masks.astype(dtype), check_contrast=False)
            print(f"mask -> {args.output}")
    finally:
        seg.release()
    return 0


def _cmd_viewer(args: argparse.Namespace) -> int:
    from .viewer.cli import main as viewer_main

    argv: List[str] = []
    for name in ("images_dir", "models_dir", "model", "engine", "save_dir", "diameter",
                 "cellprob_threshold", "flow_threshold", "niter", "model_params"):
        value = getattr(args, name, None)
        if value is not None:
            argv += ["--" + name.replace("_", "-"), str(value)]
    for name in ("autosave", "list_models"):
        if getattr(args, name, False):
            argv.append("--" + name.replace("_", "-"))
    if args.gpu is not None:
        argv.append("--gpu" if args.gpu else "--cpu")
    return viewer_main(argv)


def _cmd_data_manifest(args: argparse.Namespace) -> int:
    from .training.data import DEFAULT_GROUP_REGEX, Dataset
    data = Dataset.from_folder(args.folder, mask_suffix=args.mask_suffix,
                               group_regex=args.group_regex or DEFAULT_GROUP_REGEX,
                               compute_hashes=args.hash)
    if args.split:
        data = data.with_group_split(tuple(args.split), seed=args.seed)
    data.to_manifest(args.output)
    print(f"{data} -> {args.output}")
    return 0 if len(data) else 1


def _cmd_data_verify(args: argparse.Namespace) -> int:
    from .training.data import Dataset
    report = Dataset.from_manifest(args.manifest).verify()
    print(report.summary())
    for sample in (report.missing + report.image_changed)[:20]:
        print("  ", sample)
    for row in report.mask_changed[:20]:
        print("   mask changed:", row["sample_id"])
    return 0 if report.ok else 1


def _parse_value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def _cmd_train(args: argparse.Namespace) -> int:
    from .training.trainers import FAMILIES, RECIPES, TrainConfig, run_training
    if args.list_families:
        for family in FAMILIES:
            print(f"{family:16s} {json.dumps(RECIPES[family])}")
        return 0
    for needed in ("family", "train", "out"):
        if not getattr(args, needed):
            print(f"omnishim train: --{needed} is required", file=sys.stderr)
            return 2
    overrides = {}
    for item in args.set or []:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            print(f"omnishim train: --set expects KEY=VALUE, got {item!r}", file=sys.stderr)
            return 2
        overrides[key.strip()] = _parse_value(value)
    if args.weights:
        from .catalog import find_model

        args.weights = str(find_model(args.weights))
    cfg = TrainConfig(family=args.family, train=args.train, valid=args.valid, weights=args.weights, out=args.out,
                      name=args.name or "", device=args.device, seed=args.seed, limit=args.limit,
                      verify=not args.no_verify, allow_mask_drift=args.allow_mask_drift,
                      overwrite=args.overwrite, overrides=overrides)
    # Validate recipe settings before starting a potentially long training run.
    recipe = cfg.recipe
    from .training.trainers import resolve_splits

    if args.select_best and args.family not in ("cellpose3", "omnipose"):
        raise ValueError("--select-best is currently supported for cellpose3 and omnipose runs, "
                         "whose checkpoints are named *_epoch_<n>")
    if args.select_best or args.dry_run:
        train, valid = resolve_splits(cfg)
        if args.select_best and (valid is None or not len(valid)):
            raise ValueError("--select-best needs a nonempty validation set (--valid or a valid manifest split)")
    if args.dry_run:
        print(json.dumps({"family": cfg.family, "name": cfg.name, "n_train": len(train),
                          "n_valid": 0 if valid is None else len(valid), "weights": cfg.weights, "recipe": recipe}, indent=1))
        return 0
    result = run_training(cfg)
    print(f"finished in {result.seconds / 60:.1f} min; final checkpoint {result.final_checkpoint}")
    if args.select_best:
        from .training.select import select_best
        from .training.trainers import resolve_splits
        _, valid = resolve_splits(cfg)
        if valid is None:
            print("omnishim train: --select-best needs a valid set", file=sys.stderr)
            return 2
        chosen = select_best(cfg.out, valid, every=cfg.recipe.get("save_every"), device=cfg.device)
        print(f"selected epoch {chosen['best']['epoch']}: {chosen['best']['path']}")
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    from .training.data import Dataset
    from .training.select import select_best
    valid = Dataset.load_any(args.valid)
    if any(s.split for s in valid) and valid.subset("valid"):
        valid = valid.subset("valid")
    chosen = select_best(args.run_dir, valid.head(args.limit), every=args.every, device=args.device)
    print(f"selected epoch {chosen['best']['epoch']} (valid_map {chosen['best']['valid_map']:.4f}): {chosen['best']['path']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnishim",
        description="2D segmentation, mask curation and training with native Cellpose 3 / "
                    "Omnipose U-Nets and Cellpose 4 DINO/SAM models.")
    parser.add_argument("--version", action="version", version=_version())
    sub = parser.add_subparsers(dest="command")

    models = sub.add_parser("models", help="inspect the checkpoint catalog")
    models_sub = models.add_subparsers(dest="models_command")
    p_list = models_sub.add_parser("list", help="list available checkpoints")
    p_list.add_argument("--dir", default=None, help="extra model directory")
    p_list.add_argument("--inspect", action="store_true",
                        help="open each checkpoint (slow, exact metadata)")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=_cmd_models_list)
    p_add = models_sub.add_parser("add-dir", help="persist a model directory")
    p_add.add_argument("path")
    p_add.set_defaults(func=_cmd_models_add_dir)
    p_dirs = models_sub.add_parser("dirs", help="show the model directory search path")
    p_dirs.set_defaults(func=_cmd_models_dirs)
    p_aliases = models_sub.add_parser("aliases", help="list stable model aliases")
    p_aliases.add_argument("--dir", default=None, help="extra model directory")
    p_aliases.add_argument("--verify", action="store_true",
                           help="re-hash every alias target against its recorded SHA-256")
    p_aliases.add_argument("--json", action="store_true")
    p_aliases.set_defaults(func=_cmd_models_aliases)
    p_alias = models_sub.add_parser(
        "alias", help="point a stable alias at a checkpoint (create, update or roll back)")
    p_alias.add_argument("alias", help="stable name, e.g. dino_omnipose_cell_deep")
    p_alias.add_argument("target", help="versioned checkpoint name or path")
    p_alias.add_argument("--reason", default=None, help="recorded in the alias history")
    p_alias.add_argument("--dir", default=None, help="extra model directory")
    p_alias.set_defaults(func=_cmd_models_alias)
    p_install = models_sub.add_parser(
        "install", help="verified copy of a checkpoint under a new versioned name")
    p_install.add_argument("source", help="checkpoint file to copy")
    p_install.add_argument("--name", required=True, help="new versioned file name")
    p_install.add_argument("--dir", required=True, help="destination model directory")
    p_install.add_argument("--sha256", default=None, help="expected SHA-256 of the source")
    p_install.add_argument("--alias", default=None, help="also point this stable alias at it")
    p_install.add_argument("--card", default=None,
                           help="model card JSON written as <name>.model_card.json")
    p_install.add_argument("--reason", default=None, help="recorded in the alias history")
    p_install.set_defaults(func=_cmd_models_install)
    models.set_defaults(func=lambda a: (models.print_help(), 0)[1])

    info = sub.add_parser("info", help="checkpoint identity")
    info.add_argument("checkpoint")
    info.set_defaults(func=_cmd_info)

    for kind in ("encoders", "decoders"):
        p_kind = sub.add_parser(kind, help=f"list registered {kind}")
        p_kind.add_argument("--json", action="store_true")
        p_kind.set_defaults(func=lambda a, k=kind: _cmd_registry(a, k))

    predict = sub.add_parser("predict", help="segment one image")
    predict.add_argument("image")
    predict.add_argument("-m", "--model", required=True,
                         help="checkpoint name or path")
    predict.add_argument("-o", "--output", default=None, help="output mask .tif")
    predict.add_argument("--decoder", default="auto",
                         help="auto uses checkpoint metadata; see omnishim decoders for overrides")
    predict.add_argument("--diameter", type=float, default=None,
                         help="diameter in pixels; omitted uses model default; 0 uses a CP3 size model when present")
    predict.add_argument("--cellprob-threshold", dest="cellprob_threshold",
                         type=float, default=0.0, help="foreground threshold (native Omnipose: distance threshold)")
    predict.add_argument("--flow-threshold", dest="flow_threshold",
                         type=float, default=0.4, help="flow-error rejection threshold")
    predict.add_argument("--niter", type=int, default=0, help="flow integration iterations; 0 = automatic (default)")
    device = predict.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, default=None, choices=[0, 1],
                        help="legacy switch: 1 uses CUDA, 0 uses CPU; not a GPU index")
    device.add_argument("--cpu", dest="gpu", action="store_const", const=0, help="use CPU")
    predict.set_defaults(func=_cmd_predict)

    viewer = sub.add_parser("viewer", help="launch the napari mask viewer")
    from .viewer.config import ENGINES, normalize_engine

    viewer.add_argument("--images-dir", dest="images_dir", default=None, help="folder of images and masks")
    viewer.add_argument("--models-dir", dest="models_dir", default=None, help="model catalog folder")
    viewer.add_argument("--model", default=None, help="checkpoint name/path to preselect; click Load Model to load")
    viewer.add_argument("--engine", default=None, type=normalize_engine, choices=ENGINES,
                        help="Auto follows checkpoint metadata; explicit choices override reconstruction")
    dev = viewer.add_mutually_exclusive_group()
    dev.add_argument("--gpu", action="store_true", default=None, help="use CUDA (first visible GPU)")
    dev.add_argument("--cpu", dest="gpu", action="store_false", help="use CPU")
    viewer.add_argument("--diameter", type=float, default=None, help="diameter in pixels; 0 requests a CP3 size model")
    viewer.add_argument("--cellprob-threshold", "--cellprob", dest="cellprob_threshold", type=float, default=None)
    viewer.add_argument("--flow-threshold", "--flow", dest="flow_threshold", type=float, default=None)
    viewer.add_argument("--niter", type=int, default=None, help="integration iterations; 0 = automatic")
    viewer.add_argument("--model-params", dest="model_params", default=None, metavar="FILE",
                        help="JSON {model: {parameter: value}} applied when that model is loaded")
    viewer.add_argument("--autosave", action="store_true", help="save masks when browsing to another image")
    viewer.add_argument("--save-dir", default=None, help="target of Save to other folder")
    viewer.add_argument("--list-models", action="store_true", help="list models and exit without opening Qt")
    viewer.set_defaults(func=_cmd_viewer)

    data = sub.add_parser("data", help="build and check training manifests")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    manifest = data_sub.add_parser("manifest", help="pair images and masks in a folder into a CSV")
    manifest.add_argument("folder")
    manifest.add_argument("-o", "--output", required=True)
    manifest.add_argument("--mask-suffix", dest="mask_suffix", default="_masks")
    manifest.add_argument("--group-regex", dest="group_regex", default=None,
                          help="text removed from sample ids to form split groups (default: frame tokens)")
    manifest.add_argument("--split", type=float, nargs=3, metavar=("TRAIN", "VALID", "TEST"), default=None,
                          help="assign group-safe splits, e.g. 0.8 0.1 0.1")
    manifest.add_argument("--seed", type=int, default=0)
    manifest.add_argument("--hash", action="store_true", help="store SHA-256 of every file")
    manifest.set_defaults(func=_cmd_data_manifest)
    verify = data_sub.add_parser("verify", help="compare files with the hashes in a manifest")
    verify.add_argument("manifest")
    verify.set_defaults(func=_cmd_data_verify)

    train = sub.add_parser("train", help="train any model family from one interface")
    train.add_argument("--family", default=None,
                       help="cellpose3, omnipose, dino_omni, sam_omni, dino_cellpose or sam_cellpose; see --list-families")
    train.add_argument("--list-families", dest="list_families", action="store_true",
                       help="print each family and its default recipe")
    train.add_argument("--train", default=None, help="manifest or folder; a split column selects split == train")
    train.add_argument("--valid", default=None, help="manifest or folder (default: split == valid of --train)")
    train.add_argument("--weights", default=None, help="starting checkpoint path or catalog name (required except Omnipose from scratch)")
    train.add_argument("--out", default=None, help="run folder; checkpoints go to OUT/models")
    train.add_argument("--name", default=None, help="checkpoint name")
    train.add_argument("--device", default="cuda:0", help="torch device, e.g. cuda:0 or cpu")
    train.add_argument("--seed", type=int, default=20260904)
    train.add_argument("--limit", type=int, default=None, help="first N samples per split (smoke test)")
    train.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="override a recipe value, e.g. --set n_epochs=50")
    train.add_argument("--no-verify", dest="no_verify", action="store_true", help="skip hash verification")
    train.add_argument("--allow-mask-drift", dest="allow_mask_drift", action="store_true",
                       help="accept masks that differ from the manifest and record them in mask_drift.csv")
    train.add_argument("--overwrite", action="store_true")
    train.add_argument("--dry-run", dest="dry_run", action="store_true", help="resolve the data and recipe, then stop")
    train.add_argument("--select-best", dest="select_best", action="store_true",
                       help="after training, score checkpoints on valid (cellpose3, omnipose)")
    train.set_defaults(func=_cmd_train)

    select = sub.add_parser("select", help="score a run's checkpoints on a validation set")
    select.add_argument("run_dir")
    select.add_argument("--valid", required=True)
    select.add_argument("--every", type=int, default=None, help="only epochs divisible by this, plus the last")
    select.add_argument("--device", default="cuda:0")
    select.add_argument("--limit", type=int, default=None)
    select.set_defaults(func=_cmd_select)

    return parser


def _version() -> str:
    from . import __version__
    return f"omnishim {__version__}"


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    from .core.errors import OmnishimError

    try:
        result = args.func(args)
    except (OmnishimError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"omnishim {args.command}: {exc}", file=sys.stderr)
        return 2
    return int(result or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
