# omnishim - implementation contract (v0.4.0)

This file is the shared interface contract for the port. Read it before writing
code; keep the contracts stable once other modules depend on them.

## Source of truth

Reference implementation (READ ONLY - never modify anything under it):

    G:\python_code\Moma_cellPose\omnishim\              <- the package to port
    G:\python_code\Moma_cellPose\Moma_CPM_cell_mask_viewer.py   <- viewer to port
    G:\python_code\Moma_cellPose\Moma_CPM_FOV.py               <- consumer of the package
    G:\python_code\Moma_cellPose\tests\omnishim\             <- tests to port
    G:\python_code\Moma_cellPose\CPModels\                   <- trained checkpoints (never copy)

Copy code out of the reference project, then adapt. The reference project must
stay byte-identical; do not write, move or delete anything inside it.

## Interpreter / environment

    G:\miniconda3\envs\Moma_cellpose\python.exe

cellpose 4.2.1.1, torch 2.8 (CUDA available), napari 0.8, magicgui 0.10,
PyQt6, pytest 9.1.1. The package is ALREADY installed editable:

    G:\miniconda3\envs\Moma_cellpose\python.exe -m pip install -e . --no-build-isolation --no-deps

so "import omnishim" resolves to src/omnishim from any working directory.
Run tests from the repo root: G:\python_code\omnishim.

## Layout and write scopes

    src/omnishim/__init__.py            LEAD      lazy exports, __version__
    src/omnishim/core/*.py              LEAD      types/registry/errors (done)
    src/omnishim/utils.py               NUMERICS  vendored Omnipose helpers
    src/omnishim/fields.py              NUMERICS  Eikonal solver, div_rescale
    src/omnishim/affinity.py            NUMERICS  affinity graph + boundaries
    src/omnishim/flows.py               NUMERICS  masks -> flows (targets)
    src/omnishim/steps.py               NUMERICS  Euler integration
    src/omnishim/masks.py               NUMERICS  compute_masks / flow_error
    src/omnishim/targets.py             NUMERICS  on-the-fly t2.1 targets
    src/omnishim/augment.py             NUMERICS  channel-preserving augment
    tests/unit/test_core.py             NUMERICS
    tests/unit/test_omni_otf.py         NUMERICS
    tests/unit/test_targets_t21.py      NUMERICS
    tests/unit/test_augment_tier2.py    NUMERICS
    src/omnishim/encoders/*.py          LEAD      encoder registry + sam/dino
    src/omnishim/decoders/*.py          LEAD      decoder registry + omni/cellpose
    src/omnishim/checkpoints.py         LEAD      detect/tag/build_net
    src/omnishim/catalog.py             LEAD      CPModels discovery
    src/omnishim/models.py              LEAD      legacy facade + OmniCellposeModel
    src/omnishim/pipeline.py            LEAD      Segmenter
    src/omnishim/cli.py                 LEAD      CLI
    src/omnishim/viewer/*.py            VIEWER    napari viewer port
    tests/unit/test_viewer.py           VIEWER
    src/omnishim/compat/*.py            COMPAT    legacy + MoMa_CPM wrapper
    tests/integration/test_moma_compat.py  COMPAT
    docs/*.md, README.md                LEAD

Only touch files inside your own scope. If you need a change in someone else's
file, message the Lead instead of editing it.

## Architecture

    image -> [encoder] -> planes (flow_y, flow_x, cellprob[, dist, bd])
                         -> [decoder] -> instance mask

An **encoder** owns the network (backbone) and the output-channel layout.
A **decoder** owns the mask reconstruction given the planes.
A **Segmenter** binds one encoder + one decoder + checkpoint provenance.

### omnishim.core.types (already implemented)

    ModelInfo(path, name, family, backbone, nout, tier, is_omni, tagged,
              encoder, decoder, size_bytes, extra)
        .channels -> ("flow_y","flow_x","cellprob") or TIER2_CHANNELS

    DecoderOutput(masks, bounds=None, iscell=None, extras={})

    SegmentationOutput(masks, flows=None, styles=None, diams=None, aux=[], info=None)
        iterable as (masks, flows, styles, diams), .mask property

### omnishim.core.registry (already implemented)

    from omnishim.core.registry import encoders, decoders   # Registry instances
    @encoders.register("cellpose_sam", aliases=("sam",), backbone="sam_vitl")
    class MyEncoder(Encoder): ...

    decoders.get(name) -> class; decoders.create(name, **params) -> instance
    decoders.names() / .describe() / .meta(name)
    entry-point groups: "omnishim.encoders", "omnishim.decoders"

### omnishim.encoders.base.Encoder  (LEAD)

    class Encoder:
        name: ClassVar[str]                 # registry key
        backbone: ClassVar[str]             # "sam_vitl" | "dino_vitl" | ...
        bsize: ClassVar[int]                # tile size used by run_net
        channels: ClassVar[tuple] = TIER1_CHANNELS   # for nout=3

        def __init__(self, nout: int = 3, *, dtype=torch.bfloat16, device=None)
        def build(self) -> torch.nn.Module          # network on device/dtype
        def load_weights(self, path) -> list[str]   # skipped keys
        def split_output(self, yf: torch.Tensor|np.ndarray) -> dict[str, np.ndarray]
            # naming: "flow_y","flow_x","cellprob" (+ "dist","bd" when nout>=5);
            # flows are the (2,H,W) unit-vector pair used by the decoders

### omnishim.decoders.base.Decoder  (LEAD)

    class Decoder:
        name: ClassVar[str]
        tiers: ClassVar[tuple[int, ...]] = (1,)     # checkpoint tiers it serves
        requires_dist: ClassVar[bool] = False       # needs a "dist" plane

        def __init__(self, **params)                # reconstruction defaults
        def reconstruct(self, planes: dict[str, np.ndarray], ctx: ReconstructContext) -> DecoderOutput

    ReconstructContext: dataclass with
        shape: tuple[int,int]        # (Ly, Lx)
        cellprob_threshold: float
        flow_threshold: float
        niter: int|None
        min_size: int
        max_size: int|None
        nclasses: int
        device: torch.device
        tier: int|None

    The two shipped decoders:
        "omnipose"  -> omnishim.masks.compute_masks  (Eikonal, tiers 1/2/3)
        "cellpose"  -> cellpose dynamics.resize_and_compute_masks (heat flow)

### omnishim.checkpoints (LEAD, legacy-compatible)

    OMNI_MARKER_KEY = "omni_reconstruction"
    TIER2_CHANNELS  = ("bd","dist","flow_y","flow_x","cellprob")
    detect_checkpoint(path) -> ModelInfo      # .is_omni/.tier/.nout/.backbone kept
    tag_checkpoint(path, tier=1) -> bool
    inspect_checkpoint(path) -> ModelInfo     # alias with catalog enrichment
    load_backbone_into_net(net, path, device) -> list[str]
    build_net(nout=3, backbone="sam_vitl", init_from="cpsam", device=None,
              use_bfloat16=True, mark_omni=True) -> (net, skipped)
    resolve_model_path(name_or_path) -> str
    CP_NEW_API: bool

### omnishim.catalog (LEAD)

    discover_model_dirs() -> list[Path]       # env OMNISHIM_MODEL_DIRS (os.pathsep),
                                              # then config file, then CPModels defaults
    list_models(models_dir=None, *, inspect=False) -> list[ModelInfo]
    find_model(name_or_path, models_dir=None) -> Path
    register_model(name, path) / model_table() -> str

### omnishim.pipeline (LEAD)

    Segmenter.from_checkpoint(path, *, encoder=None, decoder=None, gpu=None,
                              device=None, nout=None, omni_params=None) -> Segmenter
    .eval(images, **cellpose_eval_kwargs) -> SegmentationOutput
    .predict(image) -> np.ndarray
    .info -> ModelInfo ; .model -> underlying cellpose model ; .release()

### omnishim.models (LEAD, backward compatible with the vendored copy)

    OmniCellposeModel(gpu=False, pretrained_model=None, nout=3,
                      backbone_model=None, omni_params=None, device=None,
                      use_bfloat16=True, decoder=None, encoder=None)
        .eval(x, ..., omni_mask_threshold=, omni_niter=, omni_cluster=,
              omni_diam_threshold=, omni_eps=, omni_min_samples=,
              omni_suppress=, omni_interp=, omni_use_hysteresis=,
              omni_foreground=)
        .last_omni_aux  list of per-image dicts
        .release()

### omnishim.compat (COMPAT)

    omnishim.compat.moma.MoMaCellposeEngine(...)   # MoMa_CPM-shaped facade:
        load_models(model="channel"|"cell"|"all")
        release_models(model="channel"|"cell"|"all")
        eval_images(imgs, model="channel"|"cell")
        describe_models() -> dict
    omnishim.compat.legacy: re-exports for old import sites
    omnishim.compat.engines: "auto"/"cellpose"/"omnishim"/"omnipose" resolution

### omnishim.viewer (VIEWER)

    omnishim.viewer.app: build_viewer(), main(argv=None)
    omnishim.viewer.cli: main(argv=None)   # console script omnishim-viewer
    OmnishimViewerConfig: images_dir, models_dir, engine, autosave...

## Behavioural contracts that must not regress

1. Flow magnitude convention: unit vectors (~5x unit magnitude before
   normalization in flows.py; the x5 factor is applied in the loss, not here).
2. omnishim.masks.compute_masks(dP, dist, bd=..., iscell=...) raises
   NotImplementedError for omni=False / 3D.
3. omnishim.utils exposes edt, EDT_BACKEND, hysteresis_threshold,
   divergence_torch, normalize99, normalize_field, kernel_setup, get_steps,
   diameters, dist_to_diam, fill_holes_and_remove_small_masks.
4. Checkpoint compatibility: a checkpoint is a plain torch state_dict.
   backbone = "dino_*" when "encoder.cls_token" is in the keys else "sam_vitl";
   nout = W2.shape[0] // ps**2; omni marker buffer = "omni_reconstruction".
   Legacy cellpose-3 checkpoints (no W2/encoder.blocks) must be rejected with
   a clear message, not a stack trace.
5. OmniCellposeModel.eval must accept and ignore omni_* kwargs (they are
   stripped before the cellpose parent eval), and must be 2D only.
6. The package must keep working when the local omnishim/ folder of
   Moma_cellPose is not on sys.path (editable install wins).

## Test commands

    cd G:\python_code\omnishim
    G:\miniconda3\envs\Moma_cellpose\python.exe -m pytest tests -q
    G:\miniconda3\envs\Moma_cellpose\python.exe -m pytest tests -q -m "not weights and not gpu"

GPU/weights tests must be marked (pytest markers: slow, gpu, weights, viewer)
and skipped by default when the resource is missing.

## Style

Python >= 3.10, "from __future__ import annotations", type hints on public
APIs, numpy-style docstrings, no side effects at import time, logging via
logging.getLogger("omnishim.<module>").
