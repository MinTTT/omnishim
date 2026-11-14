
"""Channel eval-param matrix on every call path (no GPU, no model weights loaded)."""
import sys, os, json
sys.dont_write_bytecode = True
ROOT = sys.argv[1]                      # repo root to test (current or snapshot)
MP = sys.argv[2]                        # Moma_pipeline root
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(MP, "src"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
LEGACY = r"G:/python_code/Moma_cellPose/CPModels/cellpose_sideGrooves_20250708-2"
DEEP = r"G:/python_code/Moma_cellPose/CPModels/models/dino_omnipose_channel_deep_r001_20261108_s20260904"

from omnishim.compat.moma import MoMaCellposeEngine

class FakeModel:
    def __init__(self): self.calls = []
    def eval(self, imgs, **kwargs):
        self.calls.append((imgs, kwargs)); return ("masks", "flows", "styles")
    def release(self): pass

def probe(label, path, params="NOARG"):
    engine = MoMaCellposeEngine(cell_model_path="unused-cells", channel_model_path=path) if params == "NOARG" \
        else MoMaCellposeEngine(cell_model_path="unused-cells", channel_model_path=path,
                                channel_model_params=params)
    engine.channel_model = FakeModel()
    engine.eval_images("img", model="channel")
    sent = engine.channel_model.calls[-1][1]
    out = {"label": label, "engine_params": dict(engine.eval_channel_params), "eval_kwargs": sent}
    try: out["source"] = engine.channel_params_source
    except Exception as exc: out["source"] = "n/a(%s)" % type(exc).__name__
    return out

rows = [probe("A legacy, no params", LEGACY),
        probe("B legacy, {} (MomaFOV-style)", LEGACY, {}),
        probe("C legacy, explicit", LEGACY, {"diameter": 45, "min_size": 7}),
        probe("D deep, no params", DEEP),
        probe("E deep, {} (MomaFOV-style)", DEEP, {}),
        probe("F deep, explicit", DEEP, {"diameter": 45, "min_size": 7})]

# moma_pipeline facade: default (no path -> package default) and rollback path
import moma_pipeline.models as mpm
default_path = mpm.DEFAULT_CHANNEL_MODEL_PATH
for label, kwargs in (("G moma_pipeline default (no params)", {}),
                      ("H moma_pipeline rollback path (no params)", {"channel_model_path": LEGACY}),
                      ("I moma_pipeline default, {} (MomaFOV-created engine)", {}),
                      ("J moma_pipeline rollback, {} (MomaFOV-created engine)", {"channel_model_path": LEGACY})):
    use = dict(kwargs)
    if label.startswith("I"):
        use.update(cell_model_params={}, channel_model_params={})
    elif label.startswith("J"):
        use.update(cell_model_params={}, channel_model_params={})
    engine = mpm.create_engine(**use)
    engine._engine.channel_model = FakeModel()
    engine.eval_images("img", model="channel")
    rows.append({"label": label, "channel_model_path": os.path.basename(str(engine.channel_model_path)),
                 "engine_params": dict(engine.eval_channel_params),
                 "eval_kwargs": engine._engine.channel_model.calls[-1][1],
                 "source": getattr(engine, "channel_params_source", "n/a")})
print(json.dumps({"root": ROOT, "default_channel_model": os.path.basename(default_path), "rows": rows},
                 indent=2, default=str))
