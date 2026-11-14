"""G3: the legacy channel model still loads and runs through MoMaCellposeEngine with old params."""
import sys, os, json, time, gc
sys.dont_write_bytecode=True
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-d7cfba19-e585-f1b4-7ec4-39b3bfc8f235"
import numpy as np, torch
from skimage import io
from omnishim.compat.moma import MoMaCellposeEngine
from omnishim.checkpoints import inspect_checkpoint
LEGACY=r"G:/python_code/Moma_cellPose/CPModels/cellpose_sideGrooves_20250708-2"
DEEP=r"G:/python_code/Moma_cellPose/CPModels/models/dino_omnipose_channel_deep_r001_20261108_s20260904"
IMAGE=r"G:/python_code/Moma_cellPose/FOV_example_data/SeqA_SpotDet/fov_0/bf/fov_0_bf_t_0.tiff"
out={}
for label,path in (("legacy",LEGACY),("deep",DEEP)):
    engine=MoMaCellposeEngine(cell_model_path="unused",channel_model_path=path,gpu=True)
    t=time.perf_counter();engine.load_models("channel");load=time.perf_counter()-t
    params=dict(engine.eval_channel_params)
    image=io.imread(IMAGE)
    t=time.perf_counter();result=engine.eval_images(image,model="channel");run=time.perf_counter()-t
    mask=np.asarray(result[0]);del result
    info=inspect_checkpoint(path)
    out[label]=dict(checkpoint=path,sha256=None,family=info.family,encoder=info.encoder,decoder=info.decoder,nout=info.nout,
        channel_model_class=type(engine.channel_model).__module__+"."+type(engine.channel_model).__name__,
        params=params,params_source=engine.channel_params_source,load_seconds=round(load,2),eval_seconds=round(run,2),
        mask_shape=list(mask.shape),mask_dtype=str(mask.dtype),n_channels=int(mask.max()),nonempty=int(mask.max())>0,
        gpu=torch.cuda.get_device_name(0))
    print(json.dumps(out[label]),flush=True)
    engine.release_models("all");del engine;gc.collect();torch.cuda.empty_cache()
import hashlib
for label,path in (("legacy",LEGACY),("deep",DEEP)):
    h=hashlib.sha256()
    with open(path,"rb") as fh:
        for chunk in iter(lambda: fh.read(1<<24), b""):h.update(chunk)
    out[label]["sha256"]=h.hexdigest()
with open(os.path.join(sys.argv[1],"g3_legacy.json"),"w") as fh:json.dump(out,fh,indent=2)
print("G3_GPU_DONE",flush=True)
