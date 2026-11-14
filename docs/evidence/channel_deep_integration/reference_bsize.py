import sys, os, json, time, csv, gc
sys.dont_write_bytecode=True
sys.path.insert(0,r"G:/python_code/omnishim/tests/model_training/dino_omnipose_channelseg/scripts/r001")
import framework as fw
fw.pin_gpu()
import torch, numpy as np, cellpose.models as cm
from cellpose import io
import evaluate_channels as ec
calls=[]
orig=cm.run_net
def record(net,*args,**kwargs):
    calls.append(dict(bsize=kwargs.get("bsize"), batch_size=kwargs.get("batch_size"),tile_overlap=kwargs.get("tile_overlap"),augment=kwargs.get("augment")))
    return orig(net,*args,**kwargs)
cm.run_net=record
p=r"G:/python_code/omnishim/tests/model_training/dino_omnipose_channelseg/runs/r001_final/model/chseg_finetune_deep_s20260904_selected_epoch_99"
row=fw.read_manifest('test')[0];fw.verify_files([row]);image=io.imread(row['image_path'])
t=time.perf_counter(); pred=ec.DeepPredictor(p,373);mask=pred(image)
ref=fw.read_gt(fw.TEST_ROOT/fw.SELECTED_MODEL_ID/'masks'/(row['sample_id']+'.tif'))
r=dict(route='evaluate_channels.DeepPredictor reference',sample_id=row['sample_id'],run_net_calls=calls,identical=bool(np.array_equal(mask,ref)),seconds=time.perf_counter()-t,gpu=torch.cuda.get_device_name(0),params=pred.params)
print(json.dumps(r,indent=2),flush=True)
pred.release()
with open(r"C:/Users/pan_c/AppData/Local/Temp/claude/af0484278e977e19/2dd36918-d3c5-4659-9e48-ac403c5cf93b/scratchpad/g1/reference_bsize.json",'w') as h:json.dump(r,h,indent=2)
