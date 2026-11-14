"""G2: real MomaFOV.detect_and_crop_channels with actual channel and cell models.
Copies only the first real frame into Moma_pipeline's allowed gate folder, preserving bytes.
Channel/GT replay on 3 R001 images uses the identical method; GT replay stubs only cell
inference to two labels per crop, so boxes compare channel geometry independently of cell-fill filtering.
"""
import sys, os, json, time, csv, gc, shutil, hashlib
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,r"G:/python_code/omnishim/tests/model_training/dino_omnipose_channelseg/scripts/r001")
import framework as fw
fw.pin_gpu()
import numpy as np, torch, tifffile
from moma_pipeline.detection.fov import MomaFOV
from moma_pipeline.models import create_engine
from moma_pipeline.models.defaults import DEFAULT_CHANNEL_MODEL_PATH, LEGACY_CHANNEL_MODEL_PATH
from moma_pipeline.io.images import getChamberBoxes_CPM
BASE=Path(r"G:/python_code/Moma_pipeline/scripts_dev/integration_channel_gate")
BASE.mkdir(parents=True,exist_ok=True)
OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=True)
class Log:
    def __init__(self):self.lines=[]
    def write_log(self,line):self.lines.append(line)
class CellReplay:
    def eval(self,images,**kw):
        masks=[]
        for image in images:
            m=np.ones(image.shape,np.int32);m[image.shape[0]//2:]=2;masks.append(m)
        return masks,[],[]
class ChannelReplay:
    def __init__(self,mask):self.mask=mask
    def eval(self,*a,**kw):return self.mask,[],[]
def prepare(source,label):
    folder=BASE/label/'fov_0'/'phase';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'t0.tiff';shutil.copyfile(source,dest)
    assert fw.sha256(source)==fw.sha256(dest)
    return str(folder.parent)
def extract_boxes(log):
    import ast,re
    boxes={}
    for line in log.lines:
        m=re.search(r'Channel (\d+): (\{.*\})',line)
        if m:boxes[int(m[1])]=ast.literal_eval(m[2])
    return boxes
def run(source,label,legacy=False,gt=None,cell_replay=False):
    folder=prepare(source,label);log=Log()
    # Crucial default-own-engine proof: do NOT pass MoMa_CP_model or model params.
    obj=MomaFOV(folder,'phase',log_recorder=log,dt_jobs=1)
    engine=obj.MoMa_CP_model
    if legacy:engine._engine.channel_model_path=LEGACY_CHANNEL_MODEL_PATH
    if gt is not None:engine._engine.channel_model=ChannelReplay(gt)
    if cell_replay:engine._engine.cell_model=CellReplay()
    params=dict(engine.eval_channel_params)
    calls=[]
    original=engine.eval_images
    def capture(imgs,model='channel'):
        calls.append(dict(model=model,kwargs=dict(engine.eval_channel_params if model=='channel' else engine.eval_cell_params)))
        return original(imgs,model=model)
    engine.eval_images=capture
    start=time.perf_counter();error=None;ret=None
    try:ret=obj.detect_and_crop_channels(channel_mask_save=False)
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    seconds=time.perf_counter()-start
    engine.release_models('all');gc.collect();torch.cuda.empty_cache()
    (OUT/(label+'.log')).write_text('\n'.join(log.lines),encoding='utf8')
    rec=dict(label=label,source=str(source),source_sha256=fw.sha256(source),copied_fov=folder,
             own_engine_created=True,channel_model=str(engine.channel_model_path),params=params,
             params_source=engine.channel_params_source,actual_eval_calls=calls,
             channel_boxes_before_cell_filter=extract_boxes(log),filled_channel_boxes=obj.channel_boxes,
             filled_count=len(obj.channel_boxes),directions=obj.channel_directions,
             seconds=seconds,return_code=ret,error=error,cell_replay=cell_replay)
    print(json.dumps({k:v for k,v in rec.items() if k not in ('channel_boxes_before_cell_filter','filled_channel_boxes','directions')},default=str),flush=True)
    return rec
results=[]
for label,source in [('seqa',r"G:/python_code/Moma_cellPose/FOV_example_data/SeqA_SpotDet/fov_0/bf/fov_0_bf_t_0.tiff"),
                     ('tie',r"G:/python_code/Moma_cellPose/FOV_example_data/DataFromTiE/fov_0/phase/t0.tiff")]:
    results.append(run(source,label+'_new'))
    results.append(run(source,label+'_legacy',legacy=True))
# Compare new pipeline boxes to GT-mask boxes on first three test images. Same row/direction/filtering route.
rows=fw.read_manifest('test')[:3];fw.verify_files(rows)
for i,row in enumerate(rows):
    results.append(run(row['image_path'],f'test{i}_new',cell_replay=True))
    results.append(run(row['image_path'],f'test{i}_gt',gt=fw.read_gt(row['mask_path']),cell_replay=True))
comparisons=[]
for i in range(0,len(results),2):
    a,b=results[i:i+2];ab=list(a['channel_boxes_before_cell_filter'].values());bb=list(b['channel_boxes_before_cell_filter'].values())
    pairs=[];used=set()
    for box in ab:
        candidates=[(fw.box_iou(box,other),j,other) for j,other in enumerate(bb) if j not in used]
        if not candidates:continue
        value,j,other=max(candidates,key=lambda x:x[0])
        if value>=0.5:
            used.add(j);d={key:int(box[key])-int(other[key]) for key in fw.BOX_KEYS}
            pairs.append(dict(iou=value,linf=max(abs(v) for v in d.values()),delta=d,new_box=box,comparison_box=other))
    comparisons.append(dict(new=a['label'],comparison=b['label'],n_new=len(ab),n_comparison=len(bb),n_pairs=len(pairs),
                            pairs=pairs,median_linf=float(np.median([p['linf'] for p in pairs])) if pairs else None))
with (OUT/'g2_summary.json').open('w') as h:json.dump(dict(results=results,comparisons=comparisons,gpu=torch.cuda.get_device_name(0)),h,indent=2,default=str)
print('G2_DONE',[(r['label'],r['filled_count'],r['error']) for r in results],flush=True)
