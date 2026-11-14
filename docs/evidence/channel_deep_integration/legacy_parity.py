import sys,os,json,time,gc,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[1]+'/src')
sys.path.insert(0,sys.argv[2]+'/src')
os.environ['CUDA_VISIBLE_DEVICES']='GPU-d7cfba19-e585-f1b4-7ec4-39b3bfc8f235'
from omnishim.compat.moma import MoMaCellposeEngine
import numpy as np,torch
from skimage import io
P=r'G:/python_code/Moma_cellPose/CPModels/cellpose_sideGrooves_20250708-2'
rows=[]
for tag,im in [('seqa',r'G:/python_code/Moma_cellPose/FOV_example_data/SeqA_SpotDet/fov_0/bf/fov_0_bf_t_0.tiff'),('tie',r'G:/python_code/Moma_cellPose/FOV_example_data/DataFromTiE/fov_0/phase/t0.tiff')]:
    for suffix,pars in [('default',None),('empty',{})]:
        e=MoMaCellposeEngine(channel_model_path=P,channel_model_params=pars,gpu=True)
        t=time.perf_counter();m=np.asarray(e.eval_images(io.imread(im),'channel')[0]);sec=time.perf_counter()-t
        filename=tag+'_'+suffix+'.npy';np.save(Path(sys.argv[3])/filename,m)
        rows.append(dict(tag=tag,mode=suffix,kwargs=dict(e.eval_channel_params),count=int(m.max()),seconds=sec,filename=filename,mask_sha256=hashlib.sha256(m.tobytes()).hexdigest()))
        e.release_models('all');del e;gc.collect();torch.cuda.empty_cache()
json.dump(rows,open(Path(sys.argv[3])/'results.json','w'),indent=2)
print(json.dumps(rows),flush=True)
