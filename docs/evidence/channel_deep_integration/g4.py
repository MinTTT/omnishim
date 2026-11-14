import subprocess, sys, json
mods=["moma_pipeline","moma_pipeline.models","moma_pipeline.models.engine","moma_pipeline.models.defaults","omnishim.compat","omnishim.compat.moma"]
code=("import sys,importlib,json; importlib.import_module(sys.argv[1]); "
      "bad=[m for m in sys.modules if m=='torch' or m.startswith('torch.') or m=='cellpose' or m.startswith('cellpose.') "
      "or m=='omnishim.models' or m=='omnishim.pipeline']; print(json.dumps(sorted(bad)))")
rows=[]
for m in mods:
    r=subprocess.run([sys.executable,"-B","-c",code,m],capture_output=True,text=True)
    rows.append(dict(module=m,exit=r.returncode,forbidden=json.loads(r.stdout.strip()) if r.returncode==0 else r.stderr[-400:]))
print(json.dumps(rows,indent=2))
open(sys.argv[1],"w").write(json.dumps(rows,indent=2))
