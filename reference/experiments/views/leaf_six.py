"""Transfer the development-locked conditional-state fusion to all six fixed SRSA resolutions."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import logit,expit
from leaf_experiment import HERE,OUTPUT,version,load,evaluate,data
from leaf_scores import normal_rank

def run(f):
    stem=Path(f).stem
    dst=OUTPUT/"six"/(stem+".json")
    if dst.exists():return
    _,y,cut,base,dual,period,src=load(f,False)
    lock=json.loads((OUTPUT/"lock.json").read_bytes())
    assert lock["source_sha256"]==version()
    q=np.load(OUTPUT/"eva"/(stem+".npy"),allow_pickle=False)
    parts=[logit(np.clip(base,1e-15,1-1e-15))]
    from raw.run import OLD
    with np.load(HERE/"archived-logits"/(stem+".npz")) as arc:
        for d in (2,4,8,16,32):
            if str(d) in arc:
                z=arc[str(d)]
            elif d==8:
                z=np.load(OLD/"scale8"/"scales"/(stem+".npy"))
            else: raise ValueError("missing resolution "+str(d))
            a=np.arange(0,len(base),d)
            b=np.minimum(a+d,len(base))
            if len(z)!=len(a):raise ValueError("wrong compressed length")
            parts.append(np.interp(np.arange(len(base)),(a+b-1)*.5,z))
    six=expit(np.mean(parts,axis=0))
    values=evaluate(y,{"six":six,"six_leaf":normal_rank(six)+lock["weight"]*q},period)
    expected=json.loads((OLD/"scale8"/"multires"/(stem+".json")).read_bytes())["scores"]["1_2_4_8_16_32"]
    if abs(values["six"]-expected)>=1e-8:raise ValueError("frozen six-scale score drift")
    dst.write_text(json.dumps(dict(file=f,source_sha256=src,metrics=values),allow_nan=False))

if __name__=="__main__":
    folder=OUTPUT/"six";folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,data.INDEX))
    vals=[json.loads((folder/(Path(f).stem+".json")).read_bytes())["metrics"] for f in data.INDEX]
    summary={k:float(np.mean([r[k] for r in vals])) for k in vals[0]}
    (folder/"summary.json").write_text(json.dumps(summary,indent=2))
    print(len(vals),summary)
