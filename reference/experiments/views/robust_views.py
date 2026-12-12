"""Input-only offline sensor-level empirical tails; development selection precedes evaluation."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
sys.path.insert(0,str(Path(__file__).resolve().parent/"raw"))
from raw.run import CACHE,evaluate
from state_scores import gaussian_rank

HERE=Path(__file__).resolve().parent
OUT=HERE/"robust"
VIEWS=("level","variation","joint","joint_crossfit")

def sparse_tail(v):
    # Convert measurements to dimensionless two-sided midrank tail surprisal per sensor.
    n,c=v.shape
    u=(rankdata(v,axis=0,method="average")-.5)/n
    tail=-np.log(2*np.minimum(u,1-u))
    keep=int(np.ceil(np.sqrt(c)))
    return np.partition(tail,-keep,axis=1)[:,-keep:].mean(1)

def views(x):
    n=len(x);t=np.arange(n)
    by={k:[] for k in ("level","variation")}
    for d in (1,2,4,8,16,32):
        a=np.arange(0,n,d);b=np.minimum(n,a+d);mid=(a+b-1)/2
        if len(a)<2:continue
        z=np.add.reduceat(x,a,axis=0,dtype=np.float64)/(b-a)[:,None]
        # Absolute first difference detects both intermittency and unusual inactivity.
        v=np.abs(np.diff(z,axis=0));v=np.concatenate((v[:1],v))
        for key,signal in (("level",z),("variation",v)):
            u=sparse_tail(signal)
            by[key].append(gaussian_rank(np.interp(t,mid,u)))
    return {k:gaussian_rank(np.max(v,axis=0)) if v else np.zeros(n) for k,v in by.items()}

def run(args):
    row,split,chosen=args
    f=row["file"];stem=Path(f).stem;folder=OUT/split;receipt=folder/(stem+".json")
    if receipt.exists():return
    src=CACHE/"TSB-AD-M"/f
    assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
    x=pd.read_csv(src,usecols=lambda col:col!="Label").dropna().to_numpy(dtype="f4")
    assert x.shape==(row["n"],row["channels"])
    v=views(x);aux=np.load(HERE/"raw"/"crossfit"/split/(stem+".npy"))
    v["joint"]=gaussian_rank((v["level"]+v["variation"])/2)
    v["joint_crossfit"]=gaussian_rank(v["joint"]+aux)
    z=v if chosen is None else {chosen:v[chosen]}
    if chosen is not None:
        p=folder/(stem+".npy");np.save(p,z[chosen].astype("f4"))
    df=pd.read_csv(src)
    assert df.Label.notna().all()
    y=df.Label[df.drop(columns="Label").notna().all(axis=1)].to_numpy(dtype="uint8")
    metrics=evaluate(y,z,row["period"])
    receipt.write_text(json.dumps(dict(file=f,values=metrics,source=row["source_sha"])),encoding="utf8")

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=("dev","eva"));a=p.parse_args()
    rows=json.loads((HERE/(a.split+".json")).read_bytes());folder=OUT/a.split;folder.mkdir(exist_ok=True,parents=True)
    chosen=None if a.split=="dev" else json.loads((OUT/"lock.json").read_bytes())["chosen"]
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[(r,a.split,chosen) for r in rows]))
    metrics=[json.loads((folder/(Path(r["file"]).stem+".json")).read_bytes())["values"] for r in rows]
    means={k:float(np.mean([v[k] for v in metrics])) for k in metrics[0]}
    obj=dict(count=len(rows),means=means,scoring="input-only offline; global empirical ranks, local block center interpolation")
    if a.split=="dev":
        obj["chosen"]=max(VIEWS,key=means.get);obj["sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/("lock.json" if a.split=="dev" else "evaluation.json")).write_text(json.dumps(obj,indent=2),encoding="utf8")
    print(obj)

if __name__=="__main__":
    main()
