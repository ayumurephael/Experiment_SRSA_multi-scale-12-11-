"""Grade input-only inference after scores are fixed. Closed-block output is held forward."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
import argparse, json, sys, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
from state_scores import gaussian_rank
from scale_fusion import align, HERE
from raw.run import evaluate,CACHE,DEV
from portable_readout import streaming_at_points

def case(arg):
    row,split,scales=arg;f=row["file"];stem=Path(f).stem;key="-".join(map(str,scales))
    root=HERE/"logits"/("portable-"+split)
    dst=HERE/"portable-results"/split/key/(stem+".json")
    if dst.exists():return
    records=[root/(stem+"."+str(d)+".npz") for d in scales]
    if not all(p.exists() for p in records):return
    bk=HERE/"raw"/"crossfit"/split/(stem+".npy")
    if not bk.exists():return
    xdata=CACHE/"TSB-AD-M"/f
    assert hashlib.sha256(xdata.read_bytes()).hexdigest()==row["source_sha"]
    df=pd.read_csv(xdata);keep=df.drop(columns="Label").notna().all(axis=1)
    y=df.Label[keep].to_numpy();n=len(y)
    assert n==row["n"] and np.isfinite(y).all() and set(np.unique(y))<={0,1}
    traces=[];grids=[]
    for d,path in zip(scales,records):
        with np.load(path) as item:
            assert str(item["source"])==row["source_sha"] and str(item["checkpoint"])==DEV["model"]
            z=item["offline"]
            assert len(z)==(n+d-1)//d and np.all(np.isfinite(z))
            traces.append(align(z,d,n));grids.append((item["emissions"],item["causal"]))
    offline=expit(np.mean(traces,axis=0));causal=streaming_at_points(grids,n)
    aux=np.load(bk);assert aux.shape==(n,) and np.isfinite(aux).all()
    candidates=dict(offline=offline,stream=causal,offline_crossfit=gaussian_rank(offline)+aux,standalone_crossfit=aux)
    values=evaluate(y.astype(np.int8),candidates,row["period"])
    rec=dict(file=f,source=row["source_sha"],period=row["period"],values=values,
             first_emission=min((t[0].item() for t,s in grids if len(t)),default=None))
    tmp=dst.with_suffix(f".{os.getpid()}.part");tmp.write_text(json.dumps(rec,allow_nan=False),"utf8");tmp.replace(dst)

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=["dev","eva"]);p.add_argument("--scales",type=int,nargs="+",default=[1,2,4,8,16,32]);args=p.parse_args()
    rows=json.loads((HERE/(args.split+".json")).read_bytes())
    folder=HERE/"portable-results"/args.split/"-".join(map(str,args.scales));folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(3) as ex:list(ex.map(case,[(r,args.split,args.scales) for r in rows]))
    files=[folder/(Path(r["file"]).stem+".json") for r in rows]
    receipts=[json.loads(f.read_bytes()) for f in files if f.exists()]
    print(len(receipts),"/",len(rows))
    if len(receipts)==len(rows):
        summary={key:float(np.mean([r["values"][key] for r in receipts])) for key in receipts[0]["values"]}
        (folder/"summary.json").write_text(json.dumps(dict(count=len(rows),means=summary),indent=2),"utf8")
        print(summary)

if __name__=="__main__":main()
