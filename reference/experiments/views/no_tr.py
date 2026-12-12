"""Input-only SRSA with per-window normalization. Offline and genuinely past-only readouts."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from model_views import Predictor,normalizer,starts,torch,HASH,TRAIN
from window_engine import Engine

SCALES=(1,2,4,8,16,32)
ROOT=Path(__file__).resolve().parent

def normalize(v):
    q=np.quantile(v,[.25,.5,.75],axis=0)
    spread=q[2]-q[0]
    center=q[1].astype("f4")
    scale=np.where(spread>=1e-3,np.maximum(1e-3,spread/1.349),1.).astype("f4")
    return np.clip((v-center)/scale,-30,30)

def read_scale(engine,x,d):
    """Reads only x; scale indices are converted to wall-clock indices by the caller."""
    n,c=x.shape
    a=np.arange(0,n,d);b=np.minimum(n,a+d)
    v=x if d==1 else (np.add.reduceat(x,a,axis=0,dtype=np.float64)/(b-a)[:,None]).astype("f4")
    k=min(2048,len(v));pos=starts(len(v),2048,512)
    sums=np.zeros(len(v));counts=np.zeros(len(v),np.int32)
    times=[];samples=[]
    # The startup schedule depends only on the number of points received so far.
    # No retrospectively filled early intervals or partial last block in the streaming track.
    for length in (8,16,32,64,128,256,512,1024):
        if length>len(v) or length*d>n:break
        z=engine.predict(normalize(v[:length])[None],allow_graph=False)[0]
        times.append(length*d-1);samples.append(float(z[-1]))
    batch=max(1,min(12,88//c,len(pos)));i=0;checked=False
    while i<len(pos):
        take=pos[i:i+batch]
        try:
            blocks=np.stack([normalize(v[a:a+k]) for a in take])
            if len(take)<batch:blocks=np.concatenate((blocks,np.repeat(blocks[-1:],batch-len(take),axis=0)))
            z=engine.predict(blocks,allow_graph=len(pos)>=3*batch)[:len(take)]
            if not checked:
                ref=engine.pred.window(v[take[0]:take[0]+k],np.arange(k,dtype="f8"),normalizer(v[take[0]:take[0]+k]))["anomaly_logits"].reshape(-1)
                if np.max(np.abs(ref-z[0]))>1e-6:
                    if batch==1:raise ArithmeticError("single-window logit mismatch")
                    batch=max(1,batch//2);continue
                checked=True
        except torch.OutOfMemoryError:
            if batch==1:raise
            batch=max(1,batch//2);torch.cuda.empty_cache();continue
        for p,q in zip(take,z):
            sums[p:p+k]+=q;counts[p:p+k]+=1
            if k==2048 and p%512==0 and (p+k)*d<=n:
                times.append((p+k)*d-1);samples.append(float(q[-1]))
        i+=len(take)
    if np.any(counts<1) or not np.all(np.isfinite(sums)): raise ValueError("invalid scale")
    return sums/counts,np.array(times,dtype="i8"),np.array(samples,dtype="f8")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["dev","eva"]);p.add_argument("--offset",type=int,default=0)
    p.add_argument("--scales",type=int,nargs="+",default=list(SCALES));args=p.parse_args()
    assert set(args.scales)<=set(SCALES)
    with TRAIN.open("rb") as f:
        h=hashlib.sha256()
        while chunk:=f.read(8<<20):h.update(chunk)
        assert h.hexdigest()==HASH
    torch.cuda.set_per_process_memory_fraction(min(.34,11*2**30/torch.cuda.get_device_properties(0).total_memory))
    predictor=Predictor(TRAIN,"cuda");assert predictor.use_bfloat16
    engine=Engine(predictor)
    jobs=json.loads((ROOT/(args.split+".json")).read_bytes())
    jobs.sort(key=lambda r:(r["channels"],-r["n"]))
    # File names and hashes are restricted to I/O; no prefix lengths are passed to read_scale.
    jobs=jobs[args.offset%len(jobs):]+jobs[:args.offset%len(jobs)]
    dst=ROOT/("portable-"+args.split);dst.mkdir(exist_ok=True)
    for row in jobs:
        stem=Path(row["file"]).stem; x=None
        for d in sorted(args.scales,reverse=True):
            path=dst/(stem+"."+str(d)+".npz")
            if path.exists():continue
            with path.with_suffix(".lock").open("a") as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if path.exists():continue
                if x is None:
                    src=Path("/data1/zhangchen/2026-11-26/benchmarks/TSB-AD-M")/row["file"]
                    assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
                    x=pd.read_csv(src,usecols=lambda col:col!="Label").dropna().to_numpy(dtype="f4")
                    assert x.shape==(row["n"],row["channels"])
                start=time.monotonic();z,t,s=read_scale(engine,x,d)
                tmp=path.with_suffix(".part")
                with tmp.open("wb") as f:np.savez_compressed(f,offline=z,emissions=t,causal=s,source=row["source_sha"],checkpoint=HASH)
                tmp.replace(path);print(stem,d,round(time.monotonic()-start,1),flush=True)

if __name__=="__main__":main()
