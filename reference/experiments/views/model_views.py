"""SRSA input-view experiment. Generation consumes observations and public reference length only."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

if not hasattr(torch,"get_autocast_dtype"):
    old_autocast = torch.is_autocast_enabled
    torch.is_autocast_enabled = lambda device="cuda": old_autocast() if device=="cuda" else torch.is_autocast_cpu_enabled()
    torch.get_autocast_dtype = lambda device: torch.get_autocast_gpu_dtype() if device=="cuda" else torch.get_autocast_cpu_dtype()
from shifted_attention.evaluation.inference import Predictor, normalizer, starts

HERE=Path(__file__).resolve().parent
DATA=Path("/data1/zhangchen/2026-11-26/benchmarks/TSB-AD-M")
TRAIN=Path("/data1/zhangchen/2026-12-05/fast-production/srsa-guarded-v1/checkpoints/seed-17/step-016000.pt")
PUBLIC=HERE/"srsa-256-step16000.pt"
HASH="a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1"
PUBLIC_HASH="7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa"
VIEWS=("avg2","avg8","avg32","d1","d2","p2","p4","p8","p16","p32")

def construct(x,cut,view):
    if view.startswith("avg"):
        width=int(view[3:])
        # Causal box, actual denominator for the first incomplete window.
        idx=np.arange(len(x));lo=np.maximum(0,idx-width+1)
        acc=np.empty((len(x)+1,x.shape[1]),np.float64)
        acc[0]=0
        np.cumsum(x,axis=0,dtype=np.float64,out=acc[1:])
        y=((acc[idx+1]-acc[lo])/(idx+1-lo)[:,None]).astype("f4")
    elif view in ("d1","d2"):
        y=x
        for _ in range(int(view[1])):
            y=np.diff(y,axis=0,prepend=y[:1])
    elif view.startswith("p"):
        d=int(view[1:])
        a=np.arange(0,len(x),d);b=np.minimum(a+d,len(x))
        y=(np.add.reduceat(x,a,axis=0,dtype=np.float64)/(b-a)[:,None]).astype("f4")
        # Estimate view statistics from transformed prefix alone, including its own partial last bin.
        ca=np.arange(0,cut,d);cb=np.minimum(ca+d,cut)
        ref=(np.add.reduceat(x[:cut],ca,axis=0,dtype=np.float64)/(cb-ca)[:,None]).astype("f4")
        return y,normalizer(ref)
    else: raise ValueError(view)
    return y,normalizer(y[:cut])

@torch.inference_mode()
def infer(pred,view,stats):
    k=min(2048,len(view));n,c=view.shape
    positions=starts(n,2048,512)
    norm=np.clip((view-stats[0])/stats[1],-30,30)
    sums=np.zeros(n,dtype="f8");counts=np.zeros(n,dtype="i4")
    batch=max(1,min(20,88//c,len(positions)))
    times=torch.arange(k,dtype=torch.float64,device="cuda")
    i=0;checked=False
    while i<len(positions):
        take=positions[i:i+batch]
        try:
            v=torch.from_numpy(np.stack([norm[a:a+k] for a in take])).cuda()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=pred.model(v,torch.ones_like(v,dtype=torch.bool),times.expand(len(take),-1),
                               torch.ones((len(take),c),device="cuda",dtype=torch.bool))
            scores=out["anomaly_logits"].float().cpu().numpy()
            if not bool(out["anomaly_valid"].all()) or not np.isfinite(scores).all():raise ValueError("invalid logits")
            del v,out
            if not checked:
                gold=pred.window(view[take[0]:take[0]+k],np.arange(k,dtype="f8"),stats)["anomaly_logits"].reshape(-1)
                if np.max(np.abs(gold-scores[0]))>1e-6:
                    if batch==1:raise ValueError("single-window parity failure")
                    batch=max(1,batch//2);continue
                checked=True
        except torch.cuda.OutOfMemoryError:
            if batch==1:raise
            batch=max(1,batch//2);torch.cuda.empty_cache();continue
        for a,s in zip(take,scores):sums[a:a+k]+=s;counts[a:a+k]+=1
        i+=len(take)
    assert np.all(counts>0)
    return sums/counts

def main():
    ap=argparse.ArgumentParser();ap.add_argument("split",choices=["dev","eva"]);ap.add_argument("--views",nargs="+",choices=VIEWS,default=VIEWS)
    ap.add_argument("--offset",type=int,default=0);args=ap.parse_args()
    path=TRAIN if TRAIN.exists() else PUBLIC
    with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==(HASH if path==TRAIN else PUBLIC_HASH) if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()==(HASH if path==TRAIN else PUBLIC_HASH)
    torch.set_num_threads(1)
    props=torch.cuda.get_device_properties(0);torch.cuda.set_per_process_memory_fraction(min(.32,11*2**30/props.total_memory))
    predictor=Predictor(path,"cuda");assert predictor.use_bfloat16
    rows=json.loads((HERE/(args.split+".json")).read_bytes())
    jobs=[(r,v) for r in rows for v in args.views]
    jobs.sort(key=lambda item: (item[0]["n"]*item[0]["channels"]/ (int(item[1][1:]) if item[1][0]=="p" else 1)),reverse=True)
    # Perturb worker entry order. All workers may finish remaining unlocked files.
    jobs=jobs[args.offset%len(jobs):]+jobs[:args.offset%len(jobs)]
    folder=HERE/args.split;folder.mkdir(exist_ok=True)
    for r,view in jobs:
        stem=Path(r["file"]).stem
        output=folder/(stem+"."+view+".npy")
        if output.exists():continue
        with output.with_suffix(".lock").open("a") as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if output.exists():continue
            source=DATA/r["file"]
            if hashlib.sha256(source.read_bytes()).hexdigest()!=r["source_sha"]:raise ValueError(source)
            data=pd.read_csv(source).dropna()
            raw=data.iloc[:,:-1].to_numpy(dtype="f4")
            assert raw.shape==(r["n"],r["channels"]) and "Label"==data.columns[-1]
            values,stats=construct(raw,r["cut"],view)
            score=infer(predictor,values,stats)
            temp=output.with_suffix(".part")
            with temp.open("wb") as fp:np.save(fp,score)
            temp.replace(output);print(r["file"],view,len(score),flush=True)

if __name__=="__main__":main()
