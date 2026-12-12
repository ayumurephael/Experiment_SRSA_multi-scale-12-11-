"""Run the frozen compact or cumulative Softplus detector on an external array."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

PRESETS={"1-2":(1,2),"1-2-4":(1,2,4),"1-2-4-8":(1,2,4,8),"1-2-4-8-16":(1,2,4,8,16),
         "1-2-4-8-16-32":(1,2,4,8,16,32),"1-8-32":(1,8,32)}

def read_offline(engine,x,scale):
    from no_tr import normalize,normalizer,starts,torch
    n,c=x.shape
    a=np.arange(0,n,scale);b=np.minimum(n,a+scale)
    grid=x if scale==1 else (np.add.reduceat(x,a,axis=0,dtype=np.float64)/(b-a)[:,None]).astype("f4")
    width=min(2048,len(grid))
    offsets=starts(len(grid),2048,512)
    batch=max(1,min(12,88//c,len(offsets)))
    accum=np.zeros(len(grid))
    count=np.zeros(len(grid),np.int32)
    first=0
    while first<len(offsets):
        where=offsets[first:first+batch]
        windows=np.stack([normalize(grid[p:p+width]) for p in where])
        if len(windows)<batch:
            windows=np.concatenate((windows,np.repeat(windows[-1:],batch-len(windows),axis=0)))
        try:
            result=engine.predict(windows,allow_graph=len(offsets)>=3*batch)
            if first==0:
                raw=grid[where[0]:where[0]+width]
                expected=engine.pred.window(raw,np.arange(width,dtype="f8"),normalizer(raw))["anomaly_logits"].reshape(-1)
                if np.max(np.abs(result[0]-expected))>1e-6:
                    if batch==1:raise ValueError("single-window parity failure")
                    batch=max(1,batch//2)
                    continue
        except torch.cuda.OutOfMemoryError:
            if batch==1:raise
            batch=max(1,batch//2)
            engine.active=None
            engine.graph=None
            torch.cuda.empty_cache()
            continue
        for p,z in zip(where,result):
            accum[p:p+width]+=z;count[p:p+width]+=1
        first+=len(where)
    if np.any(count==0) or not np.isfinite(accum).all():raise ValueError("invalid neural output")
    return accum/count

def fuse(x,scales,reader,readout="equal"):
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():raise ValueError("finite [T,C] required")
    if readout not in ("equal","octave-interpolation"):
        raise ValueError("invalid readout")
    weighted=readout=="octave-interpolation"
    if weighted and tuple(scales)!=(1,8,32):
        raise ValueError("the sparse octave interpolation uses the calibrated 1/8/32 grid")
    weights={1:2./6,8:2.5/6,32:1.5/6} if weighted else {}
    result=np.zeros(len(x),np.float64)
    clock=np.arange(len(x))
    for d in scales:
        a=np.arange(0,len(x),d);b=np.minimum(len(x),a+d)
        z=reader(x,d)
        if z.shape!=(len(a),) or not np.isfinite(z).all():raise ValueError("invalid logit grid")
        evidence=np.logaddexp(0.,np.interp(clock,(a+b-1)/2,z))
        result+=weights[d]*evidence if weighted else evidence
    return result if weighted else result/len(scales)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",type=Path,required=True,help="extracted SRSA-16k offline inference bundle")
    p.add_argument("--weights",type=Path,required=True);p.add_argument("--observations",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--scales",choices=sorted(PRESETS),default="1-8-32")
    p.add_argument("--readout",choices=["equal","octave-interpolation"],default="equal")
    args=p.parse_args()
    if args.output.exists() or args.output.suffix!=".npy":raise ValueError("choose a new .npy output")
    sys.path.insert(0,str(args.bundle.resolve()))
    from model_views import HASH,PUBLIC_HASH,Predictor
    from window_engine import Engine
    m=hashlib.sha256()
    with args.weights.open("rb") as f:
        while block:=f.read(8<<20):m.update(block)
    if m.hexdigest() not in (PUBLIC_HASH,HASH):raise ValueError("unrecognized 16k checkpoint")
    model=Predictor(args.weights,"cuda")
    if not model.use_bfloat16:raise ValueError("reference computation uses CUDA BF16")
    engine=Engine(model)
    x=np.load(args.observations,allow_pickle=False).astype("f4",copy=False)
    score=fuse(x,PRESETS[args.scales],lambda v,d:read_offline(engine,v,d),args.readout)
    with args.output.open("xb") as f:np.save(f,score,allow_pickle=False)
if __name__=="__main__":main()
