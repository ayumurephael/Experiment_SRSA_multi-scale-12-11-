"""Run A–G from a fixed SRSA checkpoint. The model receives only observed values."""
import argparse
import copy
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
from model_views import HASH, PUBLIC_HASH, Predictor, starts, torch
from window_engine import Engine
from views import observations,normalizer,interpolate_rows

HERE=Path(__file__).resolve().parent
DESIGN_SHA=hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest()

def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        while True:
            data=f.read(8 << 20)
            if not data: break
            digest.update(data)
    return digest.hexdigest()

class PointEngine(Engine):
    """Return the exact tensor consumed by the final point head, plus its usual logit."""
    def eager(self,v,obs,t,cm):
        b,k,_=v.shape
        parts=[]
        def capture(module,args):
            parts.append(args[0].reshape(b,-1,args[0].shape[-1]))
        handle=self.pred.model.point_score.register_forward_pre_hook(capture)
        try:
            scores=super().eager(v,obs,t,cm)
        finally:
            handle.remove()
        features=torch.cat(parts,1)[:,:k]
        return torch.cat((scores.unsqueeze(-1),features.float()),dim=-1)

def infer(engine,raw,stats,width,hop,scratch=None):
    n,c=raw.shape
    k=min(n,width)
    starts_here=starts(n,width,hop)
    scaled=np.clip((raw-stats[0])/stats[1],-30.,30.)
    batch=max(1,min(12,(88*2048)//(c*k),len(starts_here)))
    ztotal=np.zeros(n,dtype=np.float64);counts=np.zeros(n,dtype=np.int32)
    features=None
    if scratch is not None:
        dimension=engine.pred.model.config.final_width
        features=np.memmap(scratch,mode="w+",dtype=np.float32,shape=(n,dimension))
    checked=False
    i=0
    while i<len(starts_here):
        take=starts_here[i:i+batch]
        windows=np.stack([scaled[a:a+k] for a in take])
        if len(take)<batch:
            windows=np.concatenate((windows,np.repeat(windows[-1:],batch-len(take),axis=0)))
        try:
            output=engine.predict(windows,allow_graph=len(starts_here)>=3*batch)
            logits=output[:,:,0] if features is not None else output
            if not checked:
                ref=engine.pred.window(raw[take[0]:take[0]+k],np.arange(k,dtype="f8"),stats)["anomaly_logits"].reshape(-1)
                diff=float(np.max(np.abs(ref-logits[0])))
                if diff>1e-6:
                    if batch==1:
                        raise ValueError(("single-window reference mismatch",n,c,k,diff))
                    batch=max(1,batch//2)
                    continue
                checked=True
        except torch.cuda.OutOfMemoryError:
            if batch==1:raise
            engine.graph=None
            engine.active=None
            gc.collect()
            torch.cuda.empty_cache()
            batch=max(1,batch//2)
            continue
        for j,a in enumerate(take):
            ztotal[a:a+k]+=logits[j];counts[a:a+k]+=1
            if features is not None:
                features[a:a+k]+=output[j,:,1:]
        i+=len(take)
    assert np.all(counts>0) and np.isfinite(ztotal).all()
    if features is not None:
        for a in range(0,n,4096):
            e=min(n,a+4096)
            features[a:e]/=counts[a:e,None]
    return ztotal/counts,features

@torch.inference_mode()
def feature_fusion(head,raw_features,coarse_features,anchor):
    n=len(raw_features)
    feature_score=np.empty(n,"f4")
    late_score=np.empty_like(feature_score)
    max_affine=0.
    for a in range(0,n,2048):
        e=min(n,a+2048)
        h1=torch.from_numpy(np.asarray(raw_features[a:e]))
        h2=torch.from_numpy(interpolate_rows(coarse_features,anchor,np.arange(a,e)))
        z1=head(h1);z2=head(h2)
        early=head(.5*(h1+h2))
        late=.5*(z1+z2)
        affine=head[1](.5*(head[0](h1)+head[0](h2)))
        max_affine=max(max_affine,float((affine-late).abs().max()))
        feature_score[a:e]=early.flatten().numpy()
        late_score[a:e]=late.flatten().numpy()
    assert np.isfinite(feature_score).all() and np.isfinite(late_score).all() and max_affine<1e-4
    return feature_score,late_score,max_affine

def evaluate_record(x,normal_engine,feature_engine,head,scratch,tag):
    smooth,dec,pooled,first,left,right=observations(x)
    n=len(x)
    common=normalizer(x)
    scale_stats=normalizer(pooled)
    clock=np.arange(n)
    align=lambda scores,index: np.interp(clock,index,scores)
    result={}
    begin=time.monotonic()
    times={}
    def measure(key):
        nonlocal begin
        times[key]=round(time.monotonic()-begin,3)
        print(tag,key,times[key],flush=True)
        begin=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="e3-",dir=scratch) as tmp:
        z1,h1=infer(feature_engine,x,common,2048,512,Path(tmp)/"native.f32")
        result["A"]=z1;measure("A")
        z2,h2=infer(feature_engine,pooled,common,2048,512,Path(tmp)/"mean.f32")
        result["D"]=align(z2,right);measure("D")
        result["G_pre"],result["G_score"],check=feature_fusion(head,h1,h2,right)
        result["G_window_score"]=.5*(result["A"]+result["D"])
        del h1,h2
        measure("G")
    result["B"]=infer(normal_engine,smooth,common,2048,512)[0];measure("B")
    result["C"]=align(infer(normal_engine,dec,common,2048,512)[0],right);measure("C")
    result["C_first"]=align(infer(normal_engine,first,common,2048,512)[0],left);measure("C_first")
    if n<=2048:
        result["E"]=result["A"]
    else:
        result["E"]=infer(normal_engine,x,common,4096,1024)[0]
    measure("E")
    if all(np.array_equal(a,b) for a,b in zip(common,scale_stats)):
        result["F_record"]=result["D"]
    else:
        result["F_record"]=align(infer(normal_engine,pooled,scale_stats,2048,512)[0],right)
    measure("F_record")
    if not all(v.shape==(n,) and np.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite or irregular score grid")
    return result,dict(seconds=times,affine_error_max=check)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["dev","eva"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--memory-gib",type=float,default=30.)
    p.add_argument("--order",choices=["small-first","large-first"],default="small-first")
    p.add_argument("--max-channels",type=int,default=None,help="limit a helper's work to the shapes that fit its available GPU memory")
    args=p.parse_args()
    signature=sha(args.weights)
    assert signature in (HASH,PUBLIC_HASH)
    torch.set_num_threads(1)
    free,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(args.memory_gib*2**30/total,.8*free/total))
    pred=Predictor(args.weights,"cuda")
    if not pred.use_bfloat16:raise ValueError("CUDA BF16 required for the paired study")
    pred.model.requires_grad_(False)
    normal_engine=Engine(pred);feature_engine=PointEngine(pred)
    head=copy.deepcopy(pred.model.point_score).cpu().float().eval()
    folder=HERE/"scores"/args.split
    folder.mkdir(exist_ok=True,parents=True)
    scratch=HERE/"scratch"
    scratch.mkdir(exist_ok=True)
    rows=json.loads((HERE/(args.split+".json")).read_bytes())
    if args.max_channels is not None:rows=[r for r in rows if r["channels"]<=args.max_channels]
    if args.split=="eva" and not (HERE/"dev_summary.json").is_file():
        raise RuntimeError("the controlled development cohort is still underway")
    rows=sorted(rows,key=lambda r:r["n"]*r["channels"],reverse=args.order=="large-first")[:args.limit]
    claims=HERE/"claims"/args.split
    claims.mkdir(parents=True,exist_ok=True)
    while True:
        skipped=False
        for row in rows:
            stem=Path(row["file"]).stem
            target=folder/(stem+".npz")
            if target.exists():continue
            with (claims/(stem+".lock")).open("a") as claim:
                try:fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    skipped=True
                    continue
                if target.exists():continue
                src=args.data/row["file"]
                assert sha(src)==row["source_sha"]
                x=pd.read_csv(src,usecols=lambda name:name!="Label").dropna().to_numpy(dtype="f4")
                assert x.shape==(row["n"],row["channels"])
                print("begin",row["file"],x.shape,flush=True)
                results,telemetry=evaluate_record(x,normal_engine,feature_engine,head,scratch,stem)
                temp=target.with_suffix(f".{os.getpid()}.tmp")
                with temp.open("wb") as f:
                    np.savez_compressed(f,**results,source=row["source_sha"],weights=signature,version=DESIGN_SHA,telemetry=json.dumps(telemetry))
                temp.replace(target)
                print("finished",target.name,flush=True)
        if not skipped:break
        time.sleep(15)

if __name__=="__main__":
    main()
