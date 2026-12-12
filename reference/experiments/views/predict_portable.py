"""Offline or past-only frozen SRSA on an external observation matrix (Linux CUDA)."""
from pathlib import Path
import argparse
import hashlib
import sys
import numpy as np
from scipy.special import expit
from portable_readout import align_logits,streaming_at_points
from portable_operators import combine

MODES=("offline","offline-softplus","offline-softplus-block-median","offline-crossfit","offline-fisher","offline-block-median","past-only")

def scores_from_views(x,read_view,mode,scales=(1,2,4,8,16,32)):
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():raise ValueError("invalid observations")
    if mode not in MODES:raise ValueError(mode)
    if tuple(scales) not in ((32,),(1,),(1,8),(1,2,4,8,16,32)):raise ValueError("unsupported view configuration")
    softplus=mode in ("offline-softplus","offline-softplus-block-median")
    if softplus and tuple(scales)!=(1,2,4,8,16,32):
        raise ValueError("the evaluated Softplus readout uses all six dyadic scales")
    tracks=[];total=np.zeros(len(x))
    for d in scales:
        z,t,v=read_view(x,d)
        if mode=="past-only":tracks.append((t,v))
        elif softplus:tracks.append(align_logits(z,d,len(x)))
        else:total+=align_logits(z,d,len(x))
    if mode=="past-only":return streaming_at_points(tracks,len(x))
    p=combine(tracks,"soft_union") if softplus else expit(total/len(scales))
    if mode in ("offline","offline-softplus"):return p
    sys.path.insert(0,str(Path(__file__).resolve().parent/"raw"))
    from crossfit import model
    from statistics_branch import normal_score
    if mode in ("offline-block-median","offline-softplus-block-median"):
        from median_crossfit import model as median_model
        return normal_score(p)+median_model(x,"median_blocks")
    stat=model(x,"crossfit")
    if mode=="offline-fisher":
        from raw.tail_score import fisher_upper_rank_score
        return fisher_upper_rank_score(p,stat)
    return normal_score(p)+stat

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True);parser.add_argument("--observations",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--mode",choices=MODES,required=True)
    parser.add_argument("--geometry",choices=("native","native-eight","six","coarse32"),default="six")
    args=parser.parse_args()
    if args.output.suffix!=".npy":parser.error("use an .npy output")
    if args.output.exists():raise FileExistsError(args.output)
    from model_views import HASH,PUBLIC_HASH,Predictor
    from no_tr import read_scale
    from window_engine import Engine
    digest=hashlib.sha256()
    with args.weights.open("rb") as f:
        while block:=f.read(8<<20):digest.update(block)
    if digest.hexdigest() not in (HASH,PUBLIC_HASH):raise ValueError("unrecognized 16k checkpoint")
    model=Predictor(args.weights,"cuda")
    if not model.use_bfloat16:raise ValueError("the evaluated CUDA run used bf16")
    engine=Engine(model)
    x=np.load(args.observations,allow_pickle=False).astype("f4",copy=False)
    scales={"native":(1,),"native-eight":(1,8),"six":(1,2,4,8,16,32),"coarse32":(32,)}
    result=scores_from_views(x,lambda v,d:read_scale(engine,v,d),args.mode,scales[args.geometry])
    with args.output.open("xb") as f:np.save(f,result,allow_pickle=False)

if __name__=="__main__":main()
