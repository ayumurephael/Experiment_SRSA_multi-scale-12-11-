"""Export every A–G score on one external [time, channels] matrix without labels."""
import argparse
import copy
from pathlib import Path
import sys
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",type=Path,required=True);p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--observations",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--scratch",type=Path,required=True,help="scratch directory for temporary FP32 point embeddings")
    args=p.parse_args()
    if args.output.exists() or args.output.suffix!=".npz":raise ValueError("choose a new .npz output")
    args.scratch.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.bundle.resolve()))
    from model_views import HASH,PUBLIC_HASH,Predictor,torch
    from controlled_inference import PointEngine,evaluate_record,sha
    from window_engine import Engine
    from infer_selected import read_offline
    if sha(args.weights) not in (HASH,PUBLIC_HASH):raise ValueError("unrecognized released checkpoint")
    torch.set_num_threads(1)
    pred=Predictor(args.weights,"cuda")
    if not pred.use_bfloat16:raise ValueError("CUDA BF16 is required")
    pred.model.requires_grad_(False)
    x=np.load(args.observations,allow_pickle=False).astype("f4",copy=False)
    model=Engine(pred);features=PointEngine(pred)
    head=copy.deepcopy(pred.model.point_score).cpu().float().eval()
    result,_=evaluate_record(x,model,features,head,args.scratch,"input")
    n=len(x);left=np.arange(0,n,2);right=np.minimum(left+2,n)-1
    result["F_local"]=np.interp(np.arange(n),right,read_offline(model,x,2))
    result["G_window_softplus"]=(np.logaddexp(0.,result["A"])+np.logaddexp(0.,result["D"]))/2.
    with args.output.open("xb") as f:np.savez_compressed(f,**result)
if __name__=="__main__":main()
