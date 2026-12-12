"""Reference-conditioned frozen inference on a supplied, finite T by C matrix."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
HERE=Path(__file__).resolve().parent
from portable_readout import align_logits
from raw.statistics_branch import normal_score,scores
from raw.tail_score import fisher_upper_rank_score

FACTORS=(1,2,4,8,16,32)
WEIGHTS={"a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1",
         "7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa"}

def reference_score(predictor,x,cut):
    from shifted_attention.evaluation.inference import normalizer,starts
    center,scale=normalizer(x[:cut])
    v=np.clip((x-center)/scale,-30,30)
    channels=x.shape[1]
    identity=(np.zeros(channels,"f4"),np.ones(channels,"f4"))
    tracks=[]
    for d in FACTORS:
        left=np.arange(0,len(x),d);right=np.minimum(left+d,len(x))
        view=v if d==1 else (np.add.reduceat(v,left,axis=0,dtype=np.float64)/(right-left)[:,None]).astype("f4")
        total=np.zeros(len(view));coverage=np.zeros(len(view),dtype=np.int32)
        for a in starts(len(view),2048,512):
            window=view[a:a+2048]
            outputs=predictor.window(window,np.arange(len(window),dtype="f8"),identity)
            logits=outputs["anomaly_logits"].reshape(-1)
            if not outputs["anomaly_valid"].all() or logits.shape!=(len(window),) or not np.isfinite(logits).all():
                raise ArithmeticError("invalid SRSA anomaly logits")
            total[a:a+len(window)]+=logits
            coverage[a:a+len(window)]+=1
        if (coverage==0).any():raise ArithmeticError("incomplete model coverage")
        z=total/coverage
        if d==1:z=logit(np.clip(expit(z),1e-15,1-1e-15))
        tracks.append(align_logits(z,d,len(x)))
    return expit(np.mean(tracks,axis=0))

def predict(predictor,observations,reference_points,fusion="fisher"):
    x=np.asarray(observations,dtype=np.float32)
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError("observations must be a nonempty finite T by C matrix")
    if not isinstance(reference_points,(int,np.integer)) or not 1<=reference_points<=len(x):
        raise ValueError("supply an explicit reference length in observation rows")
    model=reference_score(predictor,x,reference_points)
    statistical=normal_score(scores(x,reference_points)["ensemble"])
    if fusion=="fisher":return fisher_upper_rank_score(model,statistical)
    if fusion!="gaussian":raise ValueError("fusion must be fisher or gaussian")
    return normal_score(model)+statistical

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True);p.add_argument("--observations",type=Path,required=True)
    p.add_argument("--reference-points",type=int,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--fusion",choices=("fisher","gaussian"),default="fisher")
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.output.suffix!=".npy":p.error("use a .npy output file")
    with a.weights.open("rb") as h:
        digest=hashlib.sha256()
        while part:=h.read(8<<20):digest.update(part)
    if digest.hexdigest() not in WEIGHTS:raise ValueError("unexpected step-16000 model")
    if a.device=="cuda":
        from model_views import Predictor
    else:
        from shifted_attention.evaluation.inference import Predictor
    result=predict(Predictor(a.weights,a.device),np.load(a.observations,allow_pickle=False),a.reference_points,a.fusion)
    with a.output.open("xb") as h:np.save(h,result,allow_pickle=False)

if __name__=="__main__":main()
