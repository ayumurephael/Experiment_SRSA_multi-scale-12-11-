"""Cross-check the user-facing whole-array inference path on the actual frozen CPU weights."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit,ndtri
from scipy.stats import rankdata
from predict_reference import HERE,predict,FACTORS
sys.path.insert(0,str(HERE.parent/"2026-12-05-fast-production/SRSA"))
from shifted_attention.evaluation.inference import normalizer,Predictor
from raw.statistics_branch import scores

def main():
    torch.set_num_threads(2)
    w=HERE.parent/"2026-12-06-srsa-tsbad-contribution/weights/srsa-256-step16000.pt"
    sha=hashlib.sha256(w.read_bytes()).hexdigest()
    assert sha=="7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa"
    model=Predictor(w,"cpu")
    x=np.random.default_rng(17).standard_normal((193,4)).astype("f4");p=85
    got=predict(model,x,p,fusion="gaussian")
    got_fisher=predict(model,x,p,fusion="fisher")
    sys.path.insert(0,str(HERE.parent/"2026-12-10-acer-tsb-target"))
    from inference_multiview import predict_multiview
    from predict_reference import reference_score
    gold,_=predict_multiview(model,x,p,resolutions=FACTORS,smoothing=1,evidence="none")
    archived_error=float(np.max(abs(reference_score(model,x,p)-gold)))
    m,s=normalizer(x[:p]);xnorm=np.clip((x-m)/s,-30,30)
    clocks=np.arange(len(x));tracks=[]
    for d in FACTORS:
        a=clocks[::d];b=np.minimum(len(x),a+d)
        v=np.array([xnorm[i:j].mean(axis=0,dtype=np.float64) for i,j in zip(a,b)],dtype="f4")
        z=model.window(v,np.arange(len(v),dtype="f8"),(np.zeros(4,"f4"),np.ones(4,"f4")))["anomaly_logits"].ravel()
        tracks.append(np.interp(clocks,(a+b-1)/2,z))
    prob=expit(np.mean(tracks,axis=0))
    rank=lambda z:ndtri((rankdata(z,method="average")-.5)/len(z))
    expected=rank(prob)+rank(scores(x,p)["ensemble"])
    err=float(np.max(np.abs(expected-got)))
    upper=lambda z:(len(z)+.5-rankdata(z,method="average"))/len(z)
    f_err=float(np.max(abs(got_fisher-(-np.log(upper(prob))-np.log(upper(scores(x,p)["ensemble"]))))))
    if max(err,f_err,archived_error)>1e-10:raise AssertionError((err,f_err,archived_error))
    (HERE/"reference-api-check.json").write_text(json.dumps(dict(public_weights_sha256=sha,shape=list(x.shape),
        prefix_points=p,scales=list(FACTORS),max_abs_score_error=err,fisher_max_abs_score_error=f_err,
        archived_model_score_error=archived_error,device="cpu",dtype="float32")),encoding="utf8")
    print("max_abs_score_error",err,f_err)
if __name__=="__main__":main()
