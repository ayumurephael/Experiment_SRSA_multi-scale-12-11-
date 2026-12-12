"""Select a scale-fusion operator on twelve disjoint development files, then transfer 2→6 views."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
import argparse,hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.stats import rankdata
from state_scores import gaussian_rank
from state_experiment import adaptive
from raw.run import load,evaluate,EXTERNAL,data,OLD
HERE=Path(__file__).resolve().parent
NAMES=("logit","prob","rank","soft_union","prefix_logit","prefix_max","acf_prob","acf_logit")

def align(z,d,n):
    a=np.arange(0,n,d);b=np.minimum(n,a+d)
    if len(z)!=len(a):raise ValueError("invalid compressed view")
    return np.interp(np.arange(n),(a+b-1)/2,z)

def operator(z,cut,name):
    if name=="logit":return expit(z.mean(axis=0))
    if name=="prob":return expit(z).mean(axis=0)
    if name=="rank":return np.mean([gaussian_rank(v) for v in z],axis=0)
    if name=="soft_union":
        # Geometric mean of survival probabilities in log-space.
        return np.logaddexp(0,z).mean(axis=0)
    if name in ("prefix_logit","prefix_max"):
        center=np.median(z[:,:cut],axis=1)
        q=np.quantile(z[:,:cut],[.25,.75],axis=1)
        sigma=(q[1]-q[0])/1.349
        sigma=np.where(sigma>0,sigma,1.)
        u=(z-center[:,None])/sigma[:,None]
        return u.mean(0) if name=="prefix_logit" else u[0]+u[1:].max(0)
    scores=expit(z).mean(0) if name=="acf_prob" else expit(z.mean(0))
    return adaptive(scores,cut)[0]

def run(row):
    file,split=row;stem=Path(file).stem
    dst=HERE/"fusion"/split/(stem+".json")
    if dst.exists():return
    _,y,cut,base,dual,period,src=load(file,split=="dev")
    slow=HERE/"raw"/"dev8" if split=="dev" else OLD/"scale8"/"scales"
    zz={1:logit(np.clip(base,1e-15,1-1e-15)),8:align(np.load(slow/(stem+".npy")),8,len(base))}
    cand={"native":base}
    names=NAMES if split=="dev" else [json.loads((HERE/"fusion"/"lock.json").read_bytes())["chosen"]]
    z=np.stack([zz[d] for d in (1,8)])
    for name in names:cand["two_"+name]=operator(z,cut,name)
    if split=="eva":
        with np.load(HERE/"archived-logits"/(stem+".npz")) as m:
            for d in m:zz[int(d)]=align(m[d],int(d),len(base))
        zs=np.stack([zz[d] for d in sorted(zz)])
        cand["two_logit"]=dual;cand["six_logit"]=operator(zs,cut,"logit")
        for name in names:cand["six_"+name]=operator(zs,cut,name)
    val=evaluate(y,cand,period)
    dst.write_text(json.dumps(dict(file=file,source=src,values=val),allow_nan=False),"utf8")

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=["dev","eva"]);args=p.parse_args()
    files=list(EXTERNAL if args.split=="dev" else data.INDEX)
    folder=HERE/"fusion"/args.split;folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as ex:list(ex.map(run,[(f,args.split) for f in files]))
    rows=[json.loads((folder/(Path(f).stem+".json")).read_bytes())["values"] for f in files]
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    if args.split=="dev":
        chosen=max(NAMES,key=lambda n:means["two_"+n])
        record=dict(chosen=chosen,means=means,selection="highest two-scale dev macro; same operator used on all 180 for two and six scales",files=files,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (folder.parent/"lock.json").write_text(json.dumps(record,indent=2),"utf8")
    else:(folder.parent/"summary.json").write_text(json.dumps(means,indent=2),"utf8")
    print(means)
if __name__=="__main__":main()
