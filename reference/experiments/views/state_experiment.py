"""Choose global additions exclusively on Tuning-M; apply locks unchanged on Eva-M."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate
from state_scores import duration_state,gaussian_rank
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"raw"))
from run import load,evaluate,EXTERNAL,data

def adaptive(base,cut):
    # Reference score autocorrelation via FFT. Positive-sequence integrated correlation
    # time; maximum estimable lag = sqrt(reference length). Include the native scale.
    ref=gaussian_rank(base[:cut]);ref=ref-ref.mean()
    cap=min(len(ref)-1,int(np.sqrt(len(ref))))
    if cap<=0 or np.dot(ref,ref)<=1e-12:
        return base.copy(),1
    ac=correlate(ref,ref,mode="full",method="fft")[len(ref)-1:len(ref)+cap]/np.dot(ref,ref)
    zero=np.flatnonzero(ac[1:]<=0);end=1+int(zero[0]) if len(zero) else len(ac)
    target=max(1,min(cap,round(1+2*sum(ac[1:end]))))
    widths=[1];w=2
    while w<=target:widths.append(w);w*=2
    return np.mean([uniform_filter1d(base.astype("f8"),w,mode="nearest") for w in widths],axis=0),target

def process(query):
    file,split=query
    out=HERE/"state"/split/(Path(file).stem+".json")
    if out.exists():return
    x,y,cut,base,dual,period,source=load(file,split=="dev")
    dwell,pair=duration_state(x,cut)
    a,tau=adaptive(dual,cut)
    gz=gaussian_rank(dual)
    components=dict(dwell=gaussian_rank(dwell),joint=gaussian_rank(pair))
    components["combined"]=.5*(components["dwell"]+components["joint"])
    candidates={"dual":dual,"acf":a}
    names=[f"{k}@{w:g}" for k in components for w in (.25,.5,1.)] if split=="dev" else [json.loads((HERE/"state"/"lock.json").read_bytes())["chosen"]]
    for name in names:
        if name=="acf":continue
        k,w=name.split("@");candidates[name]=gz+float(w)*components[k]
        if split=="eva":candidates["evidence_only"]=components[k]
    met=evaluate(y,candidates,period)
    out.write_text(json.dumps(dict(file=file,source=source,ref_n=cut,tau=tau,values=met),allow_nan=False),encoding="utf-8")

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=["dev","eva"]);p.add_argument("--jobs",type=int,default=3);args=p.parse_args()
    files=list(EXTERNAL if args.split=="dev" else data.INDEX)
    folder=HERE/"state"/args.split;folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as ex:list(ex.map(process,[(f,args.split) for f in files]))
    rows=[json.loads((folder/(Path(f).stem+".json")).read_bytes()) for f in files]
    means={k:float(np.mean([r["values"][k] for r in rows])) for k in rows[0]["values"]}
    print(len(rows),means,flush=True)
    if args.split=="dev":
        opts=[k for k in means if k!="dual"]
        sel=max(opts,key=means.get)
        (folder.parent/"lock.json").write_text(json.dumps(dict(chosen=sel,means=means,files=files,code_sha256=hashlib.sha256((HERE/"state_scores.py").read_bytes()+Path(__file__).read_bytes()).hexdigest()),indent=2),"utf8")
    else:(folder.parent/"summary.json").write_text(json.dumps(means,indent=2),"utf8")
if __name__=="__main__":main()
