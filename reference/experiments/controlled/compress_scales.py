"""Study fixed and unlabeled scale compression after the duration diagnosis."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import numpy as np
import pandas as pd
from grade import HERE,PREVIOUS,CACHE,archive,align,evaluate,save

OUT=HERE/"metrics/scale_compression"
POLICY=hashlib.sha256((HERE/"distill_design.json").read_bytes()).hexdigest()
SCALES=(1,8,32)
EQUAL=np.ones(3)/3
GRID=np.array([2.,2.5,1.5])/6.

def basis(row,split,all_scales=False):
    scales=(1,2,4,8,16,32) if all_scales else SCALES
    return {d:np.logaddexp(0.,align(archive(row,split,d),d,row["n"])) for d in scales}

def moment(row):
    z=basis(row,"dev",True)
    x=np.stack([z[d] for d in SCALES],axis=1)
    y=np.stack(list(z.values())).mean(0)
    x-=x.mean(0)
    y-=y.mean()
    scale=float(y@y)
    return None if scale==0 else ((x.T@x)/scale,(x.T@y)/scale)

def fit(moments):
    use=[p for p in moments if p is not None]
    if not use:return EQUAL
    h=np.mean([p[0] for p in use],axis=0);g=np.mean([p[1] for p in use],axis=0)
    choices=[]
    for size in (1,2,3):
        for subset in itertools.combinations(range(3),size):
            ids=list(subset)
            mat=np.zeros((size+1,size+1))
            mat[:size,:size]=h[np.ix_(ids,ids)];mat[size,:size]=1;mat[:size,size]=1
            rhs=np.r_[g[ids],1.]
            solution=np.linalg.lstsq(mat,rhs,rcond=None)[0][:size]
            if abs(solution.sum()-1)<1e-8 and np.min(solution)>=-1e-9:
                w=np.zeros(3);w[ids]=np.maximum(0,solution);w/=w.sum()
                loss=float(w@h@w-2*g@w)
                choices.append((round(loss,13),float(np.linalg.norm(w-EQUAL)),w))
    return min(choices,key=lambda v:v[:2])[-1]

def one(job):
    split,row,weights=job;path=OUT/split/(row["file"][:-4]+".json")
    if path.exists():
        old=json.loads(path.read_bytes())
        assert old["policy"]==POLICY and old["weights"]==weights
        return
    z=basis(row,split)
    pred={k:sum(value*z[d] for d,value in zip(SCALES,w)) for k,w in weights.items() if k!="equal"}
    pred["equal"]=np.stack([z[d] for d in SCALES]).mean(0)
    src=CACHE/"TSB-AD-M"/row["file"]
    assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
    y=pd.read_csv(src).dropna().Label.to_numpy("int8")
    q=evaluate(y,pred,row["period"])
    save(path,dict(file=row["file"],source=row["source_sha"],policy=POLICY,weights=weights,metrics=q))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("split",choices=["dev","eva"]);ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    folder=OUT/args.split;folder.mkdir(parents=True,exist_ok=True)
    rows=json.loads((PREVIOUS/(args.split+".json")).read_bytes())
    if args.split=="dev":
        # Source IDs only group development folds. They never enter the released scorer.
        meta=pd.read_csv(PREVIOUS/"audit_generalization.csv").query("split=='dev'").set_index("file")
        sites=[meta.loc[r["file"],"source"] for r in rows]
        with ProcessPoolExecutor(args.workers) as ex:moments=list(ex.map(moment,rows))
        trained=fit(moments).tolist()
        folds={s:fit([m for m,t in zip(moments,sites) if t!=s]).tolist() for s in set(sites)}
        jobs=[("dev",r,dict(equal=EQUAL.tolist(),geometry=GRID.tolist(),fitted=folds[s])) for r,s in zip(rows,sites)]
    else:
        admission=json.loads((OUT/"dev_summary.json").read_bytes())
        assert admission["policy"]==POLICY
        if not admission["advance"]:
            print("Development gate did not advance a method; Eva scores were not accessed.")
            return
        weights={"equal":EQUAL.tolist()}
        for k in admission["advance"]:weights[k]=admission["deployment"][k]
        jobs=[("eva",r,weights) for r in rows]
    with ProcessPoolExecutor(args.workers) as ex:list(ex.map(one,jobs))
    records=[json.loads((folder/(r["file"][:-4]+".json")).read_bytes()) for r in rows]
    matrix=pd.DataFrame([dict(file=r["file"],**r["metrics"]) for r in records]).set_index("file")
    assert len(matrix)==len(rows) and matrix.index.is_unique and np.isfinite(matrix.to_numpy()).all()
    ref=pd.read_csv(HERE/"metrics/coverage_budget"/(args.split+"_per_file.csv")).set_index("file").loc[matrix.index,"s1_8_32"]
    assert np.abs(matrix.equal-ref).max()<1e-9
    means=matrix.mean().to_dict()
    matrix.to_csv(OUT/(args.split+"_per_file.csv"))
    result=dict(files=len(rows),policy=POLICY,means=means)
    if args.split=="dev":
        result.update(deployment=dict(geometry=GRID.tolist(),fitted=trained),fold_weights=folds,
                      advance=[k for k in ("geometry","fitted") if means[k]>means["equal"]])
    save(OUT/(args.split+"_summary.json"),result)
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
