"""Grade locked observation-only inference; labels are joined here after model scoring."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"2026-12-11-srsa-vuspr"
FROZEN = HERE.parent/"2026-12-10-acer-tsb-target/frozen"
sys.path.insert(0, str(FROZEN))
from experiment import evaluate, CACHE

SCALES = (1,2,4,8,16,32)
DESIGN = json.loads((HERE/"design.json").read_bytes())
VERSION = hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest()

def save(path, record):
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
    tmp.replace(path)

def align(z,d,n,centers=True):
    a=np.arange(0,n,d)
    b=np.minimum(n,a+d)
    if z.shape!=(len(a),) or not np.isfinite(z).all():
        raise ValueError("invalid compressed trace")
    return np.interp(np.arange(n),(a+b-1)*.5 if centers else b-1,z)

def archive(row,split,d):
    path=PREVIOUS/"logits"/("portable-"+split)/(Path(row["file"]).stem+f".{d}.npz")
    with np.load(path,allow_pickle=False) as f:
        if str(f["source"])!=row["source_sha"] or str(f["checkpoint"])!=DESIGN["training_checkpoint_sha256"]:
            raise ValueError("input or checkpoint mismatch")
        return f["offline"]

def cached(row,split):
    n=row["n"]
    pred={}
    total=np.zeros(n)
    for count,d in enumerate(SCALES,1):
        contribution=np.logaddexp(0.,align(archive(row,split,d),d,n))
        total+=contribution
        pred[f"single_{d}"]=contribution
        if count>1:
            pred[f"through_{d}"]=total/count
    return pred

def controlled(row,split):
    path=HERE/"scores"/split/(Path(row["file"]).stem+".npz")
    if not path.exists():
        return None
    with np.load(path,allow_pickle=False) as out:
        if str(out["version"])!=VERSION or str(out["source"])!=row["source_sha"]:
            raise ValueError("inference receipt mismatch")
        pred={k:out[k] for k in out if k not in ("version","source","weights","telemetry")}
        if str(out["weights"]) not in (DESIGN["public_checkpoint_sha256"],DESIGN["training_checkpoint_sha256"]):
            raise ValueError("unrecognized weights")
    pred["F_local"]=align(archive(row,split,2),2,row["n"],centers=False)
    keys={"A","B","C","D","E","F_record","F_local","C_first","G_pre","G_score","G_window_score"}
    if set(pred)!=keys or any(z.shape!=(row["n"],) for z in pred.values()):
        raise ValueError("invalid controlled panel")
    pred["G_window_softplus"]=(np.logaddexp(0.,pred["A"])+np.logaddexp(0.,pred["D"]))/2.
    return pred

def grade(job):
    phase,split,row=job
    dest=HERE/"metrics"/phase/split/(Path(row["file"]).stem+".json")
    if dest.exists():
        previous=json.loads(dest.read_bytes())
        assert previous["version"]==VERSION and previous["source"]==row["source_sha"]
        if phase!="controlled" or "G_window_softplus" in previous["metrics"]:
            return
        with np.load(HERE/"scores"/split/(Path(row["file"]).stem+".npz"),allow_pickle=False) as out:
            assert str(out["source"])==row["source_sha"] and str(out["version"])==VERSION
            fused=(np.logaddexp(0.,out["A"])+np.logaddexp(0.,out["D"]))/2.
        src=CACHE/"TSB-AD-M"/row["file"]
        assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
        y=pd.read_csv(src).dropna().Label.to_numpy(dtype=np.int8)
        assert len(y)==len(fused)==row["n"]
        previous["metrics"].update(evaluate(y,{"G_window_softplus":fused},row["period"]))
        save(dest,previous)
        return
    if phase=="scale_depth":
        pred=cached(row,split)
    else:
        pred=controlled(row,split)
        if pred is None:
            return
    src=CACHE/"TSB-AD-M"/row["file"]
    assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
    df=pd.read_csv(src).dropna()
    y=df.Label.to_numpy(dtype=np.int8)
    assert len(df)==row["n"] and set(np.unique(y))=={0,1}
    metrics=evaluate(y,pred,row["period"])
    if phase=="scale_depth":
        ref=PREVIOUS/"portable-operators"/split/"per_file.csv"
        if ref.exists():
            official=pd.read_csv(ref).set_index("file")
            assert abs(metrics["through_32"]-official.loc[row["file"],"soft_union"])<1e-9
    save(dest,dict(file=row["file"],version=VERSION,source=row["source_sha"],period=row["period"],n=row["n"],metrics=metrics))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["scale_depth","controlled"])
    parser.add_argument("split",choices=["dev","eva"])
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    rows=json.loads((PREVIOUS/(args.split+".json")).read_bytes())
    directory=HERE/"metrics"/args.phase/args.split
    directory.mkdir(parents=True,exist_ok=True)
    if args.split=="eva" and not (directory.parent/"dev_summary.json").exists():
        raise ValueError("development results have to be frozen first")
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(grade,[(args.phase,args.split,r) for r in sorted(rows,key=lambda r:-r["n"])]))
    receipts=[directory/(Path(r["file"]).stem+".json") for r in rows]
    complete=sum(p.exists() for p in receipts)
    print("Verified",complete,"/",len(rows),args.phase,args.split,flush=True)
    if complete!=len(rows):
        return
    files=[json.loads(path.read_bytes()) for path in receipts]
    matrix=pd.DataFrame([dict(file=r["file"],**r["metrics"]) for r in files]).set_index("file")
    assert np.isfinite(matrix.to_numpy()).all() and matrix.index.is_unique
    matrix.to_csv(directory.parent/(args.split+"_per_file.csv"))
    means=matrix.mean().to_dict()
    output=dict(split=args.split,phase=args.phase,version=VERSION,files=len(rows),means=means)
    if args.phase=="scale_depth" and args.split=="dev":
        candidates=["single_1"]+[f"through_{d}" for d in SCALES[1:]]
        output["development_choice"]=max(candidates,key=lambda k:round(means[k],12))
    save(directory.parent/(args.split+"_summary.json"),output)
    print(json.dumps(output))

if __name__=="__main__":
    main()
