"""Choose a common scale readout on Tuning-M, then carry that one readout to all Eva-M files."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from portable_score import HERE,CACHE,DEV,evaluate
from portable_readout import align_logits
from portable_operators import OPERATORS,combine

ROOT=HERE/"portable-operators"
SCALES=(1,2,4,8,16,32)

def one(job):
    row,split,names,rules=job
    name=row["file"]
    stem=Path(name).stem
    target=ROOT/split/(stem+".json")
    if target.is_file():
        value=json.loads(target.read_bytes())
        if value["rules"]!=rules or value["source_sha"]!=row["source_sha"] or set(value["values"])!=set(names):
            raise ValueError("inconsistent receipt "+name)
        return value
    aligned=[]
    for scale in SCALES:
        with np.load(HERE/"logits"/("portable-"+split)/(stem+"."+str(scale)+".npz"),allow_pickle=False) as track:
            assert str(track["source"])==row["source_sha"] and str(track["checkpoint"])==DEV["model"]
            aligned.append(align_logits(track["offline"],scale,row["n"]))
    values={method:combine(aligned,method) for method in names}
    path=CACHE/"TSB-AD-M"/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row["source_sha"]
    y=pd.read_csv(path).dropna().Label.to_numpy("uint8")
    assert len(y)==row["n"] and set(np.unique(y))<={0,1}
    metrics=evaluate(y,values,row["period"])
    control=json.loads((HERE/"portable-results"/split/"1-2-4-8-16-32"/(stem+".json")).read_bytes())["values"]["offline"]
    assert abs(metrics["mean"]-control)<1e-8
    data=dict(file=name,rules=rules,source_sha=row["source_sha"],checkpoint=DEV["model"],values=metrics)
    tmp=target.with_suffix(".tmp");tmp.write_text(json.dumps(data,allow_nan=False),"utf8");tmp.replace(target)
    return data

def main(split):
    if split not in ("dev","eva"):raise ValueError(split)
    rules={k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in ("portable_operators.py","portable_operator_trial.py")}
    folder=ROOT/split;folder.mkdir(parents=True,exist_ok=True)
    rows=json.loads((HERE/(split+".json")).read_bytes())
    assert len(rows)==len({r["file"] for r in rows})==(12 if split=="dev" else 180)
    if split=="dev":names=OPERATORS
    else:
        lock=json.loads((ROOT/"dev/summary.json").read_bytes())
        assert lock["rules"]==rules and lock["count"]==12
        if lock["frozen"]=="mean":return
        names=("mean",lock["frozen"])
    with ProcessPoolExecutor(2) as pool:
        output=list(pool.map(one,[(row,split,names,rules) for row in rows]))
    frame=pd.DataFrame([dict(file=r["file"],source_sha=r["source_sha"],**r["values"]) for r in output])
    means=frame[list(names)].mean().to_dict()
    chosen=max(names,key=lambda opt:means[opt]) if split=="dev" else names[1]
    record=dict(split=split,count=len(rows),means=means,frozen=chosen,rules=rules,selection="best file mean on the 12 Tuning-M files, fixed for all 180 Eva-M files")
    frame.to_csv(folder/"per_file.csv",index=False)
    (folder/"summary.json").write_text(json.dumps(record,indent=2),"utf8")
    print(split,len(rows),means,chosen,flush=True)

if __name__=="__main__":
    for split in sys.argv[1:] or ["dev","eva"]:main(split)
