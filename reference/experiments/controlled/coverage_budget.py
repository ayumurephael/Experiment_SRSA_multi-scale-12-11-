"""A development-selected three-pass frequency coverage control with fixed scales."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import numpy as np
import pandas as pd
from grade import HERE,PREVIOUS,archive,align,save,evaluate,CACHE

LOCK=HERE/"coverage_design.json"
CONFIG=json.loads(LOCK.read_bytes())
SHA=hashlib.sha256(LOCK.read_bytes()).hexdigest()
OUT=HERE/"metrics/coverage_budget"

def key(scales):return "s"+"_".join(map(str,scales))

def cost(n,scales):
    total=0
    for d in scales:
        length=(n+d-1)//d
        width=min(length,2048)
        last=length-width
        count=1+(last+511)//512
        total+=count*width
    return total

def one(job):
    split,row,candidates=job
    n=row["n"];source=CACHE/"TSB-AD-M"/row["file"]
    path=OUT/split/(source.stem+".json")
    if path.exists():
        r=json.loads(path.read_bytes())
        assert r["version"]==SHA and set(r["means"])=={key(s) for s in candidates}
        return
    vectors={d:np.logaddexp(0.,align(archive(row,split,d),d,n)) for d in {v for s in candidates for v in s}}
    outputs={key(s):np.stack([vectors[d] for d in s]).mean(axis=0) for s in candidates}
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row["source_sha"]
    labels=pd.read_csv(source).dropna().Label.to_numpy(dtype=np.int8)
    assert len(labels)==n
    means=evaluate(labels,outputs,row["period"])
    save(path,dict(file=source.name,source=row["source_sha"],version=SHA,means=means,
                   input_positions={key(s):cost(n,s) for s in candidates+[CONFIG["fixed_three_pass_control"],CONFIG["full_reference"]]}))

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=["dev","eva"]);p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    rows=json.loads((PREVIOUS/(args.split+".json")).read_bytes())
    candidates=CONFIG["candidates"]
    if args.split=="eva":
        lock=json.loads((OUT/"dev_summary.json").read_bytes())
        assert lock["version"]==SHA
        candidates=[lock["chosen"]]
    folder=OUT/args.split;folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(one,[(args.split,r,candidates) for r in sorted(rows,key=lambda r:-r["n"])]))
    records=[json.loads((folder/(r["file"][:-4]+".json")).read_bytes()) for r in rows]
    matrix=pd.DataFrame([dict(file=r["file"],**r["means"]) for r in records]).set_index("file")
    operations=pd.DataFrame([dict(file=r["file"],**r["input_positions"]) for r in records]).set_index("file")
    assert np.isfinite(matrix.to_numpy()).all() and matrix.index.is_unique
    means=matrix.mean().to_dict()
    chosen=max(candidates,key=lambda s:round(means[key(s)],12))
    matrix.to_csv(OUT/(args.split+"_per_file.csv"))
    operations.to_csv(OUT/(args.split+"_positions.csv"))
    result=dict(files=len(rows),version=SHA,chosen=chosen,means=means,input_positions=operations.sum().to_dict())
    save(OUT/(args.split+"_summary.json"),result)
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
