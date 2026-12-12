"""A fixed prefix-free test: combine episode-wise neighbourhood distances by their median."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"raw"))
from median_crossfit import model
from run import CACHE,evaluate,normal_score,load

def process(job):
    r,split=job;f=r["file"];src=CACHE/"TSB-AD-M"/f;stem=Path(f).stem
    dest=ROOT/"raw"/"median_blocks"/split
    rec=dest/(stem+".json")
    if rec.exists():return
    assert hashlib.sha256(src.read_bytes()).hexdigest()==r["source_sha"]
    x=pd.read_csv(src,usecols=lambda c:c!="Label").dropna().to_numpy(dtype="f4")
    s=model(x,"median_blocks")
    assert len(s)==r["n"] and np.isfinite(s).all()
    np.save(dest/(stem+".npy"),s)
    # Introduce labels and prefix model as measurement controls only after prediction.
    _,y,_,_,dual,period,_=load(f,split=="dev")
    ref=np.load(ROOT/"raw/crossfit"/split/(stem+".npy"))
    values=evaluate(y,dict(stat=s,standard=ref,hybrid=normal_score(dual)+s,mixed_control=normal_score(dual)+ref),period)
    rec.write_text(json.dumps(dict(file=f,source=r["source_sha"],values=values)),encoding="utf8")

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=["dev","eva"]);p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    folder=ROOT/"raw/median_blocks"/a.split;folder.mkdir(exist_ok=True,parents=True)
    rows=json.loads((ROOT/(a.split+".json")).read_bytes())
    with ProcessPoolExecutor(a.workers) as ex:list(ex.map(process,[(r,a.split) for r in rows]))
    records=[json.loads((folder/(Path(r["file"]).stem+".json")).read_bytes())["values"] for r in rows]
    sums={k:float(np.mean([v[k] for v in records])) for k in records[0]}
    (folder/"summary.json").write_text(json.dumps(dict(count=len(rows),means=sums),indent=2),encoding="utf8")
    print(sums)

if __name__=="__main__":main()
