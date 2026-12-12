"""Lock a two-weight SRSA/conditional-tree comparison on the separate development corpus."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from leaf_scores import score,normal_rank,SCALES

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/"leaf"
sys.path.insert(0,str(HERE/"raw"))
from run import load,evaluate,EXTERNAL,data

WEIGHTS=(.5,1.)

def version():
    return hashlib.sha256(Path(__file__).read_bytes()+(HERE/"leaf_scores.py").read_bytes()).hexdigest()

def process(arg):
    f,dev,weights=arg
    folder=OUTPUT/("dev" if dev else "eva")
    row=folder/(Path(f).stem+".json")
    if row.exists():
        return
    x,y,cut,base,dual,period,src=load(f,dev)
    encoded=score(x,cut).astype("f4")
    np.save(folder/(Path(f).stem+".npy"),encoded,allow_pickle=False)
    common=normal_rank(dual)
    candidates={"native":base,"dual":dual,"leaf":encoded}
    for w in weights:
        candidates[f"leaf@{w:g}"]=common+w*encoded
    measured=evaluate(y,candidates,period)
    row.with_suffix(".tmp").write_text(json.dumps(dict(file=f,source_sha256=src,metrics=measured),allow_nan=False))
    row.with_suffix(".tmp").replace(row)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["dev","eva"])
    args=parser.parse_args()
    dev=args.phase=="dev"
    files=list(EXTERNAL if dev else data.INDEX)
    assert not set(EXTERNAL)&set(data.INDEX)
    folder=OUTPUT/args.phase
    folder.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/"lock.json"
    if dev:
        weights=WEIGHTS
    else:
        decision=json.loads(lock.read_bytes())
        assert decision["source_sha256"]==version()
        weights=[decision["weight"]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(process,[(f,dev,weights) for f in files]):
            pass
    rows=[json.loads((folder/(Path(i).stem+".json")).read_bytes())["metrics"] for i in files]
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    if dev:
        w=max(weights,key=lambda v:means[f"leaf@{v:g}"])
        lock.write_text(json.dumps(dict(scales=SCALES,weight=w,source_sha256=version(),development_files=files,
                                      development_means=means),indent=2),encoding="utf-8")
    (folder/"summary.json").write_text(json.dumps(means,indent=2),encoding="utf-8")
    print(args.phase,len(files),means,flush=True)

if __name__=="__main__":
    main()
