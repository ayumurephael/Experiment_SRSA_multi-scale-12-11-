"""Fixed prefix-support innovation on top of the unmodified two-resolution detector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import pca_views as pca
import numpy as np
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"raw"))
from run import load


def process(pair):
    rec,split=pair
    f=rec["file"]
    path=ROOT/"pca/support"/split/Path(f).with_suffix(".json")
    if path.exists():return
    _,y,cut,_,dual,period,source=load(f,split=="dev")
    signal=np.load(ROOT/"pca/signal"/split/Path(f).with_suffix(".npy"), allow_pickle=False)
    assert len(y)==len(signal) and source==rec["source_sha"]
    model_z=ndtri(pca.percentile(dual))
    # The signal is itself a full-sequence tied mid-rank in (0,1).
    sensor_z=ndtri(signal)
    excess=np.maximum(0.,sensor_z-sensor_z[:cut].max())
    score=model_z+excess
    met=pca.evaluate(y,dict(dual=dual,support=score),period)
    prefix="scale8/dev9" if split=="dev" else "scale8/results"
    r=json.loads((pca.OLD/prefix/path.name).read_bytes())
    expected=r["mix"]["VUS-PR"] if split=="dev" else r["mix"]
    assert abs(expected-met["dual"]) < 1e-8
    pca.save(path,dict(file=f,**met,raised=int(np.count_nonzero(excess)),n=len(y)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["dev","eva"])
    args=ap.parse_args()
    split=args.stage
    manifest=json.loads((ROOT/(split+".json")).read_bytes())
    lock=ROOT/"pca/support/lock.json"
    script_hash=hashlib.sha256(Path(__file__).read_bytes()+Path(pca.__file__).read_bytes()).hexdigest()
    if split=="eva":
        gate=json.loads(lock.read_bytes())
        assert gate["run_eva"] and gate["code"]==script_hash
    with ProcessPoolExecutor(2) as ex:list(ex.map(process,((rec,split) for rec in manifest)))
    results=[json.loads((lock.parent/split/Path(r["file"]).with_suffix(".json")).read_bytes()) for r in manifest]
    means={k:float(np.mean([r[k] for r in results])) for k in ["dual","support"]}
    if split=="dev":
        locked=dict(run_eva=means["support"]>means["dual"],means=means,code=script_hash)
        pca.save(lock,locked)
    print(json.dumps(means))


if __name__=="__main__":
    main()
