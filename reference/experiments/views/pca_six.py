"""Transfer the tuning-set-frozen support correction unchanged to six dyadic scales."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import pca_support as support
import numpy as np
from scipy.special import expit, logit, ndtri

ROOT=support.ROOT
OLD=support.pca.OLD
DEST=ROOT/"pca/six"


def aligned(v,d,n):
    left=np.arange(0,n,d)
    right=np.minimum(left+d,n)
    assert len(v)==len(left)
    return np.interp(np.arange(n),(left+right-1)*.5,v)


def process(r):
    f=r["file"]
    name=support.Path(f).with_suffix(".json").name
    path=DEST/name
    if path.exists():return
    _,y,cut,base,_,period,source=support.load(f,False)
    n=len(y)
    stem=support.Path(f).stem
    parts={1:logit(np.clip(base,1e-15,1-1e-15)),8:aligned(np.load(OLD/"scale8/scales"/(stem+".npy")),8,n)}
    with np.load(ROOT/"archived-logits"/(stem+".npz")) as bundle:
        for d in [2,4,16,32]:
            parts[d]=aligned(bundle[str(d)],d,n)
    raw=expit(np.mean([parts[d] for d in sorted(parts)],axis=0))
    signal=np.load(ROOT/"pca/signal/eva"/(stem+".npy"),allow_pickle=False)
    sensor_z=ndtri(signal)
    z=ndtri(support.pca.percentile(raw))
    correction=np.maximum(0,sensor_z-sensor_z[:cut].max())
    met=support.pca.evaluate(y,dict(six=raw,support=z+correction),period)
    ref=json.loads((OLD/"scale8/multires"/name).read_bytes())["scores"]["1_2_4_8_16_32"]
    assert abs(met["six"]-ref)<1e-8
    support.pca.save(path,dict(file=f,source=source,**met))


if __name__=="__main__":
    previous=json.loads((ROOT/"pca/support/lock.json").read_bytes())
    h=hashlib.sha256(support.Path(support.__file__).read_bytes()+support.Path(support.pca.__file__).read_bytes())
    assert previous["run_eva"] and previous["code"]==h.hexdigest()
    policy=dict(prior=previous["code"],method="identical dev-positive formula, transferred from two to six views",code=hashlib.sha256(support.Path(__file__).read_bytes()).hexdigest())
    path=ROOT/"pca/six-lock.json"
    if path.exists():
        assert json.loads(path.read_bytes())==policy
    else:support.pca.save(path,policy)
    files=json.loads((ROOT/"eva.json").read_bytes())
    with ProcessPoolExecutor(2) as pool:list(pool.map(process,files))
