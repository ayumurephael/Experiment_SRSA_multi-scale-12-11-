"""Unsupervised multiresolution subspace evidence with a frozen SRSA-16k score."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.covariance import oas

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-12-10-acer-tsb-target"
DEST = HERE / "pca"
sys.path.insert(0, str(OLD/"frozen"))
from experiment import CACHE, data, evaluate

MODEL_SHA = "a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1"
SCALES = [1, 2, 4, 8, 16, 32]
WEIGHTS = [0.25, 0.50]


def save(path, row):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def percentile(v):
    return (rankdata(v, method="average") - .5) / len(v)


def robust_z(x, cut):
    ref = x[:cut]
    low,med,high = np.quantile(ref, [.25,.5,.75], axis=0)
    sd = np.std(ref, axis=0)
    scale = np.where(high>low,(high-low)/1.349,np.where(sd>0,sd,1.0))
    # Smooth, monotone tail compression; constant reference channels stay eligible.
    return np.arcsinh((x-med)/scale)


def subspace(v, fit):
    training = v[:fit]
    centered = v - np.mean(training, axis=0)
    empirical = centered[:fit].T @ centered[:fit] / fit
    values,vecs = np.linalg.eigh(empirical)
    values = np.maximum(values[::-1], 0)
    vecs = vecs[:,::-1]
    if not values[0]:
        return percentile(np.sum(centered**2, axis=1))
    # Effective dimension of the unshrunk reference. Round up to an integer.
    r = min(len(values), max(1, int(np.ceil(values.sum()**2 / np.dot(values,values)))))
    # OAS shrinks towards a scalar identity; eigenvectors are unchanged.
    if len(values)==1:
        alpha=0.
    else:
        _,alpha=oas(centered[:fit],assume_centered=True)
    shrunk=(1-alpha)*values + alpha*values.mean()
    proj=centered@vecs[:,:r]
    t2=np.sum(proj**2/np.maximum(shrunk[:r],np.finfo(float).eps*values[0]),axis=1)
    if r == len(values):
        return percentile(t2)
    # Compute explicit residual to avoid subtracting almost equal squared norms.
    residual=centered-proj@vecs[:,:r].T
    spe=np.einsum("ij,ij->i",residual,residual)
    return np.maximum(percentile(t2),percentile(spe))


def pca_evidence(x,cut):
    z=robust_z(x,cut)
    time=np.arange(len(x))
    scores=[]
    for d in SCALES:
        begin=np.arange(0,len(z),d)
        end=np.minimum(begin+d,len(z))
        view=np.add.reduceat(z,begin,axis=0)/(end-begin)[:,None]
        fit=np.count_nonzero(end<=cut)
        if fit<2:continue
        s=subspace(view,fit)
        scores.append(np.interp(time,(begin+end-1)*.5,s))
    if not scores:return np.full(len(x),.5)
    return percentile(np.mean(scores,axis=0))


def measure(job):
    split,r,weights=job
    f=r["file"]
    dst=DEST/split/Path(f).with_suffix(".json")
    if dst.is_file(): return None
    start=perf_counter()
    p=CACHE/"TSB-AD-M"/f
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r["source_sha"]
    df=pd.read_csv(p).dropna()
    x=df.iloc[:,:-1].to_numpy(dtype="float64")
    assert x.shape==(r["n"],r["channels"])
    if split=="dev":
        with np.load(OLD/"frozen/dev-scores"/Path(f).with_suffix(".npz")) as h:
            assert str(h["model"])==MODEL_SHA and str(h["source"])==r["source_sha"]
            native=h["score"]
            assert str(h["score_sha"])==hashlib.sha256(native.tobytes()).hexdigest()
    else:
        assert data.BULK[f]["checkpoint_sha256"]==MODEL_SHA and data.BULK[f]["source_sha256"]==r["source_sha"]
        native=data.scores(f)[0]
    signal=pca_evidence(x,r["cut"])
    quant=percentile(native)
    scores={f"pca{v:.2f}":((1-v)*quant+v*signal) for v in weights}
    y=df.Label.to_numpy(dtype="uint8")
    if split=="dev":
        scores["native"]=native
        expected=json.loads((OLD/"scale8/dev9"/Path(f).with_suffix(".json")).read_bytes())["native"]["VUS-PR"]
    else:
        expected=data.METRICS[f]["VUS-PR"]
        assert np.array_equal(y.astype(bool),data.labels(data.INDEX[f]))
    metrics=evaluate(y,scores,r["period"])
    if "native" in metrics: assert abs(metrics["native"]-expected)<1e-8
    mids=DEST/"signal"/split
    mids.mkdir(exist_ok=True,parents=True)
    np.save(mids/Path(f).with_suffix(".npy"),signal)
    save(dst,dict(file=f,model=MODEL_SHA,sha256=r["source_sha"],period=r["period"],n=r["n"],cut=r["cut"],
                  native=expected,scores=metrics,seconds=perf_counter()-start))
    return f


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["dev","lock","eva"])
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    lock=DEST/"lock.json"
    current_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dev=json.loads((HERE/"dev.json").read_bytes())
    if args.stage=="lock":
        if lock.exists():raise FileExistsError(lock)
        rows=[json.loads((DEST/"dev"/Path(r["file"]).with_suffix(".json")).read_bytes()) for r in dev]
        assert len(rows)==12
        means={w:float(np.mean([r["scores"][f"pca{w:.2f}"] for r in rows])) for w in WEIGHTS}
        selected=max(WEIGHTS,key=lambda w:(means[w],-w))
        save(lock,dict(weights_considered=WEIGHTS,dev_means=means,native=float(np.mean([r["native"] for r in rows])),
                       selected=selected,criterion="maximum macro VUS-PR on the twelve tuning files, ties prefer smaller PCA weight",
                       code=current_hash,development_files=sorted(r["file"] for r in rows)))
        return
    rows=dev if args.stage=="dev" else json.loads((HERE/"eva.json").read_bytes())
    if args.stage=="dev": weights=WEIGHTS
    else:
        locked=json.loads(lock.read_bytes())
        assert locked["code"]==current_hash
        weights=[locked["selected"]]
        assert set(r["file"] for r in rows).isdisjoint(locked["development_files"])
    rows=sorted(rows,key=lambda r:-r["n"]*r["channels"])
    with ProcessPoolExecutor(args.workers) as pool:
        for f in pool.map(measure,((args.stage,r,weights) for r in rows)):
            if f:print(f,flush=True)


if __name__=="__main__":
    run()
