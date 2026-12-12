"""Development selection and verification of the legacy reference-prefix SRSA input views."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import sys

import pca_views as shared
import numpy as np
from scipy.special import expit,logit

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"model-eval"
PROTOCOL=json.loads((ROOT/"protocol.json").read_bytes())["model_views"]
GROUPS=PROTOCOL["groups"]
GROUPS_ORDER=list(GROUPS)
VIEWS=tuple(dict.fromkeys(v for group in GROUPS.values() for v in group))
NAMES=[f"{g}@{w}" for g in GROUPS for w in (0.25,0.5,1.0)]+["dyadic_equal"]


def digest():
    return hashlib.sha256(Path(__file__).read_bytes()+(ROOT/"model_views.py").read_bytes()+
                          json.dumps(PROTOCOL,ensure_ascii=False).encode()).hexdigest()


def load_case(split,r):
    f=r["file"]
    if split=="dev":
        y=shared.pd.read_csv(shared.CACHE/"TSB-AD-M"/f).dropna().Label.to_numpy("uint8")
        with np.load(shared.OLD/"frozen/dev-scores"/(Path(f).stem+".npz")) as h:
            assert str(h["model"])==shared.MODEL_SHA and str(h["source"])==r["source_sha"]
            native=h["score"]
        ref=json.loads((shared.OLD/"scale8/dev9"/Path(f).with_suffix('.json')).read_bytes())
        control=ref["mix"]["VUS-PR"]
    else:
        y=shared.pd.read_csv(shared.CACHE/"TSB-AD-M"/f).dropna().Label.to_numpy('uint8')
        assert np.array_equal(y.astype(bool),shared.data.labels(shared.data.INDEX[f]))
        with np.load(ROOT/"raw/native-cloud"/(Path(f).stem+".npz")) as h:
            assert str(h['sha'])==shared.MODEL_SHA and str(h['source'])==r['source_sha']
            native=h['score']
        assert native.dtype==np.float64
        control=json.loads((shared.OLD/"scale8/results"/Path(f).with_suffix('.json')).read_bytes())["mix"]
    assert len(y)==len(native)==r["n"]
    return logit(np.clip(native,1.e-15,1.-1.e-15)),y,control


def calibrated(z,cut):
    ref=z[:cut]
    return (z-ref.mean())/(ref.std() or 1.)


def required(name):
    return GROUPS["dyadic"] if name=="dyadic_equal" else GROUPS[name.split("@")[0]]


def process(job):
    split,r,active=job;f=r["file"];stem=Path(f).stem
    destination=OUT/split/(stem+".json")
    if destination.exists():return True
    views=VIEWS if split=="dev" else required(active[0])
    files={}
    for v in views:
        name=f"{stem}.{v}.npy"
        origin=(ROOT/"verified-logits"/split/name).with_suffix('.origin')
        candidates=[ROOT/origin.read_text(encoding='utf8')] if origin.exists() else [ROOT/"logits"/split/name]
        files[v]=next((p for p in candidates if p.exists()),None)
    if not all(files.values()):return False
    native,y,control=load_case(split,r)
    cut=r["cut"];n=len(y)
    z={}
    for v in views:
        a=np.load(files[v],allow_pickle=False)
        if v.startswith('p'):
            d=int(v[1:]);left=np.arange(0,n,d);right=np.minimum(n,left+d)
            assert a.shape==(len(left),)
            a=np.interp(np.arange(n),(left+right-1)*.5,a)
        assert np.all(np.isfinite(a)) and a.shape==(n,)
        z[v]=a
    norm={v:calibrated(a,cut) for v,a in z.items()}
    anchor=calibrated(native,cut)
    candidates={"native":expit(native)}
    if split=="dev":candidates.update({v:expit(a) for v,a in z.items()})
    for name in active:
        group=required(name)
        if name=="dyadic_equal":a=(native+sum(z[v] for v in group))/(1+len(group))
        else:a=anchor+float(name.split("@")[1])*np.maximum.reduce([norm[v] for v in group])
        candidates[name]=a
    metrics=shared.evaluate(y,candidates,r["period"])
    expected=(json.loads((shared.OLD/"scale8/dev9"/Path(f).with_suffix(".json")).read_bytes())["native"]["VUS-PR"]
              if split=="dev" else shared.data.METRICS[f]["VUS-PR"])
    assert abs(metrics["native"]-expected)<1.e-8,(f,metrics["native"],expected)
    shared.save(destination,dict(file=f,source_sha256=r["source_sha"],checkpoint=shared.MODEL_SHA,cut=cut,
                                period=r["period"],sha=digest(),metrics=metrics,historical_dual=control))
    return True


def run(split,workers):
    rows=json.loads((ROOT/(split+".json")).read_bytes());lockpath=OUT/"selection.json"
    if split=="dev":active=NAMES
    else:
        lock=json.loads(lockpath.read_bytes())
        assert lock["advance"] and lock["code"]==digest()
        active=[lock["chosen"]]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(process,[(split,r,active) for r in rows]))
    results={p.stem:json.loads(p.read_bytes()) for p in (OUT/split).glob("*.json")}
    print(f"{split} completed {len(results)}/{len(rows)}",flush=True)
    if len(results)!=len(rows):return
    assert all(row["sha"]==digest() for row in results.values())
    mean=lambda k:sum(r["metrics"][k] for r in results.values())/len(results)
    dual=sum(r["historical_dual"] for r in results.values())/len(results)
    means={k:mean(k) for k in next(iter(results.values()))["metrics"]}
    if split=="dev":
        chosen=max(NAMES,key=lambda k:means[k])
        lock=dict(chosen=chosen,advance=means[chosen]>dual,code=digest(),control=dual,dev=means,views=required(chosen))
        if lockpath.is_file():assert json.loads(lockpath.read_bytes())==lock
        else:shared.save(lockpath,lock)
        print(json.dumps(lock,ensure_ascii=False))
    else:
        shared.save(OUT/"evaluation.json",dict(count=len(results),code=digest(),control=dual,means=means))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("split",choices=["dev","eva"]);ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args();run(args.split,args.workers)
