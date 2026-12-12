"""Frozen SRSA-16k score-only and prefix-anchored input/score hybrids, offline full-series protocol."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
RUNS=HERE.parents[1]
CACHE=RUNS/"2026-11-26-implementation/ops/benchmark-cache"
sys.path.insert(0,str(RUNS/"2026-12-08-srsa-comparison/new"))
sys.path.insert(0,str(CACHE/"source-verified/TSB/TSB_AD/evaluation"))
from basic_metrics import basic_metricor
import data

def rank(x):
    return rankdata(x,method="average")/len(x)

def smooth(x,w):
    return uniform_filter1d(np.asarray(x,dtype="float64"),w,mode="nearest")

def tail(x,ref):
    q1,m,q9=np.quantile(ref,[.025,.5,.975])
    floor=max(1e-6,(q9-q1)*.01)
    return np.maximum((x-m)/max(q9-m,floor),(m-x)/max(m-q1,floor))

def channel_evidence(x,cut):
    # Per-channel robust level/innovation, low-activity and relation violations.
    # Selection of nearest peer, scale and center uses prefix only.
    n,c=x.shape
    ref=x[:cut]
    cutidx=np.linspace(0,cut-1,min(cut,4096),dtype=int)
    z=ref[cutidx].astype("f8")
    sd=z.std(0)
    active=sd>1e-8*np.maximum(1,np.max(np.abs(z),axis=0))
    corr=np.zeros((c,c))
    if active.sum()>1:
        zz=(z[:,active]-z[:,active].mean(0))/sd[active]
        corr[np.ix_(active,active)]=(zz.T@zz)/len(zz)
    np.fill_diagonal(corr,0)
    level=np.zeros(n); difference=np.zeros(n); freeze=np.zeros(n); relation=np.zeros(n)
    for i in range(c):
        v=x[:,i].astype("f8")
        delta=np.abs(np.diff(v,prepend=v[0]))
        np.maximum(level,tail(v,v[:cut]),out=level)
        np.maximum(difference,tail(delta,delta[:cut]),out=difference)
        activity=smooth(delta,33)
        ref_activity=activity[16:max(17,cut-16)] if cut>32 else smooth(delta[:cut],33)
        lo,med=np.quantile(ref_activity,[.025,.5])
        if med>1e-8:
            quiet=np.log((med+max(lo*.03,med*.0001))/(np.maximum(activity,0)+max(lo*.03,med*.0001)))
            np.maximum(freeze,quiet,out=freeze)
        j=int(np.argmax(np.abs(corr[i])))
        if abs(corr[i,j])>=.5:
            e=v-(corr[i,j]*sd[i]/sd[j])*x[:,j].astype("f8")
            np.maximum(relation,tail(e,e[:cut]),out=relation)
    return level,difference,freeze,relation

def transforms(f,score,metadata=None):
    r=data.INDEX[f] if metadata is None else metadata
    cut=min(max(1,r["prefix"]),len(score))
    native=rank(score)
    s17=smooth(score,17);s129=smooth(score,129)
    two=tail(score,score[:cut])
    p=CACHE/"TSB-AD-M"/f
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r["source_sha256"]
    x=pd.read_csv(p).dropna().iloc[:,:-1].to_numpy(dtype=np.float32)
    assert x.shape==(len(score),len(r["channels"]) if isinstance(r["channels"],list) else r["channels"])
    lv,df,quiet,peer=channel_evidence(x,cut)
    evidence=np.maximum.reduce([rank(np.log1p(lv)),rank(np.log1p(df)),rank(peer),rank(quiet)])
    raw=rank(lv);dyn=rank(df)
    return {
        "native":score,"mean17":s17,"mean129":s129,"mean513":smooth(score,513),
        "background":.6*native+.4*rank(score-smooth(score,513)),
        "two_tail":two,"two_tail_mix":.5*native+.5*rank(two),
        "dual_scale":.5*rank(s17)+.5*rank(s129),"raw_level_mix":.5*native+.5*raw,
        "innovation_mix":.5*native+.5*dyn,"quiet_mix":.5*native+.5*rank(quiet),
        "relation_mix":.5*native+.5*rank(peer),"prefix_evidence_mix":.5*native+.5*rank(evidence),
        "prefix_multiscale":.5*rank(s17)+.25*rank(smooth(evidence,17))+.25*rank(smooth(evidence,129)),
    }

def evaluate(y,score_map,period):
    """Same 250 quantiles, shoulder weights, original-event restoration and recall integrals as pinned TSB."""
    grader=basic_metricor()
    y=y.astype(np.int8)
    spans=grader.range_convers_new(y)
    n=len(y);pos=int(y.sum())
    quantiles=np.linspace(0,n-1,250).astype(int)
    grid={}
    for k,s in score_map.items():
        assert np.isfinite(s).all()
        b=np.searchsorted(np.sort(-s)[quantiles],-s,side="left").astype(np.uint8)
        count=np.bincount(b,minlength=250).cumsum()
        tp=np.bincount(b[y.astype(bool)],minlength=250).cumsum()
        grid[k]=(b,count,tp)
    out={k:0. for k in grid}
    # The pinned scorer constructs shoulders with the complete list of original intervals.
    for w in range(period+1):
        ext=grader.sequencing(y,spans,w)
        shoulder=np.flatnonzero((ext>0)&(y==0)); weights=ext[shoulder]
        groups=grader.new_sequence(ext,spans,w)
        for k,(b,count,tp) in grid.items():
            extra=np.bincount(b[shoulder],weights=weights,minlength=250).cumsum()
            exist=np.bincount([b[a:e+1].min() for a,e in groups],minlength=250).cumsum()/len(groups)
            hit=tp+extra
            tpr=np.minimum(1,hit/(pos+.5*extra))*exist
            out[k]+=float(np.dot(np.diff(tpr,prepend=0.),hit/count))
    return {k:v/(period+1) for k,v in out.items()}

def run_file(f):
    p=HERE/"rows"/(Path(f).stem+".json")
    if p.exists():return
    start=time.monotonic()
    s,y,_=data.scores(f)
    results=evaluate(y,transforms(f,s),int(data.BULK[f]["period"]))
    expected=float(data.METRICS[f]["VUS-PR"]);err=abs(results["native"]-expected)
    assert err<1e-8,(f,err,expected,results["native"])
    record=dict(file=f,dataset=data.INDEX[f]["dataset"],n=len(s),source=data.INDEX[f]["source_sha256"],model=data.BULK[f]["checkpoint_sha256"],period=int(data.BULK[f]["period"]),seconds=time.monotonic()-start,parity=err,scores=results)
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(record),"utf8");tmp.replace(p)
    print(f, round(record["seconds"],1),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=4);ap.add_argument("--limit",type=int,default=180)
    args=ap.parse_args();(HERE/"rows").mkdir(exist_ok=True)
    fs=sorted(data.INDEX,key=lambda f:-data.INDEX[f]["n"])[:args.limit]
    with ProcessPoolExecutor(args.jobs) as executor:
        for _ in executor.map(run_file,fs,chunksize=1):pass
