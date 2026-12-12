"""Post-score event diagnosis. Labels partition fixed predictions and never enter inference."""
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from feedback_fusion import HERE,CACHE,logits
from portable_operators import combine

def inspect(row):
    f=row["file"];stem=Path(f).stem
    with np.load(HERE/"raw/native-cloud"/(stem+".npz")) as arc:
        assert str(arc["source"])==row["source_sha"]
        original=arc["score"]
    local=logits(row,"eva","local")
    scores={"original":original,"local_mean":expit(local.mean(axis=0)),"local_softplus":combine(local,"soft_union")}
    path=CACHE/"TSB-AD-M"/f;assert hashlib.sha256(path.read_bytes()).hexdigest()==row["source_sha"]
    y=pd.read_csv(path).dropna().Label.to_numpy("uint8")
    assert set(np.unique(y))=={0,1} and all(s.shape==y.shape and np.isfinite(s).all() for s in scores.values())
    edge=np.diff(np.r_[0,y.astype(np.int8),0]);start=np.flatnonzero(edge==1);end=np.flatnonzero(edge==-1)
    spans=end-start;event=np.repeat(np.arange(len(start)),spans);points=np.flatnonzero(y)
    phase=(3*(2*(points-start[event])+1))//(2*spans[event])
    idx=3*event+phase;counts=np.bincount(idx,minlength=3*len(start))
    keep=np.flatnonzero(counts);event_id=keep//3
    out={"file":f,"source":f.split("_")[1],"event_id":event_id,"start":start[event_id],"end_exclusive":end[event_id],
         "phase":np.asarray(["start","middle","end"])[keep%3],"points":counts[keep]}
    for key,z in scores.items():
        negative=np.sort(z[y==0]);v=z[points]
        ranks=(np.searchsorted(negative,v,"left")+np.searchsorted(negative,v,"right"))/(2*len(negative))
        out[key]=np.bincount(idx,weights=ranks,minlength=len(counts))[keep]/counts[keep]
        # This boundary is used exclusively for a post-hoc coverage measurement.
        budget=len(negative)//20;boundary=negative[len(negative)-1-budget]
        assert int(np.count_nonzero(negative>boundary))<=budget
        out[key+"_coverage"]=np.bincount(idx,weights=(v>boundary).astype(float),minlength=len(counts))[keep]/counts[keep]
    return pd.DataFrame(out)

if __name__=="__main__":
    rows=json.loads((HERE/"eva.json").read_bytes())
    assert len(rows)==len({r["file"] for r in rows})==180
    with ProcessPoolExecutor(2) as pool:events=pd.concat(list(pool.map(inspect,rows)),ignore_index=True)
    assert events.file.nunique()==180 and events.source.nunique()==17
    events.to_csv(HERE/"event-phase-scores.csv",index=False,float_format="%.12g")
    scores=["original","local_mean","local_softplus","original_coverage","local_mean_coverage","local_softplus_coverage"]
    aggregate=events.groupby(["source","phase"])[scores].mean().mul(100)
    aggregate["contributing_events"]=events.groupby(["source","phase"]).size()
    aggregate["positive_points"]=events.groupby(["source","phase"]).points.sum()
    aggregate.to_csv(HERE/"event-phase-sources.csv")
    print(aggregate.loc["Exathlon"].round(4).to_string())
