"""Diagnose fixed three- and six-scale scores after inference at a matched normal-point budget."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import numpy as np
import pandas as pd
from grade import HERE,PREVIOUS,CACHE,archive,align

def detect_at_budget(z,y):
    normal=z[y==0]
    wanted=.05*len(normal)
    index=len(normal)-int(np.ceil(wanted))
    threshold=np.partition(normal,index)[index]
    above=int((normal>threshold).sum())
    equal=int((normal==threshold).sum())
    fraction=(wanted-above)/equal
    assert -1e-12<=fraction<=1.+1e-12
    hits=(z>threshold).astype("f8")+np.clip(fraction,0.,1.)*(z==threshold)
    assert abs(hits[y==0].mean()-.05)<1e-12
    return hits

def one(row):
    name=row["file"];n=row["n"]
    local={d:np.logaddexp(0.,align(archive(row,"eva",d),d,n)) for d in (1,2,4,8,16,32)}
    fixed={"adjacent3":(1,2,4),"spread3":(1,8,32),"full6":(1,2,4,8,16,32)}
    scores={k:np.stack([local[d] for d in seq]).mean(axis=0) for k,seq in fixed.items()}
    src=CACHE/"TSB-AD-M"/name
    assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
    y=pd.read_csv(src).dropna().Label.to_numpy("int8")
    assert len(y)==n and set(y)=={0,1}
    edge=np.diff(np.r_[0,y,0])
    a=np.flatnonzero(edge==1);b=np.flatnonzero(edge==-1);size=b-a
    pts=np.flatnonzero(y);event=np.repeat(np.arange(len(a)),size)
    third=(3*(2*(pts-a[event])+1))//(2*size[event])
    idx=3*event+third
    count=np.bincount(idx,minlength=3*len(a));present=np.flatnonzero(count)
    j=present//3
    result={"file":name,"id":j,"start":a[j],"stop":b[j],"length":size[j],"points":count[present],
            "part":np.take(["start","middle","end"],present%3),
            "duration":np.where(size[j]<32,"short_lt32",np.where(size[j]<2048,"medium_32_2047","long_ge2048"))}
    for key,z in scores.items():
        hits=detect_at_budget(z,y)[pts]
        result[key]=np.bincount(idx,weights=hits,minlength=len(count))[present]/count[present]
    return pd.DataFrame(result)

if __name__=="__main__":
    rows=json.loads((PREVIOUS/"eva.json").read_bytes())
    assert len(rows)==180
    with ProcessPoolExecutor(2) as ex:
        events=pd.concat(ex.map(one,rows),ignore_index=True)
    audit=pd.read_csv(PREVIOUS/"audit_generalization.csv").query("split=='eva'").set_index("file")
    events["source"]=events.file.map(audit.source)
    assert events.source.notna().all() and events.file.nunique()==180
    events.to_csv(HERE/"event_duration_per_event.csv",index=False,float_format="%.12g")
    scores=["adjacent3","spread3","full6"]
    filewise=events.groupby(["duration","part","file"],sort=True)[scores].mean()
    average=filewise.groupby(["duration","part"])[scores].mean()
    average["files"]=filewise.groupby(["duration","part"]).size()
    average["events"]=events.groupby(["duration","part"]).size()
    average["points"]=events.groupby(["duration","part"]).points.sum()
    average["event_weighted_spread3"]=events.groupby(["duration","part"]).spread3.mean()
    average["event_weighted_full6"]=events.groupby(["duration","part"]).full6.mean()
    average.to_csv(HERE/"event_duration_summary.csv")
    print(average.xs("middle",level="part").round(4).to_string())
