"""Transfer the local Softplus readout to the two existing statistics protocols with dev-only choices."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from portable_score import HERE,CACHE,DEV,evaluate
from portable_readout import align_logits
from raw.statistics_branch import scores,normal_score
from raw.tail_score import fisher_upper_rank_score

OUT=HERE/"feedback-fusion"
OLD=HERE.parent/"2026-12-10-acer-tsb-target"
SCALES=(1,2,4,8,16,32)

def logits(row,split,setting):
    n=row["n"];stem=Path(row["file"]).stem
    if setting=="local":
        tracks=[]
        for scale in SCALES:
            with np.load(HERE/"logits"/("portable-"+split)/(stem+"."+str(scale)+".npz")) as a:
                assert str(a["source"])==row["source_sha"] and str(a["checkpoint"])==DEV["model"]
                tracks.append(align_logits(a["offline"],scale,n))
        return np.stack(tracks)
    if split=="dev":
        with np.load(OLD/"frozen/dev-scores"/(stem+".npz")) as a:
            assert str(a["source"])==row["source_sha"] and str(a["model"])==DEV["model"]
            native=logit(np.clip(a["score"],1e-15,1-1e-15))
        slow=align_logits(np.load(HERE/"raw/dev8"/(stem+".npy")),8,n)
        return np.stack([native,slow])
    with np.load(HERE/"raw/native-cloud"/(stem+".npz")) as a:
        assert str(a["source"])==row["source_sha"] and str(a["sha"])==DEV["model"]
        values=[logit(np.clip(a["score"],1e-15,1-1e-15))]
    with np.load(HERE/"archived-logits"/(stem+".npz")) as a:
        for scale in SCALES[1:]:
            v=np.load(OLD/"scale8/scales"/(stem+".npy")) if scale==8 else a[str(scale)]
            values.append(align_logits(v,scale,n))
    return np.stack(values)

def one(job):
    row,split,setting,choices,revision=job;name=row["file"];stem=Path(name).stem
    target=OUT/setting/split/(stem+".json")
    if target.is_file():
        prior=json.loads(target.read_bytes())
        assert prior["revision"]==revision and set(prior["values"])==set(choices) and prior["sha"]==row["source_sha"]
        return prior
    z=logits(row,split,setting)
    soft=np.logaddexp(0,z).mean(axis=0)
    src=CACHE/"TSB-AD-M"/name;assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
    if setting=="local":
        stat=np.load(HERE/"raw/median_blocks"/split/(stem+".npy"))
        assert stat.shape==soft.shape and np.isfinite(stat).all()
        control=soft
    else:
        x=pd.read_csv(src,usecols=lambda col:col!="Label").dropna().to_numpy("f4")
        stat=normal_score(scores(x,row["cut"])["ensemble"])
        control=fisher_upper_rank_score(expit(z.mean(axis=0)),stat)
    all_scores={"control":control}
    if "gaussian" in choices:all_scores["gaussian"]=normal_score(soft)+stat
    if "fisher" in choices:all_scores["fisher"]=fisher_upper_rank_score(soft,stat)
    y=pd.read_csv(src).dropna().Label.to_numpy("uint8")
    assert len(y)==len(soft) and set(np.unique(y))<={0,1}
    metrics=evaluate(y,all_scores,row["period"])
    if setting=="local":
        k="soft_union";p=HERE/"portable-operators"/split/(stem+".json")
    else:
        k=("two" if split=="dev" else "six")+"_fisher";p=HERE/"raw/copula"/split/(stem+".json")
    previous=json.loads(p.read_bytes())["values"][k]
    assert abs(previous-metrics["control"])<1e-8,(name,previous,metrics["control"])
    r=dict(file=name,sha=row["source_sha"],values=metrics,revision=revision)
    temp=target.with_suffix(".part");temp.write_text(json.dumps(r,allow_nan=False),"utf8");temp.replace(target)
    return r

def run(setting):
    rev=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    choices=("control","gaussian","fisher") if setting=="local" else ("control","fisher")
    for split in ("dev","eva"):
        folder=OUT/setting/split;folder.mkdir(parents=True,exist_ok=True)
        rows=json.loads((HERE/(split+".json")).read_bytes());size=12 if split=="dev" else 180
        assert len(rows)==len({row["file"] for row in rows})==size
        with ProcessPoolExecutor(2) as ex:
            results=list(ex.map(one,[(r,split,setting,choices,rev) for r in rows]))
        matrix=pd.DataFrame([dict(file=r["file"],source_sha=r["sha"],**r["values"]) for r in results])
        means=matrix[list(choices)].mean().to_dict()
        chosen=max(choices,key=means.get) if split=="dev" else choices[1]
        matrix.to_csv(folder/"per_file.csv",index=False)
        (folder/"summary.json").write_text(json.dumps(dict(count=size,frozen=chosen,means=means,revision=rev),indent=2),"utf8")
        print(setting,split,means,chosen,flush=True)
        if chosen=="control":break
        choices=("control",chosen)

if __name__=="__main__":
    for setting in ("local","reference"):run(setting)
