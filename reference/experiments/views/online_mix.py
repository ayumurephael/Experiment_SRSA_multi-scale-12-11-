"""Strict online fusion, evaluated separately from the benchmark's retrospective detectors."""
import os
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[v]="1"
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logit
from portable_score import HERE,CACHE,DEV,streaming_at_points,evaluate
from publish import grid,link

def running_z(x):
    """At t use moments through and including t. Constant histories return zero."""
    k=np.arange(1,len(x)+1,dtype="f8")
    mean=np.cumsum(x,dtype="f8")/k
    second=np.cumsum(x*x,dtype="f8")/k
    variance=np.maximum(0,second-mean*mean)
    # Ignore subtraction roundoff for exactly or numerically constant histories.
    ok=variance>64*np.finfo(float).eps*np.maximum(second,1.)
    return np.divide(x-mean,np.sqrt(variance),out=np.zeros(len(x)),where=ok)

def mix(stream,stat):
    e=np.finfo(float).eps
    return running_z(logit(np.clip(stream,e,1-e)))+running_z(stat)

def one(args):
    r,split,sc=args;stem=Path(r["file"]).stem;folder=HERE/"online-results"/split/"-".join(map(str,sc))
    out=folder/(stem+".json")
    if out.exists():return
    paths=[HERE/"logits"/("portable-"+split)/(stem+"."+str(d)+".npz") for d in sc]
    if not all(f.is_file() for f in paths):return
    signals=[]
    for d,f in zip(sc,paths):
        with np.load(f) as h:
            assert str(h["checkpoint"])==DEV["model"] and str(h["source"])==r["source_sha"]
            signals.append((h["emissions"],h["causal"]))
    s=streaming_at_points(signals,r["n"]);aux=np.load(HERE/"raw/online"/split/(stem+".npy"))
    z=mix(s,aux)
    for c in (7,51,len(s)//2):
        np.testing.assert_array_equal(z[:c],mix(s[:c],aux[:c]))
    f=CACHE/"TSB-AD-M"/r["file"];assert hashlib.sha256(f.read_bytes()).hexdigest()==r["source_sha"]
    df=pd.read_csv(f);y=df.Label[df.drop(columns="Label").notna().all(axis=1)].to_numpy(dtype="uint8")
    val=evaluate(y,dict(srsa=s,stat=aux,combined=z),r["period"])
    tmp=out.with_suffix(f".{os.getpid()}.temp");tmp.write_text(json.dumps(val),encoding="utf8");tmp.replace(out)

def main():
    for scales in [(32,),(1,2,4,8,16,32)]:
        for split in ("dev","eva"):
            tag="-".join(map(str,scales));folder=HERE/"online-results"/split/tag;folder.mkdir(exist_ok=True,parents=True)
            if not (HERE/"portable-results"/split/tag/"summary.json").is_file() or (folder/"summary.json").exists():continue
            rows=json.loads((HERE/(split+".json")).read_bytes())
            with ProcessPoolExecutor(2) as ex:list(ex.map(one,[(r,split,scales) for r in rows]))
            values=[json.loads((folder/(Path(r["file"]).stem+".json")).read_bytes()) for r in rows]
            means={k:sum(v[k] for v in values)/len(values) for k in values[0]}
            (folder/"summary.json").write_text(json.dumps(dict(count=len(rows),means=means)),encoding="utf8")
    rows=[]
    for tag in ["32","1-2-4-8-16-32"]:
        for split in ["dev","eva"]:
            f=HERE/"online-results"/split/tag/"summary.json"
            if f.is_file():
                v=json.loads(f.read_bytes());m=v["means"];rows.append([tag,split+" · "+str(v["count"]),*[f"{100*m[k]:.4f}" for k in ("srsa","stat","combined")]])
    txt='<section id="causal-fusion"><h2>只用已到达的观测融合两种证据</h2><p>严格历史发射的模型分数阶梯式更新，最粗尺度更新尤其稀疏。为检验是否可与连续的历史统计互补，对已就绪的 SRSA 概率取 logit，与历史统计分数分别以截至 t 的全部分数计算累积均值、总体方差和当前 z 值；数值上恒定时取 0。两个 z 等权相加。每个文件另做三次前缀截断，检查截断前的输出完全相同。</p>'+grid(["时间倍率","样本","历史 SRSA ↑","历史统计 ↑","历史融合 ↑"],rows)+'<p>上述分数全程只读取当前及过去。若新序列的前期状态不同，累积校准本身仍会受到影响。均值是严格回放的实测记录。'+link("online_mix.py","融合、截断验证和逐点计分")+'。</p></section>'
    (HERE/"online-section.html").write_text(txt,encoding="utf8")
if __name__=="__main__":main()
