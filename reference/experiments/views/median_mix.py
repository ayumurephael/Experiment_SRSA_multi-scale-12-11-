"""Transfer the development-qualified median-of-neighbourhoods rule, at a fixed unit weight."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from portable_score import HERE,align,CACHE,DEV,evaluate,gaussian_rank
from publish import grid,link

def one(arg):
    row,split,scales=arg;stem=Path(row["file"]).stem
    dest=HERE/"median-results"/split/"-".join(map(str,scales))
    receipt=dest/(stem+".json");med=HERE/"raw/median_blocks"/split/(stem+".npy")
    models=[HERE/"logits"/("portable-"+split)/(stem+"."+str(d)+".npz") for d in scales]
    if receipt.is_file() or not med.is_file() or not all(p.is_file() for p in models):return
    # The statistics generator persists its hash-verified prediction before grading it.
    if not med.with_suffix(".json").is_file():return
    stat=np.load(med);n=row["n"];assert stat.shape==(n,) and np.isfinite(stat).all()
    vectors=[]
    for d,p in zip(scales,models):
        with np.load(p) as h:
            assert str(h["source"])==row["source_sha"] and str(h["checkpoint"])==DEV["model"]
            vectors.append(align(h["offline"],d,n))
    z=gaussian_rank(expit(np.mean(vectors,axis=0)))+stat
    src=CACHE/"TSB-AD-M"/row["file"]
    assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
    df=pd.read_csv(src)
    y=df.Label[df.drop(columns="Label").notna().all(axis=1)].to_numpy(dtype="uint8")
    vals=evaluate(y,{"combined":z},row["period"])
    tmp=receipt.with_suffix(f".{os.getpid()}.temp");tmp.write_text(json.dumps(vals),encoding="utf8");tmp.replace(receipt)

def main():
    sections=[]
    for scales in [(32,),(1,2,4,8,16,32)]:
        row=["仅 32 倍" if len(scales)==1 else "固定六尺度"]
        for split in ["dev","eva"]:
            records=json.loads((HERE/(split+".json")).read_bytes())
            folder=HERE/"median-results"/split/"-".join(map(str,scales))
            folder.mkdir(exist_ok=True,parents=True)
            with ProcessPoolExecutor(2) as ex:list(ex.map(one,[(r,split,scales) for r in records]))
            expected=[folder/(Path(r["file"]).stem+".json") for r in records]
            if all(p.exists() for p in expected):
                mean=float(np.mean([json.loads(p.read_bytes())["combined"] for p in expected]))
                (folder/"summary.json").write_text(json.dumps(dict(count=len(expected),combined=mean)),encoding="utf8")
                row.append(f"{100*mean:.4f}%")
            else:row.append("待完整核验")
        sections.append(row)
    dev=HERE/"raw/median_blocks/dev/summary.json"
    if not dev.is_file():return
    txt='<section id="block-median"><h2>对重复异常的反馈实验</h2><p>五折对照提示，异常若在另一个时间块重复，混合近邻库就可能将其视为熟悉状态。保留五折、隔离带、统计特征、尺度和邻居数，把距离改成跨时间块的中位数。每个待测窗分别在四个参考块中找三个最近邻，以所有可用参考窗共享的特征均值和标准差度量距离；对各块内三个距离的均值取 log(1+x)，再取块间中位数。这样一个反复异常的参考块无法单独决定分数。如果某个正常工况只在一个时间块出现，该规则也可能误报。所有序列使用同一公式。</p>'
    eva=HERE/"raw/median_blocks/eva/summary.json"
    line=lambda x:f"{100*x:.4f}%"
    results=[]
    for split,file in [("开发 12 条",dev),("正式 180 条",eva)]:
        if not file.is_file():continue
        m=json.loads(file.read_bytes())["means"];results.append([split,line(m["standard"]),line(m["stat"]),line(m["mixed_control"]),line(m["hybrid"])])
    txt+=grid(["样本","五折统计 ↑","分块中位统计 ↑","五折＋原双尺度 ↑","分块中位＋原双尺度 ↑"],results)
    txt+='<p>上表两列单独统计均能从纯观测计算，右两列保留原模型指定前缀。下表将相同分块中位统计以固定单位权重，与同样完全取消指定段的 SRSA 全段高斯秩相加；可用信息为整条已录完的观测。</p>'+grid(["无指定前缀组合","Tuning-M 12 条 VUS-PR ↑","Eva-M 180 条 VUS-PR ↑"],sections)
    txt+='<p>'+link("median_blocks.py","固定统计分数与对照")+' · '+link("raw/median_crossfit.py","四个参考块的中位距离")+' · '+link("median_mix.py","无前缀组合与计分")+'。</p></section>'
    path=HERE/"median-section.html";temp=path.with_suffix(".temp");temp.write_text(txt,encoding="utf8");temp.replace(path)

if __name__=="__main__":main()
