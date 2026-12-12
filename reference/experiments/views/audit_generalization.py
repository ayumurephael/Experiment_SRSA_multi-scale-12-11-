"""Audit reference contamination and observation-only overlap from the raw TSB-AD-M CSVs.

This diagnostic reads labels after scoring. It never supplies features or parameters
to a detector. Hashes canonicalize signed zeros and include rows, columns and order.
"""
from collections import defaultdict
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "2026-11-26-implementation/ops/benchmark-cache/TSB-AD-M"


def matrix_hash(values, dtype):
    x=np.array(values,dtype=dtype,order="C",copy=True)
    x[x==0]=0
    h=hashlib.sha256()
    h.update(np.array(x.shape,dtype="<i8").tobytes())
    h.update(memoryview(x))
    return h.hexdigest()


def row_audit(split, row):
    name=row["file"]
    p=CACHE/name
    source_hash=hashlib.sha256(p.read_bytes()).hexdigest()
    assert source_hash==row["source_sha"]
    df=pd.read_csv(p)
    orig_n=len(df)
    df=df.dropna()
    assert len(df)==row["n"] and df.columns[-1]=="Label"
    x=df.iloc[:,:-1].to_numpy(dtype=np.float64)
    y=df.Label.to_numpy()
    assert np.isfinite(x).all() and set(np.unique(y))<={0,1}
    y=y.astype(np.uint8)
    cut=min(len(y),int(re.search(r"_tr_(\d+)_",name)[1]))
    assert cut==row["cut"]
    edges=np.diff(np.r_[0,y.astype(int),0])
    start,end=np.flatnonzero(edges==1),np.flatnonzero(edges==-1)
    assert len(start)==len(end)
    return dict(split=split,file=name,source=name.split("_")[1],source_sha256=source_hash,
                n=len(y),raw_rows=orig_n,channels=x.shape[1],cut=cut,
                observed_f32_sha=matrix_hash(x,"<f4"),observed_f64_sha=matrix_hash(x,"<f8"),
                positive_points=int(y.sum()),prefix_positive_points=int(y[:cut].sum()),
                total_events=len(start),prefix_events=int((start<cut).sum()),
                prefix_whole_events=int((end<=cut).sum()),first_positive=int(start[0]) if len(start) else -1,
                labels_sha256=hashlib.sha256(y.tobytes()).hexdigest())


def group(rows,key):
    out=defaultdict(list)
    for r in rows:out[r[key]].append(r)
    return out


def stats(rows):
    pos=sum(r["prefix_positive_points"] for r in rows)
    points=sum(r["cut"] for r in rows)
    return (len(rows),len(group(rows,"observed_f32_sha")),sum(r["prefix_positive_points"]>0 for r in rows),
            pos,points,f"{100*pos/points:.3f}%",sum(r["prefix_events"] for r in rows))


def fmt_table(head,rows):
    return ('<div style="overflow-x:auto"><table><thead><tr>'+''.join(f'<th>{escape(str(x))}</th>' for x in head)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in r)+'</tr>' for r in rows)+
            '</tbody></table></div>')


def main():
    all_rows=[row_audit(s,r) for s in ["dev","eva"] for r in json.loads((HERE/(s+".json")).read_bytes())]
    with (HERE/"audit_generalization.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=all_rows[0].keys());writer.writeheader();writer.writerows(all_rows)
    splits=group(all_rows,"split")
    assert len(splits["dev"])==12 and len(splits["eva"])==180
    overlaps={}
    for field in ["observed_f32_sha","observed_f64_sha","source_sha256"]:
        dev=set(group(splits["dev"],field));eva=set(group(splits["eva"],field))
        overlaps[field]=dict(dev_unique=len(dev),eva_unique=len(eva),cross=len(dev&eva))
    conflicts=[r for r in group(all_rows,"observed_f32_sha").values() if len({v["labels_sha256"] for v in r})>1]
    heads=["样本","文件","不同观测矩阵","前缀含异常的文件","前缀异常点","前缀总点","异常点占比","与前缀相交的事件"]
    report=['<section id="prefix-audit"><h2>参考前缀与数据重叠审计</h2>',
            '<p>这里直接读取每个原始 CSV 的全部观测和逐点标签，复核 SHA-256，按官方读取顺序删除含缺失值的行。用前 '+ 
            '<code>min(_tr_,T)</code> 个有效位置定义历史协议的校准前缀，连续的正标签归为一个事件，跨越前缀终点的事件计作相交。此处的标签仅用于审计。</p>',
            fmt_table(heads,[[k,*stats(splits[s])] for k,s in [("Eva-M","eva"),("Tuning-M","dev")]]),
            '<details><summary>按来源查看污染程度</summary>',
            fmt_table(heads,[[f"{s} · {k}",*stats(block)] for s in ("eva","dev")
                             for k,block in sorted(group(splits[s],"source").items())]),
            '</details>']
    f32=overlaps["observed_f32_sha"];f64=overlaps["observed_f64_sha"]
    report.extend([f'<p>仅对模型实际接收的观测矩阵计算内容指纹，包含形状、顺序和逐元素 float32 值，排除文件名、通道名和标签并统一正负零。'
                   f'Eva 的 180 个文件对应 {f32["eva_unique"]} 个不同观测矩阵，开发集 12 个文件对应 {f32["dev_unique"]} 个，两者有 {f32["cross"]} 个相同矩阵。'
                   f'以 float64 重复核查，Eva / 开发 / 重叠分别为 {f64["eva_unique"]} / {f64["dev_unique"]} / {f64["cross"]}。'
                   f'全体观测相同但标签不同的组有 {len(conflicts)} 个。该核查针对完全一致的序列；共享设备、局部重合的时间片或经过重采样的副本仍可彼此相关。</p>',
                   '<p>已登记的原始 16k、双尺度与六尺度沿用文件的 <code>_tr_</code> 长度估计归一化参数。历史官方提交的 <code>fit(X)</code> 接收同一前缀，'
                   '故这些结果对应有校准段的离线协议。评估未知前缀的新序列时，要将完整原始序列交给独立实现并重新推理和计分。文件名中首次异常位置不参与这些归一化计算。</p>',
                   '<p><a href="../2026-12-11-srsa-vuspr/audit_generalization.csv">192 个文件的矩阵哈希与污染明细</a> · <a href="../2026-12-11-srsa-vuspr/audit_generalization.py">复核脚本</a> · <a href="../2026-12-06-srsa-checkpoint-benchmarks/tsad/deployed/bench.py">原始 16k 输入处理</a>。</p></section>'])
    (HERE/"audit_generalization.html").write_text("\n".join(report),encoding="utf-8")
    print(json.dumps(dict(overlap=overlaps,conflicts=len(conflicts),eva=stats(splits["eva"]),dev=stats(splits["dev"]))))


if __name__=="__main__":
    main()
