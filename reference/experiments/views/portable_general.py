"""Decompose the impact of model normalization vs statistical reference on the same 180 files."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from publish import HERE,grid,link

def read(scales):
    where=HERE/"portable-results/eva"/scales
    summary=where/"summary.json"
    if not summary.is_file():return None
    assert json.loads(summary.read_bytes())["count"]==180
    return pd.DataFrame([dict(file=r["file"],source_sha256=r["source"],**r["values"])
        for p in where.glob("*.json") if p!=summary for r in [json.loads(p.read_bytes())]])

def main():
    single=read("1");multi=read("1-2-4-8-16-32")
    if single is None or multi is None:return
    old=pd.read_csv(HERE/"raw/six_transfer.csv")
    col=["file","source_sha256"]
    a=old.merge(single[col+["offline","stream"]].rename(columns={"offline":"local_single","stream":"single_causal"}),on=col,validate="one_to_one")
    a=a.merge(multi[col+["offline","stream","offline_crossfit","standalone_crossfit"]],on=col,validate="one_to_one")
    assert len(a)==180 and a.observed_f32_sha.nunique()==164
    cols=["native","local_single","six","offline","six_prefix","six_crossfit","offline_crossfit","single_causal","stream"]
    df=a[cols].mean()*100
    groups=a.groupby("dataset")[cols].mean()*100
    tgt="取消指定段的六尺度"
    labels=["给定前缀单尺度","逐窗归一化单尺度","给定前缀六尺度",tgt,"给定前缀六尺度＋指定参考统计","给定前缀六尺度＋五折统计",tgt+"＋五折统计","仅历史单尺度","仅历史六尺度"]
    unique=a.groupby("observed_f32_sha")[cols].mean().mean()*100
    src=(a.groupby(["dataset","observed_f32_sha"])[cols].mean().groupby(level=0).mean().mean()*100)
    out='<section id="matched-portable"><h2>把移除参考段的代价拆成两步</h2><p>每个文件使用相同的权重、标签、周期、时间尺度与 2048/512 模型窗口。前缀模型使用历史实现的归一化与池化顺序；局部版本在每个池化视图内逐窗标准化。下表的归一化变化包括这项顺序差异。先替换统计参考集，再比较保留同一五折统计分支时替换模型预处理的效果。</p>'
    out+=grid(["相同模型权重","180 文件等权 ↑","164 独立观测等权 ↑","去重后 17 来源等权 ↑"],[[label,f"{df[c]:.4f}",f"{unique[c]:.4f}",f"{src[c]:.4f}"] for label,c in zip(labels,cols)])
    out+=f'<p>从六尺度＋指定段近邻出发，替换统计库为五折带来 {df.six_crossfit-df.six_prefix:+.3f} 个百分点；保持该五折分支，只替换模型的输入归一化与池化顺序带来 {df.offline_crossfit-df.six_crossfit:+.3f} 个百分点。总变化为 {df.offline_crossfit-df.six_prefix:+.3f}。这条替换路径沿用单位融合权重，其他替换顺序的贡献可能不同。</p>'
    diff=a.offline-a.local_single
    groups_delta=(groups.offline-groups.local_single)
    out+=f'<p>在同样不读指定前缀的离线推理中，多尺度相对单尺度变化 {100*diff.mean():+.3f} 个百分点，{int((diff>0).sum())}/180 条和 {int((groups_delta>0).sum())}/17 个来源上升。仅历史回放中，六尺度相对单尺度变化 {df.stream-df.single_causal:+.3f} 个百分点。</p>'
    out+='<details><summary>按来源查看六尺度模型和统计组合</summary>'+grid(["来源","原六尺度 ↑","取消前缀六尺度 ↑","原六尺度＋指定段统计 ↑","完全取消指定段＋五折统计 ↑","只读历史 ↑"],[[k,*[f"{r[c]:.3f}" for c in ["six","offline","six_prefix","offline_crossfit","stream"]]] for k,r in groups.iterrows()])+'</details><p>'+link("portable-results-paired.csv","配对的 180 条结果")+' · '+link("portable_general.py","统计口径与分解")+'。</p></section>'
    a.to_csv(HERE/"portable-results-paired.csv",index=False)
    (HERE/"portable-paired.html").write_text(out,encoding="utf8")

if __name__=="__main__":main()
