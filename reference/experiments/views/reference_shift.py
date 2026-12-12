"""Descriptive conditional failure audit; scores are immutable and there is no selector."""
from pathlib import Path
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
CACHE=HERE.parent/"2026-11-26-implementation/ops/benchmark-cache/TSB-AD-M"
def sketch(part):
    ix=np.linspace(0,len(part)-1,min(512,len(part)),dtype=int)
    return np.sort(part[ix],axis=0)

def difference(a,b):
    vals=[]
    for j in range(a.shape[1]):
        x=a[:,j];y=b[:,j]
        support=np.unique(np.r_[x,y])
        vals.append(np.max(abs(np.searchsorted(x,support,"right")/len(x)-np.searchsorted(y,support,"right")/len(y))))
    return float(np.mean(vals))

def process(r):
    f=r["file"];p=CACHE/f
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r["source_sha"]
    x=pd.read_csv(p,usecols=lambda c:c!="Label").dropna().to_numpy(dtype="f4")
    cut=r["cut"];n=len(x)
    if not (2<=cut<n):return dict(file=f,within=None,after=None,prefix_fraction=cut/n)
    # Fixed diagnostic, never used for weighting an algorithm.
    ref=sketch(x[:cut]);split=cut//2
    pairs=[(sketch(x[:split]),sketch(x[split:cut])),(ref,sketch(x[cut:]))]
    d=[difference(a,b) for a,b in pairs]
    return dict(file=f,within=d[0],after=d[1],prefix_fraction=cut/n)

def main():
    rows=json.loads((HERE/"eva.json").read_bytes())
    with ProcessPoolExecutor(2) as ex:table=pd.DataFrame(list(ex.map(process,rows)))
    original=pd.read_csv(HERE/"raw/eva.csv")
    cf=pd.read_csv(HERE/"raw/crossfit/eva/summary.csv")
    table=table.merge(original[["file","dual","ensemble@1","dataset"]],validate="one_to_one").merge(cf[["file","hybrid"]],validate="one_to_one")
    aud=pd.read_csv(HERE/"audit_generalization.csv").query("split=='eva'")
    table=table.merge(aud[["file","prefix_positive_points","cut"]],validate="one_to_one")
    table["gain"]=100*(table["ensemble@1"]-table.hybrid)
    for col in ["within","after","prefix_fraction"]:
        print(col,table[col].describe().to_dict())
    from publish import grid,link
    rs=[];summary={}
    for name,g in [("全部有效文件",table),("指定前缀内无标注异常点",table[table.prefix_positive_points==0]),("指定前缀内至少一个标注异常点",table[table.prefix_positive_points>0])]:
        stats=[len(g),100*g["ensemble@1"].mean(),100*g.hybrid.mean(),g.gain.mean()]
        rs.append([name,str(stats[0]),*[f"{v:.3f}" for v in stats[1:]]]);summary[name]=stats
    assoc={}
    for col in ["within","after","prefix_fraction"]:
        nan=table[[col,"gain"]].dropna()
        assoc[col]=float(spearmanr(nan[col],nan.gain).statistic)
    section='<section id="calibration-drift"><h2>前缀干净、覆盖工况与得分提升是三个问题</h2><p>下面固定双尺度模型的逐点分数与统计特征，只换参考库。先完成逐文件评分，再用标签查看前缀是否含异常。不同组收录的设备与异常类型不同。</p>'+grid(["事后分组","文件","指定前缀融合 ↑","五折融合 ↑","使用指定段的均值差（百分点）"],rs)
    section+=f'<p>对每个通道用最多 512 个等间隔观测的经验分布计算 Kolmogorov–Smirnov 距离，再跨通道平均，以检查参考段对工况的覆盖。指定段与后续记录的距离、指定段前半与后半的距离、参考段占记录的比例，与“指定段融合减五折融合”的逐文件 Spearman 相关分别为 {assoc["after"]:+.3f}、{assoc["within"]:+.3f}、{assoc["prefix_fraction"]:+.3f}。距离同时包含自然漂移和异常变化。该事后诊断没有进入任何模型的分支选择。</p>'
    section+='<p>即使一份记录只有两个重复的稳定水平，完全相同的观测也可对应两种设备规范，分别将不同的水平视为正常。观测本身无法唯一确定哪段是异常。工况说明、投运验收记录或同设备过往正常历史可以消除这种歧义；直接取开头固定比例仍需验证开头的含义。</p><p>'+link("reference_shift.py","分布漂移计算")+' · '+link("reference-shift.csv","逐文件诊断")+'。</p></section>'
    table.to_csv(HERE/"reference-shift.csv",index=False);(HERE/"reference-shift.html").write_text(section,encoding="utf8")
    print(summary,assoc)

if __name__=="__main__":main()
