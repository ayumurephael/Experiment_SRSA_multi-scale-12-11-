"""PREDECLARED: frozen 16k at 1/8, one invariant bank, unit rank-addition.

Evaluate 12 disjoint development files. Run the same formula once on the 180
evaluation files iff its development macro exceeds the unmodified dual-scale
model (43.213489%). Record comparison to existing bank even if inferior.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from run import HERE,EXTERNAL,data,load,evaluate,normal_score
from invariant_bank import invariant_score,canonical_observations

OUT=HERE/"invariant"
FILES=[Path(__file__),HERE/"invariant_bank.py",HERE/"statistics_branch.py"]

def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}

def invariance_test():
    trials=[]
    for c in (1,2,5,11):
        rng=np.random.default_rng(17+c);n=1152;cut=512
        x=rng.normal(size=(n,c))
        if c>1:
            x[:cut,0]=.25;x[cut:,0]=rng.integers(-1,2,n-cut)
            x[:,1]=np.where(x[:,1]>.9,1.,0.) # zero IQR, nonzero range
        ref=invariant_score(x,cut)
        perm=rng.permutation(c)
        for key,transform,cperm in [
            ("reorder",x[:,perm],perm),
            ("units",x*np.linspace(.25,12,c)+np.linspace(-1,5,c),np.arange(c)),
            ("both",(x*np.linspace(.25,12,c)+np.linspace(-1,5,c))[:,perm],perm),
        ]:
            z=canonical_observations(x,cut)[:,cperm]
            z2=canonical_observations(transform,cut)
            actual=invariant_score(transform,cut)
            trials.append(dict(c=c,operation=key,canonical_max_abs=float(np.max(np.abs(z-z2))),
                               score_max_abs=float(np.max(np.abs(ref-actual)))))
    return trials


def process(arg):
    f,split=arg;stem=Path(f).stem
    dst=OUT/split/(stem+".json")
    if dst.exists():
        r=json.loads(dst.read_bytes())
        if r.get("source_code_sha256")==hashes():return r
    x,y,cut,base,dual,period,sha=load(f,split=="dev")
    z=invariant_score(x,cut)
    val=evaluate(y,dict(model=dual,stat=z,hybrid=normal_score(dual)+z),period)
    previous=json.loads((HERE/split/(stem+".json")).read_bytes())
    assert abs(val["model"]-previous["dual"])<1e-8 and previous["source_sha256"]==sha
    r=dict(file=f,source_sha256=sha,dataset=f.split("_")[1],**val,original=previous["ensemble@1"],
           source_code_sha256=hashes(),statistic_sha256=hashlib.sha256(z.tobytes()).hexdigest())
    temp=dst.with_suffix(".part");temp.write_text(json.dumps(r,allow_nan=False),"utf8");temp.replace(dst)
    return r

def mean_report(rows):
    df=pd.DataFrame(rows)
    means=100*df[["model","stat","hybrid","original"]].mean()
    delta=df.hybrid-df.model
    old=df.hybrid-df.original
    sources=(100*df.groupby("dataset")[["model","stat","hybrid","original"]].mean()).to_dict("index")
    return dict(count=len(df),means=means.to_dict(),diff_model_pp=float(100*delta.mean()),
                diff_original_pp=float(100*old.mean()),wins_model=int((delta>1e-9).sum()),
                wins_original=int((old>1e-9).sum()),sources=sources)

def report():
    dev=json.loads((OUT/"dev-summary.json").read_bytes())
    eva_path=OUT/"eva-summary.json"
    ev=json.loads(eva_path.read_bytes()) if eva_path.exists() else None
    tr=json.loads((OUT/"invariance.json").read_bytes())
    header=["划分","文件","双尺度 SRSA ↑","原统计融合 ↑","对称统计单独 ↑","对称统计融合 ↑","相对双尺度 Δ ↑","相对原统计融合 Δ ↑"]
    table="<table><thead><tr>"+"".join("<th>"+v+"</th>" for v in header)+"</tr></thead><tbody>"
    for k,r in (("开发",dev),("Eva-M",ev)):
        if r is None:continue
        m=r["means"]
        cells=[k,str(r["count"]),*[f"{m[j]:.4f}" for j in ("model","original","stat","hybrid")],
               f'{r["diff_model_pp"]:+.4f}',f'{r["diff_original_pp"]:+.4f}']
        table+="<tr>"+"".join("<td>"+escape(v)+"</td>" for v in cells)+"</tr>"
    table+="</tbody></table>"
    result="" if ev is None else f'<p>在 180 条正式文件中，较双尺度提升 {ev["wins_model"]} 条，较原统计融合提升 {ev["wins_original"]} 条。两种融合对所有文件使用各自固定的同一配置。这次复核已知 Eva 结果属于方法迭代，不能视作独立于此前研究的新盲测。</p>'
    sec=f"""<section id="symmetric-statistics"><h2>未知设备上的传感器顺序与单位变化</h2><p>针对原统计库对通道排列和单位的敏感性，我们固定一种对称统计分支。先在独立开发文件上检验，预先规定只有超过双尺度 SRSA 的 43.2135% 才执行一次正式 180 条评测。继续使用一个冻结的 16k 和同一参考前缀。</p>
    <div style="overflow:auto">{table}</div>{result}
    <details><summary>从观测到输出的定义与复现</summary><ol>
    <li>对每通道取前缀中位数 m、四分位距 h，计算 (x−m)/h。如果 h=0，用前缀极差替代；两者都为零时，保留相对 m 的符号 −1、0、1。对无量纲值四舍五入到小数点后九位，减少浮点表示带来的伪差分。</li>
    <li>宽度仍为 16、32、64、128、256、512，采用半窗步长，前缀内不足三个完整参考窗时跳过该宽度。若所有尺度均跳过，统计输出恒为 0。对每个通道提取均值、总体标准差、最小值、最大值、末首差。边际分支在各通道五维特征上求新颖度并转高斯秩，排序后取最大的 ⌈√C⌉ 个均值。联合分支对这五组量分别跨通道排序，再取最小、中位、均值、最大，组成 20 维签名。</li>
    <li>两分支使用同一 kNN 评分。最多均匀取 4096 个完整前缀参考窗，各特征维按参考库均值和总体标准差标准化，标准差下界为 10⁻⁵max(1,|参考维均值|)。窗分数为最近三邻距离均值的 log1p。按窗实际中心线性插值，两端取最近值，转为全段高斯秩后跨尺度取最大；两分支再次分别转高斯秩，等权求均值再转高斯秩得到统计分数。最后加上双尺度神经分数的高斯秩，两项系数均为 1。高斯秩取 Φ⁻¹((平均并列秩−0.5)/T)。</li>
    </ol><p>任意列置换只会重排单通道向量，跨列排序后联合签名和边际汇聚相同。正仿射变换 x′=ax+b、a&gt;0 时，参考中心变成 am+b、两个备选尺度都乘 a，零尺度时相对符号也保持。有限精度、极端单位造成的信息损失可能影响数值。1、2、5、11 通道的受控数据还包含常数参考通道及四分位距为零的离散通道；共 {len(tr)} 次置换、换算与组合测试中，统计分数最大绝对变化 {max(q["score_max_abs"] for q in tr):.3g}。此数学保证和测试针对统计分支，整套系统还包含冻结 SRSA。单位以外的采样间隔、通道增减、物理分布和参考段质量仍影响输出；两分支使用的全段秩属于离线检测。</p></details>
    <p>复现代码与证据 <a href="../2026-12-11-srsa-vuspr/raw/invariant_bank.py">对称统计库</a> · <a href="../2026-12-11-srsa-vuspr/raw/invariant_transfer.py">冻结协议及评测</a> · <a href="../2026-12-11-srsa-vuspr/raw/invariant/invariance.json">变换测试</a> · <a href="../2026-12-11-srsa-vuspr/raw/invariant/dev-summary.json">开发回执</a>"""
    if ev is not None:sec+=' · <a href="../2026-12-11-srsa-vuspr/raw/invariant/eva-summary.json">Eva 180 分来源结果</a> · <a href="../2026-12-11-srsa-vuspr/raw/invariant/eva.csv">逐文件分数</a>'
    (HERE/"invariant_section.html").write_text(sec+"</p></section>","utf8")

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=["dev","eva"]);args=p.parse_args()
    split=args.split
    (OUT/split).mkdir(parents=True,exist_ok=True)
    if split=="dev":
        t=invariance_test()
        (OUT/"invariance.json").write_text(json.dumps(t,indent=2),"utf8")
        assert max(r["score_max_abs"] for r in t)<1.e-9,t
        fs=list(EXTERNAL)
    else:
        dev=json.loads((OUT/"dev-summary.json").read_bytes())
        if dev["source_code_sha256"]!=hashes() or not dev["gate_passed"]:
            raise ValueError("invalid development gate")
        fs=list(data.INDEX);assert len(fs)==180 and set(fs).isdisjoint(EXTERNAL)
    with ProcessPoolExecutor(2) as ex:
        rows=list(ex.map(process,[(f,split) for f in fs]))
    summary=mean_report(rows);summary["source_code_sha256"]=hashes()
    if split=="dev":summary["gate_passed"]=summary["diff_model_pp"]>0 and len(rows)==12
    (OUT/(split+"-summary.json")).write_text(json.dumps(summary,indent=2,allow_nan=False),"utf8")
    pd.DataFrame(rows).drop(columns=["source_code_sha256"]).to_csv(OUT/(split+".csv"),index=False)
    report()
    print(summary["means"],summary.get("gate_passed"))
if __name__=="__main__":main()
