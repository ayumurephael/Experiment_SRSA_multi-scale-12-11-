"""Controlled observation-only transformations; no labels, fitted hyperparameters or VUS."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import json
from pathlib import Path
from html import escape
import sys
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"raw"))
from statistics_branch import scores, normal_score
from crossfit import model

def compute(x,cut):
    p=scores(x,cut)
    return {**{k:normal_score(p[k]) for k in p}, "crossfit":model(x)}

def comparison(a,b):
    return dict(rho=float(spearmanr(a,b).statistic), max_abs=float(np.max(np.abs(a-b))),
                mean_abs=float(np.mean(np.abs(a-b))))

def run(c):
    rng=np.random.default_rng(17+c);n=1536;cut=640
    t=np.arange(n+384)
    f=rng.normal(size=(len(t),c));wave=np.sin(t[:,None]/np.linspace(13,63,c))
    x=wave+.3*np.sin(t[:,None]/7)+.6*f+.15*np.roll(f,1,axis=0)
    x[:n,0]+=np.where((t[:n]>820)&(t[:n]<970),1.4,0)
    ref=compute(x[:n],cut)
    scenarios={
        "reorder":(x[:n,::-1],cut,np.arange(n)),
        "affine_common":(2*x[:n]+7,cut,np.arange(n)),
        "affine_channel":(x[:n]*np.geomspace(.1,10,c)+np.linspace(-4,3,c),cut,np.arange(n)),
        "repeat2":(np.repeat(x[:n],2,axis=0),2*cut,2*np.arange(n)+1),
        "append":(x,cut,np.arange(n)),
    }
    rows={}
    for key,(new,k,indices) in scenarios.items():
        out=compute(new,k)
        rows[key]={name:comparison(ref[name],v[indices]) for name,v in out.items()}
    return rows

def main():
    record={str(c):run(c) for c in (2,5)}
    (ROOT/"assumptions.json").write_text(json.dumps(record,indent=2,allow_nan=False),"utf8")
    methods={"global":"全局汇总","marginal":"通道边际","joint":"联合特征","ensemble":"前缀统计融合","crossfit":"五折统计融合"}
    conditions={"reorder":"反转传感器顺序","affine_common":"所有通道统一换算 2x+7",
                "affine_channel":"各通道独立正仿射换算","repeat2":"各点重复两次","append":"在末尾追加 384 个观测"}
    tb=[]
    for c,data in record.items():
        for scenario,metrics in data.items():
            fields=[c,conditions[scenario]]+[f'{metrics[key]["rho"]:.4f} / {metrics[key]["max_abs"]:.3g}' for key in methods]
            tb.append("<tr>"+"".join("<td>"+escape(s)+"</td>" for s in fields)+"</tr>")
    heads=["通道数","受控变换"]+list(methods.values())
    table="<table><thead><tr>"+"".join("<th>"+s+"</th>" for s in heads)+"</tr></thead><tbody>"+"".join(tb)+"</tbody></table>"
    h=f"""<section id="invariance-audit"><h2>换设备、单位、采样率或记录长度时，哪些分数会改变？</h2>
<p>用种子 19 和 22 构造 2 通道和 5 通道无标签观测，各取 1,536 个时刻、前 640 点作为已知参考段。使用生产统计实现的六种窗口、三个特征分支及两种参考库；固定配置分别对变换前后重算。在同一物理时刻比较分数，逐项报告 Spearman ρ / 最大逐点绝对差，分数在整段转成高斯秩。ρ 等于 1 仍可能伴有幅值差异。这些是统计模块的输入敏感性测试，未计算 VUS-PR。</p>
<div style="overflow:auto">{table}</div>
<ul><li><strong>传感器顺序。</strong>全通道总体矩与边际分支的最大若干通道平均在数学上对通道排列不变。联合特征维数不超过 12 时，欧氏距离对一致置换不变。超过 12 维后，固定高斯投影按列索引取系数，重排后距离可以改变；仅固定随机种子不能保证一次具体投影不变。</li>
<li><strong>单位。</strong>逐通道的正仿射在边际和通道标准化的联合特征中原则上抵消，条件是方差下界未起作用且计算精度充足。量纲不同的通道先汇总再计算总体矩，独立单位变换可能改变全局证据和组合结果。均匀换算的检验结果只描述这两个用例。</li>
<li><strong>采样间隔。</strong>每个观测重复两次，前缀长度也翻倍，以每对中的第二点对齐；相同的 16–512 点统计窗此时覆盖一半物理时长。跨设备使用应同时记录采样间隔、降采样和缺测处理。</li>
<li><strong>未来观测。</strong>追加同分布后续数据且固定前缀，只比较原有 1,536 点。全段秩会变化，五折划分、可用邻居及尾部插值也可能变化。模型端独立的 16k 实权重截断试验中，已发射的十个端点分数最大差为 0；双向离线滑窗在过去位置的 logit 最大差为 0.58858。线上保持最新发射值与此处的全段统计融合具有不同的信息需求。</li></ul>
<p><a href="../2026-12-11-srsa-vuspr/assumptions.py">受控变换及生成式</a> · <a href="../2026-12-11-srsa-vuspr/assumptions.json">未舍入结果与逐点平均差</a> · <a href="../2026-12-11-srsa-vuspr/portable_weight_check.json">模型后缀验证</a>。</p></section>"""
    (ROOT/"assumptions.html").write_text(h,"utf8")
    print({c:{k:round(v["ensemble"]["rho"],4) for k,v in a.items()} for c,a in record.items()})
if __name__=="__main__":main()
