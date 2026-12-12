"""Frozen three-rule feedback experiment on ranking, not significance tests.

Dev12: compare equal Gaussian ranks to Fisher upper tails and equal-weight
Cauchy addition. Largest dev macro strictly above 49.001126% advances; Fisher
precedes ACAT on a tie. Test only the selected rule on 180 files with the 1/8
and 1/2/4/8/16/32 models, using identical statistics and no retuning.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import hashlib,json
from concurrent.futures import ProcessPoolExecutor
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri
from scipy.stats import rankdata

from run import HERE,OLD,EXTERNAL,data,load,evaluate
from statistics_branch import scores

OUT=HERE/"copula"
NAMES=("gaussian","fisher","acat")

def sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def transformed(v):
    r=rankdata(v,method="average")
    n=len(v)
    # Compute both tails directly from integer/midrank to avoid cancellation.
    return (r-.5)/n,(n+.5-r)/n


def combine(a,b,name):
    la,ua=a;lb,ub=b
    if name=="gaussian":return ndtri(la)+ndtri(lb)
    if name=="fisher":return -np.log(ua)-np.log(ub)
    if name=="acat":return .5*(np.tan(np.pi*(.5-ua))+np.tan(np.pi*(.5-ub)))
    raise ValueError(name)


def six_model(stem,original):
    n=len(original);tt=np.arange(n);parts=[logit(np.clip(original,1.e-15,1-1.e-15))]
    with np.load(HERE.parent/"archived-logits"/(stem+".npz")) as arc:
        assert set(arc.files)=={"2","4","16","32"}
        for d in (2,4,8,16,32):
            v=np.load(OLD/"scale8/scales"/(stem+".npy")) if d==8 else arc[str(d)]
            a=np.arange(0,n,d);b=np.minimum(a+d,n)
            assert len(v)==len(a) and np.isfinite(v).all()
            parts.append(np.interp(tt,(a+b-1)*.5,v))
    return expit(np.mean(parts,axis=0))


def grade(case):
    f,split,chosen=case
    stem=Path(f).stem;dest=OUT/split/(stem+".json")
    if dest.is_file():
        old=json.loads(dest.read_bytes())
        if old["script_sha"]==sha() and old["chosen"]==chosen:return old
    x,y,cut,orig,dual,period,src=load(f,split=="dev")
    b=transformed(scores(x,cut)["ensemble"])
    a=transformed(dual)
    methods=NAMES if split=="dev" else ("gaussian",chosen)
    grid={"two_"+name:combine(a,b,name) for name in methods}
    if split=="eva":
        c=transformed(six_model(stem,orig))
        grid.update({"six_"+name:combine(c,b,name) for name in methods})
    values=evaluate(y,grid,period)
    hist=json.loads((HERE/split/(stem+".json")).read_bytes())
    assert hist["source_sha256"]==src and abs(values["two_gaussian"]-hist["ensemble@1"])<1.e-8
    rec=dict(file=f,source_sha256=src,source=f.split("_")[1],chosen=chosen,script_sha=sha(),values=values)
    tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(rec,allow_nan=False),"utf8");tmp.replace(dest)
    return rec


def save_result(split,chosen):
    files=list(EXTERNAL if split=="dev" else data.INDEX)
    assert len(files)==(12 if split=="dev" else 180) and not(set(EXTERNAL)&set(data.INDEX))
    (OUT/split).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(grade,[(f,split,chosen) for f in files]))
    df=pd.DataFrame([dict(file=r["file"],source=r["source"],**r["values"]) for r in rows])
    df.to_csv(OUT/(split+".csv"),index=False)
    keys=list(rows[0]["values"])
    record=dict(n=len(rows),script_sha=sha(),means=(100*df[keys].mean()).to_dict(),
                sources=(100*df.groupby("source")[keys].mean()).to_dict("index"))
    if split=="dev":
        winner=max(("fisher","acat"),key=lambda k:record["means"]["two_"+k])
        record["chosen"]=winner if record["means"]["two_"+winner]>record["means"]["two_gaussian"] else None
    else:
        hist=pd.read_csv(HERE/"six_transfer.csv")
        m=df.merge(hist[["file","six_prefix"]],on="file",validate="one_to_one")
        assert np.max(np.abs(m.six_gaussian-m.six_prefix))<1.e-8
        record["chosen"]=chosen
        record["wins"]={p:int((df[p+"_"+chosen]>df[p+"_gaussian"]+1.e-9).sum()) for p in ("two","six")}
    (OUT/(split+"-summary.json")).write_text(json.dumps(record,allow_nan=False,indent=2),"utf8")
    print(split,record["means"],record["chosen"],flush=True)
    return record


def render(dev,eva):
    names=dict(gaussian="等权高斯秩",fisher="Fisher 上尾",acat="等权 Cauchy / ACAT")
    head="<tr><th>规则</th><th>开发双尺度 VUS-PR ↑</th><th>Eva 双尺度 VUS-PR ↑</th><th>Eva 六尺度 VUS-PR ↑</th></tr>"
    def cells(key):
        vals=[names[key],f'{dev["means"]["two_"+key]:.4f}']
        for prefix in ("two","six"):
            val=(eva or {}).get("means",{}).get(prefix+"_"+key)
            vals.append("—" if val is None else f"{val:.4f}")
        return "<tr>"+"".join("<td>"+escape(v)+"</td>" for v in vals)+"</tr>"
    status="两种候选的开发宏平均均未超过原高斯秩融合，实验在开发阶段结束。" if not dev["chosen"] else "按开发集 VUS-PR 宏平均锁定"+names[dev["chosen"]]+"。"
    section=f"""<section id="upper-tail-audit"><h2>高置信度被另一分支稀释时，上尾融合是否有效？</h2>
    <p>我们把 GHL 个案中强模型证据被统计分支压低视为一个研究线索，在同一批开发文件上比较三种固定规则。全部文件均以相同方式融合冻结 SRSA 与前缀统计分数。{status}</p>
    <div style="overflow:auto"><table><thead>{head}</thead><tbody>{''.join(cells(k) for k in NAMES)}</tbody></table></div>
    <p>在各自完整文件内，分别对两条证据取由小到大的秩 r（并列平均），得到上尾 p=(T+0.5−r)/T、下尾 u=(r−0.5)/T。高斯对照为 Φ⁻¹(u₁)+Φ⁻¹(u₂)；Fisher 为 −log(p₁)−log(p₂)；等权 ACAT 为 [tan(π(0.5−p₁))+tan(π(0.5−p₂))]/2。分母为时间点数 T，无逐文件权重、阈值或统计显著性判定。两条证据共享原始序列，时间点也相互相关；输出仅作异常排序，未校准为联合检验的 p 值。实验使用完整无标签文件的秩，属于离线检测。</p>
    <p>表中破折号表示冻结的开发选择没有安排该测试。<a href="../2026-12-11-srsa-vuspr/raw/copula_transfer.py">完整规则、开发门槛及评测入口</a> · <a href="../2026-12-11-srsa-vuspr/raw/copula/dev.csv">开发逐文件分数</a> · <a href="../2026-12-11-srsa-vuspr/raw/copula/dev-summary.json">开发选择</a>"""
    if eva:section+=' · <a href="../2026-12-11-srsa-vuspr/raw/copula/eva.csv">Eva 180 逐文件分数</a> · <a href="../2026-12-11-srsa-vuspr/raw/copula/eva-summary.json">来源汇总</a>'
    (HERE/"copula_section.html").write_text(section+"</p></section>","utf8")

if __name__=="__main__":
    dev=save_result("dev",None)
    render(dev,None)
    if dev["chosen"]:
        eva=save_result("eva",dev["chosen"])
        render(dev,eva)
