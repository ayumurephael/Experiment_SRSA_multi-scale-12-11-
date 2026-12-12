"""Transfer the earlier development-locked Fisher rule to observation-only offline SRSA.

Usage: python portable_fisher.py eva --scales 32 --jobs 2
       python portable_fisher.py dev --scales 1 2 4 8 16 32 --jobs 2
Repeat the same command as inputs arrive. Only a complete split writes summary.json.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from html import escape
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.special import expit,logit

from run import CACHE, DEV, HERE, OLD, evaluate, normal_score
from tail_score import fisher_upper_rank_score
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from portable_readout import align_logits

OUT=HERE/"portable-fisher"
SIX=(1,2,4,8,16,32)
VERSIONS=[Path(__file__),HERE/"tail_score.py",ROOT/"portable_readout.py",HERE/"crossfit.py",HERE/"copula/dev-summary.json"]

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def atomic(path,text):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,suffix=".part",prefix=path.name+".",encoding="utf8",delete=False) as f:
        f.write(text);temp=Path(f.name)
    temp.replace(path)

def write_json(path,val):
    atomic(path,json.dumps(val,indent=2,ensure_ascii=False,allow_nan=False))

def registered_model(stem,n,scales,sha):
    with np.load(ROOT/"archived-logits"/(stem+".npz")) as ar:
        if scales==(32,):return expit(align_logits(ar["32"],32,n))
        assert set(ar.files)=={"2","4","16","32"}
        with np.load(HERE/"native-cloud"/(stem+".npz")) as native:
            assert str(native["source"])==sha and str(native["sha"])==DEV["model"]
            parts=[logit(np.clip(native["score"],1.e-15,1-1.e-15))]
        for d in scales[1:]:
            v=np.load(OLD/"scale8/scales"/(stem+".npy")) if d==8 else ar[str(d)]
            parts.append(align_logits(v,d,n))
        return expit(np.mean(parts,axis=0))

def one_file(args):
    row,split,scales,version=args;f=row["file"];stem=Path(f).stem;n=row["n"]
    key="-".join(map(str,scales));folder=OUT/split/key;dest=folder/(stem+".json")
    if dest.exists():
        old=json.loads(dest.read_bytes())
        if old["version"]!=version or old["source_sha"]!=row["source_sha"] or old["model_sha"]!=DEV["model"]:
            raise RuntimeError("stale result; move previous result folder before continuing")
        return old
    tracks=[ROOT/"logits"/("portable-"+split)/(stem+"."+str(d)+".npz") for d in scales]
    stat_file=HERE/"crossfit"/split/(stem+".npy");stat_record=stat_file.with_suffix(".json")
    if not all(p.is_file() for p in [*tracks,stat_file,stat_record]):return None
    stat=np.load(stat_file,allow_pickle=False);receipt=json.loads(stat_record.read_bytes())
    assert stat.shape==(n,) and np.isfinite(stat).all()
    assert receipt["sha"]==row["source_sha"] and hashlib.sha256(stat.tobytes()).hexdigest()==receipt["stat_sha"]
    aligned=[]
    for d,p in zip(scales,tracks):
        with np.load(p,allow_pickle=False) as z:
            assert str(z["checkpoint"])==DEV["model"] and str(z["source"])==row["source_sha"]
            v=z["offline"];assert v.shape==((n+d-1)//d,) and np.isfinite(v).all()
            aligned.append(align_logits(v,d,n))
    model=expit(np.mean(aligned,axis=0))
    candidates=dict(model=model,stat=stat,gaussian=normal_score(model)+stat,
                    fisher=fisher_upper_rank_score(model,stat))
    if split=="eva":
        reg=registered_model(stem,n,scales,row["source_sha"])
        candidates.update(registered_gaussian=normal_score(reg)+stat,registered_fisher=fisher_upper_rank_score(reg,stat))
    # The only access to data labels is after all candidate scores have been frozen.
    source=CACHE/"TSB-AD-M"/f
    assert digest(source)==row["source_sha"]
    frame=pd.read_csv(source);mask=frame.drop(columns="Label").notna().all(axis=1)
    y=frame.loc[mask,"Label"].to_numpy()
    assert y.shape==(n,) and np.isfinite(y).all() and set(np.unique(y))<={0,1}
    met=evaluate(y.astype(np.int8),candidates,int(row["period"]))
    prior_path=ROOT/"portable-results"/split/key/(stem+".json")
    if prior_path.is_file():
        prior=json.loads(prior_path.read_bytes())["values"]
        for new,old in [("model","offline"),("gaussian","offline_crossfit"),("stat","standalone_crossfit")]:
            assert abs(met[new]-prior[old])<1.e-8,(f,new,met[new],prior[old])
    rec=dict(file=f,source_sha=row["source_sha"],period=row["period"],n=n,model_sha=DEV["model"],version=version,
             statistic_sha=receipt["stat_sha"],score_sha256=hashlib.sha256(candidates["fisher"].tobytes()).hexdigest(),
             scales=scales,values=met)
    write_json(dest,rec)
    return rec

def render():
    entries=[]
    for split,size in (("dev",12),("eva",180)):
        for key in ("32","1-2-4-8-16-32"):
            p=OUT/split/key/"summary.json"
            if not p.is_file():continue
            r=json.loads(p.read_bytes())
            entries.append((split,key,r))
    heads=["划分","尺度","文件","本窗 SRSA ↑","五折统计 ↑","高斯融合 ↑","Fisher 融合 ↑","Fisher−高斯 ↑","指定前缀模型 + 五折高斯 ↑","指定前缀模型 + 五折 Fisher ↑"]
    table="<table><thead><tr>"+"".join("<th>"+v+"</th>" for v in heads)+"</tr></thead><tbody>"
    for split,key,r in entries:
        m=r["means_pct"]
        cells=[split,key,str(r["count"]),*[f"{m[k]:.4f}" for k in ("model","stat","gaussian","fisher")],f'{m["fisher"]-m["gaussian"]:+.4f}']
        cells.extend("—" if k not in m else f"{m[k]:.4f}" for k in ("registered_gaussian","registered_fisher"))
        table+="<tr>"+"".join("<td>"+escape(v)+"</td>" for v in cells)+"</tr>"
    table+="</tbody></table>"
    h=f"""<section id="portable-fisher"><h2>移除指定参考前缀后，上尾融合能否迁移？</h2>
    <p>原参考段实验在 12 条开发文件上冻结 Fisher 规则；本节直接迁移这个规则，未再次选择。各列为逐文件 VUS-PR 的宏平均（%），Δ 为百分点。仅列全数到齐且校验成功的划分。比较单一 32 倍输入与固定六尺度输入，模型为同一个冻结 SRSA 16k。</p><div style="overflow:auto">{table}</div>
    <p>从原始观测中每 d 点平均池化，每个推理窗以自己的中位数和 IQR/1.349 做通道归一化，滑窗宽度 2,048、步长 512。重叠处取 logit 均值，按实际池化块中心插值回原时间，模型分数是相应尺度 logit 等权均值的 sigmoid。五折统计参考库在当前完整文件的其他时间块拟合，留出被查询的连续块及一窗宽的缓冲带。模型与统计库均不接收设备来源、指定正常前缀、首次异常位置或标签。全段统计和双向滑窗会使用后续观测，适用于离线数据。Eva 的末两列另行替换成依赖指定前缀归一化的神经模型，用于分离模型归一化和统计参考库的影响。</p>
    <p>对每个时刻，分别计算模型和统计分数在整段 T 个时点中的平均并列秩 r，取 p=(T+0.5−r)/T，两个分支的 −log(p) 等权相加。此处两条证据共享序列，输出用于排序，不作检验 p 值。<a href="../2026-12-11-srsa-vuspr/raw/tail_score.py">可复用推理函数</a> · <a href="../2026-12-11-srsa-vuspr/raw/portable_fisher.py">增量测评代码</a> · <a href="../2026-12-11-srsa-vuspr/raw/crossfit.py">五折参考库</a>。</p>"""
    if entries:
        links=["<a href='../2026-12-11-srsa-vuspr/raw/portable-fisher/"+s+"/"+key+"/summary.json'>"+s+" "+key+" 汇总</a>" for s,key,_ in entries]
        h+="<p>"+" · ".join(links)+"。</p>"
    atomic(HERE/"portable_fisher.html",h+"</section>")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=["dev","eva"]);p.add_argument("--scales",type=int,nargs="+",default=list(SIX))
    p.add_argument("--jobs",type=int,default=2);args=p.parse_args();scales=tuple(args.scales)
    if scales not in ((32,),SIX):p.error("only 32 and 1 2 4 8 16 32 are registered")
    if args.jobs<1:p.error("jobs must be positive")
    lock=json.loads((HERE/"copula/dev-summary.json").read_bytes());assert lock["chosen"]=="fisher"
    rows=json.loads((ROOT/(args.split+".json")).read_bytes());expected=12 if args.split=="dev" else 180
    assert len(rows)==expected and len({r["file"] for r in rows})==expected
    version={str(f.relative_to(ROOT)):digest(f) for f in VERSIONS}
    key="-".join(map(str,scales));folder=OUT/args.split/key;folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        completed=[r for r in ex.map(one_file,[(r,args.split,scales,version) for r in rows]) if r is not None]
    print(args.split,key,len(completed),"/",expected,flush=True)
    if len(completed)==expected:
        df=pd.DataFrame([dict(file=r["file"],source_sha=r["source_sha"],**r["values"]) for r in completed])
        columns=list(completed[0]["values"]);means=(100*df[columns].mean()).to_dict()
        summary=dict(count=len(df),expected=expected,complete=True,checkpoint_sha=DEV["model"],scales=scales,
                    means_pct=means,version=version,files_sha256=hashlib.sha256("\n".join(df.file).encode()).hexdigest())
        atomic(folder/"per_file.csv",df.to_csv(index=False))
        write_json(folder/"summary.json",summary);print(means,flush=True)
    render()

if __name__=="__main__":main()
