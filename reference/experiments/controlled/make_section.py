"""Render completed, paired 180-file evidence into the existing research report."""
import hashlib
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"2026-12-11-srsa-vuspr"
BASE="../"+HERE.name+"/"
FAMILY=HERE/"metrics/scale_depth"
GEOMETRY=HERE/"metrics/controlled"
BUDGET=HERE/"metrics/coverage_budget"

def link(path,text):return f'<a href="{BASE}{path}">{html.escape(text)}</a>'
def table(header,rows):
    head="".join(f"<th>{text}</th>" for text in header)
    body="".join("<tr>"+"".join(f"<td>{value}</td>" for value in row)+"</tr>" for row in rows)
    return f'<div class="sc tables"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
def pct(value):return f"{100*value:.4f}%"
def difference(value):return f"{100*value:+.3f}"
def index(path):
    df=pd.read_csv(path).set_index("file")
    if df.index.has_duplicates or np.any(~np.isfinite(df.to_numpy())):raise ValueError(path)
    return df

def cluster_summary(method,control,groups):
    df=groups[["source","observed_f32_sha"]].copy()
    df["value"]=method;df["difference"]=method-control
    if len(df)!=180 or df.isna().any().any():raise ValueError("unmatched official record")
    distinct=df.groupby(["source","observed_f32_sha"],sort=True)[["value","difference"]].mean()
    sites=distinct.groupby(level="source").mean()
    assert len(distinct)==164 and len(sites)==17
    rng=np.random.default_rng(17)
    samples=rng.integers(0,len(sites),(10000,len(sites)))
    bounds=np.percentile(sites.difference.to_numpy()[samples].mean(axis=1),[2.5,97.5])
    eps=1e-11
    return dict(file=method.mean(),increment=(method-control).mean(),distinct=distinct.value.mean(),site=sites.value.mean(),
                delta_site=sites.difference.mean(),low=float(bounds[0]),high=float(bounds[1]),
                wins=int((df.difference>eps).sum()),ties=int((abs(df.difference)<=eps).sum()),losses=int((df.difference< -eps).sum()))

def phase_contrasts(matrix):
    d={"平滑 B−A":matrix.B-matrix.A,"抽点 C−A":matrix.C-matrix.A,"均值 D−C":matrix.D-matrix.C,
       "平滑×抽点 D−C−B＋A":matrix.D-matrix.C-matrix.B+matrix.A,
       "扩大窗口 E−A":matrix.E-matrix.A,"同标称支持 D−E":matrix.D-matrix.E,
       "首采样点−末采样点":matrix.C_first-matrix.C,"尺度独立归一化 F_record−D":matrix.F_record-matrix.D,
       "逐窗更新 F_local−F_record":matrix.F_local-matrix.F_record,
       "逐点特征−匹配分数融合 G_pre−G_score":matrix.G_pre-matrix.G_score,
       "先融合窗内表征−通常的逐窗打分 G_score−G_window_score":matrix.G_score-matrix.G_window_score,
       "同样两条输入只增加 Softplus":matrix.G_window_softplus-matrix.G_window_score}
    return pd.DataFrame(d,index=matrix.index)

def main():
    dev=index(FAMILY/"dev_per_file.csv")
    eva=index(FAMILY/"eva_per_file.csv")
    a=pd.read_csv(PREVIOUS/"audit_generalization.csv").query("split=='eva'").set_index("file").loc[eva.index]
    assert len(dev)==12 and len(eva)==180
    selection=json.loads((FAMILY/"dev_summary.json").read_bytes())
    headings=["方法","开发集 VUS-PR ↑","180 文件 VUS-PR ↑","相对前一行的增量 ↑（百分点）","逐文件升／平／降",
              "164 份不同观测等权 ↑","17 个来源等权 ↑"]
    combinations=[]
    records=[]
    additions=[]
    for scale in (2,4,8,16,32):
        key=f"through_{scale}"
        ref="single_1" if scale==2 else f"through_{scale//2}"
        brief=cluster_summary(eva[key],eva[ref],a)
        records.append(dict(method=key,control=ref,**brief))
        if brief["file"]<=.4:continue
        scales=", ".join(str(d) for d in (1,2,4,8,16,32) if d<=scale)
        if scale<32:
            additions.append(dict(method="Softplus · "+scales.replace(", ","/"),evidence="metrics/scale_depth/eva_per_file.csv",
                                  field=key,code=["infer_selected.py","grade.py"]))
        combinations.append([scales,pct(dev[key].mean()),pct(brief["file"]),difference(brief["increment"]),
                             f'{brief["wins"]} / {brief["ties"]} / {brief["losses"]}',pct(brief["distinct"]),pct(brief["site"])])
    summary=pd.DataFrame(records).set_index("method")
    summary.to_csv(FAMILY/"paired_effects.csv")
    assert selection["development_choice"] in eva and len(combinations)>0
    chosen=selection["development_choice"]
    marker=chosen.split("_")[-1]
    single=[k for k in eva if k.startswith("single_")]
    chunks=['<section id="experiment3"><h2>实验三 · 尺度组合、输入变换与逐点表征</h2>',
            f'<h3>增加哪些分辨率带来了收益？</h3><p>固定同一份 step 16,000 权重、窗内归一化、切窗方式和 Softplus 读出。先使用 1 倍尺度，每次再加入下一个二倍尺度，并让所有已加入的尺度等权。12 条开发文件按宏平均选中最高尺度为 {marker} 的组合。180 条正式文件的单个尺度均未过 40% 收录线，单尺度最高为 {pct(eva[single].mean().max())}。同一指标达到 {pct(eva[chosen].mean())} 需要结合多个分辨率提供的证据。</p>',
            table(headings,combinations),
            '<p>第一行的增量相对共用当前窗内归一化的 1 倍对照；后续每行只多一个尺度。“升／平／降”按配对文件统计，绝对差不超过 10⁻¹¹ 计平。先合并相同观测再让 17 个来源等权，能看到不同设备构成下的影响。逐文件分数和按来源重采样的区间见下方数据。</p>',
            '<p>推理时，对每个通道连续 d 个原始点取实际块均值，末块按实际点数求均值。每个尺度都按最多 2,048 个块、步长 512 个块切窗，末窗右对齐。对每个窗的每个通道单独计算中位数与四分位距。IQR ≥ 0.001 时使用 max(0.001, IQR / 1.349) 作为除数，其余取 1，标准化值裁剪到 ±30。模型先输出逐块异常 logit，再均匀平均重叠窗。在真实块中心进行线性插值，两端取端点值。对每个对齐后的 logit 计算 logaddexp(0, z)，跨尺度取等权算术平均。相同的输入观测即可产生分数。所有实验均为整段离线评分。</p>',
            '<p>'+link("design.json","A–G 和尺度实验的锁定设计")+' · '+link("grade.py","读取冻结权重输出、评分与校验")+' · '+link("metrics/scale_depth/dev_per_file.csv","12 条开发数据")+' · '+link("metrics/scale_depth/eva_per_file.csv","180 条正式数据及全部单尺度对照")+' · '+link("metrics/scale_depth/paired_effects.csv","配对增量与来源区间")+'。</p>']
    if (BUDGET/"eva_summary.json").is_file():
        budget=json.loads((BUDGET/"eva_summary.json").read_bytes())
        locked=json.loads((BUDGET/"dev_summary.json").read_bytes())
        new=index(BUDGET/"eva_per_file.csv").loc[eva.index]
        k="s"+"_".join(map(str,locked["chosen"]))
        assert budget["chosen"]==locked["chosen"] and budget["files"]==180
        z=new[k];base=eva["through_4"];all6=eva["through_32"]
        if z.mean()>.4:
            positive=cluster_summary(z,base,a)
            against_six=cluster_summary(z,all6,a)
            pd.DataFrame([dict(control="1/2/4",**positive),dict(control="six",**against_six)]).to_csv(BUDGET/"paired_effects.csv",index=False)
            domains=a[["source","observed_f32_sha"]].assign(sparse=z,six=all6)
            domains["delta"]=domains["sparse"]-domains["six"]
            site=domains.groupby(["source","observed_f32_sha"])[["sparse","six","delta"]].mean().groupby(level="source").mean()
            site.to_csv(BUDGET/"per_source.csv")
            best=site.delta.idxmax();worst=site.delta.idxmin()
            additions.append(dict(method="Softplus · "+"/".join(map(str,locked["chosen"])),evidence="metrics/coverage_budget/eva_per_file.csv",
                                  field=k,code=["infer_selected.py","coverage_budget.py"]))
            allpos=budget["input_positions"]
            cr=allpos["s1_2_4"];six=allpos["s1_2_4_8_16_32"];newcost=allpos[k]
            selected=", ".join(map(str,locked["chosen"]))
            chunks+=['<h3>将神经推理限制到三个尺度时，应该覆盖多宽的时间范围？</h3>',
                     f'<p>逐级增加尺度的开发结果显示粗尺度仍有贡献。下一轮固定三个前向视图及相同的读出，将相邻的 1/2/4 与跨范围的 1/4/32、1/8/32 比较。12 条开发文件中，两项跨度候选均先完成评分，再锁定 {selected} 进入全部正式文件。三个尺度的正式均分为 {pct(z.mean())}，与相邻三个尺度相差 {difference(positive["increment"])} 个百分点，与六个尺度相差 {difference((z-all6).mean())} 个百分点。</p>',
                     table(["视图配置","正式 VUS-PR ↑","模型处理的窗口位置数 ↓","相对六尺度的位置数 ↓"],
                           [["1, 2, 4",pct(base.mean()),f"{cr:,}",f"{cr/six:.1%}"],[selected,pct(z.mean()),f"{newcost:,}",f"{newcost/six:.1%}"],
                            ["1, 2, 4, 8, 16, 32",pct(all6.mean()),f"{six:,}","100.0%"]]),
                     f'<p>与六尺度相比，三尺度在 {against_six["wins"]} 个文件上升、{against_six["losses"]} 个下降、{against_six["ties"]} 个持平；逐文件差的中位数为 {difference((z-all6).median())} 个百分点。按观测去重后，来源中改善最大的是 {html.escape(best)}（{difference(site.loc[best,"delta"])}），退化最多的是 {html.escape(worst)}（{difference(site.loc[worst,"delta"])}）。17 个来源等权的差为 {difference(against_six["delta_site"])} 个百分点，按来源有放回抽样 10,000 次得到的描述性 95% 区间为 [{difference(against_six["low"])}, {difference(against_six["high"])}] 个百分点。区间跨过零，当前证据支持用较少的窗口位置取得近似整体成绩。</p>',
                     '<p>位置数是各个视图中窗口实际长度之和，重复覆盖的时间位置重复计数。各来源的通道数、批处理和显卡调度也会影响实际延迟。'+link("coverage_design.json","后续试验的锁定规则")+' · '+link("coverage_budget.py","三尺度评分与计算量代码")+' · '+link("metrics/coverage_budget/dev_summary.json","开发选择")+' · '+link("metrics/coverage_budget/eva_per_file.csv","正式逐文件结果")+' · '+link("metrics/coverage_budget/per_source.csv","17 个来源的变化")+' · '+link("metrics/coverage_budget/paired_effects.csv","配对差与区间")+' · '+link("metrics/coverage_budget/eva_positions.csv","全部输入位置计数")+'。</p>']
    uncertainty=HERE/"metrics/benchmark_uncertainty/stratified_paired.csv"
    compression=HERE/"metrics/scale_compression"
    if (compression/"eva_summary.json").is_file():
        compact=json.loads((compression/"eva_summary.json").read_bytes())
        held=json.loads((compression/"dev_summary.json").read_bytes())
        if "geometry" in held["advance"] and compact["means"]["geometry"]>.4:
            additions.append(dict(method="Softplus · 1/8/32 · 对数尺度插值",evidence="metrics/scale_compression/eva_per_file.csv",
                                  field="geometry",code=["infer_selected.py","compress_scales.py"]))
            chunks+=['<h3>用三次模型前向近似六个尺度时，尺度间缺口应怎样计权？</h3>',
                     f'<p>固定 1、8、32 倍的三份对齐 Softplus 证据。把它们放在 log₂(d) 的 0、3、5 三个位置，用相邻证据按指数距离线性插出遗漏的 1、2、4，再对六个位置等权平均。化简后，三个实测视图的权重依次为 1/3、5/12、1/4，所有序列共享。这个方法在 12 条开发记录得到 {pct(held["means"]["geometry"])}，正式 180 条得到 {pct(compact["means"]["geometry"])}，相对同一组三尺度等权改变 {difference(compact["means"]["geometry"]-compact["means"]["equal"])} 个百分点。额外的中间尺度完全由三份证据计算。使用该配置时在下面的推理命令增加 <code>--readout octave-interpolation</code>。</p>',
                     '<p>'+link("distill_design.json","尺度补点与开发准入规则")+' · '+link("compress_scales.py","消融、留来源验证与复算")+' · '+link("metrics/scale_compression/dev_summary.json","开发选择及锁定权重")+' · '+link("metrics/scale_compression/eva_per_file.csv","逐文件对应值")+'。</p>']
    if uncertainty.is_file():
        u=pd.read_csv(uncertainty).set_index("comparison")
        assert (u.bootstrap_replicates==40000).all() and (u.seed==17).all() and (u.files==180).all()
        rows=[]
        for key,label in [("six_minus_old_submission","六尺度减原 16k 榜单版本"),("three_minus_six","三尺度 1/8/32 减六尺度")]:
            v=u.loc[key];rows.append([label,f"{v.estimate_pp:+.4f}",f"[{v.lower_95_pp:+.4f}, {v.upper_95_pp:+.4f}]"])
        chunks+=['<h3>按官方文件权重，提升有多稳定？</h3><p>各来源固定为官方 180 文件所占的原权重。在每个来源内部对不同观测矩阵簇有放回抽样，相同观测的重复文件始终整簇保留。40,000 次配对抽样，随机种子 17。区间反映这 17 个已观测来源内部的变异。</p>',
                 table(["预先固定的比较","VUS-PR 宏均差 ↑（百分点）","分层配对 95% 区间（百分点）"],rows),
                 '<p>'+link("benchmark_uncertainty.py","官方文件权重与簇抽样实现")+' · '+link("metrics/benchmark_uncertainty/stratified_paired.csv","两组比较完整结果")+'。</p>']
    phases=HERE/"event_duration_summary.csv"
    if phases.is_file():
        e=pd.read_csv(phases).query('part=="middle"').set_index("duration")
        chunks+=['<h3>持续异常的中段是否跟得上？</h3><p>对已经固定的三组达标配置，在同一文件分配恰好 5% 的正常点误报预算。若分数在预算边界并列，按剩余预算平均分配命中权重。真实事件按原始时间步平分为开始、中段和结束三个阶段。下表先在每条文件内对事件中段的覆盖率等权平均，再对有相应事件的文件等权。标签只在这一事后覆盖率诊断中用于划分事件与估算预算。</p>',
                 table(["真实事件持续长度","文件数","贡献中段的事件数","相邻三尺度覆盖率 ↑","跨度三尺度覆盖率 ↑","六尺度覆盖率 ↑"],
                       [[label,int(e.loc[k,"files"]),int(e.loc[k,"events"]),pct(e.loc[k,"adjacent3"]),pct(e.loc[k,"spread3"]),pct(e.loc[k,"full6"])]
                        for k,label in [("short_lt32","1–31 点"),("medium_32_2047","32–2,047 点"),("long_ge2048","≥2,048 点")]]),
                 f'<p>跨度三尺度相对六尺度，在短事件中段的覆盖率相差 {difference(e.loc["short_lt32","spread3"]-e.loc["short_lt32","full6"])} 个百分点，在长事件中段相差 {difference(e.loc["long_ge2048","spread3"]-e.loc["long_ge2048","full6"])} 个百分点。长事件只有 {int(e.loc["long_ge2048","events"])} 个，设备外推还需更多样本。32 对应最粗输入块宽，2,048 对应原始时间网格的模型窗长。表中三组的文件构成可能不同，同一行的三种配置共享文件。'+link("event_duration.py","预算、分段与聚合代码")+' · '+link("event_duration_per_event.csv","全部事件分阶段覆盖率")+' · '+link("event_duration_summary.csv","不同持续时间及开始／中段／结束汇总")+'。</p>']
        from plot_interventions import main as draw
        draw()
        chunks+=[f'<figure><img src="{BASE}scale-duration.svg" style="max-width:100%;height:auto" alt="左图展示不同尺度数量的正式 VUS-PR，右图比较三种固定尺度组合对各持续时长事件中段的覆盖率。"><figcaption>左图的菱形与圆点使用相同的冻结权重与分数公式；右图按事件时长显示差异的方向。'+link("plot_interventions.py","作图代码")+'。</figcaption></figure>']
    if (GEOMETRY/"dev_summary.json").is_file():
        dm=index(GEOMETRY/"dev_per_file.csv")
        phase_contrasts(dm).to_csv(GEOMETRY/"dev_contrasts.csv")
    if (GEOMETRY/"eva_summary.json").is_file():
        full=index(GEOMETRY/"eva_per_file.csv").loc[eva.index]
        from duplicate_controls import audit as audit_duplicates
        duplicate=audit_duplicates()
        formal=phase_contrasts(full)
        formal.to_csv(GEOMETRY/"eva_contrasts.csv")
        descriptions={"A":"原始时序，2048/512","B":"因果末端两点平均，步长 1","C":"各块取末观测","D":"每两点块均值","E":"原始时序，4096/1024","F_record":"每个压缩视图单独估计全段统计","F_local":"每个压缩窗单独估计统计","C_first":"各块取首观测",
                      "G_pre":"时间对齐后等权融合分类前向量","G_score":"同一表征分别分类后等权融合","G_window_score":"先对每个窗分类，再在时间轴和两个尺度均匀融合",
                      "G_window_softplus":"将同样两个对齐的窗口 logit 分别先过 Softplus 再等权融合"}
        accepted=[k for k in descriptions if full[k].mean()>.4]
        if accepted:
            additions.extend(dict(method="实验三 "+k+" · "+descriptions[k],evidence="metrics/controlled/eva_per_file.csv",
                                  field=k,code=["controlled_inference.py","views.py","grade.py"]) for k in accepted)
            chunks+=['<h3>控制平滑、抽样和归一化后，哪些方法仍然有效？</h3>',table(["设置","操作","开发 VUS-PR ↑","正式 VUS-PR ↑","相对 A ↑（百分点）"],
                         [[k,descriptions[k],pct(dm[k].mean()),pct(full[k].mean()),difference((full[k]-full.A).mean())] for k in accepted])]
        pairs=[("B","A","在完整网格引入二点平滑"),("C","A","原值抽点，扩大物理跨度"),("D","C","同一抽点时钟上引入块均值"),
               ("E","A","原网格直接扩大窗口"),("D","E","标称时间跨度相同，改用块均值输入"),
               ("C_first","C","首采样点替换末采样点"),("F_record","D","用压缩视图各自估计整段统计"),
               ("F_local","F_record","用当前压缩窗口单独估计统计"),("G_pre","G_score","将融合移到最后一层 LayerNorm 之前"),
               ("G_score","G_window_score","先对齐表征，再用 FP32 冻结头打分"),
               ("G_window_softplus","G_window_score","相同两条输入上只增加逐尺度 Softplus")]
        allpairs=[]
        for new,old,label in pairs:
            item=cluster_summary(full[new],full[old],a)
            allpairs.append(dict(new=new,old=old,contrast=label,dev_delta=(dm[new]-dm[old]).mean(),**item))
        pd.DataFrame(allpairs).to_csv(GEOMETRY/"paired_effects.csv",index=False)
        highlight=[r for r in allpairs if r["new"] in accepted]
        if highlight:
            chunks+=['<p>对每个达到收录线的配置，只替换下表指定的一处操作。“升／平／降”为逐文件计数；来源区间对每个去重来源的增量做配对重采样。</p>',
                     table(["改变的操作","新设置／对照","开发差 ↑（百分点）","正式差 ↑（百分点）","逐文件升／平／降","来源等权差的 95% 区间（百分点）"],
                           [[r["contrast"],r["new"]+" / "+r["old"],difference(r["dev_delta"]),difference(r["increment"]),f'{r["wins"]} / {r["ties"]} / {r["losses"]}',
                             f'[{difference(r["low"])}, {difference(r["high"])}]'] for r in highlight])]
        xdelta=float((full.D-full.C-full.B+full.A).mean())
        chunks+=[f'<p>在二倍尺度的四格对照中，块均值相对直接抽点带来 {difference((full.D-full.C).mean())} 个百分点；只在原始时钟平滑相对原始输入带来 {difference((full.B-full.A).mean())}。两者相减，平滑与抽点在 VUS-PR 上的经验交互量是 {difference(xdelta)} 个百分点。这项配对描述专用于解释尺度带来的变化。'+link("metrics/controlled/paired_effects.csv","全部成对效应、来源区间及胜负数")+'。</p>']
        receipts=[HERE/"scores/eva"/(Path(file).stem+".npz") for file in full.index]
        if all(p.is_file() for p in receipts):
            residual=[]
            for p in receipts:
                with np.load(p,allow_pickle=False) as packet:residual.append(json.loads(str(packet["telemetry"]))["affine_error_max"])
            chunks+=[f'<p>最终线性层对两个已经归一化的向量取均值，理论上等价于对这两个向量的分数取均值。用全部正式文件的实际表征核对，FP32 最大绝对差为 {max(residual):.3g}。把均值移至 LayerNorm 前才能改变表示几何。G_pre 相对严格匹配的 G_score 在开发集上相差 {difference((dm.G_pre-dm.G_score).mean())}，在正式集上相差 {difference((full.G_pre-full.G_score).mean())} 个百分点。</p>']
        chunks+=[f'<p>正式清单有 {duplicate["groups"]} 组文件包含相同的观测矩阵。每个文件单独运行模型后，在 {duplicate["pairs"]} 对记录的 {duplicate["checks"]} 次逐点轨迹比较中，{duplicate["identical"]} 次逐点相等，全组最大绝对差为 {duplicate["max_abs_error"]:.3g}。'+link("duplicate_controls.py","观测重复检查实现")+' · '+link("metrics/controlled/duplicate_inputs.csv","并行复算明细")+'。</p>']
        chunks+=['<p>A 到 E 共享当前完整原始记录各通道的中位数和 IQR，在同一个输入单位下比较。A 是原始时钟。B 是逐点二点滑动均值，尾部的不完整块按实际长度处理。C 取每块末个实际观测。D 用同一组位置读取 B 的块均值，两种块输出都从真实末点插值到原始时钟。E 在原始时钟上加倍窗长和步长，与 C、D 的标称时间覆盖匹配。F 只改变独立估计归一化统计的位置。在 G 的两个视图中先平均重叠窗口的 512 维逐点表征，再插值对齐。两条分支共用冻结的 LayerNorm 和线性分类器，同一套 FP32 读出分别在跨尺度特征融合后、或在各尺度特征各自打分后求平均。'+link("controlled_inference.py","原模型前向、共享分类器和特征对齐")+' · '+link("views.py","输入变换和时间对齐")+' · '+link("metrics/controlled/eva_per_file.csv","全部逐文件对照")+' · '+link("metrics/controlled/eva_contrasts.csv","配对因素分解")+'。</p>']
    if (HERE/"audit.json").exists():
        audit=json.loads((HERE/"audit.json").read_bytes())
        err=max(p["abs_error"] for r in audit["crosschecks"] for p in r["records"].values())
        chunks+=[f'<p>对 {audit["stock_integrator_held_sources"]} 个不同来源的文件用原版 TSB-AD VUS 函数复算三尺度和六尺度，最大绝对差 {err:.2g}（0–1 口径）。另覆盖 {audit["input_shape_and_alignment_cases"]} 组长度／步长组合，核对末块、端点和逐点向量插值。'+link("audit.py","独立复算代码")+' · '+link("audit.json","数值核验记录")+'。</p>']
    if (HERE/"raw-inference-parity.json").is_file():
        parity=json.loads((HERE/"raw-inference-parity.json").read_bytes())
        counts=[r["points"] for r in parity["cases"]]
        error=max(v["pointwise_max"] for row in parity["cases"] for v in row["outputs"].values())
        chunks+=[f'<p>另在 A100 上直接载入公开 16k 权重，对 {counts[0]:,} 点的 MSL 与 {counts[1]:,} 点的 TAO 原始记录重新执行三尺度推理。两个序列都包含非整除的末块，TAO 还经过重叠窗拼接。等权和对数尺度插值两种分数与归档逐点比较，最大绝对差为 {error:.2g}。'+link("real_gpu_parity.py","独立原始数据前向")+' · '+link("raw-inference-parity.json","逐尺度误差及分数 SHA")+' · '+link("runtime.json","模型源码与运行环境")+'。</p>']
    chunks+=['<p>对独立观测矩阵复现三尺度时，将离线推理包解压到同一个目录，使用固定的 step 16,000 权重和以下命令。改变 <code>--scales</code> 为上述相邻尺度组合可复算同一系列。</p><pre>python infer_selected.py --bundle /path/to/unpacked-srsa --weights srsa-256-step16000.pt --observations observations.npy --scales 1-8-32 --output score.npy</pre>',
             '<p>'+link("infer_selected.py","直接从观测到逐点评分")+' · '+link("predict_controls.py","直接从观测输出 A–G 对照分数")+' · '+link("README.zh-CN.md","从冻结权重或缓存复算的完整命令")+' · <a href="../2026-12-11-srsa-vuspr/SRSA-16k-离线推理.zip">固定主干和软件依赖</a>。</p></section>']
    catalog=HERE/"catalog_additions.json"
    temp=catalog.with_suffix(".tmp")
    temp.write_text(json.dumps(additions,ensure_ascii=False,indent=2),"utf8")
    temp.replace(catalog)
    dest=HERE/"report_section.html"
    data="".join(chunks).replace("；","。").encode()
    tmp=dest.with_suffix(".next")
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(hashlib.sha256(data).hexdigest(),dest)
if __name__=="__main__":main()
