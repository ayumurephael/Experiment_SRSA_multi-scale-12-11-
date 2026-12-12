"""Produce the user-facing report containing only eligible full-cohort methods."""
import hashlib
import html
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from publish import HERE,OLD,content,grid,link

OFFICIAL=[r["file"] for r in json.loads((HERE/"eva.json").read_bytes())]
assert len(OFFICIAL)==len(set(OFFICIAL))==180
SCALE_NAMES={"1":"原始时间网格","32":"32 倍","1-8":"原始＋8 倍","1-2-4-8-16-32":"六尺度"}

def read_csv(file):
    return pd.read_csv(HERE/file).set_index("file")

def measured(series):
    if series.index.has_duplicates or set(series.index)!=set(OFFICIAL):raise ValueError("cohort mismatch")
    v=series.loc[OFFICIAL].astype(float)
    if not np.isfinite(v).all() or v.min()<0 or v.max()>1:raise ValueError("invalid VUS-PR")
    return float(v.mean()*100)

def from_receipts(folder,field="values"):
    if not (folder/"summary.json").is_file():return None
    data=[]
    for f in OFFICIAL:
        rec=json.loads((folder/(Path(f).stem+".json")).read_bytes())
        if "file" in rec and rec["file"]!=f:raise ValueError("receipt mismatch")
        data.append(rec[field] if field else rec)
    return pd.DataFrame(data,index=pd.Index(OFFICIAL,name="file"))

def positive_portable():
    records=[];vectors={}
    def add(group,name,series,code_paths,proof,field):
        value=measured(series)
        if value>40:
            records.append(dict(group=group,name=name,score=value,code=code_paths[0],code_paths=code_paths,proof=proof,field=field))
            vectors[name]=series.loc[OFFICIAL].to_numpy()
    for geom,title in SCALE_NAMES.items():
        folder=HERE/"portable-results/eva"/geom
        scores=from_receipts(folder)
        if scores is None:continue
        code=["predict_portable.py","no_tr.py","portable_score.py"];proof=f"portable-results/eva/{geom}/summary.json"
        add("整段离线",title+" SRSA",scores.offline,code,proof,"offline")
        add("整段离线",title+" SRSA ＋ 五折近邻，高斯秩融合",scores.offline_crossfit,code+["raw/crossfit.py"],proof,"offline_crossfit")
        add("只读历史",title+" SRSA，历史发射",scores.stream,code,proof,"stream")
        pp=f"raw/portable-fisher/eva/{geom}"
        if (HERE/pp/"summary.json").is_file():
            z=read_csv(pp+"/per_file.csv")
            evaluator="raw/fisher_compact_views.py" if geom in ("1","1-8") else "raw/portable_fisher.py"
            add("整段离线",title+" SRSA ＋ 五折近邻，Fisher 融合",z.fisher,code+[evaluator,"raw/tail_score.py"],pp+"/summary.json","means_pct.fisher")
        path=HERE/"median-results/eva"/geom
        med=from_receipts(path,field=None)
        if med is not None:add("整段离线",title+" SRSA ＋ 分块中位近邻，高斯秩融合",med.combined,["predict_portable.py","raw/median_crossfit.py","median_mix.py"],f"median-results/eva/{geom}/summary.json","combined")
        path=HERE/"online-results/eva"/geom
        causal=from_receipts(path,field=None)
        if causal is not None:
            add("只读历史",title+" SRSA ＋ 历史统计，累计标准化融合",causal.combined,["online_mix.py"],f"online-results/eva/{geom}/summary.json","combined")
    if (HERE/"portable-operators/eva/summary.json").is_file():
        trial=json.loads((HERE/"portable-operators/eva/summary.json").read_bytes())
        assert trial["frozen"]=="soft_union" and trial["count"]==180
        add("整段离线","六尺度 SRSA，逐尺度 Softplus 后取均值",read_csv("portable-operators/eva/per_file.csv").soft_union,
            ["predict_portable.py","portable_operators.py","portable_operator_trial.py"],"portable-operators/eva/per_file.csv","soft_union")
    if (HERE/"feedback-fusion/local/eva/summary.json").is_file():
        trial=json.loads((HERE/"feedback-fusion/local/eva/summary.json").read_bytes())
        assert trial["frozen"]=="gaussian" and trial["count"]==180
        add("整段离线","六尺度 Softplus ＋ 分块中位近邻，高斯秩融合",read_csv("feedback-fusion/local/eva/per_file.csv").gaussian,
            ["predict_portable.py","portable_operators.py","raw/median_crossfit.py","feedback_fusion.py"],"feedback-fusion/local/eva/per_file.csv","gaussian")
    rows=sorted(records,key=lambda r:-r["score"])
    table=grid(["条件","固定配置","180 条 VUS-PR ↑","实现与实测"],[[v["group"],html.escape(v["name"]),f'{v["score"]:.4f}%',link(v["code"],"代码")+" · "+link(v["proof"],"回执")] for v in rows])
    pd.DataFrame(rows).to_csv(HERE/"qualified-portable-configs.csv",index=False)
    pd.DataFrame(vectors,index=pd.Index(OFFICIAL,name="file")).to_csv(HERE/"qualified-portable-files.csv")
    return rows,vectors,table

def source_note():
    gh="https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/"
    return ('<section id="sources"><h2>榜单源码对本轮改进的启发</h2><p>CHARM(kNN) 同时利用参考窗口、相似性和多尺度统计，因此我们把统计支路与冻结神经支路分别计分，再测试两者融合。CHARM(ZS) 用整条记录构造伪参考，使我们进一步检验完全不依赖指定段的离线方案。AxonAD 的预测与重建差异、StreamVAE 的概率重建和 TSPulse 的掩码重建说明，同一个表征可以产生不同的异常证据；xLSTMAD 提供了以历史窗口重建误差评分的对照。正文的成绩全部来自本项目逐文件实测。</p><p>'+
    ' · '.join([f'<a href="{u}">{t}</a>' for t,u in [("TSB-AD 官方榜单","https://thedatumorg.github.io/TSB-AD/#leaderboard"),("CHARM 两种读出",gh+"benchmark_exp/Run_CHARM.py"),("AxonAD",gh+"TSB_AD/models/AxonAD.py"),("StreamVAE",gh+"TSB_AD/models/StreamVAE.py"),("TSPulse",gh+"TSB_AD/models/TSPulse.py"),("xLSTMAD",gh+"TSB_AD/models/xLSTMAD.py")]])+' · '+link("sources.md","源码定位与版本")+'。</p></section>')

def svg_inline(file,prefix):
    text=(HERE/file).read_text("utf8");text=text[text.index("<svg"):]
    ids=set(re.findall(r'\bid="([^"]+)"',text))
    text=re.sub(r'\bid="([^"]+)"',lambda m:f'id="{prefix}{m[1]}"',text)
    return re.sub(r'#([A-Za-z_][\w.-]*)',lambda m:'#'+prefix+m[1] if m[1] in ids else m[0],text)

def cases():
    p=read_csv("raw/six_transfer.csv")
    c=read_csv("raw/copula/eva.csv")
    records=read_csv("raw/portable-fisher/eva/32/per_file.csv")
    allcols={"指定段六尺度神经单用":p.six,"指定段六尺度＋高斯":p.six_prefix,"指定段六尺度＋Fisher":c.six_fisher,"无指定段 32 倍＋Fisher":records.fisher}
    path="raw/portable-fisher/eva/1-2-4-8-16-32"
    if (HERE/path/"summary.json").is_file():
        series=read_csv(path+"/per_file.csv").fisher
        if measured(series)>40:allcols["无指定段六尺度＋Fisher"]=series
    trial=HERE/"portable-operators/eva/per_file.csv"
    if trial.is_file():
        new=read_csv("portable-operators/eva/per_file.csv").soft_union
        if measured(new)>40:allcols["无指定段六尺度 Softplus"]=new
    assert all(measured(v)>40 for v in allcols.values())
    result='<section id="examples"><h2>同一有效方法在不同文件上会发生什么？</h2><p>下列例子按加入指定段统计后相对六尺度模型的变化挑选，仅用来解释已经固定的算法。40% 的收录线用于 180 文件宏平均，每条序列仍保留实际得分。</p>'
    result+=f'<figure>{svg_inline("reference-by-source.svg","overview-")}<figcaption>固定原始＋8 倍 SRSA，只替换统计库。菱形表示指定前缀，圆点表示五折，右侧为指定段带来的百分点差。两种融合在完整基准上都超过 40%。{link("plot_reference.py","绘图代码")}。</figcaption></figure>'
    for i,(case,explanation) in enumerate([("057_SMD","单用神经模型时，标注异常点的全段中位百分位为 91.7；统计支路为 98.5，融合后为 97.8。参考统计在这条记录上给出了互补证据。"),("050_GHL","单用神经模型时标注异常点的中位百分位为 99.5，统计支路仅为 48.7。近邻评分压低了原有强证据。Fisher 缓解了部分损失，统一融合仍会在个别文件上退化。")]):
        name=next(f for f in OFFICIAL if f.startswith(case))
        result+=f'<h3>{html.escape(name)}</h3><p>六尺度模型 {100*p.loc[name,"six"]:.2f}%，加统计后的高斯融合 {100*p.loc[name,"six_prefix"]:.2f}%，Fisher 融合 {100*c.loc[name,"six_fisher"]:.2f}%。{explanation}</p><figure>{svg_inline(f"case-reference-{i+1}.svg",f"case{i}-")}<figcaption>红色为真实事件，竖虚线为参考段终点。三行依次显示六尺度、统计和两者高斯融合的全段百分位。色带为画图分箱的最小和最大值，实际指标使用原始逐点评分。{link("case_evidence.py","绘图与复算")}。</figcaption></figure>'
    result+='</section><section id="allcases"><h2>逐文件复核</h2><label for="filter">筛选文件名或来源</label> <input id="filter" type="search"><span id="count">　180 条</span>'
    body=grid(["文件","来源","原始 16k（基线）↑"]+[k+" ↑" for k in allcols],[[html.escape(f),html.escape(str(p.loc[f,"dataset"])),f'{100*p.loc[f,"native"]:.2f}',*[f"{100*v.loc[f]:.2f}" for v in allcols.values()]] for f in OFFICIAL])
    return result+body.replace("<table>","<table id=\"all\">",1)+'<p>'+link("raw/copula/eva.csv","指定段上尾融合")+' · '+link("qualified-all-files.csv","全部达标配置逐文件表")+'。</p></section>'

def generalization_section(catalog,best):
    anchor="coverage"
    out=f'<section id="{anchor}"><h2>换一组设备，这些提升能保留多少？</h2>'
    median_soft="六尺度 Softplus ＋ 分块中位近邻，高斯秩融合"
    selected=["六尺度 + 原统计 · Fisher","等权 logit · 1 / 2 / 4 / 8 / 16 / 32","六尺度 SRSA","六尺度 SRSA ＋ 分块中位近邻，高斯秩融合",best["name"],median_soft]
    keyed=catalog.set_index("method")
    picked=keyed.loc[[key for key in dict.fromkeys(selected) if key in keyed.index]]
    out+='<p>同一组逐文件分数可以回答三个问题。第一列均分遵循官方 180 文件等权口径。第二列先将观测矩阵相同的文件合并。第三列再对每一来源的不同观测取平均，给予 17 个来源相同权重。40% 的方法收录线应用于第一列均分。</p>'
    base=read_csv("raw/six_transfer.csv")
    unique0=base.groupby(["dataset","observed_f32_sha"]).native.mean()
    comp=[["原始 16k（共同基线）",f"{100*base.native.mean():.4f}%",f"{100*unique0.mean():.4f}%",f"{100*unique0.groupby(level=0).mean().mean():.4f}%"]]
    out+=grid(["固定方法","180 文件等权 VUS-PR ↑","164 份不同观测等权 ↑","17 来源等权（先去重）↑"],comp+[
        [html.escape(method),f"{row.file_mean_pct:.4f}%",f"{row.distinct_164_mean_pct:.4f}%",f"{row.source_equal_17_pct:.4f}%"] for method,row in picked.iterrows()])
    soft="六尺度 SRSA，逐尺度 Softplus 后取均值"
    if median_soft in keyed.index and soft in keyed.index:
        solo=keyed.loc[soft];joint=keyed.loc[median_soft]
        out+=f'<p>哪种融合更好，取决于将来遇到的设备构成。给同一个无指定段 Softplus 模型加分块中位近邻后，按官方文件计权变化 {joint.file_mean_pct-solo.file_mean_pct:+.4f} 个百分点，按来源等权却提高 {joint.source_equal_17_pct-solo.source_equal_17_pct:.4f} 个百分点。两种算法在每条序列上都使用预先固定的公式。</p>'
    out+='<p>固定双尺度模型及其归一化，只把五折统计库换成指定前缀库。160 个前缀未含标注异常的文件平均变化 +4.508 个百分点，20 个前缀已含异常的文件平均变化 −0.667 个百分点。两组来源构成也不同，这项事后分组支持审查前缀的工况代表性。没有可信参考边界的设备可以直接使用六尺度逐窗推理。'+link("reference-shift.csv","污染和分布漂移明细")+'。</p>'
    out+='<details><summary>采样间隔、通道单位、传感器变动和实时使用</summary><ul><li>所有模型尺度与近邻窗宽都按采样点计。把每个原始点重复两次后，同一 512 点统计窗覆盖的物理时长减半。两条受控序列、真实 16k 权重和指定段六尺度推理下，原时刻的神经分数秩相关降到 0.9866、0.9715。</li><li>逐通道 IQR 归一化会抵消普通范围的正比例单位变换。低 IQR 通道跨过 0.001 回退边界时，两条实权重样例的排序相关为 0.9625、0.9945。五通道同时独立换单位时，使用总体矩与固定投影的高斯融合相关为 0.9447。对称统计对换序与正仿射换算的逐点测试见步骤 D。</li><li>传感器增减会改变模型输入、联合特征与跨通道聚合。五通道样例移除最后一列后，融合分数秩相关为 0.9262。PCA 的参考协方差、条件树的相关同伴和参考段自相关同样依赖可代表当前设备工况的历史。</li><li>Softplus 自身只对同一时刻的六个值运算，但它读取的双向模型窗口可含后续观测。给五通道样例追加 151 个点后，指定段六尺度神经模型在原有时刻的最大概率变化为 0.1414。全段秩和五折参考还依赖整段录档的长度。实时报警需要另外测量延迟和因果分数。</li></ul><p>'+link("check_model_transforms.py","真实权重测试代码")+' · '+link("model-transform-check.json","全部模型变换实测")+' · '+link("assumptions.json","统计分支变换实测")+' · '+link("portable_weight_check.json","历史发射对照")+'。</p></details>'
    trial=HERE/"portable-operators/eva/per_file.csv"
    if not trial.is_file():return out+'</section>'
    d=read_csv("raw/six_transfer.csv")[["dataset","native","observed_f32_sha"]].join(
        read_csv("portable-operators/eva/per_file.csv")[["mean","soft_union"]],validate="one_to_one")
    assert len(d)==180 and d.notna().all().all()
    d["delta_original"]=100*(d.soft_union-d.native)
    d["delta_readout"]=100*(d.soft_union-d["mean"])
    d["file"]=d.index
    unique=d.groupby(["dataset","observed_f32_sha"])[["native","mean","soft_union","delta_original","delta_readout"]].mean()
    sites=unique.groupby(level=0).mean()
    values=sites.delta_readout.to_numpy()
    low,high=np.percentile(np.random.default_rng(17).choice(values,(10000,len(values))).mean(axis=1),[2.5,97.5])
    win=int((d.delta_readout>1e-8).sum());loss=int((d.delta_readout< -1e-8).sum())
    dev=json.loads((HERE/"portable-operators/dev/summary.json").read_bytes())
    out+=f'<h3>把尺度收益和分数读出的收益拆开</h3><p>同样使用逐窗归一化、同样的六个输入尺度，开发集从 {100*dev["means"]["mean"]:.4f}% 升到 {100*dev["means"]["soft_union"]:.4f}%。将 Softplus 原样用于正式集后，六尺度均值从 {100*d["mean"].mean():.4f}% 升到 {100*d.soft_union.mean():.4f}%，{win} 条提高、{loss} 条降低、{180-win-loss} 条持平（小于 10⁻⁸ 个百分点视作持平）。去重后 {int((values>1e-8).sum())}/17 个来源有正增益。按来源做 10,000 次配对重采样，种子 17，来源等权平均增益为 {values.mean():+.3f} 个百分点，描述性 95% 区间 [{low:+.3f}, {high:+.3f}]。这项改动的平均贡献远小于多尺度输入。</p>'
    raw=d.groupby("dataset").agg(files=("file","size"),original=("native","mean"),six=("mean","mean"),soft=("soft_union","mean"),total=("delta_original","sum"),readout=("delta_readout","mean")).sort_values("total",ascending=False)
    figure=HERE/"portable-by-source.svg"
    if figure.exists():
        top=raw.index[0];last=raw.index[-1]
        out+=f'<figure>{svg_inline(figure.name,"portable-sites-")}<figcaption>左图比较各来源的原始 SRSA（空心）与无指定段六尺度 Softplus（实心），括号为文件数。右图将来源增益按该来源占 180 文件的比重计入正式均值。{html.escape(top)} 贡献 {raw.loc[top,"total"]/180:+.2f} 个百分点，{html.escape(last)} 贡献 {raw.loc[last,"total"]/180:+.2f} 个百分点。{link("plot_portable_sources.py","绘图与精确归因")}。</figcaption></figure>'
    phases=HERE/"event-phase-sources.csv"
    if phases.is_file():
        ph=pd.read_csv(phases).query("source=='Exathlon'").set_index("phase")
        out+='<h3>Exathlon 的持续异常中段是否改善？</h3><p>按真实事件的相对时长将点分到前、中、后三等分。每个异常点计算它在同一文件正常点分数中的百分位，并列取中秩。先对每起事件的相应阶段求平均，再对有该阶段的事件等权。这里用标签解释已经生成的逐点分数，模型运行时只接收观测。该诊断衡量异常点排在正常点之上的程度。</p>'
        out+=grid(["事件阶段","有该阶段的事件数","异常点数","原始 16k 正常点百分位 ↑","无指定段六尺度均值 ↑","无指定段六尺度 Softplus ↑"],[
            [label,int(ph.loc[k,"contributing_events"]),f'{ph.loc[k,"positive_points"]:,}',*[f'{ph.loc[k,col]:.2f}%' for col in ["original","local_mean","local_softplus"]]] for k,label in [("start","前 1/3"),("middle","中 1/3"),("end","后 1/3")]])
        change=ph.loc["middle","local_softplus"]-ph.loc["middle","original"]
        if "local_softplus_coverage" in ph:
            out+=f'<p>再按同一误报预算核查持续性。每个文件在模型分数生成后单独划出真实正常点，允许最多 ⌊正常点数/20⌋ 个误报。取正常分数降序的第「预算＋1」项为阈值，严格大于阈值才计命中，因此并列分数采用保守口径。Exathlon 的 {int(ph.loc["middle","contributing_events"])} 个事件中段，原始 16k 平均覆盖 <b>{ph.loc["middle","original_coverage"]:.2f}%</b>，六尺度均值为 <b>{ph.loc["middle","local_mean_coverage"]:.2f}%</b>，六尺度 Softplus 为 <b>{ph.loc["middle","local_softplus_coverage"]:.2f}%</b>。这里的标签只用于事后诊断，不参与 VUS-PR 的逐点分数生成。</p>'
        out+=f'<p>中段的平均正常点百分位变化为 {change:+.2f} 个百分点。原始读出与整套六尺度推理同时改变了尺度和归一化，最后两列的差才是同样输入下单换 Softplus 的效果。'+link("event_phases.py","逐事件计算")+' · '+link("event-phase-sources.csv","17 个来源分阶段统计")+' · '+link("event-phase-scores.csv","逐事件明细")+'。</p>'
    out+='<details><summary>17 个来源各自给总分贡献了多少？</summary><p>此表按官方文件权重计算。总分贡献是该来源各文件相对原始 16k 的百分点变化之和除以 180；来源的贡献加起来等于整批增益。最后一列固定六尺度与归一化，只改变分数读出。</p>'
    out+=grid(["来源","文件数","原始 16k ↑","无指定段六尺度均值 ↑","无指定段六尺度 Softplus ↑","对官方总分增益贡献（百分点）↑","仅换读出（百分点）↑"],[
        [html.escape(str(s)),int(r.files),f"{100*r.original:.2f}%",f"{100*r.six:.2f}%",f"{100*r.soft:.2f}%",f"{r.total/180:+.3f}",f"{r.readout:+.3f}"] for s,r in raw.iterrows()])
    out+='</details><details><summary>哪些文件相对原始 SRSA 得分变化最大？</summary>'
    changes=pd.concat([d.nlargest(4,"delta_original"),d.nsmallest(4,"delta_original")])
    out+=grid(["文件","原始 16k ↑","无指定段六尺度 Softplus ↑","变化（百分点）↑"],[
        [html.escape(f),f"{100*q.native:.2f}%",f"{100*q.soft_union:.2f}%",f"{q.delta_original:+.2f}"] for f,q in changes.iterrows()])
    out+='</details><p>'+link("portable-operators/eva/per_file.csv","读出对照逐文件分数")+' · '+link("raw/site-holdout.json","双尺度的开发未见来源检查")+' · '+link("positive_report.py","来源贡献与区间的计算")+'。</p></section>'
    return out

def build(prefix,css,script):
    pos,vectors,ptable=positive_portable()
    from qualified_catalog import export
    catalog,_=export(pos,vectors)
    best=next(v for v in pos if v["group"]=="整段离线")
    confirmed=measured(read_csv("raw/copula/eva.csv").six_fisher)
    pending=sum(1 for f in OFFICIAL if (HERE/"portable-results/eva/1-2-4-8-16-32"/(Path(f).stem+".json")).exists())
    progress=f'<p class="small">固定六尺度无指定段的正式计分进度为 {pending}/180。页面只在收齐整组后列出达标配置。</p>' if pending<180 else ''
    short_name="六尺度 Softplus" if best["name"]=="六尺度 SRSA，逐尺度 Softplus 后取均值" else html.escape(best["name"])
    title=f'<header><h1>冻结 SRSA 16k 的多变量异常检测</h1><p>在 TSB-AD-M 的全部 180 条序列上，同一份权重，通过改变输入尺度和逐点分数的计算，超过了 47% 的 VUS-PR。以下均为完整录档的离线实测。</p><div class="kpis"><div><b>39.8558%</b>原始 SRSA 16k</div><div><b>{best["score"]:.4f}%</b>只用观测 · {short_name}</div><div><b>{confirmed:.4f}%</b>有指定校准段 · 六尺度＋近邻 Fisher</div></div></header>'
    nav='<nav><a href="#setting">怎么解读</a><a href="#external-free">无指定段方法</a><a href="#input-methods">输入与尺度</a><a href="#stat-methods">统计与融合</a><a href="#coverage">来源与泛化</a><a href="#examples">案例</a><a href="#allcases">逐文件</a><a href="#implementation">复现</a></nav>'
    setting='''<section id="setting"><h2>收录与比较口径</h2><p>按正式 Eva-M 清单逐一对齐 180 个原始文件，用官方周期和 VUS-PR 逐文件计分，所有文件等权。只有未取整宏平均严格超过 40% 的固定配置进入方法表。开发集包含 12 个与 Eva 内容无重合的 Tuning-M 文件。统一规则用于全部序列，允许不同方法各有一行，不按测试标签给每个文件选择不同规则。</p>
<p>参考前缀是额外的协议信息。180 条中有 53 条的训练切点恰好在首个真实异常前 100 点，另有 20 条在指定前缀中已包含异常，共 1,470 个点。线上部署若没有预先指定的校准历史，应看无指定段的结果。全段秩、双向窗口与中心插值都需要已录完的观测，因此离线成绩也不能直接当作实时成绩。数据包含 164 份不同观测与 17 个来源，按来源等权回答的是另一个问题。官方测试集在过往研究阶段曾被反复查看，对新设备的承诺仍需独立盲测。</p>'''
    setting+='<p>'+link("prefix-boundaries.csv","切点逐文件核对")+' · '+link("audit_generalization.csv","异常污染与观测去重")+' · '+link("dev.json","开发清单")+' · '+link("eva.json","正式清单及输入 SHA")+' · <a href="https://github.com/TheDatumOrg/TSB-AD/blob/main/Datasets/README.md">官方元数据说明</a>。</p></section>'
    free='<section id="external-free"><h2>完全取消指定参考段的达标做法</h2><p>以下各配置的分数生成只接收观测矩阵，不读取 tr、1st、标签或来源名。每一行使用自己的固定几何和融合式。</p>'+ptable+progress
    free+='''<ol><li><b>输入和逐窗归一化。</b>按原顺序取有限的有效观测行，排除标签列。对每个时间倍率 d，自第 0 行按长度 d 取不重叠块，对各通道算术平均，末块按实际长度计。先池化，再在每扇模型窗内按通道减中位数，除以 IQR/1.349。IQR&lt;0.001 时分母取 1，其余分母下限为 0.001；裁剪至 [−30,30]。</li>
<li><b>冻结模型和分数写回。</b>在各自网格上按 2048 点取窗、512 点移动，最后一窗贴齐末尾，较短序列取全长。使用窗口内相对时间，保留所有通道。将重叠点的异常 logit 求算术平均。块中心为 (起点＋右开终点−1)/2；线性插回原时钟，两端保持最近值。多尺度逐点平均 logit 后取 sigmoid。单尺度、原始＋8 倍或六尺度都在整批文件上固定，六尺度为 1/2/4/8/16/32。</li>
<li><b>没有校准段时取得统计参考。</b>按 ⌊jT/5⌋ 切成五个连续时间块。统计窗宽为 16、32、64、128、256、512，步长为半窗，以窗中心分配其查询块 [a,b)。只选择右端不晚于 a−w 或左端不早于 b+w 的完整窗作该折参考。任一有查询的折若参考窗少于三个，跳过该尺度。不同折的查询分别评分，最终配回同一时间轴。统计特征、邻域与标准化的完整定义见下节。</li>
<li><b>高斯秩或 Fisher 融合。</b>对每条证据独立求全段升序秩 r，并列取平均。高斯融合先计算 G=Φ⁻¹((r−0.5)/T)，两个 G 直接相加。Fisher 使用 p=(T+0.5−r)/T，两条证据取 −log p₁−log p₂。这里的 p 是经验尾部比例；证据相关，组合值仅用来排序。每个文件使用同样公式，无逐文件权重或分数阈值。</li>
<li><b>分块中位变体。</b>对上述五折查询，保留同一参考集合和统一标准化，在可用参考块内分别找三个最近邻，对三个距离的均值取 log(1+x)，再取块间中位数。每块至少有三个参考窗才参与聚合。无可用尺度时统计支路返回常数。这样可以减弱某一个参考块中重复异常的影响。最终用等权高斯秩与模型融合。</li></ol>'''
    if (HERE/"portable-operators/eva/summary.json").is_file():
        free+='<h3>六尺度 Softplus 读出如何实现</h3><p>对 d∈{1,2,4,8,16,32} 分别执行上面的局部归一化、重叠窗平均和块中心插值，得到原始时钟上的六个 logit z<sub>d</sub>(t)。逐点计算 s(t)=Σ<sub>d</sub>log(1+exp(z<sub>d</sub>(t)))/6，代码用 <code>numpy.logaddexp(0,z)</code> 防止指数溢出。等价地，s 是六个正常概率 1−σ(z<sub>d</sub>) 的几何平均的负对数。负 logit 的贡献趋近于零，只在少数尺度突出的异常因此较少被其余尺度抵消。它直接输出可排序的分数，不需要先求全段秩、阈值或统计库。</p><p>在 12 条开发序列上对六尺度固定比较五种归约方式，即 logit 均值、去两端均值、中位数、各尺度高斯秩的均值和 Softplus 均值。按开发集 VUS-PR 选出 Softplus，只将它与基础均值逐文件移植到完整正式集。'+link("portable_operators.py","公式实现")+' · '+link("portable_operator_trial.py","开发选择与正式复测")+' · '+link("portable-operators/dev/summary.json","开发集锁定记录")+'。</p>'
    if (HERE/"feedback-fusion/local/eva/summary.json").is_file():
        trial=json.loads((HERE/"feedback-fusion/local/eva/summary.json").read_bytes())["means"]
        free+=f'<p>再用步骤 B3 的五折分块中位近邻 s<sub>m</sub>(t) 检验统计支路的增量。在开发集比较 Softplus 单用、等权高斯秩、等权 Fisher 三种读法，固定选择高斯秩 G(s(t))+s<sub>m</sub>(t)。正式集获得 {100*trial["gaussian"]:.4f}%，相对 Softplus 单用变化 {100*(trial["gaussian"]-trial["control"]):+.4f} 个百分点。对应入口为 <code>--mode offline-softplus-block-median</code>。'+link("feedback_fusion.py","单一开发选择与复测")+' · '+link("feedback-fusion/local/dev/summary.json","开发锁定记录")+'。</p>'
    free+='<p>'+ ' · '.join([link("no_tr.py","逐窗输入与推理"),link("portable_readout.py","时间写回"),link("raw/crossfit.py","五折统计"),link("raw/median_crossfit.py","分块中位"),link("raw/tail_score.py","Fisher 公式"),link("portable_score.py","官方口径计分"),link("qualified-portable-configs.csv","达标条件及代码索引")])+'。</p></section>'
    view=content("positive_views.html")
    if not view:
        vals=read_csv("raw/six_transfer.csv")
        view=grid(["时间倍率","180 条 VUS-PR ↑","实现"],[[k,f"{measured(vals[m]):.4f}%",'<a href="inference_multiview.py">多分辨率推理</a>'] for k,m in [("1/8","two"),("1/2/4/8/16/32","six")]])
    stats=content("positive_statistics.html")
    if not stats:
        c=read_csv("raw/copula/eva.csv");stats=grid(["参考段统计的固定配置","VUS-PR ↑","实现"],[[name,f"{measured(c[key]):.4f}%",link("raw/copula_transfer.py","合并与复算")] for name,key in [("双尺度＋高斯","two_gaussian"),("双尺度＋Fisher","two_fisher"),("六尺度＋高斯","six_gaussian"),("六尺度＋Fisher","six_fisher")]])
        stats+=content("raw/section.html").split("<details open>",1)[-1].split("</details>",1)[0].replace("<summary>输入组织、参考库和逐点分数的完整定义</summary>","")
    reg='<section id="input-methods"><h2>指定段归一化与输入视图</h2><p>有校准段时，先用 K 个原始观测按通道求中位数和 IQR，沿用同一分母保护与裁剪，再在已经归一化的原网格上池化。这个顺序保留全段相对校准历史的偏移。其余窗长、步长、中心对齐和 logit 平均与前述规则一致。</p>'+re.sub(r"<h2>[^<]+</h2>","",view,count=1)+'</section>'
    stat='<section id="stat-methods"><h2>统计参考与异常分数融合</h2>'+re.sub(r"<h2>[^<]+</h2>","",stats,count=1)+'</section>'
    implementation='''<section id="implementation"><h2>从观测文件复现</h2><p>将有限、时间有序的 T × C 观测保存为 observations.npy。使用随本实验固定的 shifted_attention 源码，将其目录加入 PYTHONPATH。训练 checkpoint 的 SHA-256 为 <code>a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1</code>，可部署的推理权重为 <code>7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa</code>。24k 或其他训练步数的权重不能复现本文成绩。</p>
<p><b>有明确校准段。</b> K 为实际可用的校准行数。高斯融合将参数改为 <code>--fusion gaussian</code>。</p><pre>python predict_reference.py --weights srsa-256-step16000.pt --observations observations.npy --reference-points K --fusion fisher --output scores.npy</pre>
<p><b>不提供校准段。</b> 使用支持 BF16 的 Linux CUDA 环境。下例生成六尺度 Softplus 分数。沿用 <code>--geometry six</code> 并选择 <code>--mode offline</code> 得到六尺度 logit 均值，选择 <code>--mode offline-block-median</code> 得到分块中位近邻融合。低计算量变体支持 <code>--geometry coarse32 --mode offline-fisher</code> 或 <code>--geometry native-eight --mode offline-crossfit</code>。</p><pre>python predict_portable.py --weights srsa-256-step16000.pt --observations observations.npy --geometry six --mode offline-softplus --output scores.npy</pre>'''
    implementation+=f'<p>全部 {len(catalog)} 个达标配置在同一目录建立索引，包含每行的输入前提、代码相对路径与 SHA-256、指标字段及原始回执。逐文件表使用相同方法 ID，数值为 0–1。'+link("qualified-methods.csv","全部达标方法与代码索引")+' · '+link("qualified-all-files.csv","180 文件 × 全部达标方法")+' · '+link("qualified_catalog.py","重建索引")+'。</p>'
    weights=json.loads((HERE.parent/"2026-12-06-srsa-tsbad-contribution/hf-publication.json").read_bytes())
    implementation+='<p>两种主要推理入口与固定版本的模型源码已整理成一个压缩包。在 Linux 解压到同一目录，下载对应权重，在包的根目录运行上面的命令即可。GPU 实测为 PyTorch 2.2.1+cu121、cuDNN 8902、BF16，推理不依赖基准 CSV 的列名或文件名。'+link("SRSA-16k-离线推理.zip","下载可独立运行的推理代码包")+f' · <a href="{html.escape(weights["url"])}">Hugging Face 固定版本权重</a> · '+link("build_inference_bundle.py","代码包构建和哈希校验")+'。</p>'
    ver=HERE/"winners-official-parity.json"
    if ver.is_file():
        check=json.loads(ver.read_bytes())
        implementation+=f'<p>用原版 VUS 积分器独立复算了两种主方法在四个不同来源样例上的全部八个指标值，最大绝对差为 {check["max_abs_error"]:.2g}（0–1 口径）。'+link("winners-official-parity.json","两种主方法官方复算明细")+' · '+link("verify_winners.py","复算代码")+'。</p>'
    implementation+='<p>'+' · '.join([link("predict_reference.py","指定段完整入口"),link("predict_portable.py","纯观测完整入口"),'<a href="frozen/pinned-src.tar.gz">固定模型源码</a>',link("reference-api-check.json","真实权重数值核验"),link("portable-api-check.json","三个来源的回执核验"),link("raw/portable-final-integrity.json","1,080 份推理记录完整性"),link("raw/official-parity.json","官方指标交叉核验"),link("raw/无前缀评测续跑.md","GPU 计算与断点复算")])+'。</p></section>'
    localcss='<style>.current figure svg{width:100%;height:auto;max-width:900px}.current pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eff4f1;padding:12px}.current .sc{max-width:100%}.current #all td:first-child{overflow-wrap:anywhere}.current td,.current th{vertical-align:top}.current a{overflow-wrap:anywhere}</style>'
    experiment3 = HERE.parent/"2026-12-11-srsa-experiment3/report_section.html"
    study = experiment3.read_text("utf8") if experiment3.is_file() else ""
    if study:
        nav = nav.replace('<a href="#coverage">', '<a href="#experiment3">实验三</a><a href="#coverage">')
    body=title+nav+setting+free+reg+stat+study+generalization_section(catalog,best)+source_note()+cases()+implementation
    return prefix+css+localcss+'<main><div class="current">'+body.replace("；","。")+'</div></main>'+script
