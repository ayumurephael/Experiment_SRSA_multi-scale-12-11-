"""Render only completed Eva-M configurations with file-macro VUS-PR > 40%.

No score selection within a file. Rows are built from the individual file results;
the display filter operates only on the final 180-file global macro average.
"""
import json
from html import escape
from pathlib import Path
import tempfile
import pandas as pd

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
FILES=[r["file"] for r in json.loads((ROOT/"eva.json").read_bytes())]
assert len(FILES)==len(set(FILES))==180
BASE="../"+ROOT.name+"/"

def link(label,target):
    return f'<a href="{BASE+target}">{escape(label)}</a>'

def batch_dir(path,nested=None):
    records=[]
    for f in FILES:
        q=path/(Path(f).stem+".json")
        if not q.is_file():return None
        r=json.loads(q.read_bytes())
        if "file" in r:assert r["file"]==f
        values=r[nested] if nested else r
        records.append({**values,"file":f})
    return pd.DataFrame(records)

def validate(df):
    assert len(df)==180 and df.file.is_unique and set(df.file)==set(FILES)

def build(registry=None):
    rows={g:[] for g in ("无指定段","双方使用指定段","仅模型使用指定段")}
    def add(group,label,df,col,reference,mechanism):
        validate(df);series=df[col];assert series.notna().all() and series.between(0,1).all()
        pct=100*series.mean()
        if pct<=40:return
        rows[group].append((label,pct,mechanism,reference))
        if registry is not None:
            field=col
            if "policy" in df and df.policy.nunique()==1:
                field+=f" [policy={df.policy.iloc[0]}]"
            registry.append(dict(group=group,name=label,reference=reference,field=field,
                                 values=df.set_index("file")[col].loc[FILES]))
    controls=pd.read_csv(RAW/"reference-controls-per-file.csv").query("split=='eva'")
    get=lambda k:controls.loc[controls.policy.eq(k)]
    original=pd.read_csv(RAW/"eva.csv");validate(original)
    baseline=100*original.base.mean()
    old=pd.read_csv(RAW/"six_transfer.csv")
    sym=pd.read_csv(RAW/"invariant/eva.csv")
    fish=pd.read_csv(RAW/"copula/eva.csv")
    ref="raw/reference-controls-per-file.csv"
    add("无指定段","前 10% 自建库 · 统计单用",get("first10"),"stat",ref,"A、B1")
    for tag,text in [("all","全段自身建库"),("first10","前 10%"),("first50","前 50%"),("crossfit","五折隔离参考")]:
        add("仅模型使用指定段","双尺度 + "+text+"统计 · 高斯",get(tag),"hybrid",ref,"A、B、C")
    for label,df,col,receipt,process in [
        ("指定段统计单用",original,"standalone_ensemble","raw/eva.csv","A、B1"),
        ("指定段对称统计单用",sym,"stat","raw/invariant/eva.csv","D"),
        ("双尺度 + 对称统计 · 高斯",sym,"hybrid","raw/invariant/eva.csv","D、C"),
        ("双尺度 + 原统计 · 高斯",old,"two_prefix","raw/six_transfer.csv","A、B1、C"),
        ("六尺度 + 原统计 · 高斯",old,"six_prefix","raw/six_transfer.csv","A、B1、C"),
        ("双尺度 + 原统计 · Fisher",fish,"two_fisher","raw/copula/eva.csv","A、B1、C"),
        ("六尺度 + 原统计 · Fisher",fish,"six_fisher","raw/copula/eva.csv","A、B1、C"),
    ]:add("双方使用指定段",label,df,col,receipt,process)
    add("仅模型使用指定段","六尺度 + 五折统计 · 高斯",old,"six_crossfit","raw/six_transfer.csv","A、B2、C")
    med=batch_dir(RAW/"median_blocks/eva","values")
    if med is not None:add("仅模型使用指定段","双尺度 + 分块中位统计 · 高斯",med,"hybrid","raw/median_blocks/eva/","A、B3、C")
    for key,lang in (("1","原始时间网格"),("1-8","双尺度"),("32","32 倍"),("1-2-4-8-16-32","六尺度")):
        fld=RAW/"portable-fisher/eva"/key
        if (fld/"summary.json").is_file():
            receipt="raw/portable-fisher/eva/"+key+"/per_file.csv"
            d=pd.read_csv(fld/"per_file.csv")
            for tag,suffix in [("gaussian","高斯"),("fisher","Fisher")]:
                add("无指定段",lang+" + 五折统计 · "+suffix,d,tag,receipt,"A、B2、C")
                if key in ("1","32") or tag=="fisher":
                    add("仅模型使用指定段",lang+" + 五折统计 · "+suffix,d,"registered_"+tag,receipt,"A、B2、C")
        mf=ROOT/"median-results/eva"/key
        if (mf/"summary.json").is_file():
            m=batch_dir(mf);assert m is not None
            add("无指定段",lang+" + 分块中位统计 · 高斯",m,"combined","median-results/eva/"+key+"/","A、B3、C")
    return rows,baseline

def main():
    rows,base=build()
    sec=['<section id="positive-statistics"><h2>统计分支如何与冻结 SRSA 组合</h2>',
         f'<p>以下分数均为 TSB-AD-M 正式 180 个文件的 VUS-PR，先逐文件计分，再等权平均并乘 100。每一行对全部文件执行同一个方法。结果栏仅收录正式宏平均严格大于 40% 的配置。共同对照为原生 SRSA 16k 的 <strong>{base:.4f}%</strong>。每行的明细链接给出该配置的逐文件结果。</p>']
    explain={
        "无指定段":"推理输入可以只有当前文件的观测序列。首段比例由记录长度计算；本窗归一化、五折统计、全段秩均按完整录档离线执行。",
        "双方使用指定段":"外部须能指定与本次协议可比的参考段长度 L。统计单用时仅统计库需要 L；融合时神经模型和统计库均使用 L。180 个文件中有 20 个参考段已含异常，测评保留了这些点。发布结果呈现的是这种参考质量。",
        "仅模型使用指定段":"统计参考库由观测自动确定，神经分支仍用指定参考长度 L 归一化。该对照单独改变统计建库策略；完整部署仍需要 L。"}
    for group,data in rows.items():
        if group=="无指定段":
            # The preceding observation-only SRSA table already contains the full neural variants.
            data=[r for r in data if r[0].startswith("前 10%")]
        if not data:continue
        sec.append(f'<h3>{group}</h3><p>{explain[group]}</p><div style="overflow:auto"><table><thead><tr><th>配置</th><th>VUS-PR ↑（%）</th><th>实现步骤</th><th>正式结果</th></tr></thead><tbody>')
        for label,pct,how,receipt in data:
            # Link an actual exemplar receipt plus full folder when a bank stores one JSON per file.
            audit=link("逐文件",receipt) if not receipt.endswith("/") else link("示例文件",receipt+Path(FILES[0]).stem+".json")+" · "+link("全部文件",receipt)
            sec.append(f"<tr><td>{escape(label)}</td><td>{pct:.4f}</td><td>{escape(how)}</td><td>{audit}</td></tr>")
        sec.append("</tbody></table></div>")
    sec+=['''<details open><summary>A　由原始观测构造三个统计视角</summary>
<p>输入 X∈ℝ<sup>T×C</sup> 按原时间和传感器排列。CSV 取数值观测列，剔除任一观测缺失的行，使用剩余采样点的序号作时钟。神经输入为 float32，统计窗的累计和、平方和、极值及距离使用 float64。所有标签只用于最后评测。定义 G(v)ᵢ=Φ⁻¹((rᵢ−0.5)/|v|)，r 为升序平均并列秩，常数向量变换为零。</p>
<ol><li>独立遍历原始点宽 w∈{16,32,64,128,256,512}，半窗步长 w/2，只取完整窗 [a,a+w)，a 从 0 起，最后一个起点不超过 T−w。T&lt;w+w/2 时跳过该宽度。每窗每通道计算均值 μ、总体标准差 σ、最小 l、最大 h、末值减首值 δ。标准差用 √max(0,E[x²]−μ²)，防止舍入造成的负方差。</li>
<li><strong>跨通道原量纲汇总。</strong>令 m=mean<sub>c</sub> μ，s=√max(0,mean<sub>c</sub>(σ²+μ²)−m²)，H=max<sub>c</sub> h，L₀=min<sub>c</sub> l。每窗描述为 (s,H−L₀,H,L₀,m)。量纲显著不同的通道会改变这些总体矩。</li>
<li><strong>通道边际。</strong>每个通道以 (μ,σ,l,h,δ) 五维描述独立查询同通道参考窗。将该通道在当前宽度全部查询窗的距离序列变换为 G；每个窗取跨通道最大的 ⌈√C⌉ 项算术平均。五折时先拼齐各折查询结果再计算秩。</li>
<li><strong>通道联合。</strong>用对应参考的通道均值 M 与尺度 S 将描述转换为 ((μ−M)/S,σ/S,(l−M)/S,(h−M)/S,δ/S)，按描述块依次拼接所有通道，得到 5C 维。若 5C&gt;12，右乘种子 17 的 NumPy <code>default_rng</code> 高斯矩阵，尺寸 (5C,12)，元素为 N(0,1)/√12。测量单位与通道排列会影响这一原设计的整体结果；需要保持统计分支对这两种变换不变时见步骤 D。</li>
<li><strong>每种描述的邻域距离。</strong>从合格参考窗按时间索引均匀取至多 4,096 项，索引为 <code>linspace(0,R−1,min(R,4096),dtype=int)</code>。每个描述分量减这个库的均值，再除以 max(总体标准差,10⁻⁵max(1,|该分量均值|))。精确计算欧氏最近的三个参考窗，窗新颖度为 log(1+(d₁+d₂+d₃)/3)。对每个视角在窗中心 a+(w−1)/2 做线性插值回逐点时钟，两端保持最近窗值，再分别施加 G。各视角先逐点取有效宽度的最大值，各自再施加 G；三视角等权平均后再施加 G，得到逐点统计分数 s。无可用宽度时令 s≡0。</li></ol>''']
    sec.append('<p>'+link("窗特征、三种描述、标准化和 kNN","raw/statistics_branch.py")+' · '+link("源观测与评分对齐审计","raw/feature-row-audit.json")+'。</p></details>')
    sec+=['''<details open><summary>B　确定哪些窗可以充当参考</summary>
<ol><li><strong>B1　给定或自定的首段。</strong>指定段使用实际可用的前 L 点（本次 L=min(T,文件元数据的训练段长度)）。固定比例首段取 L=max(1,⌊qT⌋)，其中 q 为该行统一的 0.10 或 0.50。参考窗必须满足 a+w≤L。少于三个参考窗时跳过该宽度。联合描述用 X[:L] 的逐通道均值 M 和总体标准差；标准差下界为 10⁻⁵max(1,|M|)。参考段中某一查询窗可能也在库中，算法保留其零距离。固定比例法需要知道完整 T，且假定前段能体现有用的背景分布；它没有正常标签保证。</li>
<li><strong>B2　全段库与五折隔离库。</strong>全段法向全文件所有完整窗开放建库，查询含自身；不使用外部参考边界。五折边界 bⱼ=⌊jT/5⌋，j=0…5。查询窗按中心落在哪个 [u,v) 决定持出折。可入库参考窗必须满足 a+w≤u−w 或 a≥v+w；若任一有查询窗的折不满三个合格参考窗，对全部折跳过该宽度。在全段与五折实现中，联合描述的 M 从相应全部合格参考窗的 μ 取均值，S=√max(0,mean(σ²+μ²)−M²) 并应用上述尺度下界；之后邻域库再限为 4,096 窗。全段法可能命中查询窗自身；五折避开邻近时间片，但若其他折中重复出现同类异常，它仍可能被当作常见背景。</li>
<li><strong>B3　分块中位。</strong>沿用 B2 的五折划分与隔离带。参考窗按自己的中心归入原始时间块，先在全部合格参考窗上均匀取至多 4,096 个，用这些样本共同估计每个描述维的均值和尺度。分别对每个可用参考块计算 log(1+该块三个最近邻距离均值)，再取可用块分数的中位数；四块齐全时取中间两分数均值。少于三个参考窗的块忽略。若某查询折无任何原始参考块含三个窗，则跳过整种宽度；如果限额抽样后仍无可用块，代码报错。目的在于降低单个含重复故障的参考块对新颖度的影响，也可能抬高只在一个参考块出现的正常状态。</li></ol>''']
    sec.append('<p>'+link("首段比例与五折入口","raw/references.py")+' · '+link("全段与隔离五折","raw/crossfit.py")+' · '+link("分块中位逻辑","raw/median_crossfit.py")+' · '+link("原模型与分块中位统计的组合","median_blocks.py")+' · '+link("无指定段模型与分块中位统计的组合","median_mix.py")+'。</p></details>')
    sec+=['''<details open><summary>C　重建双尺度、六尺度神经证据并生成最终异常分数</summary>
<ol><li>固定 SRSA 16k，训练检查点 SHA-256 为 <code>a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1</code>。双尺度 d∈{1,8}，六尺度 d∈{1,2,4,8,16,32}，单独 32 倍行 d=32。指定段版逐通道从 X[:L] 取中位 m、四分位距 h。若 h≥0.001，比例 k=max(0.001,h/1.349)，否则 k=1；先将 (X−m)/k 裁剪至 ±30，再在原采样时钟做不重叠 d 点均值池化。最后不足 d 点时按实际点数求平均。无指定段版先池化原始观测，再用每个实际送入模型的窗自身计算相同的中位数、尺度与裁剪。这两种次序会产生不同输出。</li>
<li>各尺度均以 2,048 个压缩点为模型窗，步长 512；比窗短的序列取全长，尾部增加与最后一点对齐的窗，避免遗漏。输入以窗内 0…k−1 为相对时间。把同一尺度所有覆盖该点的异常 logit 取等权平均，按实际池化块中心 (a+b−1)/2 插回原钟，首尾取最近值。各尺度对齐后的 logit 逐点等权平均，经 sigmoid 得神经分数 b。历史归档在原始尺度以 logit(clip(原始概率,10⁻¹⁵,1−10⁻¹⁵)) 还原 logit。</li>
<li><strong>高斯秩。</strong>统计分数 s 已在步骤 A 或 D 的最后一次变换成高斯秩，融合结果是 G(b)+s。<strong>Fisher 上尾。</strong>对 b 和 s 分别在完整文件内求平均并列秩 r，定义 p=(T+0.5−r)/T；融合输出 −log(p<sub>b</sub>)−log(p<sub>s</sub>)。两项权重均为 1。分数越高表示越异常；两条证据及相邻时间点相关，所得量仅用于排序，不是已校准的事件概率或显著性 p 值。</li>
<li>三视角与权重先在 12 个文件不重合的开发序列上统一选定；上尾规则也只在开发集双尺度比较一次，再移植到六尺度和本窗归一化。正式文件均不按标签选择规则、尺度、权重、阈值或模型。多个开发文件和正式文件可能共享来源；同一正式榜单上的方法迭代不构成新增站点的盲测。合成预训练、模型参数及测评指标未因此变化。</li></ol>''']
    sec.append('<p>'+link("指定段 1/8 与前缀统计","raw/run.py")+' · '+link("指定段六尺度迁移","raw/six_transfer.py")+' · '+link("本窗推理入口","no_tr.py")+' · '+link("纯观测 Fisher 推理函数","raw/tail_score.py")+' · '+link("无指定段评测","raw/portable_fisher.py")+' · '+link("高斯与 Fisher 的受控比较","raw/copula_transfer.py")+' · '+link("开发选择","raw/lock.json")+'。</p></details>')
    sec+=['''<details><summary>D　需要通道排列和逐传感器正仿射单位不变时</summary>
<p>给定参考段，每通道取中位 m、四分位距 h，令 Z=(X−m)/h。若 h=0，改用参考段极差；若仍为零，令 Z=sign(X−m)。对 Z 取小数点后九位，降低浮点重表达的误差。对 Z 采用 A 的相同宽度、完整参考窗和 kNN 新颖度。保留通道边际分支；替换联合描述，每窗先求各通道的 μ、σ、l、h、δ，再分别对每种描述跨通道排序，取最小、中位、均值、最大，按固定次序拼为 20 维。边际分支也对各通道新颖度先排序再取最大的 ⌈√C⌉ 项平均。两分支分别按实际窗中心插值、转 G、跨尺度取最大，再各自施加 G；等权平均，最终再转 G 得到 s。单用输出 s，融合输出 G(b)+s。空尺度返回零。</p>
<p>正仿射换算 x′=ax+b、a&gt;0 时，中心和尺度随单位同步改变；常数参考情况下符号也不变。排序后同一统计描述对列排列不敏感。1、2、5、11 通道的 12 次置换/换算及复合变换测试中，统计分数逐点最大差为零。中途损失测量精度、非线性单位换算、传感器增减、重采样以及不同工况属于其他变化。该保证仅来自统计分支；模型端依然使用指定参考段，未据此声称整个模型对单位或排序严格不变。</p>''']
    sec.append('<p>'+link("不变统计实现","raw/invariant_bank.py")+' · '+link("开发门槛与正式评分","raw/invariant_transfer.py")+' · '+link("不变性实测","raw/invariant/invariance.json")+' · '+link("原统计输入变换对照","assumptions.json")+'。</p></details></section>')
    result="\n".join(sec)
    path=ROOT/"positive_statistics.html"
    with tempfile.NamedTemporaryFile("w",encoding="utf8",dir=ROOT,suffix=".part",delete=False) as f:
        f.write(result);tmp=Path(f.name)
    tmp.replace(path)
    print({k:len(v) for k,v in rows.items()},base)

if __name__=="__main__":main()
