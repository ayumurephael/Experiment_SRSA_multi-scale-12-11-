"""Audit complete fixed SRSA model-view recipes against the official 180-file manifest."""
from functools import lru_cache
from html import escape
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'2026-12-10-acer-tsb-target'
WEIGHT='a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1'
REG={r['file']:r for r in json.loads((HERE/'eva.json').read_bytes())}
BASES={'two':(1,8),'six':(1,2,4,8,16,32)}
assert len(REG)==180 and len({Path(k).stem for k in REG})==180

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def location(p):return ('../'+OLD.name+'/' if p.is_relative_to(OLD) else '')+p.relative_to(OLD if p.is_relative_to(OLD) else HERE).as_posix()

@lru_cache(None)
def files(folder):
    result={}
    for name in sorted(REG):
        f=folder/Path(name).with_suffix('.json');r=json.loads(f.read_bytes())
        assert r['file']==name
        for key in ['source','source_sha256','sha256','sha']:
            if key in r:assert r[key]==REG[name]['source_sha'],(f,key)
        if 'checkpoint_sha256' in r:assert r['checkpoint_sha256']==WEIGHT
        result[name]=r
    assert len(result)==180
    return result

def method(key,title,family,scales,folder,field,stage,description,code,additional=(),control=None):
    scores={}
    for name,record in files(folder).items():
        value=record
        for part in field.split('/'):value=value[part]
        assert math.isfinite(value) and 0<=value<=1
        scores[name]=value
    mu=fmean(scores.values());assert mu>.4
    for f in [*code,*additional]:assert f.is_file()
    return dict(id=key,name=title,family=family,scales=scales,files=len(scores),mean=mu,mean_pct=100*mu,mean_vus_pr=mu,
                checkpoint_sha256=WEIGHT,protocol='offline_registered_reference', selection=stage,
                instructions=description,control=control,receipt_dir=location(folder),receipt_key=field,
                code=[location(p) for p in code],code_sha256={location(p):sha(p) for p in code},
                supporting_artifacts=[location(p) for p in additional],per_file=scores)

MAIN='先对每通道应用参考段中位数/IQR归一化，再提取块均值；各尺度的同一冻结SRSA输出中心插值至原网格，等权平均logit。'
DIRECT='在正式集探索过的固定尺度组合'
DEV='在内容隔离的12条开发序列上选择；基础尺度有正式集探索历史'
TRANSFER='由双尺度开发配置原样迁移；六尺度组合有正式集探索历史'

def collect():
    view=OLD/'inference_multiview.py';resolution=OLD/'resolution.py';scores=OLD/'scale8.py'
    groups=[(1,8),(1,2,4,8),(1,8,32),(1,4,16,32),(1,2,4,8,16,32)]
    out=[]
    for g in groups:
        label='_'.join(map(str,g));dual=g==(1,8)
        code=[view,scores]+([] if dual else [resolution]);folder=OLD/'scale8'/('results' if dual else 'multires')
        out.append(method('views_'+label,'等权 logit · '+ ' / '.join(map(str,g)),'pool',g,folder,'mix' if dual else 'scores/'+label,
                          DIRECT+('；另有12条开发集独立复核' if dual else ''),MAIN,code))
    for prefix,g in BASES.items():
        dual=prefix=='two';control='views_'+'_'.join(map(str,g));base=[view,scores,resolution]
        out.append(method(prefix+'_acf',('双' if dual else '六')+'尺度＋自相关平滑','acf',g,HERE/'fusion/eva','values/'+prefix+'_acf_logit',
                          DEV if dual else TRANSFER,'在上述尺度平均概率上估计参考段自相关，以积分相关时间确定平滑的尺度集合。',base+[HERE/'scale_fusion.py',HERE/'state_experiment.py',HERE/'state_scores.py'],[HERE/'fusion/lock.json'],control))
        out.append(method(prefix+'_pca',('双' if dual else '六')+'尺度＋PCA 支持范围修正','pca',g,HERE/('pca/support/eva' if dual else 'pca/six'),'support',
                          DEV if dual else TRANSFER,'给模型全序列正态秩加上多尺度PCA异常证据超过参考段最高正态秩的正部。',base+[HERE/'pca_views.py',HERE/'pca_support.py']+([] if dual else [HERE/'pca_six.py']),[HERE/'pca/support/lock.json'],control))
        out.append(method(prefix+'_leaf',('双' if dual else '六')+'尺度＋条件树叶异常分数','leaf',g,HERE/('leaf/eva' if dual else 'leaf/six'), 'metrics/leaf@0.5' if dual else 'metrics/six_leaf',
                          DEV if dual else TRANSFER,'各通道用相关通道回归预测，按参考叶上经验频率或尾概率计算异常证据；正态秩以0.5权重加入模型。',base+[HERE/'leaf_scores.py',HERE/'leaf_experiment.py']+([] if dual else [HERE/'leaf_six.py']),[HERE/'leaf/lock.json'],control))
    by_id={m['id']:m for m in out}
    # Files in multires contain names and scores. Recheck source and weights via its verified sibling.
    ref=files(OLD/'scale8/results');assert all(r['checkpoint_sha256']==WEIGHT for r in ref.values())
    for item in out:
        control=by_id.get(item['control'])
        if control:
            item['delta_control_pp']=100*(item['mean']-control['mean'])
        else:item['delta_control_pp']=None
    return out

BLOCKS={
 'pool':('多尺度模型分数','输入是对齐后的有限 T×C 观测和外部给出的参考前缀长度 L。基准读取原始 CSV 后去除含缺失值的行；复测用文件内注册的 L，部署需要提供同类参考。每通道取前 L 点的中位数 m 和四分位距 I。若 I≥0.001，取 s=max(0.001,I/1.349)，否则 s=1。将 (X−m)/s 裁剪至 [−30,30]。对表中每个倍率 d，从行 0 开始按不重叠 d 行取每通道均值；末块使用实际长度，累加采用 float64，模型输入为 float32。d=1 保留原网格。',
 '每个视图使用同一 SRSA-256、16,000 步模型；输入时间为该尺度的等距点序号。视图的窗口长 2,048 点、步长 512 点，最后一窗贴齐末尾；长度不足一窗时直接整段推理。先在视图网格等权平均覆盖同一点的原始 logits，再按压缩块真实中心 (起点＋终点−1)/2 线性插回原轴，端外取最近值。对整个配置的对齐 logits 取算术均值，经 sigmoid 得最终分数；复用原尺度概率时先裁至 [10⁻¹⁵,1−10⁻¹⁵] 再取 logit。调用 predict_multiview(predictor, X, L, resolutions=表中倍率元组, smoothing=1, evidence="none")。模型窗与中心插值都属于离线计算。'),
 'acf':('根据前缀的分数自相关平滑','先得到该行倍率的融合概率 p。对 p 的参考段取带并列平均的正态秩 Φ⁻¹((rank−0.5)/L)，减去均值。设 K=min(L−1,⌊√L⌋)，用完整互相关的非负滞后项除以中心化参考的平方和，得到 ρ(k)。从 k=1 开始累加连续严格正的项，至第一个非正项之前或 K 为止。取 τ=clip(round(1+2Σρ),1,K)。若 K≤0 或中心化平方和≤10⁻¹²，直接返回 p。',
 '对 p 分别取宽度 1,2,4,…≤τ 的中心均值，形状、偶数窗对齐和端点重复由 scipy.ndimage.uniform_filter1d(mode="nearest", origin=0) 定义。最后等权平均这些概率序列。双尺度开发集比较了八种跨尺度算子，并将锁定的处理原样迁移到六尺度。'),
 'pca':('多尺度 PCA 支持范围修正','统计支路对每个原始通道使用前缀中位数及 IQR/1.349 归一化；IQR 为零时依次回退到参考标准差、1。作逐点 arcsinh，再独立以 1/2/4/8/16/32 倍率算不重叠均值。每尺度仅用完全落在参考前缀的块拟合；少于两个参考块则跳过。参考均值中心化后以 1/n 协方差特征分解。按特征值降序取 r=clip(ceil((Σλ)²/Σλ²),1,C)。以 OAS 系数将谱向均值谱收缩，T² 为前 r 个投影平方除以收缩特征值的和，分母至少为机器精度乘最大特征值；其余维度的显式残差平方和为 SPE。',
 '记 R(s)=(并列平均秩−0.5)/当前序列长度。尺度证据为 max(R(T²),R(SPE))；r=C 时仅用 T²，参考协方差全零时改取中心化范数平方的秩。块中心插回原轴，各尺度平均后再取 R 得 e；全部尺度跳过时取 0.5。令 u=Φ⁻¹(e)，最终输出 Φ⁻¹(R(p))+max(0,u−max(u[:L]))，p 是该行倍率的模型分数。两个变体都需要完整序列的秩。'),
 'leaf':('用其他通道估计每个通道的条件分布','原始观测以 1/2/4/8/16/32 倍率取不重叠均值。每尺度取前 ⌊L/d⌋ 个完整参考块，少于两个则跳过。从参考块等距抽取至多4,096行并将每列转为并列平均秩。每通道选参考绝对 Spearman 相关最高且大于零的至多4个其他通道，并列取原列序。参考值唯一数不超过 max(2,⌊n¹ᐟ⁴⌋) 时按离散处理。有非零相关同伴、目标值非恒定且 n≥8 时，用同伴原值训练 sklearn 双输出 DecisionTreeRegressor，目标为 u=(rank−0.5)/n 和 4(u−0.5)²，min_samples_leaf=max(2,ceil(√n))，random_state=17，其余用 sklearn 默认值；否则全体使用同一叶。',
 '对叶中 m 个参考值，离散观测的证据为 log((m+参考全体类别数+1)/(1+叶内相同值个数))。连续值的尾概率为 min(1,2(1+min(叶内≤x个数,叶内≥x个数))/(m+1))；证据为 −log(尾概率)+log1p(距叶内[min,max]的外侧距离/s)，s=max(叶内IQR,参考通道标准差/√m,float32机器精度×max(1,|叶内最小值|,|叶内最大值|))。各时点取通道证据最大的 ceil(√C) 个平均，按块中心插回原轴，逐尺度转正态秩后平均，再转一次正态秩得 q；所有尺度跳过时取零。以 float32 保存 q，最终输出 Φ⁻¹(R(p))+0.5q。开发集比较权重 0.5、1，随后锁定 0.5。')}

def html(rows):
    base='../'+HERE.name+'/'
    out=['<section id="positive-model-views"><h2>模型输入视图与分数融合</h2>',
         '<p>下列配置都在同一批 TSB-AD-M 正式 180 条序列上获得超过 40% 的文件等权平均 VUS-PR。基准为每个文件按官方评测期宽计算指标，再对文件取平均。各行共用有参考前缀的冻结 SRSA；数据集名称和事件标签只在评测中使用。推理需要可获得的参考边界，新的数据源需独立验证。</p>']
    ordered=sorted(rows,key=lambda r:(r['family']!='pool',r['family'],r['mean']))
    for family,(title,*explanation) in BLOCKS.items():
        out.append('<h3>'+escape(title)+'</h3>')
        for s in explanation:out.append('<p>'+escape(s)+'</p>')
        out.append('<div class="sc tables"><table><thead><tr><th>固定配置</th><th>正式文件</th><th>VUS-PR ↑（%）</th><th>相对同倍率模型（百分点）</th><th>配置来源</th></tr></thead><tbody>')
        members=[r for r in ordered if r['family']==family]
        for r in members:
            delta=r['delta_control_pp'];out.append('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in [r['name'],r['files'],f"{r['mean_pct']:.4f}",('基础模型分数' if delta is None else f'{delta:+.4f}'),r['selection']])+'</tr>')
        out.append('</tbody></table></div>')
        if family in ['pca','leaf']:out.append('<p>这两种完整配置达到报告门槛。配对结果显示，加入该分支后，正式集均分低于同倍率模型。</p>')
        paths=list(dict.fromkeys(v for r in members for v in [*r['code'],*r['supporting_artifacts']]))
        out.append('<p>实现与选择记录见 '+' · '.join(f'<a href="{escape(base+p)}">{escape(p.split("/")[-1])}</a>' for p in paths)+'。</p>')
    out.append('<p>每个配置的180个单文件指标、代码哈希及来源存放在 <a href="'+base+'positive_views.json">完整数值清单</a>。<a href="'+base+'positive_views.py">重新汇总</a>。</p></section>')
    return '\n'.join(out)

if __name__=='__main__':
    methods=collect()
    evidence=dict(split='TSB-AD-M Eva',n_files=180,units='per_file/mean in [0,1], mean_pct in %',manifest_sha256=sha(HERE/'eva.json'),methods=methods)
    (HERE/'positive_views.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    (HERE/'positive_views.html').write_text(html(methods),encoding='utf8')
