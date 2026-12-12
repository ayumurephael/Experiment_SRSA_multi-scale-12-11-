"""Complete-cohort information ablation for the exact fixed upper-tail score."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from publish import HERE,grid,link

def main():
    base=HERE/"raw/portable-fisher/eva/1-2-4-8-16-32"
    if not (base/"summary.json").is_file():return
    known=pd.read_csv(HERE/"raw/copula/eva.csv")
    meta=pd.read_csv(HERE/"raw/six_transfer.csv")[["file","observed_f32_sha","dataset"]]
    new=pd.read_csv(base/"per_file.csv")
    a=meta.merge(known[["file","six_fisher"]],on="file",validate="one_to_one").merge(new[["file","registered_fisher","fisher","model"]],on="file",validate="one_to_one")
    assert len(a)==180 and a.observed_f32_sha.nunique()==164 and a.dataset.nunique()==17
    cols=["six_fisher","registered_fisher","fisher","model"]
    uniq=a.groupby(["dataset","observed_f32_sha"])[cols].mean()
    rows=[]
    for name,v in [("正式 180 文件",a[cols].mean()),("164 个不同观测",uniq.mean()),("去重后 17 来源等权",uniq.groupby(level=0).mean().mean())]:
        rows.append([name,*[f"{100*v[k]:.4f}" for k in cols],f"{100*(v.fisher-v.model):+.4f}"])
    text='<section id="fisher-pairs"><h2>同一 Fisher 计分规则下，参考信息的完整配对消融</h2><p>横向依次变更统计库、模型输入与统计分支。前两列保留模型的指定段归一化；第三、四列完全取消指定段，模型改为每窗局部归一化。全部六尺度、计算顺序、权重、评价文件与融合系数均固定；不同预处理的归一化与池化先后顺序见上文。</p>'
    text+=grid(["汇总口径","指定段模型＋指定段统计 ↑","指定段模型＋五折统计 ↑","局部模型＋五折统计 ↑","局部模型单独 ↑","五折统计给局部模型的增益 ↑（百分点）"],rows)
    u=a.fisher-a.model
    rng=np.random.default_rng(17);gain=(uniq.fisher-uniq.model).groupby(level=0).mean().to_numpy()*100
    lo,hi=np.quantile(rng.choice(gain,(10000,len(gain)),replace=True).mean(axis=1),[.025,.975])
    text+=f'<p>不使用指定段时，最终统计融合相对相同预处理的六尺度神经模型在 {int((u>1e-10).sum())}/180 条改善，{int((gain>1e-8).sum())}/17 个来源改善。先按观测去重再以来源等权，用种子 17 做 10,000 次来源级配对重采样，平均增益的描述性 95% 区间为 [{lo:+.2f}, {hi:+.2f}] 个百分点。该区间衡量这 17 个来源之间的波动，未来设备仍需独立验证。</p>'
    text+='<p>'+link("fisher-paired.csv","180 条完整配对")+' · '+link("fisher_pairs.py","去重与来源级重采样")+'。</p></section>'
    a.to_csv(HERE/"fisher-paired.csv",index=False)
    (HERE/"fisher-pairs.html").write_text(text,encoding="utf8")
if __name__=="__main__":main()
