"""Plot the largest paired gain and regression of the fixed six-scale prefix hybrid."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logit,expit
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scale_fusion import HERE,align
from raw.run import load,evaluate,OLD,normal_score
from raw.statistics_branch import scores as statistics_scores
from publish import grid,link

def main():
    df=pd.read_csv(HERE/"raw/six_transfer.csv")
    df["gain"]=100*(df.six_prefix-df.six)
    examples=[df.loc[df.gain.idxmax()],df.loc[df.gain.idxmin()]]
    body=['<section id="prefix-examples"><h2>两条序列说明为什么同一统计分支会有相反效果</h2><p>在预先固定的六尺度组合评完 180 条后，取加入指定前缀统计的最大提升和最大退化。两条都使用了完全相同的算法。这种排序只用于挑选讲解案例。</p>']
    for num,r in enumerate(examples):
        f=r["file"];stem=Path(f).stem
        x,y,cut,native,_,period,_=load(f,False);n=len(y)
        tracks=[logit(np.clip(native,1e-15,1-1e-15))]
        with np.load(HERE/"archived-logits"/(stem+".npz")) as archive:
            for d in [2,4,8,16,32]:
                z=np.load(OLD/"scale8/scales"/(stem+".npy")) if d==8 else archive[str(d)]
                tracks.append(align(z,d,n))
        six=expit(np.mean(tracks,axis=0))
        stat=normal_score(statistics_scores(x,cut)["ensemble"])
        fused=normal_score(six)+stat
        m=evaluate(y,{"six":six,"six_prefix":fused},period)
        for key in m:np.testing.assert_allclose(m[key],r[key],atol=1e-7)
        tiers={k:100*(rankdata(s,method="average")-.5)/n for k,s in [("Six-scale SRSA",six),("Reference statistics",stat),("Combined",fused)]}
        fig,axs=plt.subplots(4,1,figsize=(8.2,4.0),sharex=True,height_ratios=[.38,1,1,1],layout="constrained")
        trans=np.flatnonzero(np.diff(np.r_[0,y,0].astype(int))).reshape(-1,2)
        axs[0].broken_barh([(i,j-i) for i,j in trans],(0,1),facecolors="#ab4141")
        axs[0].set_ylabel("Label",rotation=0,ha="right",va="center");axs[0].set_yticks([])
        degree=max(1,int(np.ceil(n/500)));a=np.arange(0,n,degree);b=np.minimum(n,a+degree);mid=(a+b-1)/2
        colors=["#336987","#ad6934","#246953"]
        for ax,(name,s),color in zip(axs[1:],tiers.items(),colors):
            low=np.minimum.reduceat(s,a);high=np.maximum.reduceat(s,a);mean=np.add.reduceat(s,a)/(b-a)
            ax.fill_between(mid,low,high,color=color,lw=0,alpha=.23);ax.plot(mid,mean,color=color,lw=.8)
            ax.set_ylim(0,100);ax.set_yticks([0,100]);ax.set_ylabel(name.replace(" ","\n",1),fontsize=8)
        for ax in axs:
            ax.axvline(cut-.5,color="#444",lw=.7,ls=":");ax.spines[["top","right"]].set_visible(False)
        axs[-1].set_xlabel("Sample index");axs[-1].set_xlim(0,n-1)
        out=f"case-reference-{num+1}.svg";fig.savefig(HERE/out,metadata={"Date":None});plt.close(fig)
        med=[np.median(s[y==1]) for s in tiers.values()]
        body.append(f'<h3>{f}</h3><p>六尺度 VUS-PR 为 {100*r.six:.2f}%，加入指定前缀统计得 {100*r.six_prefix:.2f}%（{r.gain:+.2f} 个百分点），改用五折库得 {100*r.six_crossfit:.2f}%。已标注异常点在全段的中位百分位分别为：单用模型 {med[0]:.1f}，单用统计 {med[1]:.1f}，融合 {med[2]:.1f}。中位百分位反映排序如何变化；VUS-PR 还计入事件附近不同容忍区间。</p><figure><img style="width:100%;max-width:900px;height:auto" src="../{HERE.name}/{out}" alt="真实事件区间与模型、参考统计及融合的百分位排序"/><figcaption>红色为真实事件，竖虚线为指定参考段终点。每条曲线单独换算全段百分位以便阅读，色带为画图分箱的最小至最大范围，实线为箱内均值。评价使用原始逐点分数。</figcaption></figure>')
    body.append('<p>'+link("case_evidence.py","作图与逐文件得分复核")+' · '+link("raw/six_transfer.csv","180 条对照")+'。</p></section>')
    (HERE/"case-evidence.html").write_text("".join(body),encoding="utf8")

if __name__=="__main__":main()
