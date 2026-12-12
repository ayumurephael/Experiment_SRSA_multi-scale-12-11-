"""Paired source-level comparison with the same SRSA model scores."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def main():
    a=pd.read_csv(HERE/"raw/eva.csv");b=pd.read_csv(HERE/"raw/crossfit/eva/summary.csv")
    both=a.merge(b,on="file",validate="one_to_one")
    df=both.groupby("dataset").agg(prefix=("ensemble@1","mean"),blocked=("hybrid","mean"),n=("file","count"))
    df["delta"]=100*(df.prefix-df.blocked);df=df.sort_values("delta")
    fig,(ax,dx)=plt.subplots(1,2,figsize=(8.6,6.9),gridspec_kw={"width_ratios":[3,1]},sharey=True,layout="constrained")
    ax.set_axisbelow(True);ax.grid(axis="x",alpha=.2);dx.axvline(0,color="#909995",lw=.7)
    y=np.arange(len(df));ax.hlines(y,100*df.blocked,100*df.prefix,color="#aebbb7",lw=2)
    ax.scatter(100*df.blocked,y,s=29,color="#ae612c",label="Blocked reference",zorder=3)
    ax.scatter(100*df.prefix,y,s=32,color="#166d66",marker="D",label="Provided prefix",zorder=3)
    ax.set_yticks(y,[f"{name}  ({int(row.n)})" for name,row in df.iterrows()]);ax.set_xlim(-1,101)
    ax.set_xlabel("Source mean VUS-PR (%)");ax.legend(loc="lower right",frameon=False,fontsize=9)
    dx.barh(y,df.delta,color=["#ad613b" if v<0 else "#377b70" for v in df.delta],height=.52)
    dx.set_xlabel("Prefix gain (pp)");dx.grid(axis="x",alpha=.14)
    for axes in [ax,dx]:
        axes.spines[["top","right","left"]].set_visible(False);axes.tick_params(axis="y",length=0)
    fig.savefig(HERE/"reference-by-source.svg",format="svg",metadata={"Date":None});plt.close(fig)
    (HERE/"reference-figure.html").write_text('<figure><img style="width:100%;max-width:860px;height:auto" src="../2026-12-11-srsa-vuspr/reference-by-source.svg" alt="17 个来源上指定前缀与五折参考库的平均 VUS-PR 及差值"/><figcaption>图 1　相同双尺度 SRSA 输出，只替换统计参考库。左侧菱形为指定前缀，圆点为五折参考库；括号为文件数。右侧为二者的百分点差。越过零线的方向因数据来源而异。<a href="../2026-12-11-srsa-vuspr/plot_reference.py">绘图代码</a>。</figcaption></figure>',encoding="utf8")
if __name__=="__main__":main()
