"""Source contributions to the frozen model's change on the official 180-file macro mean."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def main():
    base=pd.read_csv(HERE/"raw/six_transfer.csv")[["file","dataset","native"]]
    new=pd.read_csv(HERE/"portable-operators/eva/per_file.csv")[["file","soft_union"]]
    rows=base.merge(new,on="file",validate="one_to_one")
    assert len(rows)==rows.file.nunique()==180
    by=rows.groupby("dataset").agg(n=("file","size"),base=("native","mean"),result=("soft_union","mean"))
    by["gain"]=100*(by.result-by.base)*by.n/len(rows)
    by=by.sort_values("gain",ascending=False)
    assert len(by)==17 and abs(by.gain.sum()-100*(rows.soft_union-rows.native).mean())<1e-10
    y=np.arange(len(by))
    plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","svg.hashsalt":"srsa-16k-portable-by-source"})
    fig,(a,b)=plt.subplots(1,2,figsize=(8.7,5.7),sharey=True,gridspec_kw={"width_ratios":[1.6,1]})
    fig.subplots_adjust(left=.22,right=.97,bottom=.11,top=.91,wspace=.18)
    for ax in (a,b):
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#bac7c3")
        ax.set_axisbelow(True);ax.grid(axis="x",color="#e2e9e6",lw=.65);ax.tick_params(axis="both",length=0)
    a.hlines(y,100*by.base,100*by.result,color="#a7b9b3",lw=1.5)
    raw=a.scatter(100*by.base,y,s=32,marker="o",facecolor="white",edgecolor="#657a79",zorder=3,label="Original SRSA")
    improved=a.scatter(100*by.result,y,s=24,color="#086859",zorder=4,label="Six-scale Softplus")
    a.set_yticks(y,[f"{k}  ({r.n})" for k,r in by.iterrows()])
    a.invert_yaxis();a.set_xlim(-2,102);a.set_xlabel("Mean VUS-PR within source (%)")
    a.legend(handles=[raw,improved],loc="lower left",bbox_to_anchor=(-.03,1.01),frameon=False,ncol=2,
             handletextpad=.25,columnspacing=1)
    b.axvline(0,color="#657a79",lw=1)
    b.barh(y,by.gain,color=["#168571" if q>=0 else "#a94a38" for q in by.gain],height=.44)
    ran=max(by.gain.max(),1)-min(by.gain.min(),0)
    for idx,q in enumerate(by.gain):
        b.text(q+(.03*ran if q>=0 else -.03*ran),idx,f"{q:+.2f}",va="center",
               ha="left" if q>=0 else "right",fontsize=8)
    b.set_xlim(min(-.4,by.gain.min()-.2*ran),by.gain.max()+.30*ran)
    b.set_title("Contribution to benchmark gain",loc="left",fontsize=9,pad=15)
    b.set_xlabel("Percentage points (180-file mean)")
    fig.savefig(HERE/"portable-by-source.svg",format="svg",metadata={"Date":None,
                "Title":"Source contributions to the SRSA-16k benchmark improvement"})
    plt.close(fig)
if __name__=="__main__":main()
