"""Draw measured scale-depth and duration diagnostics from the complete cohorts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def main():
    dense=json.loads((HERE/"metrics/scale_depth/eva_summary.json").read_bytes())
    sparse=json.loads((HERE/"metrics/coverage_budget/eva_summary.json").read_bytes())
    assert dense["files"]==sparse["files"]==180
    coverage=pd.read_csv(HERE/"event_duration_summary.csv").query('part=="middle"').set_index("duration")
    coverage=coverage.loc[["short_lt32","medium_32_2047","long_ge2048"]]
    plt.rcParams.update({"svg.fonttype":"none","svg.hashsalt":"srsa-experiment3","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(10.8,3.15),layout="constrained")
    ax,bx=axes
    axis=np.arange(2,7)
    values=100*np.array([dense["means"][f"through_{d}"] for d in (2,4,8,16,32)])
    ax.plot(axis,values,"o-",color="#325c83",lw=2,label="Adjacent scales")
    three=sparse["means"]["s1_8_32"]*100
    ax.plot(3,three,"D",color="#aa5528",ms=7,label="1 / 8 / 32")
    ax.annotate(f"{three:.2f}",(3,three),xytext=(0,-14),textcoords="offset points",ha="center",color="#883a15")
    ax.annotate(f"{values[-1]:.2f}",(6,values[-1]),xytext=(0,-14),textcoords="offset points",ha="center",color="#1c476c")
    ax.set(xlabel="Number of scales",ylabel="TSB-AD-M VUS-PR (%)",xticks=axis,xlim=(1.7,6.3),ylim=(39.5,48.4))
    ax.legend(loc="lower right",frameon=False)
    ax.set_title("Fixed readout across 180 files",loc="left")
    x=np.arange(3)
    palette={"adjacent3":"#62806b","spread3":"#aa5528","full6":"#325c83"}
    labels={"adjacent3":"1 / 2 / 4","spread3":"1 / 8 / 32","full6":"Six scales"}
    for j,k in enumerate(palette):
        bx.bar(x+(j-1)*.235,100*coverage[k],width=.22,label=labels[k],color=palette[k])
    bx.set(xlabel="Event duration (original samples)",ylabel="Middle-third coverage (%)",ylim=(0,68),
           xticks=x,xticklabels=["1–31","32–2,047","≥2,048"])
    bx.legend(loc="upper center",ncol=3,fontsize=8,frameon=False)
    bx.set_title("At 5% normal-point false positives",loc="left")
    for chart in axes:
        chart.grid(axis="y",alpha=.22)
        chart.set_axisbelow(True)
    fig.savefig(HERE/"scale-duration.svg",metadata={"Date":None})
    plt.close(fig)
if __name__=="__main__":main()
