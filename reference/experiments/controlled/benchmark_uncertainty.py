"""Paired within-source cluster bootstrap for the original 180-file benchmark weighting."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
VIEWS=HERE.parent/"2026-12-11-srsa-vuspr"
RUN=HERE.parent/"2026-12-06-srsa-tsbad-contribution"
N_BOOT=40_000
SEED=17
PAIRS=(("six","old_submission"),("three","six"))

def analyze():
    official=pd.read_csv(RUN/"submission/Datasets/File_List/TSB-AD-M-Eva.csv").file_name.tolist()
    meta=pd.read_csv(VIEWS/"raw/six_transfer.csv",index_col="file")[["dataset","observed_f32_sha"]]
    six=pd.read_csv(HERE/"metrics/scale_depth/eva_per_file.csv",index_col="file").through_32.rename("six")
    three=pd.read_csv(HERE/"metrics/coverage_budget/eva_per_file.csv",index_col="file").s1_8_32.rename("three")
    old=pd.read_csv(RUN/"verification/Multi_SRSA.csv",index_col="file")["VUS-PR"].rename("old_submission")
    for t in (meta,six,three,old):
        assert t.index.is_unique and set(t.index)==set(official)
    df=pd.concat([meta,six,three,old],axis=1).loc[official]
    assert len(df)==180 and df.dataset.nunique()==17 and df.observed_f32_sha.nunique()==164
    assert (df.groupby("observed_f32_sha").dataset.nunique()==1).all()
    assert abs(df.six.mean()-.47313210883021667)<1e-12
    assert abs(df.old_submission.mean()-.3985577415858436)<1e-12
    rng=np.random.default_rng(SEED)
    deltas=[f"{a}_minus_{b}" for a,b in PAIRS]
    for name,(a,b) in zip(deltas,PAIRS):
        df[name]=(df[a]-df[b])*100.
    replicates=np.zeros((N_BOOT,len(deltas)))
    n=len(df)
    for _,source in df.groupby("dataset",sort=True):
        # A drawn cluster carries every labelled file attached to the same observation matrix.
        groups=source.groupby("observed_f32_sha",sort=True)
        masses=groups.size().to_numpy()
        effects=groups[deltas].mean().to_numpy()
        k=len(masses)
        multiplicity=rng.multinomial(k,np.full(k,1/k),size=N_BOOT)
        weights=multiplicity*masses
        source_means=(weights @ effects)/weights.sum(axis=1,keepdims=True)
        replicates+=source_means*len(source)/n
    rows=[]
    for col,name in enumerate(deltas):
        low,high=np.quantile(replicates[:,col],[.025,.975])
        rows.append(dict(comparison=name,files=n,observations=164,sources=17,
                         estimate_pp=df[name].mean(),lower_95_pp=low,upper_95_pp=high,
                         bootstrap_replicates=N_BOOT,seed=SEED))
    folder=HERE/"metrics/benchmark_uncertainty"
    folder.mkdir(exist_ok=True)
    result=pd.DataFrame(rows)
    result.to_csv(folder/"stratified_paired.csv",index=False)
    print(result[["comparison","estimate_pp","lower_95_pp","upper_95_pp"]].to_string(index=False))

if __name__=="__main__":
    analyze()
