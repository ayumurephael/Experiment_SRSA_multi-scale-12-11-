"""Check independently evaluated outputs on identical observations regardless of labels."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"2026-12-11-srsa-vuspr"
def audit():
    base=HERE/"scores/eva";out=HERE/"metrics/controlled"
    groups=pd.read_csv(PREVIOUS/"audit_generalization.csv").query("split=='eva'").groupby("observed_f32_sha")
    diffs=[]
    for h,rows in groups:
        if len(rows)<2:continue
        names=list(rows.file)
        with np.load(base/(Path(names[0]).stem+".npz"),allow_pickle=False) as pack:
            baseline={k:pack[k] for k in pack if k not in ("source","version","weights","telemetry")}
        for second in names[1:]:
            with np.load(base/(Path(second).stem+".npz"),allow_pickle=False) as pair:
                for key,v in baseline.items():
                    trial=pair[key]
                    assert np.isfinite(trial).all() and v.shape==trial.shape
                    diffs.append(dict(observation=h,reference=names[0],comparison=second,method=key,length=len(v),
                                      identical=bool(np.array_equal(v,trial)),max_abs_error=float(np.max(np.abs(v-trial)))))
    df=pd.DataFrame(diffs)
    assert df.comparison.nunique()==16 and df.observation.nunique()==5
    df.to_csv(out/"duplicate_inputs.csv",index=False)
    return dict(pairs=int(df.comparison.nunique()),groups=int(df.observation.nunique()),checks=len(df),
                identical=int(df.identical.sum()),max_abs_error=float(df.max_abs_error.max()))
if __name__=="__main__":
    print(json.dumps(audit()))
