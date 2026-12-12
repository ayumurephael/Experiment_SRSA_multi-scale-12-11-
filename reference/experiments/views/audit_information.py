"""Post-run provenance audit. Labels are used exclusively to describe the reference, never to choose a score."""
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
CACHE=HERE.parent/"2026-11-26-implementation"/"ops"/"benchmark-cache"/"TSB-AD-M"

def audit(split):
    files=json.loads((HERE/(split+".json")).read_bytes())
    rows=[]
    for r in files:
        f=r["file"]
        source=CACHE/f
        assert hashlib.sha256(source.read_bytes()).hexdigest()==r["source_sha"]
        df=pd.read_csv(source)
        assert df.columns[-1]=="Label"
        missing_labels=int(df["Label"].isna().sum())
        finite_x_missing_label=int((df.iloc[:,:-1].notna().all(axis=1)&df["Label"].isna()).sum())
        df=df.dropna()
        x=df.iloc[:,:-1].to_numpy(dtype="<f4")
        y=df.iloc[:,-1].to_numpy(dtype=np.uint8)
        h=hashlib.sha256();h.update(np.array(x.shape,dtype="<i8").tobytes());h.update(x.tobytes(order="C"))
        hx=h.hexdigest();h.update(y.tobytes())
        assert x.shape==(r["n"],r["channels"]) and np.isfinite(x).all()
        cut=min(len(y),int(re.search(r"_tr_(\d+)_",f)[1]))
        assert cut==r["cut"]
        rows.append(dict(file=f,source=f.split("_id_")[0].split("_",1)[1],obs=hx,obs_label=h.hexdigest(),
                         missing_labels=missing_labels,rows_dropped_only_for_label=finite_x_missing_label,
                         tagged_first_before_cut=int(f.split("_1st_")[-1].split(".")[0])<cut,
                         reference_has_positive=bool(y[:cut].any())))
    return rows

def main():
    dev,eva=audit("dev"),audit("eva")
    summary={}
    for key,rows in (("dev",dev),("eva",eva)):
        summary[key]=dict(n=len(rows),distinct_obs=len({r["obs"] for r in rows}),
                          distinct_obs_labels=len({r["obs_label"] for r in rows}),sources=Counter(r["source"] for r in rows),
                          contaminated=sum(r["reference_has_positive"] for r in rows),
                          tagged_contaminated=sum(r["tagged_first_before_cut"] for r in rows),
                          missing_label_rows=sum(r["missing_labels"] for r in rows),
                          rows_dropped_only_for_label=sum(r["rows_dropped_only_for_label"] for r in rows))
    summary["intersection"]={k:len({r[k] for r in dev}&{r[k] for r in eva})
                             for k in ("file","obs","obs_label","source")}
    (HERE/"inference_audit.json").write_text(json.dumps(dict(summary=summary,dev=dev,eva=eva),ensure_ascii=False,indent=2))
    print(json.dumps(summary))

if __name__=="__main__":
    main()
