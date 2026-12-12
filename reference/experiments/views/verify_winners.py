"""Re-score both shortlisted offline recommendations with the upstream, unmodified VUS integrator."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from feedback_fusion import HERE,CACHE,logits
from portable_operators import combine
from raw.statistics_branch import normal_score,scores
from raw.tail_score import fisher_upper_rank_score
from basic_metrics import basic_metricor
import basic_metrics

def one(row):
    name=row["file"];p=CACHE/"TSB-AD-M"/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row["source_sha"]
    frame=pd.read_csv(p).dropna()
    x=frame.drop(columns="Label").to_numpy("f4")
    a=combine(logits(row,"eva","local"),"soft_union")
    b=expit(logits(row,"eva","reference").mean(axis=0))
    ref=fisher_upper_rank_score(b,normal_score(scores(x,row["cut"])["ensemble"]))
    outputs={"six_softplus":a,"reference_fisher":ref}
    y=frame.Label.to_numpy("int64")
    expected={
        "six_softplus":pd.read_csv(HERE/"portable-operators/eva/per_file.csv").set_index("file").loc[name,"soft_union"],
        "reference_fisher":pd.read_csv(HERE/"raw/copula/eva.csv").set_index("file").loc[name,"six_fisher"]}
    actual={m:float(basic_metricor().RangeAUC_volume_opt(y,track,row["period"])[-1]) for m,track in outputs.items()}
    error=max(abs(actual[m]-expected[m]) for m in actual)
    assert error<1e-9,(name,error)
    return dict(file=name,original_range_auc_opt=actual,previous_scores=expected,max_abs_error=error)

if __name__=="__main__":
    rows=sorted(json.loads((HERE/"eva.json").read_bytes()),key=lambda r:(r["n"],r["file"]))
    sources=set();short=[]
    for row in rows:
        source=row["file"].split("_")[1]
        if source not in sources:
            sources.add(source);short.append(row)
        if len(short)==4:break
    with ProcessPoolExecutor(2) as pool:results=list(pool.map(one,short))
    record=dict(selection="shortest file from each of the first four distinct sources after sorting by length",
                upstream_scorer_sha256=hashlib.sha256(Path(basic_metrics.__file__).read_bytes()).hexdigest(),samples=results,
                max_abs_error=max(v["max_abs_error"] for v in results))
    (HERE/"winners-official-parity.json").write_text(json.dumps(record,indent=2),"utf8")
    print(record["max_abs_error"],len(results))
