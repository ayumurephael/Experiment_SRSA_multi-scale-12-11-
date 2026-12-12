"""Compare all three external readouts against independently graded real GPU track receipts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from predict_portable import scores_from_views
from portable_score import HERE,CACHE,evaluate

def main():
    rows=sorted(json.loads((HERE/"eva.json").read_bytes()),key=lambda r:r["n"]*r["channels"])
    dest=HERE/"portable-results/eva/1-2-4-8-16-32"
    verified=[];sources=set()
    for r in rows:
        stem=Path(r["file"]).stem;p=dest/(stem+".json")
        source=r["file"].split("_")[1]
        if not p.exists() or source in sources:continue
        full=json.loads(p.read_bytes())
        df=pd.read_csv(CACHE/"TSB-AD-M"/r["file"]).dropna();x=df.drop(columns="Label").to_numpy("f4");y=df.Label.to_numpy("uint8")
        def read(matrix,d):
            assert matrix is x
            with np.load(HERE/"logits/portable-eva"/(stem+"."+str(d)+".npz")) as h:
                assert str(h["source"])==r["source_sha"]
                return h["offline"],h["emissions"],h["causal"]
        mapping={"offline":"offline","offline-crossfit":"offline_crossfit","past-only":"stream"}
        z={dst:scores_from_views(x,read,src) for src,dst in mapping.items()}
        m=evaluate(y,z,r["period"])
        delta=max(abs(v-full["values"][k]) for k,v in m.items())
        checks={}
        for sc in [(32,),(1,2,4,8,16,32),(1,),(1,8)]:
            key="-".join(map(str,sc));results=HERE/"raw/portable-fisher/eva"/key/"per_file.csv"
            if results.is_file():
                expected=pd.read_csv(results).set_index("file").loc[r["file"],"fisher"]
                checks[key+"-offline-fisher"]=(scores_from_views(x,read,"offline-fisher",scales=sc),expected)
        softplus=HERE/"portable-operators/eva/per_file.csv"
        if softplus.is_file():
            expected=pd.read_csv(softplus).set_index("file").loc[r["file"],"soft_union"]
            checks["six-offline-softplus"]=(scores_from_views(x,read,"offline-softplus"),expected)
        median=HERE/"median-results/eva/1-2-4-8-16-32"/(stem+".json")
        checks["six-offline-block-median"]=(scores_from_views(x,read,"offline-block-median"),json.loads(median.read_bytes())["combined"])
        fusion=HERE/"feedback-fusion/local/eva"/(stem+".json")
        if fusion.is_file():
            checks["six-softplus-block-median"]=(scores_from_views(x,read,"offline-softplus-block-median"),json.loads(fusion.read_bytes())["values"]["gaussian"])
        actual=evaluate(y,{k:score for k,(score,_) in checks.items()},r["period"])
        delta=max(delta,*(abs(actual[k]-target) for k,(_,target) in checks.items()))
        assert delta<1.e-10,(r["file"],delta)
        verified.append(dict(file=r["file"],points=len(y),max_abs_vus_error=delta,readouts=list(mapping)+list(checks)))
        sources.add(source)
        if len(verified)==3:break
    assert len(verified)==3
    (HERE/"portable-api-check.json").write_text(json.dumps(verified,indent=2),encoding="utf8")
    print(verified)
if __name__=="__main__":main()
