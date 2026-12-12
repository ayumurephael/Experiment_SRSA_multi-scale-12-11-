"""Cross-check input operators and selected score replays against the stock TSB integrator."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from grade import HERE,PREVIOUS,CACHE,archive,save
from infer_selected import fuse
from views import observations,interpolate_rows,normalizer
from basic_metrics import basic_metricor

def view_checks():
    x=np.random.default_rng(17).normal(size=(53,3)).astype("f4")
    checks=0
    for n in (1,2,3,7,16,53):
        for stride in (1,2,8,32):
            moving,end,avg,first,a,b=observations(x[:n],stride)
            np.testing.assert_array_equal(moving[b],avg)
            np.testing.assert_array_equal(end,x[b])
            np.testing.assert_array_equal(first,x[a])
            for j in range(len(a)):
                np.testing.assert_array_equal(avg[j],x[a[j]:b[j]+1].astype("f8").mean(0).astype("f4"))
            actual=interpolate_rows(avg,b,np.arange(n))
            expected=np.stack([np.interp(np.arange(n),b,avg[:,c]) for c in range(x.shape[1])],axis=1)
            np.testing.assert_allclose(actual,expected,atol=3e-7)
            checks+=1
    _,scale=normalizer(np.ones((4,2),dtype=np.float32))
    np.testing.assert_array_equal(scale,np.ones(2))
    return checks

def verify(item):
    row,expected3,expected6,weighted=item
    frame=pd.read_csv(CACHE/"TSB-AD-M"/row["file"]).dropna()
    x=frame.drop(columns="Label").to_numpy(dtype="f4")
    y=frame.Label.to_numpy(dtype=int)
    records={}
    checks=[("1/8/32",(1,8,32),expected3,"equal"),("six",(1,2,4,8,16,32),expected6,"equal")]
    if weighted is not None:checks.append(("octave-interpolation",(1,8,32),weighted,"octave-interpolation"))
    for tag,recipe,target,mode in checks:
        z=fuse(x,recipe,lambda values,d:archive(row,"eva",d),mode)
        q=basic_metricor().RangeAUC_volume_opt(y,z,row["period"])[-1]
        error=abs(q-target)
        assert error<1e-9
        records[tag]=dict(value=float(q),abs_error=float(error),score_sha256=hashlib.sha256(z.astype("<f8").tobytes()).hexdigest())
    return dict(file=row["file"],records=records)

if __name__=="__main__":
    rows=sorted(json.loads((PREVIOUS/"eva.json").read_bytes()),key=lambda r:(r["n"]*r["period"],r["n"],r["file"]))
    audit=pd.read_csv(PREVIOUS/"audit_generalization.csv").query("split=='eva'").set_index("file")
    three=pd.read_csv(HERE/"metrics/coverage_budget/eva_per_file.csv").set_index("file").s1_8_32
    six=pd.read_csv(HERE/"metrics/scale_depth/eva_per_file.csv").set_index("file").through_32
    extra=HERE/"metrics/scale_compression/eva_per_file.csv"
    geometry=pd.read_csv(extra).set_index("file").get("geometry") if extra.is_file() else None
    sources=set();jobs=[]
    for row in rows:
        name=row["file"];site=audit.loc[name,"source"]
        if site in sources:continue
        jobs.append((row,three.loc[name],six.loc[name],None if geometry is None else geometry.loc[name]));sources.add(site)
        if len(jobs)==4:break
    with ProcessPoolExecutor(2) as ex:rec=list(ex.map(verify,jobs))
    data=dict(input_shape_and_alignment_cases=view_checks(),stock_integrator_held_sources=len(sources),crosschecks=rec)
    save(HERE/"audit.json",data)
    print(json.dumps(data))
