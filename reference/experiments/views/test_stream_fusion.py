"""Verify published point scores against sequential, one-tick-at-a-time emission replay."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from portable_score import streaming_at_points

def online(tracks,n):
    state={}
    dicts=[dict(zip(a,b,strict=True)) for a,b in tracks]
    scores=[]
    for t in range(n):
        for j,ev in enumerate(dicts):
            if t in ev:state[j]=ev[t]
        scores.append(float(expit(np.mean(list(state.values())))) if state else .5)
    return np.array(scores)

def main():
    parent=Path(__file__).resolve().parent
    def curve(tracks,n):return streaming_at_points([(t,s) for t,s in tracks],n)
    t1=np.array([7,15,31,63,127,255,511,1023,2047,2559])
    t8=np.array([63,127,255,511,1023,2047])
    t32=np.array([255,511,1023,2047])
    g=np.random.default_rng(17)
    tracks=[(t,g.normal(size=len(t))) for t in [t1,t8,t32,np.array([],dtype=int)]]
    n=2600;actual=curve(tracks,n);expected=online(tracks,n)
    np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=0)
    assert np.all(actual[:7]==.5) and actual[7]==expit(tracks[0][1][0])
    cut_indices=[1,7,8,12,16,63,64,65,100,255,256,511,512,513,2048,2560]
    differences=[]
    for cut in cut_indices:
        prefix=curve([(t[t<cut],s[t<cut]) for t,s in tracks],cut)
        masked=curve([(t,np.where(t>=cut,g.normal(size=len(t))+50,s)) for t,s in tracks],n)
        differences += [float(np.max(np.abs(prefix-actual[:cut]))),float(np.max(np.abs(masked[:cut]-actual[:cut])))]
    assert max(differences)==0.
    tests={
        "scorer_sha256":hashlib.sha256((parent/"portable_score.py").read_bytes()).hexdigest(),
        "ticks":n,"scales_supplied":4,"empty_scales":1,"cutoffs":len(cut_indices),
        "max_abs_error_against_online":float(np.max(np.abs(actual-expected))),
        "max_abs_after_prefix_or_suffix_perturbation":max(differences),"cold_score":float(actual[0])
    }
    (parent/"stream_fusion_test.json").write_text(json.dumps(tests,indent=2))
    print(tests)

if __name__=="__main__":main()
