"""Audit production emission timing with a future-sensitive oracle, without a GPU or model weights."""
import importlib
import json
from pathlib import Path
import sys
import types
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"2026-12-05-fast-production"/"SRSA"))
from shifted_attention.evaluation.inference import normalizer,starts

class Oracle:
    """Every output can depend on the end of its window, as in a bidirectional encoder."""
    def __init__(self):
        self.pred=self
    def predict(self,values,**kwargs):
        v=values.astype('f8')
        return v[:,:,0]+v[:,-1:,1]+v[:,:,-1].mean(axis=1,keepdims=True)
    def window(self,v,time,stats):
        norm=np.clip((v-stats[0])/stats[1],-30,30)
        return {"anomaly_logits":self.predict(norm[None])[0]}

def load_file():
    # Imported cloud launch packages (fcntl, CUDA) do not participate in read_scale.
    import torch
    m=types.ModuleType("model_views")
    m.Predictor=Oracle;m.normalizer=normalizer;m.starts=starts;m.torch=torch;m.HASH="";m.TRAIN=None
    sys.modules["model_views"]=m
    if sys.platform=="win32":sys.modules["fcntl"]=types.ModuleType("fcntl")
    return importlib.import_module("no_tr")

def main():
    module=load_file();emit=module.read_scale
    rng=np.random.default_rng(17)
    stats=[]
    for d in module.SCALES:
        n=(4096+39)*d+min(3,d-1)
        x=rng.normal(size=(n,3)).astype('f4')
        full,t,z=emit(Oracle(),x,d)
        assert len(t)==len(set(t)) and np.all(np.diff(t)>0) and np.all((t+1)%d==0)
        expected=[s*d-1 for s in (8,16,32,64,128,256,512,1024)]+[(2048+k*512)*d-1 for k in range(5)]
        assert t.tolist()==expected
        checked=0
        for end in [7*d,8*d,9*d,1024*d-1,1024*d,2048*d-1,2048*d,2048*d+1,2560*d+2,3072*d]:
            _,tc,zc=emit(Oracle(),x[:end],d)
            np.testing.assert_array_equal(tc,t[t<end])
            np.testing.assert_allclose(zc,z[t<end],atol=1e-6,rtol=0)
            checked+=int(len(tc))
        cut=2560*d
        modified=x.copy()
        modified[cut:]=rng.normal(12,7,size=modified[cut:].shape)
        changed,tc,zc=emit(Oracle(),modified,d)
        np.testing.assert_array_equal(t,tc)
        np.testing.assert_allclose(z[t<cut],zc[tc<cut],atol=1e-6,rtol=0)
        # Offline changes are expected even before the perturbation.
        delta=float(np.max(np.abs(changed[:cut]-full[:cut])))
        assert delta>1e-4
        stats.append(dict(scale=d,first_observation=t[0].item()+1,
                          full_window_points=2048*d,steady_update_interval=512*d,
                          checked_prefix_emissions=checked,offline_change_before_suffix=delta))
    record=dict(oracle="window-dependent deterministic CPU operation on unlabelled observations",rows=stats)
    (HERE/"portable_causality.json").write_text(json.dumps(record,indent=2))
    print(json.dumps(record))

if __name__=="__main__":
    main()
