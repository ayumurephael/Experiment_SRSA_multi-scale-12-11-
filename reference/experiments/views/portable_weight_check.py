"""Check the portable emission path with the published 16k weights in CPU FP32."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from test_portable_causality import load_file, HERE
from shifted_attention.evaluation.inference import Predictor

class Engine:
    def __init__(self,pred):
        self.pred=pred
    def predict(self,values,allow_graph=True):
        c=values.shape[-1]
        stats=(np.zeros(c,'f4'),np.ones(c,'f4'))
        return np.stack([self.pred.window(x,np.arange(len(x),dtype='f8'),stats)["anomaly_logits"].ravel() for x in values])

def main():
    module=load_file()
    torch.set_num_threads(2)
    p=HERE.parent/"2026-12-06-srsa-tsbad-contribution"/"weights"/"srsa-256-step16000.pt"
    checksum=hashlib.sha256(p.read_bytes()).hexdigest()
    assert checksum=="7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa"
    x=np.random.default_rng(91).normal(size=(2609,2)).astype('f4')
    eng=Engine(Predictor(p,"cpu"))
    z,t,s=module.read_scale(eng,x,1)
    zh,th,sh=module.read_scale(eng,x[:2560],1)
    assert np.array_equal(th,t[t<2560])
    delta=float(np.max(np.abs(sh-s[t<2560])))
    assert delta<=1e-6
    receipt=dict(checkpoint=checksum,device="cpu",precision="float32",fixture_shape=list(x.shape),
                 prefix_length=2560,matched_emission_times=th.tolist(),max_abs_logit_change=delta,
                 max_abs_offline_window_change=float(np.max(np.abs(z[:len(zh)]-zh))))
    (HERE/"portable_weight_check.json").write_text(json.dumps(receipt,indent=2))
    print(receipt)

if __name__=="__main__": main()
