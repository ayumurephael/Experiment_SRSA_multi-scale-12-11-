"""Check the compact scoring entry point on raw records against all archived component logits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from infer_selected import fuse,read_offline
from model_views import PUBLIC_HASH,Predictor,torch
from window_engine import Engine

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True);p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    assert hashlib.sha256(args.weights.read_bytes()).hexdigest()==PUBLIC_HASH
    rows=json.loads((root/"eva.json").read_bytes())
    short=min(rows,key=lambda r:(r["n"],r["file"]))
    medium=min((r for r in rows if r["n"]>4096 and r["n"]%32 and r["channels"]<=12 and r["file"].split("_")[1]!=short["file"].split("_")[1]),key=lambda r:r["n"])
    torch.cuda.set_per_process_memory_fraction(.1)
    torch.set_num_threads(1)
    model=Predictor(args.weights,"cuda")
    assert model.use_bfloat16
    engine=Engine(model)
    cases=[]
    for row in [short,medium]:
        src=args.data/row["file"]
        assert hashlib.sha256(src.read_bytes()).hexdigest()==row["source_sha"]
        x=pd.read_csv(src,usecols=lambda c:c!="Label").dropna().to_numpy("f4")
        tracks={d:read_offline(engine,x,d) for d in (1,8,32)}
        cached={}
        for d in tracks:
            with np.load(args.archive/(src.stem+f".{d}.npz"),allow_pickle=False) as q:
                assert str(q["source"])==row["source_sha"];cached[d]=q["offline"]
        comp={str(d):float(np.max(np.abs(tracks[d]-cached[d]))) for d in tracks}
        outputs={}
        for mode in ("equal","octave-interpolation"):
            real=fuse(x,(1,8,32),lambda _,d:tracks[d],mode)
            replay=fuse(x,(1,8,32),lambda _,d:cached[d],mode)
            diff=float(np.abs(real-replay).max())
            assert np.isfinite(real).all() and diff<=1e-6
            outputs[mode]=dict(pointwise_max=diff,score_sha256=hashlib.sha256(real.astype("<f8").tobytes()).hexdigest())
        assert max(comp.values())<=1e-6
        cases.append(dict(file=src.name,points=len(x),channels=x.shape[1],component_max=comp,outputs=outputs))
    result=dict(public_weights=PUBLIC_HASH,cuda=torch.version.cuda,torch=torch.__version__,device=torch.cuda.get_device_name(0),cases=cases)
    (root/"raw-inference-parity.json").write_text(json.dumps(result,indent=2),"utf8")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
