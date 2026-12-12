"""Frozen SRSA, average-pooled view at factor eight with fixed equal log-odds fusion."""
import hashlib,json,sys,os
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
HERE=Path(__file__).resolve().parent
BASE=Path('/data1/zhangchen/2026-12-06/srsa-checkpoint-benchmarks/tsad')
W=Path('/data1/zhangchen/2026-12-05/fast-production/srsa-guarded-v1/checkpoints/seed-17/step-016000.pt')
SHA='a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1'
REG=json.loads((BASE/'registry.json').read_bytes())
def atomic(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False))
    tmp.replace(path)
def run():
    import torch
    from shifted_attention.evaluation.inference import Predictor,starts
    torch.cuda.set_per_process_memory_fraction(0.095)
    assert hashlib.sha256(W.read_bytes()).hexdigest()==SHA
    model=Predictor(W,'cuda')
    for r in sorted(REG,key=lambda q:q['n']*q['channels']):
        stem=Path(r['file']).stem
        dest=HERE/'scales'/(stem+'.npy')
        if dest.exists():continue
        x=np.load(BASE/'geometry'/(stem+'.x.npy'),mmap_mode='r');n,c=x.shape
        begin=np.arange(0,n,8);end=np.minimum(begin+8,n);center=(begin+end-1)*0.5
        pooled=(np.add.reduceat(x,begin,axis=0,dtype=np.float64)/(end-begin)[:,None]).astype('f4')
        sums=np.zeros(len(begin));hits=np.zeros(len(begin),dtype='i4')
        for a in starts(len(begin),2048,512):
            block=pooled[a:a+2048];t=np.arange(len(block),dtype=np.float64)
            pred=model.window(block,t,(np.zeros(c,'f4'),np.ones(c,'f4')))
            assert pred['anomaly_valid'].all()
            sums[a:a+len(block)]+=pred['anomaly_logits'].reshape(-1);hits[a:a+len(block)]+=1
        assert (hits>0).all()
        z=sums/hits
        assert np.isfinite(z).all()
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as h:np.save(h,z)
        tmp.replace(dest)
        print(stem,flush=True)
def measure(k,workers):
    import time
    from shifted_attention.evaluation import tsad
    sys.path.insert(0,str(BASE))
    from metric_tiles import install
    from intervals import install as ii
    _,evaluate=tsad.backend(Path('/data1/zhangchen/2026-11-26/benchmarks'),False,'official')
    install(False);ii(False)
    pending=REG[k::workers]
    while pending:
        future=[]
        for r in pending:
            stem=Path(r['file']).stem;dest=HERE/'results'/(stem+'.json');p=HERE/'scales'/(stem+'.npy')
            if dest.exists():continue
            if not p.exists():future.append(r);continue
            n=r['n'];b=np.arange(0,n,8);end=np.minimum(b+8,n);center=(b+end-1)*.5
            z=np.interp(np.arange(n),center,np.load(p))
            with np.load(BASE/'scores/16000'/(stem+'.npz')) as h:
                assert str(h['sha'])==SHA and str(h['source'])==r['source_sha256']
                base=h['score']
            y=np.load(BASE/'geometry'/(stem+'.y.npy'))
            v=[float(evaluate(y,s,r['period'])['VUS-PR']) for s in (expit(z),expit((logit(np.clip(base,1e-15,1-1e-15))+z)*.5))]
            atomic(dest,dict(file=r['file'],sha256=r['source_sha256'],slow=v[0],mix=v[1],checkpoint_sha256=SHA))
        pending=future
        if pending:time.sleep(4)
if __name__=='__main__':
    if sys.argv[1]=='infer':run()
    else:measure(int(sys.argv[2]),int(sys.argv[3]))

