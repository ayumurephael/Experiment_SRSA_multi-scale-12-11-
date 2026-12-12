"""Frozen time-resolution ensembles. No dataset names, labels, or held-out metrics enter inference."""
from pathlib import Path
import hashlib,sys,time
import numpy as np
from scipy.special import expit,logit
from scipy.ndimage import uniform_filter1d
from scale8 import BASE,W,SHA,REG,HERE,atomic
FACTORS=(2,4,16,32)
def run():
    import torch
    from shifted_attention.evaluation.inference import Predictor,starts
    torch.cuda.set_per_process_memory_fraction(.095)
    assert hashlib.sha256(W.read_bytes()).hexdigest()==SHA
    model=Predictor(W,'cuda')
    for r in sorted(REG,key=lambda row:row['n']*row['channels']):
        f=Path(r['file']).stem;dest=HERE/'views'/(f+'.npz')
        if dest.exists():continue
        x=np.load(BASE/'geometry'/(f+'.x.npy'),mmap_mode='r');n,c=x.shape;values={}
        for d in FACTORS:
            b=np.arange(0,n,d);end=np.minimum(b+d,n)
            v=(np.add.reduceat(x,b,axis=0,dtype=np.float64)/(end-b)[:,None]).astype('f4');s=np.zeros(len(v));h=np.zeros(len(v),'i4')
            for a in starts(len(v),2048,512):
                y=v[a:a+2048];z=model.window(y,np.arange(len(y),dtype='f8'),(np.zeros(c,'f4'),np.ones(c,'f4')))
                assert z['anomaly_valid'].all()
                s[a:a+len(y)]+=z['anomaly_logits'].reshape(-1);h[a:a+len(y)]+=1
            assert (h>0).all()
            values[str(d)]=s/h
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as fh:np.savez_compressed(fh,**values)
        tmp.replace(dest)
        print(f,flush=True)
def scores(slot,total):
    from shifted_attention.evaluation import tsad
    sys.path.insert(0,str(BASE));from metric_tiles import install;from intervals import install as ii
    _,metric=tsad.backend(Path('/data1/zhangchen/2026-11-26/benchmarks'),False,'official')
    install(False);ii(False)
    pending=REG[slot::total]
    while pending:
        later=[]
        for r in pending:
            f=Path(r['file']).stem;dest=HERE/'multires'/(f+'.json');p=HERE/'views'/(f+'.npz')
            if dest.exists():continue
            if not p.exists():later.append(r);continue
            n=r['n'];t=np.arange(n);z={}
            with np.load(BASE/'scores/16000'/(f+'.npz')) as h:
                assert str(h['sha'])==SHA and str(h['source'])==r['source_sha256']
                z[1]=logit(np.clip(h['score'],1e-15,1-1e-15))
            with np.load(p) as v:
                for d in (*FACTORS,8):
                    b=np.arange(0,n,d);end=np.minimum(b+d,n)
                    s=np.load(HERE/'scales'/(f+'.npy')) if d==8 else v[str(d)]
                    z[d]=np.interp(t,(b+end-1)*.5,s)
            y=np.load(BASE/'geometry'/(f+'.y.npy'));scores={}
            for group in [(1,2,4,8),(1,4,16,32),(1,8,32),(1,2,4,8,16,32)]:
                a=expit(np.mean([z[d] for d in group],axis=0))
                scores['_'.join(map(str,group))]=float(metric(y,a,r['period'])['VUS-PR'])
            atomic(dest,dict(file=r['file'],scores=scores))
        pending=later
        if pending:time.sleep(5)
if __name__=='__main__':
    if sys.argv[1]=='infer':run()
    else:scores(int(sys.argv[2]),int(sys.argv[3]))

