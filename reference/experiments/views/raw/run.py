"""Choose the shared configuration on the independent development files, then score Eva."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,hashlib,json,re,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from statistics_branch import scores,normal_score,BRANCHES

HERE=Path(__file__).resolve().parent
RUNS=HERE.parents[1]
OLD=RUNS/'2026-12-10-acer-tsb-target'
FROZEN=OLD/'frozen'
sys.path.insert(0,str(FROZEN))
from experiment import CACHE,data,evaluate
DEV=json.loads((FROZEN/'tuning-registry.json').read_bytes())
EXTERNAL={x['file']:x for x in DEV['cases']}
WEIGHTS=(.25,.5,1.)

def load(f,dev):
    stem=Path(f).stem
    source=CACHE/'TSB-AD-M'/f
    df=pd.read_csv(source).dropna()
    y=df.Label.to_numpy(dtype=np.uint8);x=df.iloc[:,:-1].to_numpy(dtype=np.float32)
    r=EXTERNAL[f] if dev else data.INDEX[f]
    src_sha=r['source_sha' if dev else 'source_sha256']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==src_sha
    cut=min(len(y),int(re.search(r'_tr_(\d+)_',f)[1]))
    if dev:
        slow=HERE/'dev8'/(stem+'.npy')
        with np.load(FROZEN/'dev-scores'/(stem+'.npz')) as a:
            base=a['score'];assert str(a['model'])==DEV['model'] and str(a['source'])==src_sha
        period=r['period']
    else:
        slow=OLD/'scale8'/'scales'/(stem+'.npy')
        with np.load(HERE/'native-cloud'/(stem+'.npz')) as a:
            base=a['score'];assert str(a['sha'])==DEV['model'] and str(a['source'])==src_sha
        assert np.array_equal(y,data.labels(r))
        period=int(data.BULK[f]['period'])
    a=np.arange(0,len(y),8);b=np.minimum(a+8,len(y))
    z=np.interp(np.arange(len(y)),(a+b-1)*.5,np.load(slow))
    dual=expit(.5*(logit(np.clip(base,1e-15,1-1e-15))+z))
    return x,y,cut,base,dual,period,src_sha

def process(pair):
    f,dev=pair; mode='dev' if dev else 'eva'
    dest=HERE/mode/(Path(f).stem+'.json')
    if dest.exists() and (dev or json.loads(dest.read_bytes()).get('origin')=='cloud-16k-f64-ranks'):return
    chosen=None if dev else json.loads((HERE/'lock.json').read_bytes())['name']
    x,y,cut,base,dual,period,source=load(f,dev)
    cache=HERE/'locked-statistics'/(Path(f).stem+'.npy')
    if not dev and cache.is_file() and chosen=='ensemble@1':
        branch={'ensemble':np.load(cache).astype(np.float64)}
    else:branch=scores(x,cut)
    q=normal_score(dual)
    candidates={'base':base,'dual':dual}
    for name in branch:
        aux=normal_score(branch[name])
        for weight in WEIGHTS:
            tag=f'{name}@{weight:g}'
            if dev or chosen==tag:
                candidates[tag]=q+weight*aux
                if not dev or weight==WEIGHTS[0]:candidates['standalone_'+name]=aux
                if not dev:
                    cache.parent.mkdir(exist_ok=True)
                    np.save(cache,aux.astype('f4'))
    met=evaluate(y,candidates,period)
    if dev:
        expected=json.loads((OLD/'scale8/dev9'/(Path(f).stem+'.json')).read_bytes())['mix']['VUS-PR']
    else:expected=json.loads((OLD/'scale8/results'/(Path(f).stem+'.json')).read_bytes())['mix']
    assert abs(expected-met['dual'])<1e-8,(expected,met['dual'])
    result=dict(file=f,source_sha256=source,dataset=f.split('_')[1],period=period,origin='tuning-16k' if dev else 'cloud-16k-f64-ranks',**met)
    dest.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False),'utf8');dest.with_suffix('.tmp').replace(dest)
    print(f,round(met['dual'],5),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['dev','eva']);parser.add_argument('--jobs',type=int,default=3);args=parser.parse_args()
    dev=args.mode=='dev'
    target=HERE/args.mode;target.mkdir(exist_ok=True)
    files=list(EXTERNAL if dev else data.INDEX)
    assert not(set(EXTERNAL)&set(data.INDEX)) and len(EXTERNAL)==12 and len(data.INDEX)==180
    with ProcessPoolExecutor(args.jobs) as pool:
        for _ in pool.map(process,[(f,dev) for f in files]):pass
    df=pd.DataFrame([json.loads((target/(Path(f).stem+'.json')).read_bytes()) for f in files])
    df.to_csv(HERE/(args.mode+'.csv'),index=False)
    if dev:
        means=df[[k for k in df if '@' in k]].mean()
        name=means.idxmax()
        (HERE/'lock.json').write_text(json.dumps(dict(name=name,policy='max dev12 file-macro VUS-PR across 4 statistics branches and 3 fixed weights; first candidate on exact tie; single frozen choice on Eva',cases=files,values=means.to_dict(),native=df.base.mean(),dual=df.dual.mean(),code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'statistics_branch.py']}),indent=2),'utf8')
        print(means.to_dict(),name,df.dual.mean(),flush=True)
    else:
        chosen=json.loads((HERE/'lock.json').read_bytes())['name']
        print(df[['base','dual',chosen]].mean().to_dict(),flush=True)
        print(df.groupby('dataset')[['base','dual',chosen]].mean())

if __name__=='__main__':main()
