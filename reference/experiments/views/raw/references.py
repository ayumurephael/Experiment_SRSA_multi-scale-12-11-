"""Fixed reference substitutions. Crossfit prediction has no access to the official prefix."""
import argparse,hashlib
from run import HERE,DEV,EXTERNAL,CACHE,OLD,FROZEN,data,normal_score,np,pd,Path,json,load,evaluate,ProcessPoolExecutor
from crossfit import model
from statistics_branch import scores

def process(job):
    name,mode,split=job;prefix=HERE/mode/split;prefix.mkdir(exist_ok=True,parents=True)
    dest=prefix/(Path(name).stem+'.npy')
    if not dest.exists():
        path=CACHE/'TSB-AD-M'/name
        sha=EXTERNAL[name]['source_sha'] if split=='dev' else data.INDEX[name]['source_sha256']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        x=pd.read_csv(path,usecols=lambda k:k!="Label").dropna().to_numpy(dtype='f4')
        if mode in ('crossfit','all'):z=model(x,mode=mode)
        elif mode=='online':
            from online import infer
            z=infer(x)
        elif mode in ('first10','first50'):
            fraction=.10 if mode=='first10' else .50
            z=normal_score(scores(x,max(1,int(len(x)*fraction)))['ensemble'])
        else:raise ValueError(mode)
        assert z.shape==(len(x),) and np.isfinite(z).all()
        tmp=dest.with_suffix('.part')
        with tmp.open('wb') as h:np.save(h,z)
        tmp.replace(dest)
    rec=dest.with_suffix('.json')
    if rec.exists():return
    # Labels enter only after the entire feature-only score vector is persisted.
    x,y,cut,base,dual,period,sha=load(name,split=='dev')
    z=np.load(dest);result=evaluate(y,dict(stat=z,hybrid=normal_score(dual)+z),period)
    record=dict(file=name,sha=sha,stat_sha=hashlib.sha256(z.tobytes()).hexdigest(),**result)
    rec.with_suffix('.tmp').write_text(json.dumps(record));rec.with_suffix('.tmp').replace(rec)
    print(mode,split,name,flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['crossfit','all','first10','first50','online']);a.add_argument('split',choices=['dev','eva']);a.add_argument('--jobs',type=int,default=3);args=a.parse_args()
    src=EXTERNAL if args.split=='dev' else data.INDEX
    # Memory-heavy long/numerous-channel files start early to avoid a long tail.
    names=sorted(src,key=lambda f:-int(src[f]['n'])*int(src[f]['channels'] if args.split=='dev' else len(src[f]['channels'])))
    with ProcessPoolExecutor(args.jobs) as pool:
        for _ in pool.map(process,[(f,args.mode,args.split) for f in names]):pass
    where=HERE/args.mode/args.split
    df=pd.DataFrame([json.loads((where/(Path(f).stem+'.json')).read_bytes()) for f in names])
    df.to_csv(where/'summary.csv',index=False);print(100*df[['stat','hybrid']].mean(),flush=True)
if __name__=='__main__':main()
