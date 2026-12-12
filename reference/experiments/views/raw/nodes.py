from concurrent.futures import ThreadPoolExecutor
import json, sys,tarfile
from pathlib import Path
from argparse import ArgumentParser
import paramiko

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'2026-12-08-srsa-comparison/restart'))
import survey_nodes as access_module
command = """hostname; env -u LD_LIBRARY_PATH nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv,noheader,nounits
for p in /data1/zhangchen/2026-12-10/srsa16-scale8/dev8 /data1/zhangchen/2026-12-06/srsa-checkpoint-benchmarks/tsad/geometry /data1/zhangchen/2026-12-05/fast-production/srsa-guarded-v1/checkpoints/seed-17/step-016000.pt; do test -r "$p" && echo "readable $p"; done"""

def main():
    parser=ArgumentParser();parser.add_argument('--fetch',type=int,choices=[2226,2227,2229]);parser.add_argument('--audit-scores',action='store_true');parser.add_argument('--all-scores',action='store_true');arg=parser.parse_args()
    ip,pw=access_module.access()
    if arg.fetch:
        with paramiko.SSHClient() as client:
            client.load_host_keys(str(Path.home()/'.ssh'/'known_hosts'))
            client.connect(ip,port=arg.fetch,username='zhangchen',password=pw,allow_agent=False,look_for_keys=False,timeout=8)
            if arg.all_scores:
                import shutil
                dest=here/'native-cloud';dest.mkdir(exist_ok=True)
                src='/data1/zhangchen/2026-12-06/srsa-checkpoint-benchmarks/tsad/scores/16000'
                si,so,se=client.exec_command('cd '+src+' && tar cf - -- *.npz')
                with tarfile.open(fileobj=so,mode='r|*') as reader:
                    for m in reader:
                        if not m.isfile() or Path(m.name).name!=m.name or not m.name.endswith('.npz'):raise ValueError('bad entry')
                        tmp=dest/(m.name+'.part')
                        with tmp.open('wb') as out:shutil.copyfileobj(reader.extractfile(m),out)
                        tmp.replace(dest/m.name)
                assert so.channel.recv_exit_status()==0
                print('downloaded',len(list(dest.glob('*.npz'))))
                return
            with client.open_sftp() as ftp:
                src='/data1/zhangchen/2026-12-10/srsa16-scale8/dev8'
                dest=here/'dev8'; dest.mkdir(exist_ok=True)
                if arg.audit_scores:
                    src='/data1/zhangchen/2026-12-06/srsa-checkpoint-benchmarks/tsad/scores/16000'
                    dest=here/'score-audit';dest.mkdir(exist_ok=True)
                    for f in ftp.listdir(src):
                        if f.startswith('116_TAO_') and f.endswith('.npz') and Path(f).name==f:ftp.get(src+'/'+f,str(dest/f))
                    return
                for p in ftp.listdir(src):
                    if p.endswith('.npy') and Path(p).name==p:ftp.get(src+'/'+p,str(dest/p))
                print(len(list(dest.glob('*.npy'))))
        return
    access_module.COMMAND=command
    with ThreadPoolExecutor(3) as pool:r=list(pool.map(lambda p:access_module.survey(p,ip,pw),[2226,2227,2229]))
    (here/'nodes.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,ensure_ascii=False))
if __name__=='__main__':main()
