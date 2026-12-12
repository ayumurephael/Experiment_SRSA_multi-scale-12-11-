import argparse,hashlib,io,json,pathlib,shlex,sys,tarfile
import paramiko
from nodes import access_module
here=pathlib.Path(__file__).resolve().parent
files=['remote_ablation.py','statistics_branch.py','crossfit.py']
sha=hashlib.sha256(b''.join((here/f).read_bytes() for f in files)).hexdigest()
dst='/data1/zhangchen/2026-12-11/srsa-reference-ablation/'+sha[:14]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['start','get']);args=parser.parse_args()
    ip,pw=access_module.access()
    with paramiko.SSHClient() as client:
        client.load_host_keys(str(pathlib.Path.home()/'.ssh'/'known_hosts'))
        client.connect(ip,port=2227,username='zhangchen',password=pw,allow_agent=False,look_for_keys=False,timeout=8)
        def execute(cmd):
            _,out,err=client.exec_command(cmd,timeout=30)
            msg=out.read().decode()+err.read().decode();code=out.channel.recv_exit_status()
            if code:raise RuntimeError(msg)
            return msg
        if args.action=='start':
            execute('mkdir -p '+dst)
            with client.open_sftp() as ftp:
                for f in files:ftp.put(str(here/f),dst+'/'+f)
            command='cd '+dst+'; source /home/zhangchen/2026-11-26/research-platform/env.sh; export CUDA_VISIBLE_DEVICES="" PYTHONPATH=/data1/zhangchen/2026-11-26/vendor; nice -n 14 python3 -u remote_ablation.py 5 >log 2>&1; echo $? >exit'
            print(execute('tmux new-session -d -s raw_ref_'+sha[:10]+' '+shlex.quote('bash -c '+shlex.quote(command))))
        else:
            print(execute('cd '+dst+' && date -u && tail -3 log && (cat exit 2>/dev/null || true) && (ls ablation-score-receipts/*.json 2>/dev/null | wc -l) && ps -u zhangchen -o pid,ppid,stat,%cpu,%mem,etime,comm,args | grep "[r]emote_ablation.py" | cut -c1-145 | head -8'))
            with client.open_sftp() as ftp:
                try:e=ftp.open(dst+'/exit').read().strip()
                except FileNotFoundError:return
                if e!=b'0':raise RuntimeError(execute('cd '+dst+' && tail -20 log'))
            _,so,_=client.exec_command('cd '+dst+'/ablation-score-receipts && tar cf - -- *.json')
            folder=here/'reference-ablations';folder.mkdir(exist_ok=True)
            with tarfile.open(fileobj=so,mode='r|*') as reader:
                for m in reader:
                    if not m.isfile() or pathlib.Path(m.name).name!=m.name or not m.name.endswith('.json'):raise ValueError(m.name)
                    (folder/m.name).write_bytes(reader.extractfile(m).read())
            assert so.channel.recv_exit_status()==0
        (here/'ablation-deployment.json').write_text(json.dumps(dict(sha=sha,cloud=dst,port=2227)))
if __name__=='__main__':main()
