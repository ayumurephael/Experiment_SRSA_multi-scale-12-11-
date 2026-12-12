"""Check every report link and result, then exercise the packaged code in an isolated directory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import unquote,urlsplit
import zipfile
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from publish import HERE,REPORT
from portable_score import CACHE,evaluate

def links():
    tree=BeautifulSoup(REPORT.read_bytes(),"html.parser")
    ids=[tag["id"] for tag in tree.select("[id]")]
    assert len(ids)==len(set(ids))
    local=0
    for tag in tree.select("a[href]"):
        url=urlsplit(tag["href"])
        if url.scheme or url.netloc:continue
        if url.path:
            path=(REPORT.parent/unquote(url.path)).resolve()
            if not path.exists():raise FileNotFoundError(path)
            local+=1
        elif url.fragment:assert unquote(url.fragment) in ids
    assert len(tree.select("#all tbody tr"))==180 and len(tree.select("figure svg"))>=3
    return local

def values():
    matrix=pd.read_csv(HERE/"qualified-all-files.csv").set_index("file")
    index=pd.read_csv(HERE/"qualified-methods.csv")
    names=[row["file"] for row in json.loads((HERE/"eva.json").read_bytes())]
    assert list(matrix.index)==names and len(names)==len(set(names))==180
    assert index.method_id.is_unique and set(index.method_id)==set(matrix)-{"source","observed_f32_sha"}
    for r in index.itertuples(index=False):
        scores=matrix[r.method_id]
        assert scores.between(0,1).all() and scores.mean()>.4
        unique=matrix.groupby(["source","observed_f32_sha"])[r.method_id].mean()
        sites=unique.groupby(level=0).mean()
        assert len(unique)==164 and len(sites)==17
        np.testing.assert_allclose([r.file_mean_pct,r.distinct_164_mean_pct,r.source_equal_17_pct],
                                   100*np.array([scores.mean(),unique.mean(),sites.mean()]),rtol=0,atol=1e-12)
        for file,digest in zip(r.code.split(" | "),r.code_sha256.split(" | "),strict=True):
            assert hashlib.sha256((HERE/file).read_bytes()).hexdigest()==digest
        assert (HERE/r.result_artifact).exists()
    return len(index)

def isolated_archive():
    archive=HERE/"SRSA-16k-离线推理.zip"
    public=HERE.parent/"2026-12-06-srsa-tsbad-contribution/weights/srsa-256-step16000.pt"
    f="016_MSL_id_15_Sensor_tr_500_1st_780.csv"
    manifest=json.loads((HERE/"eva.json").read_bytes())
    row=next(row for row in manifest if row["file"]==f)
    raw=CACHE/"TSB-AD-M"/f
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==row["source_sha"]
    frame=pd.read_csv(raw).dropna()
    x=frame.drop(columns="Label").to_numpy("f4")
    with tempfile.TemporaryDirectory(prefix="srsa-published-") as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            expected=json.loads(z.read("manifest.json"))["files_sha256"]
            assert set(expected)|{"manifest.json"}==set(z.namelist())
            for filename,sha in expected.items():
                assert (root/filename).resolve().is_relative_to(root.resolve())
                assert hashlib.sha256(z.read(filename)).hexdigest()==sha
            z.extractall(root)
        np.save(root/"observations.npy",x)
        stem=Path(f).stem
        child="""from pathlib import Path
import sys,numpy as np,torch
root=Path.cwd();sys.path.insert(0,str(root))
torch.set_num_threads(2)
weights,tracks,stem=sys.argv[1:]
from predict_reference import main
import shifted_attention
assert Path(shifted_attention.__file__).is_relative_to(root)
sys.argv=['predict_reference.py','--weights',weights,'--observations','observations.npy','--reference-points','500','--fusion','fisher','--device','cpu','--output','reference.npy']
main()
from predict_portable import scores_from_views
x=np.load('observations.npy')
def view(matrix,d):
    assert matrix is x
    with np.load(Path(tracks)/(stem+'.'+str(d)+'.npz')) as r:return r['offline'],r['emissions'],r['causal']
np.save('portable.npy',scores_from_views(x,view,'offline-softplus'))
"""
        subprocess.run([sys.executable,"-I","-c",child,str(public),str(HERE/"logits/portable-eva"),stem],
                       cwd=root,check=True,capture_output=True,text=True,timeout=120,
                       env=dict(os.environ,PYTHONUTF8="1",PYTHONIOENCODING="utf-8"))
        ref=np.load(root/"reference.npy");p=np.load(root/"portable.npy")
        assert ref.shape==p.shape==(len(x),) and np.isfinite(ref).all() and np.isfinite(p).all()
        q=evaluate(frame.Label.to_numpy("uint8"),{"s":p},row["period"])["s"]
        target=pd.read_csv(HERE/"portable-operators/eva/per_file.csv").set_index("file").loc[f,"soft_union"]
        assert abs(q-target)<1e-10
    return dict(bundle_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),sample=f,points=len(x),
                isolated_cpu_reference_cli=True,archived_gpu_tracks_packaged_softplus_vus_pr_abs_error=abs(q-target))

if __name__=="__main__":
    record=dict(local_links=links(),qualified_methods=values(),formal_files=180,archive=isolated_archive(),
                html_sha256=hashlib.sha256(REPORT.read_bytes()).hexdigest())
    (HERE/"delivery-audit.json").write_text(json.dumps(record,indent=2),"utf8")
    print(json.dumps(record))
