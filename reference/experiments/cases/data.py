from pathlib import Path
import hashlib,json,base64,gzip,csv
import numpy as np

OUT=Path(__file__).resolve().parent
RUNS=OUT.parents[1]
REPORT=RUNS/'2026-12-06-srsa-checkpoint-benchmarks'
CASES=REPORT/'cases'
BROWSER=json.loads((CASES/'case-browser.json').read_bytes())
INDEX={r["file"]:r for r in BROWSER["files"] if r["suite"]=="tsb"}
METRICS={r["file"]:{k:float(v) for k,v in r.items() if k not in {"file","Time"}} for r in csv.DictReader((RUNS/'2026-12-06-srsa-tsbad-contribution/verification/Multi_SRSA.csv').open(encoding="utf-8-sig"))}
BULK={r["file"]:r for r in csv.DictReader((REPORT/"tsad/per-series.csv").open(encoding="utf-8-sig")) if r["step"]=="16000"}

def decode(row,key):
    path=CASES/"data"/row["id"]/(key+".js")
    data=path.read_bytes().rstrip()
    assert data.endswith(b'");')
    raw=np.frombuffer(gzip.decompress(base64.b64decode(data.rsplit(b',"',1)[1][:-3],validate=True)),dtype="u1")
    values=np.frombuffer(raw.reshape(8,-1).T.tobytes(),dtype="<f8")
    check=json.loads((CASES/"checks"/(row["id"]+".json")).read_bytes())
    assert hashlib.sha256(values.tobytes()).hexdigest()==check["assets"][key]
    return values

def labels(row):
    y=np.zeros(row["n"],dtype=bool)
    for a,b in row["events"]:y[a:b]=True
    return y

def scores(filename):
    row=INDEX[filename]
    new,author=decode(row,"scores").reshape(2,row["n"])
    assert hashlib.sha256(new.tobytes()).hexdigest()==row["srsa_score_sha256"]
    return new,labels(row),author

def channel(filename,channel_index=0):
    row=INDEX[filename]
    return decode(row,f"v{channel_index}"),row["channels"][channel_index]

def source_rows(row):
    rows=np.arange(row["n"])
    for k,(i,first) in enumerate(row["row_runs"]):
        stop=row["row_runs"][k+1][0] if k+1<len(row["row_runs"]) else row["n"]
        rows[i:stop]+=first-i
    return rows

if __name__=="__main__":
    assert len(METRICS)==len(INDEX)==len(BULK)==180
    assert set(METRICS)==set(INDEX)==set(BULK)
    out=[]
    for f,row in INDEX.items():
        new,y,author=scores(f); raw,c=channel(f); axis=source_rows(row)
        assert len(new)==len(raw)==len(axis) and (np.diff(axis)>0).all()
        assert METRICS[f]["VUS-PR"]==row["srsa_vus_pr"] and BULK[f]["source_sha256"]==row["source_sha256"]
        out.append(dict(id=row["id"],file=f,dataset=row["dataset"],n=row["n"],channels=len(row["channels"]),events=len(row["events"]),positive=int(y.sum()),prefix=row["prefix"],sha256=row["source_sha256"],score_sha256=row["srsa_score_sha256"],**METRICS[f]))
    with (OUT/"metrics.csv").open("w",encoding="utf8",newline="") as s:
        w=csv.DictWriter(s,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print(len(out),"aligned",len(set(r['dataset'] for r in out)),"sources",next(r for r in out if r["id"]=="c138"))
