"""Apply the development-locked tail rule to native-only and native-plus-eight views."""
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
from portable_fisher import HERE,ROOT,OUT,DEV,VERSIONS,atomic,digest,json,one_file,pd,write_json

def main():
    lock=json.loads((HERE/"copula/dev-summary.json").read_bytes())
    assert lock["n"]==12 and lock["chosen"]=="fisher"
    versions={str(p.relative_to(ROOT)):digest(p) for p in [*VERSIONS,Path(__file__)]}
    for split in ("dev","eva"):
        source=json.loads((ROOT/(split+".json")).read_bytes())
        expected=12 if split=="dev" else 180
        assert len(source)==len({row["file"] for row in source})==expected
        for scales in [(1,),(1,8)]:
            folder=OUT/split/"-".join(map(str,scales));folder.mkdir(parents=True,exist_ok=True)
            with ProcessPoolExecutor(2) as pool:
                completed=list(pool.map(one_file,[(row,split,scales,versions) for row in source]))
            if any(r is None for r in completed):raise RuntimeError("missing observations")
            frame=pd.DataFrame([dict(file=r["file"],source_sha=r["source_sha"],**r["values"]) for r in completed])
            values=list(completed[0]["values"]);means=(100*frame[values].mean()).to_dict()
            atomic(folder/"per_file.csv",frame.to_csv(index=False))
            write_json(folder/"summary.json",dict(count=expected,scales=scales,checkpoint_sha=DEV["model"],
                       complete=True,means_pct=means,version=versions,selection="untuned transfer of the existing Tuning-M Fisher rule"))
            print(split,scales,means,flush=True)

if __name__=="__main__":main()
