"""Audit public results by filename and source. No scores are selected or combined."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

RUN = Path(__file__).resolve().parent
CONTRIB = RUN.parent / "2026-12-06-srsa-tsbad-contribution"
OFFICIAL = CONTRIB / "upstream-snapshot" / "benchmark_exp" / "leaderboard_results"
FILES = {
    "SRSA 16k": (CONTRIB/"verification"/"Multi_SRSA.csv", "VUS-PR"),
    "CHARM(kNN)": (OFFICIAL/"CHARM_multi_mergedTable_VUS-PR.csv", "CHARM_kNN"),
    "CHARM(ZS)": (OFFICIAL/"CHARM_multi_mergedTable_VUS-PR.csv", "CHARM_ZS"),
    "AxonAD": (OFFICIAL/"Multi_AxonAD.csv", "AxonAD"),
    "StreamVAE": (OFFICIAL/"Multi_StreamVAE.csv", "StreamVAE"),
    "TSPulse(FT)": (OFFICIAL/"Multi_TSPulse.csv", "TSPulse (FT)"),
    "TSPulse(ZS)": (OFFICIAL/"Multi_TSPulse.csv", "TSPulse (ZS)"),
    "xLSTMAD": (OFFICIAL/"Multi_xLSTMAD.csv", "VUS-PR"),
}

def load(path, field):
    scores = {}
    for row in csv.DictReader(path.open(encoding="utf-8-sig",newline="")):
        name = row["file"].strip().removesuffix(".csv")
        if name in scores:
            raise ValueError(f"Duplicate file {name} in {path}")
        value = float(row[field])
        if math.isfinite(value):
            assert 0 <= value <= 1
            scores[name] = value
    return scores

def main():
    scores = {k:load(*v) for k,v in FILES.items()}
    anchor = scores["SRSA 16k"]
    assert len(anchor) == 180
    def dataset(name):
        return name.split("_id_")[0].split("_",1)[1]
    groups = defaultdict(set)
    for name in anchor:
        groups[dataset(name)].add(name)
    results = {}
    for group,names in [("ALL",set(anchor)),*sorted(groups.items())]:
        rows = {}
        for model, values in scores.items():
            matched = sorted(names & values.keys())
            if not matched:
                rows[model] = {"n":0}
                continue
            ds = [100*(values[i] - anchor[i]) for i in matched]
            rows[model] = dict(n=len(matched), mean=100*mean(values[i] for i in matched),
                               paired_delta_pp=mean(ds), anchor_paired_mean=100*mean(anchor[i] for i in matched),
                               wins=sum(x>0 for x in ds), losses=sum(x<0 for x in ds),
                               net_contribution_pp=sum(ds)/len(anchor))
        results[group] = rows
    inputs = {k:dict(path=str(f.relative_to(CONTRIB)),field=col,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                     matched=len(vals.keys() & anchor.keys()), outside=len(vals.keys()-anchor.keys()),
                     missing=sorted(anchor.keys()-vals.keys()))
              for (k,(f,col)),vals in zip(FILES.items(),scores.values(),strict=True)}
    (RUN/"source_comparison.json").write_text(json.dumps(dict(inputs=inputs,groups=results),indent=2,
                                                        ensure_ascii=False)+"\n",encoding="utf-8")
    print("group n"," | ".join(scores))
    for group, rows in results.items():
        print(group,rows["SRSA 16k"]["n"]," | ".join(
            str(round(v["mean"],2))+"("+str(v["n"])+")" if v["n"] else "—" for v in rows.values()))
    for k,v in inputs.items():
        print(k, v["matched"], v["outside"])

if __name__=="__main__":
    main()
