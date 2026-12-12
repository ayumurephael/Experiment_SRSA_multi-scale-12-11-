"""Index all eligible methods, retaining their observation requirements and primary evidence."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
from positive_statistics import build as statistical_rows
from publish import HERE

STAT_CODE={"raw/reference-controls-per-file.csv":"raw/references.py",
           "raw/eva.csv":"raw/run.py","raw/invariant/eva.csv":"raw/invariant_transfer.py",
           "raw/six_transfer.csv":"raw/six_transfer.py","raw/copula/eva.csv":"raw/copula_transfer.py"}

def stat_code(path):
    if path in STAT_CODE:return STAT_CODE[path]
    if path.startswith(("raw/portable-fisher/eva/1/","raw/portable-fisher/eva/1-8/")):return "raw/fisher_compact_views.py"
    if path.startswith("raw/portable-fisher/"):return "raw/portable_fisher.py"
    if path.startswith("raw/median_blocks/"):return "median_blocks.py"
    if path.startswith("median-results/"):return "median_mix.py"
    raise ValueError(path)

def export(portable,vectors):
    files=[r["file"] for r in json.loads((HERE/"eva.json").read_bytes())]
    audit=pd.read_csv(HERE/"audit_generalization.csv").query("split=='eva'").set_index("file").loc[files]
    assert len(files)==180 and audit.observed_f32_sha.nunique()==164 and audit.source.nunique()==17
    original=pd.read_csv(HERE/"raw/eva.csv").set_index("file").loc[files].base
    groups=["source","observed_f32_sha"]
    index=[]
    out=audit[groups].copy()
    nonprefix=[]
    def add(group,label,values,code,evidence,field):
        a=pd.Series(values,index=files,dtype="float64")
        if a.isna().any() or not a.between(0,1).all() or a.mean()<=.40:raise ValueError(label)
        for path in [*code,evidence]:
            if not (HERE/path).exists():raise FileNotFoundError(path)
        method="m_"+sha256((group+"|"+label).encode()).hexdigest()[:10]
        if method in out:raise ValueError(label)
        out[method]=a
        unique=out.groupby(groups)[method].mean()
        assert len(unique)==164
        index.append(dict(method_id=method,input_condition=group,method=label,
                      files=len(a),file_mean_pct=a.mean()*100,delta_original_pp=(a-original).mean()*100,
                      distinct_164_mean_pct=unique.mean()*100,source_equal_17_pct=unique.groupby(level=0).mean().mean()*100,
                      code=" | ".join(code),result_artifact=evidence,result_key_or_selector=field,
                      code_sha256=" | ".join(sha256((HERE/path).read_bytes()).hexdigest() for path in code)))
    for row in portable:
        group="无指定段，"+row["group"]
        add(group,row["name"],vectors[row["name"]],row["code_paths"],row["proof"],row["field"])
        if row["group"]=="整段离线":nonprefix.append(np.asarray(vectors[row["name"]]))
    statistics=[]
    statistical_rows(statistics)
    for row in statistics:
        if row["group"]=="无指定段" and not row["name"].startswith("前 10%"):
            if not any(np.allclose(row["values"].to_numpy(),v,atol=1e-10,rtol=0) for v in nonprefix):
                raise ValueError("unindexed alternate receipt "+row["name"])
            continue
        code=stat_code(row["reference"])
        group=row["group"] if row["group"]!="无指定段" else "只用观测，取前 10% 建库"
        add(group,row["name"],row["values"],[code],row["reference"],row["field"])
    for row in json.loads((HERE/"positive_views.json").read_bytes())["methods"]:
        add("指定段归一化",row["name"],pd.Series(row["per_file"]),row["code"],row["receipt_dir"],row["receipt_key"])
    study="../2026-12-11-srsa-experiment3/"
    extension=HERE/study/"catalog_additions.json"
    if extension.is_file():
        for row in json.loads(extension.read_bytes()):
            artifact=study+row["evidence"]
            values=pd.read_csv(HERE/artifact).set_index("file").loc[files,row["field"]]
            add("无指定段，整段离线",row["method"],values,[study+c for c in row["code"]],artifact,row["field"])
    index=pd.DataFrame(index).sort_values(["input_condition","file_mean_pct"],ascending=[True,False])
    index.to_csv(HERE/"qualified-methods.csv",index=False,encoding="utf-8-sig")
    out.index.name="file"
    out.to_csv(HERE/"qualified-all-files.csv",encoding="utf-8-sig")
    return index,out
