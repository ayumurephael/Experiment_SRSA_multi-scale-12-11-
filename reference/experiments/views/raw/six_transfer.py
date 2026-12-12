"""Frozen transfer protocol, fixed before evaluating the six-scale statistical fusion.

All 180 Eva-M files. Frozen 16k, archive scales exactly 1/2/4/8/16/32;
arithmetic mean of aligned logits, then sigmoid. Each of the two statistical
banks (known calibration prefix; held-out contiguous fivefold) is combined
with the model separately using the development-locked G(model)+G(stat), with
unit coefficients, across every file and source. No search or source-adaptive
selection. Rebuild and compare both 1/8 fusions against their previous receipts.
Report file macro, unique-observation macro, equally weighted source macro,
and leave-one-source-out range of the file macro as descriptive sensitivity.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from run import HERE, OLD, DEV, load, evaluate, normal_score, data
from statistics_branch import scores as statistics_scores

SCALES = (1, 2, 4, 8, 16, 32)
PARENTS = HERE.parent
COLS = ("native", "two", "six", "two_prefix", "two_crossfit", "six_prefix", "six_crossfit")
TITLES = ("原始 16k", "1/8", "六尺度", "1/8 + 前缀统计", "1/8 + 五折统计", "六尺度 + 前缀统计", "六尺度 + 五折统计")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one_file(name):
    stem = Path(name).stem
    observed, labels, cut, original, dual, period, source = load(name, False)
    n = len(labels)
    paths = {
        "native_sha": HERE / "native-cloud" / (stem + ".npz"),
        "scale8_sha": OLD / "scale8/scales" / (stem + ".npy"),
        "archived_sha": PARENTS / "archived-logits" / (stem + ".npz"),
        "prefix_score_sha": HERE / "locked-statistics" / (stem + ".npy"),
        "crossfit_score_sha": HERE / "crossfit/eva" / (stem + ".npy"),
    }
    with np.load(paths["archived_sha"], allow_pickle=False) as arc:
        if set(arc.files) != {"2", "4", "16", "32"}:
            raise ValueError((name, arc.files))
        tracks = [logit(np.clip(original, 1.e-15, 1-1.e-15))]
        for d in SCALES[1:]:
            values = np.load(paths["scale8_sha"]) if d == 8 else arc[str(d)]
            start = np.arange(0,n,d)
            end = np.minimum(n,start+d)
            if len(values)!=len(start) or not np.isfinite(values).all():
                raise ValueError((name,d))
            tracks.append(np.interp(np.arange(n), (start+end-1)*.5, values))
    six = expit(np.mean(tracks,axis=0))
    rebuilt_two = expit(.5*(tracks[0]+tracks[3]))
    np.testing.assert_array_equal(rebuilt_two, dual)
    # Recompute the locked statistic in float64: a second rank transformation of
    # an exported float32 score can merge genuinely distinct near-tied ranks.
    prefix = normal_score(statistics_scores(observed,cut)["ensemble"])
    cached_prefix = np.load(paths["prefix_score_sha"], allow_pickle=False)
    if np.max(np.abs(prefix-cached_prefix))>1.e-3:
        raise ValueError((name, "unexpected disagreement with archived prefix statistic"))
    cross = np.load(paths["crossfit_score_sha"],allow_pickle=False)
    for t in (prefix,cross):
        if t.shape!=(n,) or not np.isfinite(t).all():
            raise ValueError(name)
    xs = json.loads((HERE/"crossfit/eva"/(stem+".json")).read_bytes())
    assert xs["sha"] == source and hashlib.sha256(cross.tobytes()).hexdigest() == xs["stat_sha"]
    prev = json.loads((HERE/"eva"/(stem+".json")).read_bytes())
    assert prev["source_sha256"] == source and prev["origin"] == "cloud-16k-f64-ranks"
    z2, z6 = normal_score(rebuilt_two), normal_score(six)
    scores = dict(native=original, two=rebuilt_two, six=six, two_prefix=z2+prefix,
                  two_crossfit=z2+cross, six_prefix=z6+prefix, six_crossfit=z6+cross)
    met = evaluate(labels, scores, period)
    hist_six = json.loads((OLD/"scale8/multires"/(stem+".json")).read_bytes())["scores"]["1_2_4_8_16_32"]
    historical = dict(native=prev["base"], two=prev["dual"], six=hist_six,
                      two_prefix=prev["ensemble@1"], two_crossfit=xs["hybrid"])
    parity = {key: abs(met[key]-value) for key,value in historical.items()}
    if max(v for k,v in parity.items() if k!="two_prefix") > 1.e-8 or parity["two_prefix"]>1.e-3:
        raise ValueError((name,parity))
    return dict(file=name, dataset=data.INDEX[name]["dataset"], source_sha256=source,
                n=n, period=period, **met,
                **{"parity_"+k:v for k,v in parity.items()}, **{k:file_hash(p) for k,p in paths.items()})


def table(head, rows):
    def cell(tag,x):return f"<{tag}>{escape(str(x))}</{tag}>"
    h="".join(cell("th",v) for v in head)
    b="".join("<tr>"+"".join(cell("td",x) for x in row)+"</tr>" for row in rows)
    return f'<div style="overflow:auto"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def summarize(df):
    source = df.groupby("dataset")[list(COLS)].mean()
    uniq = df.groupby("observed_f32_sha")[list(COLS)].mean()
    means = dict(file_macro=(100*df[list(COLS)].mean()).to_dict(), unique_macro=(100*uniq.mean()).to_dict(),
                 source_macro=(100*source.mean()).to_dict())
    sensitivity={}
    for key in ["six_prefix", "six_crossfit"]:
        diff = 100*(df[key]-df.six)
        per_source = diff.groupby(df.dataset).mean()
        leave = {d:float(diff[df.dataset!=d].mean()) for d in source.index}
        sensitivity[key] = dict(versus="six", file_gain=float(diff.mean()),
            unique_gain=float(diff.groupby(df.observed_f32_sha).mean().mean()), source_gain=float(per_source.mean()),
            file_wlt=[int((diff>1.e-7).sum()),int((diff< -1.e-7).sum()),int((abs(diff)<=1.e-7).sum())],
            sources_wlt=[int((per_source>1.e-7).sum()),int((per_source< -1.e-7).sum()),int((abs(per_source)<=1.e-7).sum())],
            omit_source_gain_pp=leave, paired_6_vs_2_gain=float((df[key]-df[key.replace("six","two")]).mean()*100))
    return means,sensitivity,source


def main():
    lock=json.loads((HERE/"lock.json").read_bytes())
    assert lock["name"]=="ensemble@1" and len(lock["cases"])==12
    assert len(data.INDEX)==180 and set(lock["cases"]).isdisjoint(data.INDEX)
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(one_file, sorted(data.INDEX,key=lambda f:-data.INDEX[f]["n"])))
    df=pd.DataFrame(rows)
    audit=pd.read_csv(PARENTS/"audit_generalization.csv")
    df=df.merge(audit.loc[audit.split=="eva",["file","source_sha256","observed_f32_sha"]],
                on=["file","source_sha256"],validate="one_to_one").sort_values("file")
    assert len(df)==180 and df.file.is_unique and df.observed_f32_sha.nunique()==164
    means, sensitivity, source=summarize(df)
    counts=df.dataset.value_counts()
    par={k[7:]:float(df[k].max()) for k in df if k.startswith("parity_")}
    outputs=dict(unit="VUS-PR %; deltas in percentage points", file_count=len(df), source_count=len(source),
                 distinct_observations=df.observed_f32_sha.nunique(), checkpoint=DEV["model"],
                 scales=SCALES, code_sha256=file_hash(Path(__file__)), dev_lock_sha256=file_hash(HERE/"lock.json"),
                 score_scale=means, versus_six=sensitivity, previous_result_max_abs_error_raw=par,
                 sources_pp=(100*source).to_dict("index"))
    df.to_csv(HERE/"six_transfer.csv",index=False,encoding="utf-8-sig")
    (HERE/"six_transfer.json").write_text(json.dumps(outputs,indent=2,ensure_ascii=False,allow_nan=False),"utf8")
    hdr=["汇总口径"]+[k+" ↑" for k in TITLES]
    main_table=table(hdr,[[title]+[f"{means[key][k]:.3f}" for k in COLS] for key,title in (
        ("file_macro","官方 180 个文件等权"),("unique_macro","164 个不同观测矩阵等权"),("source_macro","17 个来源等权"))])
    stats=[]
    for tag,title in [("six_prefix","前缀统计"),("six_crossfit","五折统计")]:
        s=sensitivity[tag];leave=s["omit_source_gain_pp"]
        stats.append([title, f'{s["file_gain"]:+.3f}', f'{s["unique_gain"]:+.3f}', f'{s["source_gain"]:+.3f}',
                      " / ".join(map(str,s["file_wlt"])), " / ".join(map(str,s["sources_wlt"])),
                      f'{min(leave.values()):+.3f} ～ {max(leave.values()):+.3f}', f'{s["paired_6_vs_2_gain"]:+.3f}'])
    robust=table(["统计库","相对六尺度 Δ ↑","观测等权 Δ ↑","来源等权 Δ ↑","文件升/降/平","来源升/降/平",
                  "逐次留出一个来源的 Δ 范围","相对同统计库双尺度 Δ ↑"],stats)
    detail=table(["数据来源","文件数"]+[s+" ↑" for s in TITLES[1:]],
                 [[k,int(counts[k])]+[f'{100*row[c]:.3f}' for c in COLS[1:]] for k,row in source.iterrows()])
    start="../2026-12-11-srsa-vuspr/raw/"
    section=f"""<section id="six-transfer"><h2>同一统计证据能否迁移到六个模型尺度？</h2>
<p>在双尺度开发阶段选定三组统计描述、等权融合后，固定模型尺度 1、2、4、8、16、32，模型窗仍为 2048/512。对每条文件，从云端原始分数、八倍尺度和四个其余尺度的原始压缩 logit 重建。粗尺度按实际池化块中心线性插值，两端取最近值，六条 logit 等权平均后取 sigmoid。单个文件内将模型分数和统计分数分别变换为 G(s) = Φ⁻¹((平均并列秩−0.5)/T)，在两种统计库实验中分别等权相加。实验全程沿用同一配置。</p>
{main_table}
<p>前缀统计库使用给定参考段的完整窗。五折统计库将序列等分成五个连续块，各块仅向相隔至少一窗宽的其他块取参考；同一文件后续观测可以进入其参考库。五折分支本身只接收观测，但这里的六尺度神经分数沿用含参考前缀归一化的模型档案，因此组合仍需要参考段，两个组合均适用于离线检测。</p>
{robust}<p>Δ 的单位为 VUS-PR 百分点。164 组等权先在完全相同的观测矩阵内平均，再对组取均值；来源等权先在每个来源内部平均。逐次留出一个来源的范围描述来源组成变化的敏感性。不同矩阵仍可能来自同一设备或有部分时段重叠。</p>
<details><summary>分别查看全部 17 个来源</summary>{detail}</details>
<p>复算原模型、双尺度、六尺度和两个双尺度统计组合的逐文件历史 VUS-PR，最大绝对误差 {max(par.values()):.3g}（0–1 单位）。<a href="{start}six_transfer.py">复算代码与冻结协议</a> · <a href="{start}six_transfer.csv">逐文件指标及输入指纹</a> · <a href="{start}six_transfer.json">汇总与来源稳健性</a> · <a href="{start}lock.json">开发选择</a>。</p></section>"""
    (HERE/"six_transfer.html").write_text(section,"utf8")
    print(json.dumps(dict(means=means,sensitivity={k:{a:b for a,b in v.items() if a!="omit_source_gain_pp"} for k,v in sensitivity.items()},parity=par)))

if __name__=="__main__":main()
