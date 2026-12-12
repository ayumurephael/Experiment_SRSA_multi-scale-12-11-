"""Recompute the fixed-16k multiresolution tables from per-file TSB-AD receipts.

The HTML fragment is designed for inclusion in the existing 2026-12-10 report.
Reads only archived receipts, never selects a detector by test label.
"""
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
ARCHIVE = RUNS / "2026-12-10-acer-tsb-target"
MODEL_SHA = "a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def json_by_file(folder):
    rows = {}
    for path in folder.glob("*.json"):
        rec = json.loads(path.read_bytes())
        if path.stem != Path(rec["file"]).stem or rec["file"] in rows:
            raise ValueError(f"Ambiguous file receipt {path}")
        rows[rec["file"]] = rec
    return rows


def collect():
    frozen = csv_rows(ARCHIVE / "frozen/final-per-file.csv")
    base = {r["file"]: r for r in csv_rows(
        RUNS / "2026-12-06-srsa-checkpoint-benchmarks/tsad/per-series.csv") if r["step"] == "16000"}
    public = {r["file"]: r for r in csv_rows(
        RUNS / "2026-12-06-srsa-tsbad-contribution/verification/Multi_SRSA.csv")}
    dual = json_by_file(ARCHIVE / "scale8/results")
    six = json_by_file(ARCHIVE / "scale8/multires")
    files = {r["file"] for r in frozen}
    assert len(frozen) == len(files) == 180
    assert files == set(base) == set(public) == set(dual) == set(six)
    eva = []
    for old in frozen:
        f = old["file"]
        rec = base[f]
        assert rec["checkpoint_sha256"] == dual[f]["checkpoint_sha256"] == MODEL_SHA
        assert dual[f]["sha256"] == rec["source_sha256"]
        assert old["dataset"] == rec["dataset"]
        # The older sweep and official rerun differ slightly on TAO. Use the official
        # rerun everywhere; it agrees with the independent archived native receipt.
        assert abs(float(public[f]["VUS-PR"]) - float(old["native"])) < 1e-9
        scores = 100 * np.array([float(public[f]["VUS-PR"]), dual[f]["mix"], six[f]["scores"]["1_2_4_8_16_32"]])
        assert np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 100).all()
        eva.append(dict(file=f, group=old["cluster"], source=rec["dataset"], scores=scores))
    dev = json_by_file(ARCHIVE / "scale8/dev9")
    reg = json.loads((ARCHIVE / "frozen/tuning-registry.json").read_bytes())
    assert reg["model"] == MODEL_SHA and reg["eva_matrix_count"] == 164
    assert set(dev) == {r["file"] for r in reg["cases"]}
    assert not set(dev).intersection(files) and len({r["signature"] for r in reg["cases"]}) == len(dev) == 12
    return eva, dev


def group_by(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return dict(out)


def average(rows):
    return np.mean([r["scores"] for r in rows], axis=0)


def table(head, rows):
    return ("<div style=\"overflow-x:auto\"><table><thead><tr>" +
            "".join(f"<th>{escape(str(x))}</th>" for x in head) +
            "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows) +
            "</tbody></table></div>")


def metrics(values):
    b,d,s = values
    return [f"{b:.4f}", f"{d:.4f}", f"{s:.4f}", f"{d-b:+.4f}", f"{s-b:+.4f}"]


def build():
    eva,dev = collect()
    by_cluster = group_by(eva, "group")
    by_source = group_by(eva, "source")
    assert len(by_cluster) == 164 and len(by_source) == 17
    all_scores = np.array([r["scores"] for r in eva])
    clusters = np.array([average(v) for v in by_cluster.values()])
    sources = {k:average(v) for k,v in by_source.items()}
    q = np.random.default_rng(17).integers(len(clusters), size=(10000,len(clusters)))
    paired = clusters[:,1:] - clusters[:,0:1]
    conf = np.quantile(paired[q].mean(axis=1), [.025,.975], axis=0)
    delta = all_scores[:,2]-all_scores[:,0]
    win,tie,loss = [(v).sum() for v in (delta>1e-8, abs(delta)<=1e-8, delta< -1e-8)]
    dev1 = mean(r["native"]["VUS-PR"] for r in dev.values())*100
    dev2 = mean(r["mix"]["VUS-PR"] for r in dev.values())*100
    columns = ["计分单位","数量","原始 1× ↑","1×＋8× ↑","六尺度 ↑","双尺度增量 ↑","六尺度增量 ↑"]
    out = ['<section id="scale-archive-clean"><h2>冻结 16k 的多分辨率输入</h2>',
           '<p>同一套权重对不同时间分辨率作预测，每个文件使用相同的尺度和融合公式。下列 VUS-PR 按官方逐文件协议估计，数值乘 100；增量为百分点。</p>',
           table(columns, [
               ["Eva-M，文件等权",180,*metrics(average(eva))],
               ["Eva-M，相同观测和标签为一组",len(clusters),*metrics(clusters.mean(axis=0))],
               ["Eva-M，各来源等权",len(sources),*metrics(np.mean(list(sources.values()),axis=0))],
               ["Tuning-M，文件等权",len(dev),f"{dev1:.4f}",f"{dev2:.4f}","无存档",f"{dev2-dev1:+.4f}","—"]]),
           '<p>正式榜单口径是首行。第二行先在观测矩阵与标签完全相同的文件内取平均，再令 164 组等权。第三行先在同一来源内取平均，再令 17 个来源等权。'
           f'以 164 个组为单位用种子 17 配对自举 10,000 次，相对原模型，双尺度增量的 95% 百分位区间为 [{conf[0,0]:+.2f}, {conf[1,0]:+.2f}]，六尺度为 [{conf[0,1]:+.2f}, {conf[1,1]:+.2f}]。该分析度量收录文件重新抽样时的波动，同一来源内不同设备或序列仍可能相关。</p>',
           '<h3>输入、对齐和评分的复现步骤</h3>',
           '<ol><li>按协议删除含缺失值的原 CSV 行，保留剩余行的顺序，以 _tr_ 指定的前缀估计各通道中位数 m 和四分位距 I。I ≥ 0.001 时取 σ=max(0.001,I/1.349)，否则取 σ=1。将 (x−m)/σ 裁剪到 [−30,30]。前缀可能含异常，推理不读取标签筛除这些点。</li>',
           '<li>对于倍率 d，把从第 0 个时间点开始的观测分为不重叠的块 [jd, min((j+1)d,T))，逐通道取块均值。末尾不足 d 点的块按实际点数求均值。d=1 保留原始时间网格。分别用 {1,8} 或 {1,2,4,8,16,32}，所有通道共同进入每个视图。</li>',
           '<li>用同一 SRSA-256 16k 权重，在每个视图的点索引上按窗长 2,048、步长 512 推理，最后一个窗口贴齐末尾。每个视图在其原网格平均所有覆盖窗口的逐点 logit，再以各块的实际中心位置线性插回原时间网格；第一个和最后一个中心之外保持最近的 logit。若复用原尺度概率 p，则用 logit(clip(p,10⁻¹⁵,1−10⁻¹⁵)) 还原。</li>',
           '<li>各尺度对齐后的 logits 在同一时间点等权取均值，再逐点应用 sigmoid。解读为对多个时间尺度证据的等权组合。整个流程以完整序列离线运行，降采样与插值会使用邻近后续样本。标签仅在分数生成后用于官方指标计算。</li></ol>',
           '<p>可用归档入口 <code>predict_multiview(predictor, x, prefix_length, resolutions=(1,2,4,8,16,32), smoothing=1, evidence="none")</code>。两视图对照仅需把 resolutions 改为 (1,8)。'
           '这两条实验路径均不作分数平滑、控制包络、回填或逐文件选规则。倍率为 d 的视图用步长 d 做输入池化，区别于《实验2.md》中保持 T 不变的步长 1 移动均值。</p>',
           '<h3>哪些来源受益，哪些退化</h3>',
           f'<p>六尺度相对原始分数，180 条文件中 {win} 条改善、{loss} 条下降、{tie} 条相同（容差 10⁻⁸ 个百分点）。下表最后一列将来源内增量乘以文件数再除以 180，所有行相加等于官方均分增量。SMD 与 TAO 在增加尺度后均下降。较长尺度可以聚合跨窗口状态，也会在块均值中稀释短暂突变；这提供了可检验的解释，单靠来源均分无法识别每个下降病例的原因。</p>']
    src_rows = []
    for name,sc in sources.items():
        total = len(by_source[name])
        contribution = total*(sc[2]-sc[0])/180
        src_rows.append((contribution,[name,total,*metrics(sc),f"{contribution:+.4f}"]))
    out.append(table(["来源",*columns[1:],"对官方均分的六尺度贡献 ↑"],
                     [row for _,row in sorted(src_rows,reverse=True)]))
    out.append('<details><summary>查看 12 个 Tuning-M 文件的逐条复核</summary>')
    out.append(table(["开发文件","原始 VUS-PR ↑","双尺度 VUS-PR ↑","增量 ↑"],
                     [[f,f"{r['native']['VUS-PR']*100:.2f}",f"{r['mix']['VUS-PR']*100:.2f}",
                       f"{(r['mix']['VUS-PR']-r['native']['VUS-PR'])*100:+.2f}"] for f,r in sorted(dev.items())]))
    out.extend(['</details><p>开发清单按矩阵形状、完整观测值与标签哈希核对过，同正式 180 条无内容重复。历史实验使用过这份开发集，且曾在正式文件上比较多种尺度组合。这些结果能够复现该批文件上的提升；在新设备上验证泛化需要提前冻结配置并使用新的独立数据。六尺度开发集一栏只反映本批归档中没有对应回执。</p>',
                '<p>固定权重 SHA-256 为 <code>'+MODEL_SHA+'</code>。'
                '<a href="inference_multiview.py">多分辨率推理</a> · <a href="scale8.py">双尺度打分与指标</a> · <a href="resolution.py">六尺度打分与指标</a> · <a href="score_combo9.py">开发集复核</a> · <a href="frozen/lock_development.py">开发集去重</a> · <a href="../2026-12-11-srsa-vuspr/archive_summary.py">本节配对汇总脚本</a>。</p></section>'])
    (HERE/"archive_section.html").write_text("\n".join(out), encoding="utf-8")


if __name__=="__main__":
    build()
