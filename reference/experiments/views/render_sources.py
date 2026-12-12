"""Render the audited official-score comparison as a fragment for the sibling HTML report."""
import json
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIT = json.loads((ROOT/"source_comparison.json").read_text(encoding="utf-8"))
NOTES = (ROOT/"sources.md").read_text(encoding="utf-8")
OFFICIAL = "https://thedatumorg.github.io/TSB-AD/static/leaderboard/TSB-AD-updated.html"
RESULTS = "https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5/benchmark_exp/leaderboard_results"
DATA_PATH = "../2026-12-11-srsa-vuspr/"
METHODS = ["CHARM(kNN)", "AxonAD", "CHARM(ZS)", "StreamVAE", "SRSA 16k",
           "xLSTMAD", "TSPulse(FT)", "TSPulse(ZS)"]
BADGES = dict(zip(METHODS,["0.54","0.50","0.46","0.44","—","0.39","0.39","0.36"],strict=True))

def elem_rows(rows):
    return "".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>" for row in rows)

def link(url, text):
    return f'<a href="{escape(url,quote=True)}">{escape(text)}</a>'

def code_summary():
    paragraphs = NOTES.split("## 从代码得到的结论",1)[1].split("## 各来源上的诊断",1)[0].strip().split("\n\n")
    result=[]
    for paragraph in paragraphs:
        title,body=re.fullmatch(r"\*\*(.+?)\*\*。(.+)", paragraph).groups()
        html=escape(body)
        html=re.sub(r"`([^`]+)`",r"<code>\1</code>",html)
        html=re.sub(r"\[([^\]]+)\]\((https://[^\s)]+)\)",r'<a href="\2">\1</a>',html)
        result.append(f"<details><summary>{escape(title)}</summary><p>{html}</p></details>")
    return "\n".join(result)

def main():
    all_scores = AUDIT["groups"]["ALL"]
    assert all(all_scores[m]["n"]==180 for m in METHODS)
    global_rows = [(m,BADGES[m],f'{all_scores[m]["mean"]:.6f}%',all_scores[m]["n"])
                   for m in METHODS]
    group_rows = []
    for source, methods in AUDIT["groups"].items():
        if source == "ALL":
            continue
        group_rows.append((source,methods["SRSA 16k"]["n"],*(f'{methods[m]["mean"]:.2f}' for m in METHODS)))
    source_table = '<div style="overflow-x:auto"><table><caption>各来源的逐文件平均 VUS-PR ↑（%）</caption><thead><tr>'
    source_table += "".join(f"<th scope='col'>{escape(x)}</th>" for x in ["来源","文件",*METHODS])
    source_table += "</tr></thead><tbody>"+elem_rows(group_rows)+"</tbody></table></div>"
    output = f"""
<section id="dec11-source-audit" aria-labelledby="dec11-source-title">
  <h3 id="dec11-source-title">公开榜单方法给出的线索</h3>
  <p>官方榜单标注更新于 2026-10-20。下表第二列抄录该页面的多变量成绩，第三列对公开逐文件记录及历史 SRSA 结果做算术平均。每个方法都按完整文件名与同一批 180 条记录匹配。这是公开成绩对照，本轮冻结权重实验的新增结果见报告实测部分。{link(OFFICIAL,"官方榜单")} · {link(RESULTS,"各方法逐文件结果")}</p>
  <table><caption>TSB-AD-M 公开成绩与历史 SRSA 对照</caption><thead><tr><th scope='col'>方法</th><th scope='col'>榜单 VUS-PR ↑（0–1）</th><th scope='col'>180 文件均值 VUS-PR ↑（%）</th><th scope='col'>匹配文件数</th></tr></thead><tbody>
  {elem_rows(global_rows)}</tbody></table>
  <p>原报告称为 39.85 的基线精确到六位小数为 {all_scores["SRSA 16k"]["mean"]:.6f}%。42% 仍低于榜首公开均值 {all_scores["CHARM(kNN)"]["mean"]:.2f}%。CHARM(kNN)、AxonAD、StreamVAE、xLSTMAD 和 TSPulse(FT) 均使用基准提供的前缀进行参考或训练。CHARM(ZS) 则从整条无标签序列构造伪参考集。前缀不能假定全部正常，180 个文件中有 20 个文件名标记的首异常早于前缀末尾。</p>
  <h4>代码怎样从输入生成异常分数</h4>
  {code_summary()}
  <h4>从来源差异提出可检验的解释</h4>
  <p>GHL 有 23 条，历史 SRSA 为 1.61%，CHARM(kNN) 为 30.44%，同属 CHARM 的零样本配置为 1.32%。这提示应检验设备前缀相似度对长时间状态偏离的作用。两个 CHARM 版本还使用不同尺度和统计分支，分差不能独立归因给前缀。SVDB 的 28 条记录上，SRSA 为 26.07%，两个 CHARM 配置分别为 61.35% 和 70.75%，值得检验局部窗口形态。Exathlon 的 25 条记录上，SRSA 为 76.97%，其余表中方法在 89.49%–98.76% 之间，可结合事件中段覆盖分析。MSL 与 SMD 上 SRSA 优于表中多数方法，统一融合时也需检查这些来源是否退化。</p>
  <details><summary>查看 17 个来源的完整对照</summary>{source_table}</details>
  <p>这些来源均值仅用于诊断，各方法沿用自己的预处理、适配和出分协议。表中没有逐文件择优、来源专属组合或理论拼接分数。{link(DATA_PATH+"source_audit.py","复算代码")} · {link(DATA_PATH+"source_comparison.json","配对明细、分母及来源文件 SHA-256")} · {link(DATA_PATH+"sources.md","源码阅读记录")}</p>
</section>
"""
    (ROOT/"src_analysis_fragment.html").write_text(output.strip()+"\n",encoding="utf-8")

if __name__ == "__main__":
    main()
