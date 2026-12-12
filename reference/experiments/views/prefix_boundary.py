"""Retrospective boundary audit. None of these file fields are supplied to the portable predictor."""
import json
import pandas as pd
from publish import HERE,grid,link

def main():
    a=pd.read_csv(HERE/"audit_generalization.csv");a["tag_first"]=a.file.str.extract(r"_1st_(\d+)")[0].astype(int)
    a["observed_gap"]=a.first_positive-a.cut
    a["matches_first_minus_100"]=a.observed_gap.eq(100)
    a["matches_quarter_raw"]=a.cut.eq(a.raw_rows//4)
    rows=[]
    for split,q in a.groupby("split",sort=False):
        rows.append([split,str(len(q)),str(q.tag_first.eq(q.first_positive).sum()),str(q.matches_first_minus_100.sum()),
                     str(q.matches_quarter_raw.sum()),str((q.prefix_positive_points>0).sum())])
    cur=a[a.split.eq("eva")].merge(pd.read_csv(HERE/"raw/six_transfer.csv")[["file","six_prefix","six_crossfit"]],on="file",validate="one_to_one")
    counts=cur.matches_first_minus_100.value_counts()
    by=cur.groupby("matches_first_minus_100")[["six_prefix","six_crossfit"]].mean()*100
    text='<section id="boundary-audit"><h2>文件名中的训练切点与首起异常有多近？</h2><p>官方将 tr 定义为训练切点，将 1st 定义为第一个异常点。本次独立读取二者，再从 CSV 标签重算第一个异常点。计数仅用于查明协议提供的信息，各项条件可以重叠。<a href="https://github.com/TheDatumOrg/TSB-AD/blob/main/Datasets/README.md">TSB-AD 官方文件命名说明</a>。</p>'
    text+=grid(["划分","条数","1st 与实测首个异常相同","tr 恰在首个异常前 100 点","tr 等于原始长度整除 4","tr 前已有异常"],rows)
    text+=f'<p>在 {counts[True]} 条切点恰好早 100 点的正式文件上，原六尺度模型分别配指定段统计和五折统计，组均值为 {by.loc[True,"six_prefix"]:.2f}% 和 {by.loc[True,"six_crossfit"]:.2f}%；其余 {counts[False]} 条为 {by.loc[False,"six_prefix"]:.2f}% 和 {by.loc[False,"six_crossfit"]:.2f}%。这是事后按元数据分组。这些重复出现的边界关系说明，不能预设新设备也会提供同样的切点；计数本身不足以反推出官方逐文件生成切点的算法。线上预测也不能利用首个异常的位置确定何时停止校准。</p><p>'+link("prefix_boundary.py","审计代码")+' · '+link("prefix-boundaries.csv","逐文件元数据与标签对照")+'。</p></section>'
    a[["split","file","cut","raw_rows","tag_first","first_positive","observed_gap","matches_first_minus_100","matches_quarter_raw","prefix_positive_points"]].to_csv(HERE/"prefix-boundaries.csv",index=False)
    (HERE/"prefix-boundaries.html").write_text(text,encoding="utf8")
    print(rows,by.to_dict())
if __name__=="__main__":main()
