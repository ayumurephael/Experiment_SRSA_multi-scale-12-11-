"""Publish reproducible, complete cohorts into the existing research report."""
import hashlib
import html
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-12-10-acer-tsb-target"
REPORT = OLD / "SRSA冻结权重47目标分析.html"
LINK = "../" + HERE.name + "/"
ORIGINAL = "3e7ea452f1c0bc1eb4baea498fa13606ba97939fae8a117d89ef8c0bc3a444f9"

def link(file, title):
    return f'<a href="{LINK}{file}">{html.escape(title)}</a>'

def content(file, default=""):
    f = HERE / file
    return f.read_text("utf8") if f.exists() else default

def grid(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    return f'<div class="sc tables"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def render():
    full="1-2-4-8-16-32"
    if (HERE/"portable-results/eva"/full/"summary.json").exists() and not (HERE/"raw/portable-fisher/eva"/full/"summary.json").exists():
        subprocess.run([sys.executable,str(HERE/"raw/portable_fisher.py"),"eva","--scales","1","2","4","8","16","32","--jobs","2"],cwd=HERE,check=True,timeout=1800)
    if (HERE/"raw/portable-fisher/eva"/full/"summary.json").exists() and not (HERE/"fisher-pairs.html").exists():
        from fisher_pairs import main as summarize_upper
        summarize_upper()
    if (HERE/"portable-results/eva/1-2-4-8-16-32/summary.json").exists() and not (HERE/"portable-paired.html").exists():
        from portable_general import main as paired
        paired()
    if (HERE/"portable-results/eva/1-2-4-8-16-32/summary.json").exists() and not (HERE/"online-results/eva/1-2-4-8-16-32/summary.json").exists():
        subprocess.run([sys.executable,str(HERE/"online_mix.py")],cwd=HERE,check=True,timeout=1200)
    combinations=[(split,s) for split in ("dev","eva") for s in ("32","1-2-4-8-16-32")]
    if any((HERE/"raw/median_blocks"/split/"summary.json").exists()
           and (HERE/"portable-results"/split/s/"summary.json").exists()
           and not (HERE/"median-results"/split/s/"summary.json").exists() for split,s in combinations):
        subprocess.run([sys.executable,str(HERE/"median_mix.py")],cwd=HERE,check=True,timeout=1200)
    backup=HERE/"legacy_report.html"
    if not backup.exists():
        original=REPORT.read_bytes()
        if hashlib.sha256(original).hexdigest()!=ORIGINAL:raise RuntimeError("unexpected original report")
        backup.write_bytes(original)
    data=backup.read_bytes()
    assert hashlib.sha256(data).hexdigest()==ORIGINAL
    base=data.decode("utf8")
    prefix,body=base.split("<main>",1);history,tail=body.split("</main>",1)
    css='''<style>.current{overflow-wrap:anywhere}.current header p{max-width:85ch}.current .tables{margin:1rem 0}.current .tables td{white-space:normal}.current section,.current details{max-width:100%;min-width:0}.current .table-wrap,.current div[style*="overflow"],.current .table-scroll{overflow-x:auto;max-width:100%}.current .sc td,.current .sc th{vertical-align:top}.current section>table{display:block;overflow-x:auto}.history{margin-top:36px;border-top:2px solid #8a9894;padding-top:12px}.history>summary{font-weight:700;cursor:pointer}.current code{overflow-wrap:anywhere;white-space:normal}.current summary{cursor:pointer}.current .bar{background:#eaf2ed;border-left:4px solid #317463;padding:10px 16px}.current a:focus-visible,summary:focus-visible{outline:2px solid #285a88}</style>'''
    from positive_statistics import main as update_statistics
    from positive_report import build
    update_statistics()
    full=build(prefix,css,tail)
    payload=full.encode("utf8")
    published_sha=hashlib.sha256(payload).hexdigest()
    if not REPORT.exists() or hashlib.sha256(REPORT.read_bytes()).hexdigest()!=published_sha:
        temp=REPORT.with_suffix(f".{os.getpid()}.updated");temp.write_bytes(payload);temp.replace(REPORT)
    receipt=OLD/"后台更新完成.json"
    previous=json.loads(receipt.read_bytes())
    if previous.get(REPORT.name)==published_sha:
        print(REPORT,published_sha);return
    previous[REPORT.name]=published_sha
    previous["冻结方案扩展更新时间"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
    temp=receipt.with_suffix(f".{os.getpid()}.new");temp.write_text(json.dumps(previous,ensure_ascii=False,indent=2),"utf8");temp.replace(receipt)
    print(REPORT,previous[REPORT.name])

if __name__=="__main__":
    render()
