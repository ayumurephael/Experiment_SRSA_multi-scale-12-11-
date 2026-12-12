"""Create a deterministic, data-independent archive for the two published inference protocols."""
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import zipfile

HERE=Path(__file__).resolve().parent
UPSTREAM=HERE.parent/"2026-12-10-acer-tsb-target/frozen/pinned-src.tar.gz"
DEST=HERE/"SRSA-16k-离线推理.zip"
WEIGHTS=json.loads((HERE.parent/"2026-12-06-srsa-tsbad-contribution/hf-publication.json").read_bytes())
FILES=("predict_reference.py","predict_portable.py","portable_readout.py","portable_operators.py",
       "window_engine.py","model_views.py","no_tr.py","raw/statistics_branch.py","raw/tail_score.py",
       "raw/crossfit.py","raw/median_crossfit.py")
def digest(data):return hashlib.sha256(data).hexdigest()

def main():
    artifacts={rel:(HERE/rel).read_bytes() for rel in FILES}
    with tarfile.open(UPSTREAM) as src:
        for item in src:
            p=PurePosixPath(item.name)
            if p.is_absolute() or ".." in p.parts or p.parts[0]!="shifted_attention":raise ValueError(item.name)
            if item.isdir():continue
            if not item.isfile():raise ValueError(item.name)
            artifacts[p.as_posix()]=src.extractfile(item).read()
    artifacts["使用说明.md"]=f"""# 冻结 SRSA-256 16k 离线推理

将压缩包展开到一处，在含两个 predict 脚本的根目录执行命令。模型代码已包含在 shifted_attention 目录。推理输入为 observations.npy，形状为时间点数 × 通道数，各列顺序固定，仅含有限数值。原始基准按时间保留全部观测有效的行。输出 scores.npy 与保留的输入行一一对应，分数越高表示越异常。每次给一个新输出文件名。

使用 Python 3.10 或更新版本和 NumPy、SciPy、pandas、PyTorch。两台正式无前缀推理节点使用 Linux、Ampere GPU、PyTorch 2.2.1+cu121、cuDNN 8902 和 BF16；包内包含该 PyTorch 接口的兼容代码。在这个仓库中从命令行传入权重和观测文件即可。

公开权重为 [{WEIGHTS["filename"]}]({WEIGHTS["url"]})，SHA-256 为 `{WEIGHTS["sha256"]}`，字节数为 {WEIGHTS["bytes"]}。推理入口在加载前校验哈希。

## 完整录档，只提供观测

```sh
python predict_portable.py --weights srsa-256-step16000.pt --observations observations.npy --geometry six --mode offline-softplus --output scores.npy
```

输入在 1、2、4、8、16、32 倍不重叠块内按通道平均。在每个 2048 点模型窗内部做中位数与 IQR 归一化，步长 512。按块真实中心插回原时钟，对各尺度的异常 logit 先取 Softplus 再求均值。改为 `--mode offline` 可使用六尺度 logit 均值。改为 `--mode offline-block-median` 可加入五折分块中位近邻统计。双尺度对应 `--geometry native-eight`。上尾秩融合与普通五折库对应 `--mode offline-fisher`。这些选项在主报告中有各自对应的逐文件实测。

## 有独立给定的校准前缀

```sh
python predict_reference.py --weights srsa-256-step16000.pt --observations observations.npy --reference-points 1000 --fusion fisher --output scores.npy
```

1000 是命令示例。替换为部署数据实际可用的校准区间长度，单位为有效观测行。模型先按该段做通道归一化，再均值池化。统计支路只用完全落在该段内的窗建库，最终将模型与统计分数的经验上尾对数相加。此入口也支持 `--fusion gaussian`。脚本从命令行接收 K，不解析文件名。

正式六尺度均使用已完成的录档。评测程序在逐点分数生成完毕后单独读取真实标签并计算 VUS-PR。完整实验代码、逐文件明细与代码位置见主报告的“复现”章节。
""".encode("utf8")
    origin={"srsa_git_sha":"a972ea314620b104a7f767b6911d28d908308c49","pinned_source_archive_sha256":digest(UPSTREAM.read_bytes()),
            "public_weights":{k:WEIGHTS[k] for k in ("url","sha256","bytes","revision")},
            "files_sha256":{k:digest(v) for k,v in sorted(artifacts.items())}}
    artifacts["manifest.json"]=json.dumps(origin,ensure_ascii=False,indent=2).encode("utf8")
    tmp=DEST.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name,blob in sorted(artifacts.items()):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,blob)
    with zipfile.ZipFile(tmp) as archive:
        assert archive.testzip() is None and set(archive.namelist())==set(artifacts)
        assert all(digest(archive.read(k))==v for k,v in origin["files_sha256"].items())
    tmp.replace(DEST)
    print(DEST.name,len(artifacts),digest(DEST.read_bytes()))

if __name__=="__main__":main()
