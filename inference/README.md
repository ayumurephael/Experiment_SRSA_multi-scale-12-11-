# 单条与批量推理

正式六尺度模型在 TSB-AD-M 的 180 个 Eva 文件上取得 47.3132% 文件宏平均 VUS-PR。该方法只接收按时间排列的有限观测矩阵，适用于完整序列的回顾性检测。一次返回与输入等长的 `float64` 数组，分数越大，异常证据越强。尺度和窗口由方法 ID 固定。[方法与得分对照](../METHODS.md) · [公开权重](https://huggingface.co/ayumurephael/SRSA-256-step16000/resolve/ae5837d89e66a0e1d1acc34e2209f7302ab606cf/srsa-256-step16000.pt)

## 运行

以下 PowerShell 命令从任意工作目录运行。把 `$pkg` 设置为解压后含 `inference` 的目录，`$weights` 指向下载的公开 16k 检查点。代码也支持环境变量 `TSB_AD_SRSA_WEIGHTS`。两种本地路径都省略时，第一次运行会下载并校验固定修订的权重，保存在 Torch 缓存。安装包根目录的 `requirements.txt`。CPU 使用 FP32，CUDA 设备计算能力 ≥ 8 时使用 BF16 矩阵运算。每个文件均可有不同的时间步数和通道数。

```powershell
$pkg = 'D:/path/to/package'
$weights = 'D:/models/srsa-256-step16000.pt'
python "$pkg/inference/predict.py" --list
python "$pkg/inference/predict.py" --method six-softplus --weights "$weights" --device cuda --observations observations.npy --output softplus.npy
python "$pkg/inference/predict.py" --method ref-six-prefix-fisher --weights "$weights" --device cuda --observations observations.npy --reference-points 500 --output conditional.npy
python "$pkg/inference/predict.py" --method stat-first10 --observations observations.npy --output statistics.npy
python "$pkg/inference/predict.py" --method stream-six-stats --weights "$weights" --device cuda --observations observations.npy --output online.npy
```

输入为 `[T,C]` 的数值型 `.npy`，单通道也保留第二维。输出应选新路径。模型路径只加载一次。官方 CSV 批量入口能逐文件保存分数和输入散列。如选择外部参考协议，通过单独的 CSV 提供每个文件的参考长度。[批量推理入口](../evaluation/predict_files.py)

```python
import sys
from pathlib import Path
import numpy as np

pkg = Path("/path/to/package")
sys.path.insert(0, str(pkg.resolve()))
from inference.api import Scorer

detector = Scorer(method="six-softplus", weights="/models/srsa-256-step16000.pt", device="cuda:0")
for file in files:
    observations = np.load(file, allow_pickle=False)
    scores = detector.score(observations)
    # scores[t] 对应 observations[t]。
```

## 正式六尺度 Softplus

1. 固定倍率 (1,2,4,8,16,32)。每个倍率用相邻且不重叠的原始采样点按通道求均值。尾部保留实际剩余点，块中心为 `(begin + end - 1)/2`，其中 end 为右开边界。均值用 FP64 累加后转 FP32。
2. 在每个压缩时间轴上取最长 2,048 点的窗口，步长 512，在长序列末尾补一窗至最后一个点。对每个窗口、每个通道减本窗中位数，以 IQR/1.349 缩放。IQR 小于 0.001 时分母为 1，其余取 `max(0.001, IQR/1.349)`，标准化后裁剪至 `[-30,30]`。各尺度共用同一网络。批张量内存连续，GPU 上首次批量运行会与单窗结果比较，超出 1e-6 时缩小批量。
3. 网络在每窗输出逐点原始 logit。同一压缩点的重叠窗口 logit 均以 FP64 等权平均。在原时间轴上线性插值，区间外使用最近边界值。记第 d 个尺度插值后的 logit 为 (z_d(t))，最终得分为 `mean_d(logaddexp(0, z_d(t)))`。此顺序保留单侧异常证据，也决定分数可超过 1。封装直接调用两仓核对过的发布实现。[发布源码](vendor/shifted_attention/evaluation/softplus.py) · [固定提交与逐文件哈希](vendor/source.json)

`methods.json` 中每项给出报告 ID、命令别名、模型所需观测条件、倍率、读出、统计支路及融合方式。用 `--list` 可同时查看 51 个报告方案和 6 个原生/历史对照。等权部分尺度 Softplus 以实际参与倍率数归一化。`softplus-octaves` 在倍率 1、8、32 的逐点 Softplus 上用权重 2/6、2.5/6、1.5/6。`mean` 读出先沿尺度均分已对齐的 logit，再取 sigmoid。[全部固定配置](methods.json) · [读出与原时钟插值](readout.py)

## 参考条件和时间方向

| 配置中的 network | 归一化、时钟和输入条件 |
|---|---|
| `local` | 按每个窗口分别归一化。从同一原始序列的多个倍率构造全程回顾性分数。 |
| `reference` | 由调用方提供 `1 ≤ K ≤ T`，统一以原始 `x[:K]` 估计每通道中位数和 IQR。先标准化裁剪，再压缩、划窗与读出。原生参考轨迹遵循归档的 sigmoid、裁剪至 `[1e-15,1−1e-15]`、转回 logit 的顺序。 |
| `stream` | 每尺度仅消费已经闭合的完整块。可用块数首次达 8、16、…、1,024 时各发射一次最后一点的 logit。满 2,048 块后每增加 512 块在其右端点发射，使用末尾 2,048 块。每时刻取各已就绪尺度最近发射的 logit 均值再取 sigmoid。首个发射前为 0.5。 |
| `none` | 直接使用指定统计支路。参考前缀、固定前段、严格历史各有自己的输入条件。 |

`Scorer.requires_reference` 表示整条方法是否需要外部 K。前缀长度的单位是清理后观测点数。正式六尺度不能传 K。外部 K 的结果只对应事先能提供该段的部署场景，参考段是否正常须由数据使用方提供依据。用完整文件的中心插值、秩变换或留折统计均属于回顾性处理，前缀归一化本身不会使流程成为实时检测。历史发射版每次调用接收一段数组并按到达顺序回放，可复算任意截断的前缀。[算法代码](network.py) · [统计与融合细则](../experiments/statistics/README.md)

## 验证与归档重放

```powershell
python "$pkg/inference/verify.py"
python "$pkg/inference/verify.py" --weights "$weights"
```

第一条在本地产生确定性矩阵，核对公式、57 项路由、严格历史截断和 13 个原版源码文件。第二条同时用真实权重对比原版完整模型的 FP32 前向和各视图实现。在 149×4 的固定矩阵上，发布模型分数与完整网络的逐点最大差为 6.68×10⁻⁹，外部参考版为 3.47×10⁻⁹。窗口读出在相同数据的 C/F 内存顺序下完全相同。[校验结果](verified-formulas.json)

归档重放接受已按原协议完成窗口内推理、重叠平均的原始 logit 网格，`grids[d]` 应有 `ceil(T/d)` 个元素。使用 `scorer.score_from_logits(x, grids, reference_points=K)`，仅需参考段的方法传 K。历史发射另用 `scorer.score_from_emissions(x, tracks)`，其中 `tracks[d]=(右端点索引, 已发射logits)`。两种接口都按原时间轴复原连续分数，可分别检查统计融合与视图推理。

独立核验取真实 MSL 016（1,096×55，K=500）和 SMAP 166（4,453×25，K=1,113）。归档只提供同一模型的中间视图，统计、融合及官方 VUS-PR 都从输入重新计算。MSL 的 51 个报告条目、SMAP 的 51 个报告条目和 6 个对照的逐文件 VUS-PR 与原回执最大绝对误差均为 1.12×10⁻¹⁶ 以内，指标尺度为 0 至 1。大体积原始中间输出由以下命令显式指向。正式推理、批量测评和无权重公式自检可以单独运行。[MSL 回执](verified-real-msl.json) · [SMAP 回执](verified-real-smap.json)

```powershell
python "$pkg/inference/verify_case.py" --research-dir /archive/2026-12-11-srsa-vuspr --scale8-dir /archive/2026-12-10-acer-tsb-target/scale8/scales --data-dir /data/TSB-AD-M --evaluator-dir "$pkg/evaluation/vendor/TSB_AD/evaluation" --file 166_SMAP_id_23_Sensor_tr_1113_1st_1890.csv --output audit.json
```
