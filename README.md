# SRSA-256 多尺度实验复现指南

冻结 SRSA-256 第 16,000 步的权重，对同一个样本按 1、2、4、8、16、32 倍构造六个观测视图，融合各尺度的 Softplus 异常证据。该配置在 TSB-AD-M Eva 的 180 个多变量文件上取得 **47.3132% VUS-PR**。每份文件权重相同。其余 56 个固定实验配置及各自允许使用的信息见方法索引。其中实验三新增的 6 个受控对照（C、C_first、D、F_record、G_window_score、G_window_softplus）使用专门的输入变换，复现入口为 `experiments/controlled/`，未列入 `inference/methods.json` 的 51 个报告方案（该 API 另含 6 个原生／历史对照）。[方法索引](METHODS.md) · [交互分析报告](report/SRSA冻结权重47目标分析.html) · [Hugging Face 模型卡](https://huggingface.co/ayumurephael/SRSA-256-step16000)

| 要做的事 | 入口 | 会得到什么 |
|---|---|---|
| 给一条新序列打分 | [推理说明](inference/README.md)、[inference/predict.py](inference/predict.py) | 与原时间轴等长的一维浮点异常分数 |
| 复现某个报告配置 | [METHODS.md](METHODS.md)、[inference/api.py](inference/api.py) | 按方法 ID 运行同一套评分规则 |
| 检查统计证据和模型分数的融合 | [统计方法说明](experiments/statistics/README.md)、[scoring.py](experiments/statistics/scoring.py) | 每个方法使用的参考信息、统计量、排序或融合规则 |
| 对完整 TSB-AD-M 评测 | [evaluation/predict_files.py](evaluation/predict_files.py)、[evaluation/score_files.py](evaluation/score_files.py) | 每个文件的分数、九项指标与文件等权均值 |
| 从已有结果重算报告 | [evaluation/summarize.py](evaluation/summarize.py) | 文件、独立观测和来源三种口径的均值 |
| 复现实验 3 的尺度和 A–G 对照 | [实验 3 复现指南](experiments/controlled/README.zh-CN.md) | 受控推理、开发集锁定、逐文件分析、事件覆盖与配对不确定性 |
| 查历史生成代码、参数、原始结果 | [reference/README.md](reference/README.md)、[代码和结果对照表](results/methods.csv) | 报告所引脚本、每次实验的结果和指纹 |

## 1. 环境、权重和观测

在本目录下执行示例。Python 3.10 及以上可运行这些入口。下方首条命令安装共同依赖。GPU 机器应安装与其 CUDA 环境匹配的 PyTorch。归档 GPU 结果使用 A100、PyTorch 2.2.1+cu121、BF16 矩阵乘和 FP32 状态。CPU 路径采用 FP32，浮点结果可能随硬件和精度变化。[历史运行记录](reference/evidence/controlled/runtime.json)

```powershell
python -m pip install -r requirements.txt
python verify.py
python inference/predict.py --list
```

16k 权重文件为 `srsa-256-step16000.pt`，118,139,107 字节，SHA-256 为 `7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa`。推理入口可自动获取并校验，也可用 `--weights` 或环境变量 `TSB_AD_SRSA_WEIGHTS` 指定本地文件。全量评测还需将官方 TSB-AD-M 原始 CSV 解压至同一目录。原始多变量压缩包的 SHA-256 为 `7de86ac27f30eeb48d833bb061055670e3f3de07defd995cf2bd5db10ccc9a0d`。[固定版本权重](https://huggingface.co/ayumurephael/SRSA-256-step16000/resolve/ae5837d89e66a0e1d1acc34e2209f7302ab606cf/srsa-256-step16000.pt) · [多变量数据下载](https://www.thedatum.org/datasets/TSB-AD-M.zip)

## 2. 给一条新序列打分

准备 `observations.npy`，形状为 `[时间步, 通道]`，按采样顺序存放数值观测。此实验接口要求有限值，输出路径应指向尚未创建的文件。六尺度 Softplus 只接收观测，分数越大表示该时间点的异常证据越强。

```powershell
python inference/predict.py --method six-softplus --observations observations.npy --output scores.npy --device cpu
```

需要给多条序列打分时可复用同一份模型。

```python
import numpy as np
from inference.api import Scorer

detector = Scorer("six-softplus", device="cuda")
observations = np.load("observations.npy", allow_pickle=False)
scores = detector.score(observations)
assert scores.shape == (observations.shape[0],)
```

各尺度从第一个观测开始分块，末块按实际长度取均值并记录真实中心。每个视图上用 2,048 点窗口、512 点步长和窗内逐通道稳健归一化打分。先在这一尺度平均重叠窗 logits，再按块中心插值回原时钟，在端点延拓最近值。逐尺度计算 `logaddexp(0, z)` 后六路等权平均。窗口与插值都可使用目标点两侧的观测，因此这里测量的是离线检测。[公开推理源码](https://github.com/ayumurephael/SRSA/blob/a8721e8e0d97f1b859d5cf156fbcf878bea851be/shifted_attention/evaluation/softplus.py)

## 3. 重跑 180 个文件与九项指标

将下例的 `D:/datasets/TSB-AD-M` 换为解压后的 CSV 目录。推理与评分各跑一次。默认文件名单已随代码提供。[180 个文件](evaluation/TSB-AD-M-Eva.csv)

```powershell
$data = "D:/datasets/TSB-AD-M"
python evaluation/predict_files.py --method six-softplus --data "$data" --device cuda --output work/six-softplus/scores
python evaluation/score_files.py --data "$data" --scores work/six-softplus/scores --jobs 2 --output work/six-softplus/metrics
```

推理读取观测列、按官方样本顺序写出 `<文件名主干>.npy` 和校验回执。同一配置中断后，可在原推理命令末尾加 `--resume`。评分读取相同保留行的 `Label`，用第一观测通道估计周期，并调用随包固定的 TSB-AD 官方积分和 F1 实现。`per_file.csv` 给出每份序列的九项指标，`summary.json` 给出宏平均。并发评分的内存随 `--jobs` 和记录长度增加。若只测若干文件，两个入口都传同一个带 `file_name` 表头的 `--file-list`。[官方指标来源](evaluation/vendor/UPSTREAM.json)

直接核对报告数字只需要下列命令。程序会校验 57 个方法的逐文件向量（含实验三 6 个受控对照）、研究代码哈希，以及六尺度 Softplus 与榜单提交 CSV 的逐文件一致性。180 份文件对应 164 份独立观测和 17 个来源，来源等权口径先在各来源内合并重复观测。

```powershell
python evaluation/summarize.py --output work/recomputed
```

## 4. 比较其他方法与输入协议

方法 ID 跨报告、命令行和 CSV 一致。例如 `m_08aeacdfbb` 与 `six-softplus` 指向同一提交配置。索引中的“指定段”表示使用外部给定的参考长度，模型归一化和统计分支可能分别使用它。“前 10% 建库”只取当前观测的固定比例，“整段离线”可利用背景中的后续观测。迁移到新数据时，应保留原方法的信息条件。需要外部参考的单序列方法用 `--reference-points K`。对整个数据集用 `--reference-csv` 传入两列 `file_name,reference_points`。主提交的六尺度 Softplus 可直接在没有指定参考长度的数据上运行。[完整方法索引](METHODS.md)

`results/per_file.csv` 每行对应一个文件，方法列是 0–1 的 VUS-PR。`results/methods.csv` 的 `file_mean_pct` 以百分数表示，`delta_original_pp` 以百分点表示。`results/submission.csv` 给出公开提交的 180×9 项测量。报告记录了方法开发过程中使用公开基准的情况，应结合每个实验的开发/正式划分解释结果。[冻结权重分析报告](report/SRSA冻结权重47目标分析.html) · [榜单提交](https://github.com/TheDatumOrg/TSB-AD/pull/93)

## 5. 核验整理后的实现

TAO 的一条 10,000 点、3 通道序列从原始 CSV 经完整 CPU 推理后，逐点输出与公开 SRSA 源码完全一致。使用 MSL 和 TAO 的两组归档分数重新调用官方评测器，18 项单文件指标与公开提交的最大绝对误差为 `2.23e-16` 以内。[核验记录](results/verification.json) · [九项指标汇总](results/submission_summary.json)

对 1,096 点、55 通道的 MSL 样本，用归档的逐尺度 logits 回放 51 个报告配置。在 4,453 点、25 通道的 SMAP 样本上还核验了 6 个额外对照。两条序列均从原始观测重建统计分支。逐文件 VUS-PR 与归档成绩的最大绝对误差为 `1.11 × 10⁻¹⁶`（三位有效数字）。记录中包括各方法的逐点分数指纹。[MSL 核验](inference/verified-real-msl.json) · [SMAP 核验](inference/verified-real-smap.json) · [核验脚本](inference/verify_case.py)
