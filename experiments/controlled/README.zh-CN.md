# 冻结 SRSA 16k 的实验三

这个目录可从原始传感器观测生成 A–G 的全部逐点分数，也可用预先算好的尺度 logits 重算尺度消融、三尺度对照、教师压缩、事件覆盖和配对区间。所有命令从整理包顶层运行。参数中的路径可以指向本机或服务器的任意目录。

## 输入、权重和数值约定

| 文件 | 用途 |
|---|---|
| [开发清单](cohorts/dev.csv)、[正式清单](cohorts/eva.csv) | 12 条内容去重的开发序列、180 条正式序列。每行包含文件名、观测长度、通道数、固定评测周期、原 CSV SHA-256、来源与观测矩阵 SHA-256。两组的观测内容无交集。 |
| [主实验协议](protocol/design.json)、[两视图 Softplus 对照](protocol/g_readout_addendum.json) | A–G 的输入处理、时钟、归一化、冻结头和数值检查。 |
| [三次前向预算协议](protocol/coverage_design.json)、[固定权重与蒸馏协议](protocol/distill_design.json) | 开发候选、平局处理、留一来源拟合与正式测评准入。 |
| [原始分数指纹](protocol/reference_cases.json) | 四个不同来源的记录各有三种读出的分数 SHA-256 和官方 VUS-PR。用于新环境核验。 |

依赖为 Python 3.10 或更新版本、NumPy、pandas。原版 VUS-PR 计算还需 scikit-learn。冻结模型真实前向使用 PyTorch 与 CUDA BF16，原实验环境为 PyTorch 2.2.1+cu121、CUDA 12.1、cuDNN 8902、A100 80 GB。CPU 上可以完成读出、评测、蒸馏、统计与数值验算。权重容器的 SHA-256 为 `7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa`，原训练容器为 `a39cfb416daedcfc602d703e632024dd7569d6edf04f7c1125f32335abc18ef1`。二者都是 step 16,000。[固定版权重](https://huggingface.co/ayumurephael/SRSA-256-step16000/resolve/ae5837d89e66a0e1d1acc34e2209f7302ab606cf/srsa-256-step16000.pt)

## 1. 从一条新序列得到分数

以下 `<...>` 均代表使用者指定的路径。将后端解压到一个独立的目录，再运行推理。

```text
python -m zipfile -e "reference/assets/SRSA-16k-离线推理.zip" <backend-dir>
python experiments/controlled/run.py infer --mode both --backend <backend-dir> --weights <srsa-256-step16000.pt> --input <series.csv> --scratch <fast-local-disk> --memory-gib 30 --output <score-dir>/<series-stem>.npz
```

批量处理时使用 `--data <tsb-csv-dir> --manifest experiments/controlled/cohorts/dev.csv` 替换 `--input <series.csv>`，将 `--output` 指向新的输出目录。模型仅装载一次，依次输出每条记录的 NPZ。正式阶段把清单改为 `cohorts/eva.csv`，使用另一个目录。在相同配置上重入时加 `--resume`，程序核对输入 SHA、版本以及已有 NPZ 的网格长度、完整键和有限值后跳过已完成文件。

输入支持原始 TSB-AD CSV 和有限浮点数的 `[时间, 通道]` NPY。CSV 读取时显式排除 `Label` 列，按其余观测列删除含缺失值的行，保留原始通道顺序。清单的 CSV 校验包括原始字节和评测时钟。通用 NPY 只需提供观测值。预测包写入输入文件原始字节的 SHA，所以要用正式清单核对的包应从同一份 CSV 直接生成。`--mode scales` 执行六个块尺度，写入 `logit_1` 至 `logit_32`、各尺度和累积尺度读出、`s1_8_32`、`geometry`。`--mode controls` 执行下面的十二个 A–G 读出。`both` 对这两组共用相同的逐窗二倍尺度预测。所有方法在相同的标签剔除后的观测时间轴上输出分数。

窗口默认宽 2,048、步长 512。最后一个窗精确贴合序列终点，短序列使用实际长度，每一点的重叠窗 logit 做均值。FP64 累加 logits 并计数。真实输入单位下的各通道中位数为中心，以 IQR/1.349 为尺度，IQR 至少 0.001 时给尺度设 0.001 的下界，否则用 1，转换至 FP32 并裁到 ±30。基础时序前向由指定后端的 `Predictor` 和 `window_engine.Engine` 完成。每种新形状对应一组窗口，首个批次与原模型的单窗前向比较，最大误差阈值为 10⁻⁶。批量依据通道数和实际窗口长度设置，显存紧张时减半。末批通过复制最后一个输入补齐，求和时按真实窗口数计数。真实双视图特征以 FP32 暂存在本地磁盘，约为 `4 × 512 × (T + ceil(T/2))` 字节，该文件在单记录结束时释放。

## 2. A–G 的变量控制

| 输出键 | 如何从同一条观测序列得到分数 |
|---|---|
| `A` | 原传感器值，2,048/512。对每条完整原始观测估计一次共享的中心和尺度。 |
| `B` | 每个原采样点取最近两个值的均值，步长 1。首点按实际个数计算，末尾不足两点的块在其真实末点使用实际块均值，确保在 D 的每个读出时刻，B 的值与 D 完全相同。沿用 A 的共享统计。 |
| `C`、`C_first` | 每个连续、不重叠的两点块取最后一个原值或第一个原值。2,048/512 是压缩后的窗口网格。分别从真实末点或首点线性插回原时钟，两端取最近有效值。 |
| `D` | 同一分块中的原值用 FP64 求均值后转 FP32，与 C 使用相同归一化和真实末点。 |
| `E` | 原始时钟上使用 4,096/1,024，名义物理跨度与 C、D 相同。长度 ≤2,048 时与 A 共用同一结果。 |
| `F_record`、`F_local` | 从 D 出发分别改为用整条压缩序列、用每个压缩窗估计归一化统计。都从 D 的真实末点插值。 |
| `G_pre` | 在 A 和 D 上挂钩读取原分类头 LayerNorm 之前的 512 维逐点向量；先在各自网格上平均重叠窗口，再把 D 的向量沿真实末点对齐到 A。两视图向量等权平均后通过原冻结 FP32 LayerNorm 和线性层。 |
| `G_score` | 使用与 G_pre 相同的两个已对齐向量，各自通过同一个 FP32 冻结分类头再求均值。可隔离把融合移到 LayerNorm 前的影响。 |
| `G_window_score`、`G_window_softplus` | 使用各窗实际 BF16 主干的分类 logits。在每个视图内部先完成重叠窗平均和时间对齐，再取两个视图 logits 的均值，或分别取 Softplus 后再均值。 |

跨尺度系列（下一节）按真实**块中心**对齐，控制实验中的 C/D/F/G 则按真实**块末点**对齐。原始 A 的整段缩放与下一节的 `single_1` 逐窗缩放也不同。这两个因素在代码里分别指定。[输入变换与插值](operations.py) · [冻结模型、分类头钩子与融合](model_inference.py)

## 3. 嵌套尺度、计算预算、三尺度蒸馏

对每个尺度 `d ∈ {1,2,4,8,16,32}`，输入连续、不重叠的 `d` 点块均值，尾块按实际长度。冻结模型在压缩时间轴上逐窗估计归一化，窗口仍为 2,048/512。对 logits 先在该网格重叠平均，再按块中心在原始时钟插值并保持两端，然后逐点用 `logaddexp(0,z)` 算 Softplus。不同尺度的这些正值等权平均。

* `depth` 计算六种单尺度与加入每个倍频尺度后的五个累积读出。逐文件计算 VUS-PR 后再文件等权平均。开发均值在十二位小数相同时保留较短的前缀。
* `coverage` 在固定每条三次尺度前向时，在开发集比较 `1/4/32` 与 `1/8/32`。平局取中间尺度更小的一组。正式阶段只评被锁定的三尺度。它与固定参考 `1/2/4`、六尺度的成本为每个尺度的实际窗口数乘以窗口长度再求和。这项计数反映模型处理的时间位置数量，未换算为秒。
* `compression` 的无拟合方案在 log₂ 尺度轴上对缺失尺度做线性插值，再均匀平均六个倍频，等效为 `1/8/32` 使用 `(1/3,5/12,1/4)`。`fitted` 在每条开发序列中把三个学生轨迹与六尺度教师轨迹去均值，以教师居中平方和为单位计算 Gram 矩阵与目标内积，跳过教师恒定的序列，再文件等权平均。对三个非负、和为 1 的系数，穷举单纯形的七个非空面，以带等式约束的最小二乘求解。候选偏差在十三位小数相同时优先接近等权的系数。按开发来源留一估计各文件的验证分数。只有严格超过等权开发均值的方法进入正式评测；通过的拟合系数会在完整开发集上重估一次，对所有正式文件使用同一向量。在历史设置下，获准的是固定的几何权重。

原始贡献报告中，六尺度、固定等权三尺度、几何三尺度的正式文件均值依次为 47.3132%、47.3795%、47.1983%。三尺度比六尺度的差为 +0.0663 个百分点，按来源内观测簇重采样的 95% 区间为 [−1.2476, +1.5828]。六尺度是榜单投稿配置。[实验设计与开发选择实现](study.py) · [配对复核](protocol/paired-verification.json)

## 4. 按开发、正式顺序复现

六尺度的包可由本目录 `infer --mode scales` 或 `both` 在每份 CSV 上产生，文件名为 `<原始文件名去掉.csv>.npz`。历史缓存另支持 `<stem>.<d>.npz` 布局，每个文件包含 `offline`（压缩网格原始 logit）、`checkpoint`、`source`。必须分别传入含相应分割数据的目录。A–G 的旧归档沿用 `<stem>.npz`；旧包单独存放的 `F_local` 可用相同分割的二倍尺度缓存补齐。

```text
python experiments/controlled/run.py grade --panel coverage --split dev --manifest experiments/controlled/cohorts/dev.csv --data <tsb-csv-dir> --logits <dev-grid-dir> --vendor evaluation/vendor --output <out>/coverage/dev --workers 2
python experiments/controlled/run.py grade --panel coverage --split eva --manifest experiments/controlled/cohorts/eva.csv --data <tsb-csv-dir> --logits <eva-grid-dir> --vendor evaluation/vendor --dev-lock <out>/coverage/dev/summary.json --output <out>/coverage/eva --workers 2
```

对 `depth` 或 `compression`，分别更换 `--panel` 与输出目录，照相同顺序生成该面板自己的开发锁。对 `controls` 额外提供 `--predictions <split-control-dir>`。包含完整 F_local 的新包可以省略控制面板的 `--logits`。程序逐文件保留与输入哈希、清单、评测器和研究代码版本绑定的结果，同一输出目录可中断重入，`per_file.csv` 与 `summary.json` 在全分割成功后产生。`controls` 同时输出 `contrasts.csv`，包含平滑、抽样、交互项 D−C−B+A、物理跨度、归一化和三种串联融合的配对差。VUS-PR 结果以 0–1 保存。默认对各方法复用同一批区间肩部计算，保留原版 250 个阈值、召回积分和每条预先固定的周期；添加 `--stock` 可逐方法调用官方函数基线。完整九指标由整理包的 `evaluation/score_files.py` 提供。

要将某个固定读出交给官方九指标入口，可导出每条序列一个连续的浮点数向量。`--method through_32` 为六尺度。三尺度另可指定 `s1_8_32` 或 `geometry`。对 A–G 则传 `--predictions` 和表中的方法键，例如 `G_pre`。

```text
python experiments/controlled/run.py export --manifest experiments/controlled/cohorts/eva.csv --logits <eva-grid-dir> --method through_32 --output <out>/six-scale-npy
python evaluation/score_files.py --data <tsb-csv-dir> --scores <out>/six-scale-npy --output <out>/nine-metrics --jobs 2
```

## 5. 持续时长、重复观测与配对不确定性

```text
python experiments/controlled/run.py duration --manifest experiments/controlled/cohorts/eva.csv --data <tsb-csv-dir> --logits <eva-grid-dir> --output <out>/duration
python experiments/controlled/run.py paired --manifest experiments/controlled/cohorts/eva.csv --method-csv <out>/coverage/eva/per_file.csv --method s1_8_32 --control-csv <out>/depth/eva/per_file.csv --control through_32 --output <out>/three-vs-six.json
python experiments/controlled/run.py duplicates --manifest experiments/controlled/cohorts/eva.csv --predictions <eva-control-dir> --logits <eva-grid-dir> --output <out>/duplicate-scores.csv
```

`duration` 在每条文件的正常点中精确分配 5% 假阳性预算。若阈值上有并列，阈值处各点以同一分数权重计入，使预算准确成立。它按连续正标签形成事件，将真实长度分为 1–31、32–2,047、≥2,048 点，按每点在事件内的中心位置等分为前、中、后三段。一点事件只贡献中段。每段先平均同一文件内的事件，再按含有该段的文件等权汇总，同时保留事件数、点数及按事件等权的辅助结果。标签仅用于事后解释覆盖率。历史测量的长事件中段覆盖率为相邻三尺度 19.39%、分散三尺度 36.77%、六尺度 42.29%，对应 8 个文件中 12 起事件。

`paired` 的主估计使用正式 180 文件等权。各来源内有放回抽取独立观测矩阵，保留其所有带标签的重复文件，以原始文件数固定 17 个来源的权重，40,000 次，seed 17。另一项来源等权区间先对同一观测及来源内结果平均，再对 17 个来源重采样 10,000 次，seed 17。两种区间的估计对象不同。`duplicates` 对同一观测矩阵下不同文件独立算出的十二条分数轨迹核对逐点相等和最大差。[诊断代码](diagnostics.py)

## 6. 验证安装和数值

```text
python experiments/controlled/run.py selfcheck --head
python experiments/controlled/run.py check-model --backend <backend-dir> --weights <srsa-256-step16000.pt>
python experiments/controlled/run.py check-real --manifest experiments/controlled/cohorts/eva.csv --data <tsb-csv-dir> --logits <eva-grid-dir> --vendor evaluation/vendor
```

第一条可在 CPU 上验证 24 组边界组合、末块、插值、成本、单纯形解、并列误报预算及分类头几何。省略 `--head` 可仅用 NumPy/pandas 运行。第二条直接装载公开 16k 权重，在一条固定的 35 点、4 通道输入上用 CPU FP32 跑通六种尺度和十二条 A–G 轨迹。它核对实际冻结头的前向顺序与仿射等式。第三条从真实原始 CSV 和独立归档 logits 验证 MSL、SMAP、OPPORTUNITY、TAO 四条序列，对等权三尺度、六尺度、几何三尺度逐点校验十二个 SHA-256，并核对官方 VUS-PR 和批算积分。可用 `--file` 指定[记录](protocol/reference_cases.json)中的一个文件。本次重构复核中十二个哈希全部吻合，积分最大绝对差为 1.39×10⁻¹⁶。[验证代码](checks.py) · [实测记录](protocol/refactor-verification.json)
