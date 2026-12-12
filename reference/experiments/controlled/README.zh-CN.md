# 实验三的复算入口

本目录使用冻结的 SRSA-256 step 16,000 权重。TSB-AD-M 的开发清单有 12 个观测内容与正式集均不同的文件，正式清单有 180 个文件。各文件独立打分，宏平均按文件等权。完整设计见 [design.json](../../evidence/controlled/design.json)。阶段二只在开发集的两个中间倍率之间做一次全局选择，见 [coverage_design.json](../../evidence/controlled/coverage_design.json)。

## 从自己的观测矩阵生成分数

准备一个只含有限观测的浮点 `[时间, 通道]` NumPy 数组，解压既有的 [固定主干推理包](../../assets/SRSA-16k-%E7%A6%BB%E7%BA%BF%E6%8E%A8%E7%90%86.zip)，下载 [16k 权重](https://huggingface.co/ayumurephael/SRSA-256-step16000/resolve/ae5837d89e66a0e1d1acc34e2209f7302ab606cf/srsa-256-step16000.pt)。云端参考环境采用 Linux、PyTorch 2.2.1+cu121、A100 的 BF16 矩阵乘和 FP32 状态。权重文件 SHA-256 为 `7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa`。

```bash
python infer_selected.py --bundle /path/to/unpacked-srsa --weights srsa-256-step16000.pt --observations observations.npy --scales 1-8-32 --output spread3.npy
python predict_controls.py --bundle /path/to/unpacked-srsa --weights srsa-256-step16000.pt --observations observations.npy --scratch /path/to/temporary-space --output controls.npz
```

`infer_selected.py` 输出每个原始时间点的分数。可将三个尺度换为 1-2、1-2-4、1-2-4-8、1-2-4-8-16、1-2-4-8-16-32。末块中心根据实际长度计算，重叠窗的 logits 在各自网格先平均，插值回原始时钟后逐尺度取 Softplus，再等权平均。指定 1-8-32 和 `--readout octave-interpolation` 时，三个权重固定为 1/3、5/12、1/4。`predict_controls.py` 输出 A、B、C、C_first、D、E、F_record、F_local、G_pre、G_score、G_window_score 和事先追加的 [G_window_softplus 对照](../../evidence/controlled/g_readout_addendum.json)，在单份输入上使用整段原始统计隔离 A–E 的变量。G 临时保存原始和二倍视图的逐点向量，预计临时空间为 `4 × 512 × (T + ceil(T/2))` 字节。各个控制的准确定义与端点时钟见设计文件。

## 使用项目归档复算 TSB-AD-M

下列命令的工作目录为本文件所在目录。Windows 工作区使用 `D:/桌面/AutoResearch/.venv/Scripts/python.exe` 运行 Python。按顺序先生成开发记录，再在同一设计下生成正式记录。

```text
python grade.py scale_depth dev
python grade.py scale_depth eva
python coverage_budget.py dev
python coverage_budget.py eva
python compress_scales.py dev
python compress_scales.py eva
python audit.py
python event_duration.py
python make_section.py
python ../2026-12-11-srsa-vuspr/publish.py
```

`grade.py scale_depth` 读取既有已校验的 1,080 份正式分尺度模型输出。`coverage_budget.py` 冻结 12 份开发序列选定的三个倍率，正式阶段只评这一项。两个入口先生成固定的观测分数，再连接标签、调用 TSB-AD 的 250 阈值 VUS 积分。结果位于 [metrics](../../evidence/controlled/metrics/README.md)；[audit.py](audit.py) 用四个来源的文件直接调用上游未改动的积分函数。[event_duration.py](event_duration.py) 按 5% 正常点误报预算、原始事件持续时长与三个阶段诊断已锁定分数，预算落在并列分数上时使用恰好分配预算的命中权重。

## A–G 的云端运行与回收

控制实验运行于 2227 节点的 `/data1/zhangchen/2026-12-11/srsa-experiment3`。[实际运行回执](../../evidence/controlled/runtime.json) 保存了运行时版本和数值计算代码指纹。输入文件从原始 TSB-AD-M 读取，计算前核对原始文件 SHA-256，再只取观测列。逐文件输出先写临时文件，全部有限值和点数检查通过后原子发布。主工人使用 GPU 3，0、1、2 号 GPU 分别等待指定官方分片产出完整文件并释放锁后才开始领取记录。参与并行的 GPU 使用相互排斥的文件锁。各文件的阶段耗时和仅做数值检查的线性头误差保存在 `.npz` 的 `telemetry` 字段。

本地 `python follow.py` 回收至 `scores/dev` 与 `scores/eva`，对同一数组和标签计算完整配对诊断。收齐开发集后再启动正式集。正式结果全部齐全时才把严格高于 40% 的配置写入既有 HTML。[progress.json](../../evidence/controlled/progress.json) 记录最近一次实际回收情况。操作系统文件锁确保同一时间只有一个控制器可以处理文件。以 `--standby` 运行的备用控制器等待旧实例释放锁，接管中断任务，或在原任务已完成时复核交付并退出。只需复核一次进度时，可运行 `python remote_run.py status`。所有凭据使用主机已有的研究连接配置。

[查看研究 HTML](../../../report/SRSA%E5%86%BB%E7%BB%93%E6%9D%83%E9%87%8D47%E7%9B%AE%E6%A0%87%E5%88%86%E6%9E%90.html#experiment3)
