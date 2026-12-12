# TSB-AD-M 榜单源码与成对诊断

2026-12-11 核对了官方页面标注为 2026-10-20 更新的榜单。页面将 VUS-PR 显示为 0–1、保留两位小数。下表用公开逐文件表和同一批 180 个文件重算百分制均值。达到 42% 是本项目阶段目标，与榜首 CHARM(kNN) 的实测均值仍有距离。[官方说明](https://thedatumorg.github.io/TSB-AD/#leaderboard) · [当前榜单](https://thedatumorg.github.io/TSB-AD/static/leaderboard/TSB-AD-updated.html)

| 方法 | 榜单 TSB-AD-M | 逐文件均值 VUS-PR ↑ | 评分所需信息 |
|---|---:|---:|---|
| CHARM(kNN) | 0.54 | 53.94% | 基准提供的参考前缀、远端预训练窗口表征、全序列尺度校准 |
| AxonAD | 0.50 | 49.54% | 参考前缀训练和校准、重建与预测表征差异 |
| CHARM(ZS) | 0.46 | 45.89% | 从整条无标签序列构建伪参考集 |
| StreamVAE | 0.44 | 43.53% | 参考前缀训练、概率重建 |
| SRSA 16k | — | 39.855774% | 冻结模型、参考前缀通道缩放、2048/512 滑动推理 |
| xLSTMAD | 0.39 | 39.23% | 参考前缀训练、窗口重建 |
| TSPulse(FT) | 0.39 | 38.66% | 参考前缀微调、掩码重建 |
| TSPulse(ZS) | 0.36 | 36.10% | 预训练权重、掩码重建 |

## 从代码得到的结论

**CHARM(kNN)**。榜单链接指向专门的 runner。它同时计算两个分支。表征分支对 64、128、256 点窗口调用 CHARM 服务，先沿时间 patch 取最大值，再沿通道取均值，用查询向量和参考向量单位化后的余弦距离计算最近 3 个参考窗的平均距离。统计分支把窗口里的时间及通道作为同一组标量，计算标准差、极差、最大值、最小值和均值，逐维按参考统计向量的均值和标准差缩放后计算 3 近邻欧氏均距。统计尺度为 16、32、64、128、256、512，2–3 通道的实例仅取 128。各分支按查询窗覆盖范围平均回填逐点分数，分别对整条点分数做 z 标准化、逐点跨尺度取最大值，最后两支相加并做 min-max 缩放。参考库超过 10,000 窗时随机无放回抽样。普通 `models/CHARM.py` 只实现了较早的 embedding kNN 接口。公开 runner 可审计，嵌入的服务端编码器未包含在这个脚本中。[榜单对应 runner](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/benchmark_exp/Run_CHARM.py) · [旧接口](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/models/CHARM.py)

**CHARM(ZS)**。同一 runner 在整条序列计算单一 128 点尺度的窗口嵌入。20 个随机种子的 Isolation Forest 对单位向量给出平均可疑度，以低于或等于该序列第 70 百分位者构造伪参考库。窗口分数是 min-max 后的 3 近邻余弦均距，加上 0.4 倍 min-max 后的窗口标准差，再覆盖平均到时间点。该做法使用整条无标签序列，可用于离线转导。实时流只有过去数据时需重新定义并验证。0.70 与 0.4 是对照方法的已发表配置，本研究不会依靠这两个数声称冻结 SRSA 获得提升。[ZS 实现](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/benchmark_exp/Run_CHARM.py#L218)

**AxonAD**。模型用因果扩张卷积从历史生成预测 query，通过 EMA 教师提供表征目标。窗口有两种可观测误差。重建误差在通道上求平方误差之和，再沿窗口时间取均值。表征误差是窗口末端预测 query 与目标 query 的余弦距离在注意力头和尾部时间上的均值。两条误差各自减训练误差中位数、除以训练 IQR 后相加，按窗中心对齐。训练代码另计算注意力 KL 作诊断，最终分数表达式只有前两项。TSB-AD-M 注册配置为 100 点窗、尾部 10 步、预测步长 1。可以检验冻结 SRSA 的判别分数是否与参考分布偏离程度互补。单纯增大注意力深度不能直接产生这两条不同的证据。[检测器与评分](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/models/AxonAD.py#L611) · [配置](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/HP_list.py)

**StreamVAE**。训练前缀提供每通道均值与标准差。模型在隐表示上学习 EMA，一路用平滑分量的一阶差分形成查询，另一路用原分量减 EMA 的偏差形成查询。解码器重构通道均值并学习每通道噪声尺度，后者在时间上共享。推理使用均值潜变量，分数为高斯负对数似然在通道上求和、在时间上取均值，一个窗口对应一个居中对齐的分数。这个例子支持分别检查趋势、局部残差和噪声尺度，并不能证明把同样变换加到 SRSA 输入上一定有效。[双分支与评分](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/models/StreamVAE.py#L167) · [输入标准化](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/model_wrapper.py#L516)

**TSPulse**。TSB-AD 的多变量注册配置对 FT 和 ZS 都选择 `time` 模式，聚合长度 96。FT 在提供的训练部分更新参数。IBM 的评分函数对上下文末端的 patch 做掩码重建并拼接结果，计算原值与重建值间的平方误差，对目标时间段和通道求均值。库还提供 FFT 重建和预测两种证据，每种的语义和边界处理不同。不能把多域融合的功劳归给仅选择 time 模式的这两行榜单结果。[TSB 适配器](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/models/TSPulse.py) · [IBM 模型评分实现](https://github.com/ibm-granite/granite-tsfm/blob/4033eaee2c5548016bdb7b19f4ab60e4e0971532/tsfm_public/models/tspulse/utils/ad_helpers.py#L103)

**xLSTMAD**。窗口经过输入投影、xLSTM 编解码和输出投影，训练时用均方误差。测试时直接对整个窗口的时间和通道维取均方误差，用窗口最右点对齐此前窗口的分数，在最前端复制首窗分数。官方配置使用 50 点窗口和 40 维 embedding。同为重建误差，xLSTMAD 的右端对齐与 AxonAD/StreamVAE 的中心对齐会给同一短事件带来不同的定位偏差。评估所有变换前应先验证分数对齐。[训练与推理](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/models/xLSTMAD.py#L98)

## 各来源上的诊断

逐行按完整文件名配对，统一消除可选的 `.csv` 后缀。表内数值是各来源的逐文件算术平均。官方单一方法的输出仅用于诊断难点。未使用测试标签逐文件选方法、选窗口或形成组合结果。原报告显示为 39.85 的基线，其原始均值是 39.855774%。180 个文件中有 20 个文件名所记首异常位置早于前缀末尾，因此“参考前缀”的含义不能提升为“保证无异常”。所有方法均按官方表本身的配置解释，训练资料、是否适配或前视范围并不相同。[官方逐文件成绩](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5/benchmark_exp/leaderboard_results) · [SRSA 公开提交](https://github.com/TheDatumOrg/TSB-AD/pull/93)

| 来源 | 文件 | SRSA | CHARM(kNN) | CHARM(ZS) | AxonAD | StreamVAE | xLSTMAD |
|---|---:|---:|---:|---:|---:|---:|---:|
| GHL | 23 | 1.61 | 30.44 | 1.32 | 47.39 | 1.69 | 1.94 |
| SVDB | 28 | 26.07 | 61.35 | 70.75 | 48.22 | 48.33 | 34.30 |
| MITDB | 11 | 8.57 | 45.74 | 43.14 | 19.60 | 16.31 | 14.13 |
| Exathlon | 25 | 76.97 | 93.05 | 98.76 | 98.09 | 91.73 | 94.44 |
| MSL | 14 | 54.91 | 53.75 | 27.41 | 33.92 | 43.68 | 33.24 |
| SMD | 20 | 44.47 | 28.53 | 27.99 | 42.77 | 39.75 | 40.20 |

GHL 的结果提示应把“是否偏离本设备的历史运行范围”和“当前窗是否具有常见异常形态”作为独立证据进行对照，尤其需要分开测试参考前缀和无参考版本。SVDB 上两个 CHARM 变体都明显领先 SRSA，提示检查窗口形态的相似性。公开汇总不能拆分 CHARM 的 embedding、统计分支和对齐的贡献。Exathlon 同时有多种方法得分很高，持续状态覆盖是可检验的候选解释。在 MSL、SMD 上则要检验融合对已有强项的损失。以上差距不等于新方案可实际获得的提升。

审计代码 `source_audit.py` 与本说明位于同一目录，运行后生成 `source_comparison.json`。该文件保留 17 个来源、所有逐方法算术均值、与 SRSA 的配对变化、胜负文件数、对 180 文件总均值的贡献及输入文件 SHA-256。无随机抽样、无模型训练、无测试集选择规则。精确对照表来自官方仓库快照 303dffbfc11612995b17b06633f8c9d0ea0e38e5。IBM 链接固定的是为解释内部计算而检查的版本，不表示官方提交当时一定使用相同依赖版本。
