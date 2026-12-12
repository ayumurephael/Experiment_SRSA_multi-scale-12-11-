# 研究代码与结果出处

[报告](../report/SRSA冻结权重47目标分析.html)中的本地链接已改为本副本的相对路径。每个方法的 ID、信息条件、研究脚本、源 SHA-256 和证据文件可在一行中查到。[方法与文件索引](../results/methods.csv)

| 目录 | 内容 |
|---|---|
| `experiments/early`、`experiments/cases` | 早期目标分析、事件读数与案例诊断 |
| `experiments/views` | 输入视图、尺度读出、统计证据、参考条件与无前缀实验的研究实现 |
| `experiments/controlled` | 实验 3 的原研究实现，含尺度预算、压缩与 A–G 对照 |
| `experiments/metric_checks` | 原研究使用的积分与区间计算工具 |
| `evidence` | 配置、开发集记录、逐文件成绩、归档回执与成对诊断 |
| `assets` | 报告引用的固定主干推理工具包及其源码快照 |

日常推理和评测从主目录的 `inference`、`evaluation`、`experiments` 进入。这里保留了生成历史结果时使用的源文件；部分原始脚本的默认路径、导入及集群调度参数依赖当时的运行环境。迁移到其他机器可直接使用整理后的入口，另用本目录检查公式、对照和来源。[使用指南](../README.md)

原报告中指向逐文件回执目录的链接现指向同内容的 JSON 压缩包。报告的源指纹、重定位后指纹、归档时刻和每份文件的映射保存在索引中。CSV 与原始标签、16k 权重和体积较大的逐点缓存由运行者按需提供；官方文件名单、报告引用的直接结果和逐文件回执随此副本保存。[来源索引](source-index.json) · [受控实验结果目录](evidence/controlled/metrics/README.md)
