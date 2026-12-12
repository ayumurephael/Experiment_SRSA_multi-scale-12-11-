# 固定方法索引

每个 ID 对应同一个观测协议、评分公式与窗口设置。VUS-PR 以官方 180 个文件等权计算。代码列链接到生成该条研究记录的版本，日常推理可在 `inference/predict.py` 用相同 ID 调用。完整的参数和摘要见[分析报告](report/SRSA冻结权重47目标分析.html)，逐文件矩阵及源文件哈希见[方法清单](results/methods.csv)。

## 仅模型使用指定段

| 方法 ID | 配置 | VUS-PR ↑ | 研究代码 | 逐文件或汇总证据 |
|---|---|---:|---|---|
| `m_db212143ae` | 双尺度 + 前 10%统计 · 高斯 | 46.6291% | [references](<reference/experiments/views/raw/references.py>) | [查看](<reference/evidence/views/raw/reference-controls-per-file.csv>) |
| `m_bff0622615` | 六尺度 + 五折统计 · 高斯 | 46.1722% | [six_transfer](<reference/experiments/views/raw/six_transfer.py>) | [查看](<reference/evidence/views/raw/six_transfer.csv>) |
| `m_ff2c5a9e6d` | 六尺度 + 五折统计 · Fisher | 46.1555% | [portable_fisher](<reference/experiments/views/raw/portable_fisher.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/1-2-4-8-16-32/per_file.csv>) |
| `m_09ea5f976b` | 双尺度 + 分块中位统计 · 高斯 | 45.3119% | [median_blocks](<reference/experiments/views/median_blocks.py>) | [查看](<reference/evidence/views/raw/median_blocks/eva-receipts.zip>) |
| `m_4a2334a724` | 双尺度 + 全段自身建库统计 · 高斯 | 45.2153% | [references](<reference/experiments/views/raw/references.py>) | [查看](<reference/evidence/views/raw/reference-controls-per-file.csv>) |
| `m_8f166558fc` | 双尺度 + 前 50%统计 · 高斯 | 45.0981% | [references](<reference/experiments/views/raw/references.py>) | [查看](<reference/evidence/views/raw/reference-controls-per-file.csv>) |
| `m_4975533172` | 双尺度 + 五折统计 · Fisher | 44.9580% | [fisher_compact_views](<reference/experiments/views/raw/fisher_compact_views.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/1-8/per_file.csv>) |
| `m_762f5e63da` | 双尺度 + 五折隔离参考统计 · 高斯 | 44.8217% | [references](<reference/experiments/views/raw/references.py>) | [查看](<reference/evidence/views/raw/reference-controls-per-file.csv>) |
| `m_cfe940780f` | 原始时间网格 + 五折统计 · 高斯 | 43.5239% | [fisher_compact_views](<reference/experiments/views/raw/fisher_compact_views.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/1/per_file.csv>) |
| `m_7498c0ee5a` | 原始时间网格 + 五折统计 · Fisher | 43.4230% | [fisher_compact_views](<reference/experiments/views/raw/fisher_compact_views.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/1/per_file.csv>) |
| `m_e8a524e4c7` | 32 倍 + 五折统计 · Fisher | 41.8017% | [portable_fisher](<reference/experiments/views/raw/portable_fisher.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/32/per_file.csv>) |
| `m_8507951d0e` | 32 倍 + 五折统计 · 高斯 | 41.2450% | [portable_fisher](<reference/experiments/views/raw/portable_fisher.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/32/per_file.csv>) |

## 双方使用指定段

| 方法 ID | 配置 | VUS-PR ↑ | 研究代码 | 逐文件或汇总证据 |
|---|---|---:|---|---|
| `m_8355a85381` | 六尺度 + 原统计 · Fisher | 49.5105% | [copula_transfer](<reference/experiments/views/raw/copula_transfer.py>) | [查看](<reference/evidence/views/raw/copula/eva.csv>) |
| `m_5568cda33a` | 六尺度 + 原统计 · 高斯 | 49.2557% | [six_transfer](<reference/experiments/views/raw/six_transfer.py>) | [查看](<reference/evidence/views/raw/six_transfer.csv>) |
| `m_d225c4656a` | 双尺度 + 原统计 · Fisher | 48.8640% | [copula_transfer](<reference/experiments/views/raw/copula_transfer.py>) | [查看](<reference/evidence/views/raw/copula/eva.csv>) |
| `m_2b70881c45` | 双尺度 + 原统计 · 高斯 | 48.7546% | [six_transfer](<reference/experiments/views/raw/six_transfer.py>) | [查看](<reference/evidence/views/raw/six_transfer.csv>) |
| `m_9ba701fddb` | 双尺度 + 对称统计 · 高斯 | 48.3951% | [invariant_transfer](<reference/experiments/views/raw/invariant_transfer.py>) | [查看](<reference/evidence/views/raw/invariant/eva.csv>) |
| `m_581fabada4` | 指定段统计单用 | 45.7193% | [run](<reference/experiments/views/raw/run.py>) | [查看](<reference/evidence/views/raw/eva.csv>) |
| `m_98812b1233` | 指定段对称统计单用 | 42.9614% | [invariant_transfer](<reference/experiments/views/raw/invariant_transfer.py>) | [查看](<reference/evidence/views/raw/invariant/eva.csv>) |

## 只用观测，取前 10% 建库

| 方法 ID | 配置 | VUS-PR ↑ | 研究代码 | 逐文件或汇总证据 |
|---|---|---:|---|---|
| `m_aabc704e8c` | 前 10% 自建库 · 统计单用 | 43.1162% | [references](<reference/experiments/views/raw/references.py>) | [查看](<reference/evidence/views/raw/reference-controls-per-file.csv>) |

## 指定段归一化

| 方法 ID | 配置 | VUS-PR ↑ | 研究代码 | 逐文件或汇总证据 |
|---|---|---:|---|---|
| `m_a9b31e74e8` | 六尺度＋自相关平滑 | 46.6029% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) · [scale_fusion](<reference/experiments/views/scale_fusion.py>) · [state_experiment](<reference/experiments/views/state_experiment.py>) · [state_scores](<reference/experiments/views/state_scores.py>) | [查看](<reference/evidence/views/fusion/eva-receipts.zip>) |
| `m_d8e172ac6c` | 等权 logit · 1 / 2 / 4 / 8 / 16 / 32 | 46.5169% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) | [查看](<reference/evidence/early/scale8/multires-receipts.zip>) |
| `m_a1083be414` | 等权 logit · 1 / 4 / 16 / 32 | 46.2869% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) | [查看](<reference/evidence/early/scale8/multires-receipts.zip>) |
| `m_01e4360d63` | 等权 logit · 1 / 8 / 32 | 45.9440% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) | [查看](<reference/evidence/early/scale8/multires-receipts.zip>) |
| `m_40e89cc446` | 六尺度＋条件树叶异常分数 | 45.1930% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) · [leaf_scores](<reference/experiments/views/leaf_scores.py>) · [leaf_experiment](<reference/experiments/views/leaf_experiment.py>) · [leaf_six](<reference/experiments/views/leaf_six.py>) | [查看](<reference/evidence/views/leaf/six-receipts.zip>) |
| `m_ccbb7ea90a` | 六尺度＋PCA 支持范围修正 | 45.1630% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) · [pca_views](<reference/experiments/views/pca_views.py>) · [pca_support](<reference/experiments/views/pca_support.py>) · [pca_six](<reference/experiments/views/pca_six.py>) | [查看](<reference/evidence/views/pca/six-receipts.zip>) |
| `m_b9fbd4efd4` | 双尺度＋自相关平滑 | 45.0006% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) · [scale_fusion](<reference/experiments/views/scale_fusion.py>) · [state_experiment](<reference/experiments/views/state_experiment.py>) · [state_scores](<reference/experiments/views/state_scores.py>) | [查看](<reference/evidence/views/fusion/eva-receipts.zip>) |
| `m_1bb433ddd2` | 等权 logit · 1 / 2 / 4 / 8 | 44.7991% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) | [查看](<reference/evidence/early/scale8/multires-receipts.zip>) |
| `m_5286bb0e71` | 等权 logit · 1 / 8 | 44.6585% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) | [查看](<reference/evidence/early/scale8/results-receipts.zip>) |
| `m_89363b390b` | 双尺度＋条件树叶异常分数 | 44.5076% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) · [leaf_scores](<reference/experiments/views/leaf_scores.py>) · [leaf_experiment](<reference/experiments/views/leaf_experiment.py>) | [查看](<reference/evidence/views/leaf/eva-receipts.zip>) |
| `m_e67bdff93e` | 双尺度＋PCA 支持范围修正 | 44.0465% | [inference_multiview](<reference/experiments/early/inference_multiview.py>) · [scale8](<reference/experiments/early/scale8.py>) · [resolution](<reference/experiments/early/resolution.py>) · [pca_views](<reference/experiments/views/pca_views.py>) · [pca_support](<reference/experiments/views/pca_support.py>) | [查看](<reference/evidence/views/pca/support/eva-receipts.zip>) |

## 无指定段，整段离线

| 方法 ID | 配置 | VUS-PR ↑ | 研究代码 | 逐文件或汇总证据 |
|---|---|---:|---|---|
| `m_e43e2bbb8f` | Softplus · 1/8/32 | 47.3795% | [infer_selected](<reference/experiments/controlled/infer_selected.py>) · [coverage_budget](<reference/experiments/controlled/coverage_budget.py>) | [查看](<reference/evidence/controlled/metrics/coverage_budget/eva_per_file.csv>) |
| `m_08aeacdfbb` | 六尺度 SRSA，逐尺度 Softplus 后取均值 | 47.3132% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [portable_operators](<reference/experiments/views/portable_operators.py>) · [portable_operator_trial](<reference/experiments/views/portable_operator_trial.py>) | [查看](<reference/evidence/views/portable-operators/eva/per_file.csv>) |
| `m_9e9f8705a3` | 六尺度 Softplus ＋ 分块中位近邻，高斯秩融合 | 47.2654% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [portable_operators](<reference/experiments/views/portable_operators.py>) · [median_crossfit](<reference/experiments/views/raw/median_crossfit.py>) · [feedback_fusion](<reference/experiments/views/feedback_fusion.py>) | [查看](<reference/evidence/views/feedback-fusion/local/eva/per_file.csv>) |
| `m_d260242b54` | 六尺度 SRSA ＋ 分块中位近邻，高斯秩融合 | 47.2122% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [median_crossfit](<reference/experiments/views/raw/median_crossfit.py>) · [median_mix](<reference/experiments/views/median_mix.py>) | [查看](<reference/evidence/views/median-results/eva/1-2-4-8-16-32/summary.json>) |
| `m_89f88f1792` | Softplus · 1/8/32 · 对数尺度插值 | 47.1983% | [infer_selected](<reference/experiments/controlled/infer_selected.py>) · [compress_scales](<reference/experiments/controlled/compress_scales.py>) | [查看](<reference/evidence/controlled/metrics/scale_compression/eva_per_file.csv>) |
| `m_b965225cab` | 六尺度 SRSA | 47.1976% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) | [查看](<reference/evidence/views/portable-results/eva/1-2-4-8-16-32/summary.json>) |
| `m_33a541e4e7` | Softplus · 1/2/4/8/16 | 46.8807% | [infer_selected](<reference/experiments/controlled/infer_selected.py>) · [grade](<reference/experiments/controlled/grade.py>) | [查看](<reference/evidence/controlled/metrics/scale_depth/eva_per_file.csv>) |
| `m_fb11316500` | 六尺度 SRSA ＋ 五折近邻，高斯秩融合 | 46.6726% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) · [crossfit](<reference/experiments/views/raw/crossfit.py>) | [查看](<reference/evidence/views/portable-results/eva/1-2-4-8-16-32/summary.json>) |
| `m_e57190e6a1` | 六尺度 SRSA ＋ 五折近邻，Fisher 融合 | 46.4410% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) · [portable_fisher](<reference/experiments/views/raw/portable_fisher.py>) · [tail_score](<reference/experiments/views/raw/tail_score.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/1-2-4-8-16-32/summary.json>) |
| `m_0db3e00dbf` | 原始＋8 倍 SRSA ＋ 五折近邻，高斯秩融合 | 45.4329% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) · [crossfit](<reference/experiments/views/raw/crossfit.py>) | [查看](<reference/evidence/views/portable-results/eva/1-8/summary.json>) |
| `m_8907ed4297` | Softplus · 1/2/4/8 | 45.3652% | [infer_selected](<reference/experiments/controlled/infer_selected.py>) · [grade](<reference/experiments/controlled/grade.py>) | [查看](<reference/evidence/controlled/metrics/scale_depth/eva_per_file.csv>) |
| `m_de561adedf` | 原始＋8 倍 SRSA ＋ 五折近邻，Fisher 融合 | 45.3380% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) · [fisher_compact_views](<reference/experiments/views/raw/fisher_compact_views.py>) · [tail_score](<reference/experiments/views/raw/tail_score.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/1-8/summary.json>) |
| `m_68ce5b4797` | 原始＋8 倍 SRSA | 44.9491% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) | [查看](<reference/evidence/views/portable-results/eva/1-8/summary.json>) |
| `m_0192308dfc` | Softplus · 1/2/4 | 43.3758% | [infer_selected](<reference/experiments/controlled/infer_selected.py>) · [grade](<reference/experiments/controlled/grade.py>) | [查看](<reference/evidence/controlled/metrics/scale_depth/eva_per_file.csv>) |
| `m_8a186d5584` | 32 倍 SRSA ＋ 五折近邻，Fisher 融合 | 42.2609% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) · [portable_fisher](<reference/experiments/views/raw/portable_fisher.py>) · [tail_score](<reference/experiments/views/raw/tail_score.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/32/summary.json>) |
| `m_fe8c5eed05` | 32 倍 SRSA ＋ 五折近邻，高斯秩融合 | 41.8394% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) · [crossfit](<reference/experiments/views/raw/crossfit.py>) | [查看](<reference/evidence/views/portable-results/eva/32/summary.json>) |
| `m_00fcea1d70` | 32 倍 SRSA ＋ 分块中位近邻，高斯秩融合 | 41.7345% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [median_crossfit](<reference/experiments/views/raw/median_crossfit.py>) · [median_mix](<reference/experiments/views/median_mix.py>) | [查看](<reference/evidence/views/median-results/eva/32/summary.json>) |
| `m_1965471d2d` | 原始时间网格 SRSA ＋ 五折近邻，高斯秩融合 | 41.4094% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) · [crossfit](<reference/experiments/views/raw/crossfit.py>) | [查看](<reference/evidence/views/portable-results/eva/1/summary.json>) |
| `m_fc11286841` | 原始时间网格 SRSA ＋ 五折近邻，Fisher 融合 | 41.2456% | [predict_portable](<reference/experiments/views/predict_portable.py>) · [no_tr](<reference/experiments/views/no_tr.py>) · [portable_score](<reference/experiments/views/portable_score.py>) · [fisher_compact_views](<reference/experiments/views/raw/fisher_compact_views.py>) · [tail_score](<reference/experiments/views/raw/tail_score.py>) | [查看](<reference/evidence/views/raw/portable-fisher/eva/1/summary.json>) |
| `m_73e775c734` | Softplus · 1/2 | 40.2303% | [infer_selected](<reference/experiments/controlled/infer_selected.py>) · [grade](<reference/experiments/controlled/grade.py>) | [查看](<reference/evidence/controlled/metrics/scale_depth/eva_per_file.csv>) |

