# 主实验 · 论文 §5.1–5.3、附录 A 和 B.1

[原始实验快照](https://github.com/FSmisaka/Category_Exposure_Optimization_in_RecSys/tree/19d7a437f3975da7d99ce3563160c008efcd024d/reports/kuairec_big)中以下文件按原精度保留。请从仓库根目录运行 `python main.py reference` 查看复算结果，或 `python main.py train --protocol main` 从原始 KuaiRec 重训。完整环境见[项目说明](../../README.md)。

| 文件 | 内容及使用方式 |
|---|---|
| `reference/results_x1000.csv` | 5 个日志种子 × 3 档 × 8 个后端 × 6 种排序。Recall 和 NDCG 是乘 1,000 后的绝对值。程序从绝对值重算差值。 |
| `reference/paired_x1000.csv` | 原用户配对重抽样的点估计、区间和胜负计数。复算时检查点估计、计数与逐轮记录的一致性，引用已保存的区间端点。 |
| `reference/sources.json` | 原始 CSV 指纹与当时的中间文件记录。重训仅校验原始 CSV，避免将 ZIP 平台元数据当成样本差异。 |
| `reference/up_manifest.json` | 原始支持率、组映射、权重、运行版本和输入指纹，可用于比对再生成的日志。 |

每个条件只训练一个检查点。`alpha` 是验证集选择的加分权重，`ordered_change_rate` 统计前十名序列变化，`set_change_rate` 只统计成员更换。`mean_guided` 是 MeanShare，`NL_guided` 和 `FC_guided` 是 MDP² 的两种打分方法。
