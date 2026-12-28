# 类别曝光重排初稿的实验复核

[中文审阅与实验复核](evidence_review_zh.pdf)依据初稿、附录与本地实验存档撰写。这里的复算和新增实验没有输入盲评模型，不参与录用概率计算。原 PDF 和训练结果均保持不变。

## 怎样理解这组数字

所有差值均以 NDCG@10 × 1,000 表示。主实验中 FC 相对原榜的 +5.753 等于原始尺度上的 +0.005753。文稿有三种不同层次的证据。

- 在现有视频池内改变训练日志的生成规则，可以讨论这次改变如何影响固定反馈下的排序结果。
- 同一用户和视频的回放标签保持不变。它无法显示观看者会不会因为周围的内容不同而更愿意看完同一条视频。
- 仿真能检验预设反应机制下的决策表现。第 19 页的整列反应随整张列表变化，但全列表命中期望中的组成项可写成常数减去各组平方偏差之和。若要检验组间互补或替代对总收益的作用，可加入不可按各组单独求和的交互项，并让各仿真场景的效应幅度可比。

## 从存档复算

在项目根目录用安装了 NumPy 和 pandas 的 Python 环境运行。每条命令只在本目录内写入相应的汇总 CSV。

```bash
.venv/bin/python -B reports/p_accept_neurips2026/check_tables.py
.venv/bin/python -B reports/p_accept_neurips2026/check_personalization.py
.venv/bin/python -B reports/p_accept_neurips2026/check_bonus.py
```

| 脚本 | 输入 | 输出 |
| --- | --- | --- |
| [check_tables.py](check_tables.py) | [主实验逐组记录](../kuairec_big/reference/results_x1000.csv)、[冷启动逐组记录](../kuairec_table5/per_run.csv) | [共同领先幅度](backend_margins.csv)、[中位差与敏感性](trend_sensitivity.csv) |
| [check_personalization.py](check_personalization.py) | 本地 FC 交叉实验的候选、原始得分、森林目标和[汇总参照](../kuairec_big/fc_cross/cells_x1000.csv) | [置换结果](personalization_summary.csv)、[40 组明细](personalization_cells.csv) |
| [check_bonus.py](check_bonus.py) | 同一批检查点和各用户各组的响应曲线 | [补值对照](bonus_summary.csv)、[40 组明细](bonus_cells.csv) |

第一项使用主实验与时间切分的两套原始汇总，各有 120 组。先按后端和日志类型平均各方法，再判断两种森林是否都高于两种局部方法。共同领先幅度为两种森林的最低分减去两种局部方法的最高分。敏感性表中 all 表示全样本，drop 表示去掉一个种子或后端，only 表示只用一个日志种子，other_six 表示去掉 SASRec 和 Caser。后端子集是看过结果后选的。

后两项需要本地已有的 [FC 交叉实验](../kuairec_big/fc_cross/README.md)存档，位于 `results/kuairec_big/`。仅包含四个后端、两种日志和五个种子，未重新拟合网络或森林。P 表示偏好，H 表示偏好加热门。这里的模型由本地单独训练，不能与论文主表直接合并。没有使用测试标签选权重。每组均通过断言核对原策略逐用户 NDCG。为了减少重复排序，每组只保留组内前十名，因为同组视频统一加分，组内第十一名及以后不可能进入最终前十。另用全部 1,000 个候选核对了 40 组的第一次置换。

### 置换与补值

原 FC 和置换后的 FC 在验证、测试两部分内分别使用原用户目标与随机用户目标。每个种子在各部分生成 20 个置换，同一部分的后端与日志共享置换。置换版按验证用户和 20 个置换的平均 NDCG 选一个权重，再平均测试表现。fixed_alpha 固定原 FC 权重，其他列分别调参。正差值表示原始用户匹配表现更好。

| 名称 | 相邻数据充分时的加分 | 缺少相邻数据或已满十席时 |
| --- | --- | --- |
| MTEF_zero | p(k+1) − p(k) | 0 |
| EHG_first | (k+1)p(k+1) − kp(k) | p(1) |
| EHG_zero | (k+1)p(k+1) − kp(k) | 0 |
| rate_first | p(k+1) | p(1) |
| first_only | p(1) | p(1) |

沿用附录 A.4 的约定，p(0) 取零，p(1) 缺失时取零。所有策略都在原十档网格上按验证 NDCG 选权重，平局取较小者。fallback 按测试用户与组的组合计算，any_missing 按至少有一组回退的测试用户计算。

新增区间使用 5,000 次配对重采样。每次独立有放回抽取 706 名测试用户和五个日志种子，所有后端、日志类型及方法共享相同的抽样索引。使用固定模型和已选权重，未重采样训练初始化、验证集或置换本身。五个种子不足以精确估计尾部，未作多重比较校正。实验用于探索和设计后续验证，不能据此宣称两种策略等效或在线因果收益已经成立。

## 评估参照

按 [NeurIPS 2026 主会投稿手册](https://neurips.cc/Conferences/2026/MainTrackHandbook)取正文上限 9 页。当前作者版的第 1、21 页和文件属性含作者信息，末尾没有必交的 checklist。评估研究内容时，投稿格式另行核对。2025 年会议主会的 10 篇对照文章逐一与[官方论文集](https://proceedings.neurips.cc/paper_files/paper/2025/vol38-main-conference)核对，详见[来源表](peer_sources.csv)。按推荐系统方向选取，覆盖反事实反馈、多样化、列表级对齐、排序与序列推荐，不全是因果曝光论文。
