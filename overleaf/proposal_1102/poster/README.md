# KuaiRec 项目海报

本目录是独立的 A1 横版英文海报。上传 Overleaf 时以 `main.tex` 为主文件，编译器选择 **XeLaTeX**。本地在此目录运行 `latexmk -xelatex main.tex` 即可，无需原始数据、Python 或模型文件。

| 文件 | 修改内容 |
|---|---|
| `main.tex` | 标题、署名、页脚和三栏版式 |
| `methods.tex` | 左栏的时间划分、训练列表和三种曝光策略 |
| `results.tex` | 中栏的两种重排方法、评测流程和主表 |
| `execution.tex` | 右栏的后端结果、日志种子和同分检验 |
| `figures/data.tex` | 主表、逐后端区间、分种子增益及同分对照的数字 |
| `figures/*.tex` | 可编辑的 TikZ 矢量图，文件名对应图中内容 |
| `poster.bib` | 正文简写引文的完整条目，无须单独运行 BibTeX |
| `logos/`、两份 `.sty` 和 `LICENSE.md` | 参考模板的原始素材、主题及许可 |

## 数值来源

- 标题与作者顺序沿用项目 `Report/Final_Report/final_report.tex`。海报集中展示已完成的 KuaiRec 比较。KuaiRand 与 MDP² Forest 暂无同口径的正式结果。
- 时间划分、两种重排规则和曝光图来自报告第 4、5 节。三张小网格取自日志种子 42 的第一个 50 条训练候选池。位置从左上开始，按时间顺序逐行排列，色块表示选中。只展示匿名位置。整批列表的平均交集来自 `results/kuairec_report/summary/logging_overlaps.csv`。
- 两席增至三席的命中率示例仅用于解释公式。主表取自 `summary/main_table.csv`，用 `policy_per_seed.csv` 的 360 条记录重新核对。主表使用指标原值，右栏的配对增益和区间乘以 1,000。
- 右栏使用 `Report/KuaiRec_robustness/tables/` 下的 `backend.csv`、`logging_seeds.csv`、`exposure_differences.csv`、`tie_contributions.csv` 和 `tie_absolute.csv`。置信区间固定五份日志重抽用户。曝光策略趋势的补充检验同时重抽用户和日志种子。20 次同分随机化保持原验证权重。
- 本目录为静态快照。更新图表数字后，请同时核对正文、图注及结论。编译全程可离线完成。
