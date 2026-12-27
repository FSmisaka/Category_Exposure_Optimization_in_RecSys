# V3 模拟实验与逐种子存档

这里保存论文 §5.5、§5.6 及附录对应的逐种子观测。模拟中的收益单位为每份十条列表多出的预期命中数，所有表格均保留原尺度。已知响应函数只适用于模拟环境。

## 从仓库根目录运行

```bash
# 用本目录的逐种子存档离线重算表和图
python -m src.simulation.run --reference --output results/sim-reference

# 用真实算法跑小样本，检查流程
python -m src.simulation.run --demo --output results/sim-demo

# 重新生成全部随机列表、拟合模型并验证 260 行结果
python -m src.simulation.run --output results/simulation
python -m src.simulation.run --verify --output results/simulation
```

模拟不读取 KuaiRec 数据。重新拟合时，程序会校验固定版本的 MDP² 源码。首次运行可自动下载，离线时可将 `MDP2_SOURCE_DIR` 指向包含 `CTL/` 的目录。演示使用种子 42 和 71，每个种子 200 人，每个森林 1 棵树，置换 3 次。演示保留全部五档异质性，只用于检查运行流程。

## 结果文件

| 文件 | 口径 |
| --- | --- |
| `synthetic.csv` | 表 5。每个环境一行，`base` 为按质量排序的预期命中数，其他列为相对其增加的命中数。 |
| `synthetic_contrasts.csv` | 表 13。逐种子计算 EHG 减 NL 和 EHG 减 FC，保留两种环境的配对关系。 |
| `gradient.csv` | 表 14。按异质性强度汇总各方法的平均增益及其配对差值。 |
| `gradient_contrasts.csv` | 每个强度和种子一行。先在种子内计算森林相对 MeanShare、置换目标的增益，再跨种子取均值。 |
| `kuairec_personalization_v3.pdf`、`.png` | 图 3。左图以质量排序为基准，右图以各自的置换目标为基准。阴影为各个种子的最小值至最大值。 |

完整模拟还保存审计数据。每个种子目录 `full/<seed>/` 下的 `draws.npz` 记录用户画像、偏爱组、列表所属用户、随机分配概率、实际席位数、候选质量、生成反馈的均匀随机数和目标置换顺序。每个响应环境的 `evaluation.npz` 包含真实响应概率、组内命中数、估计响应曲线、目标份额、各验证权重的平均命中数和选定权重下的逐人测试结果。检查 `methods` 可确认行序，`design.json` 的 `weights` 对应验证矩阵的列。枚举 1,001 种可行席位分配得到每人的最优值 `oracle`，用来检查所有测试结果的上界。

## 随机化和评估

[生成机制](../../src/simulation/design.py)沿用原始 `study/synthetic.py` 与 `study/gradient.py` 的随机数流和调用顺序。每个种子生成 1,000 份五维 Dirichlet(1) 用户画像，每人 20 份训练列表。每份列表独立抽取 Dirichlet(1) 概率，再按多项分布分配 10 席。五个种子为 42、71、103、137、211。

类别响应环境 `slope` 中，首席命中概率均为 0.48，每增加一席，偏爱组的组内概率上升 0.032，其他组下降 0.022。整份列表响应环境 `joint` 中，理想份额为 $t^*=0.2+\eta(0.5 f-0.1)$，其中 $f$ 是偏爱组的独热向量。所有视频共享概率 $0.65-0.42\lVert t-t^*\rVert_2^2$。五档 $\eta$ 从 0 到 1，每档间隔 0.25。表 5 的整份列表环境直接复用表 14 最后一档的同次拟合。

每个环境共用相同的画像、分配、均匀随机数和候选质量，依照各自的真实概率生成训练反馈并[重新拟合](../../src/simulation/fit.py)。每组各有 10 个候选，质量独立均匀分布于 $[-0.06,0.06]$，只在评估时加入。按原始程序的 NumPy 参考算法进行稳定排序。前 500 人用于选择权重，后 500 人用于估计测试收益。NL 和 FC 各用 10 棵深度为 2 的树，树种子由 42 派生。目标置换分别在验证和测试组内进行。每个森林的置换策略取 20 次置换的验证均值选一次权重，再按同一权重汇总测试表现。

## 存档来源与核验

两份 CSV 来自课程交接包 `KuaiRec_AB_handoff.zip` 中的 `KuaiRec_AB/report/tables/`。仅筛选行和列，数字以原 CSV 字符串精度保留。

- `synthetic_runs.csv` 取 `backend=default`，保留 `slope` 和 `joint` 的 `base`、`mean`、`mtef`、`ehg`、`NL`、`FC`，共 60 行。`mean` 对应 MeanShare。
- `gradient_runs.csv` 保留上述六种方法及 `NL_perm`、`FC_perm` 两种置换策略在所有强度的记录，共 200 行。
- `--verify` 按种子、环境或强度及方法逐项检查权重、基准、期望命中数和收益，绝对容差为 $10^{-12}$。该选项只接受完整拟合的结果目录。拟合本身不会读取本目录的存档。
