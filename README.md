# Causal Methods for Category Exposure Optimization in Recommender Systems

**G05 · 清华大学经管学院 · Data Analytics: Inference and Decision-Making 课程项目**

当平台更常推荐用户看过的类别和热门视频时，调整前十条视频的类别配比还有多少价值？我们在 KuaiRec 上固定测试候选，让五种重排方法共享每个后端的分数。两组随机模拟进一步比较组内响应与整张列表的反馈，并检验给用户匹配不同目标配比的价值。

本仓库对应论文 `final_report_v3.tex` 和 G05 竖版海报。请从包含 `main.py` 的目录运行。**快速上手用 `python main.py`，只复算论文数字用 `python main.py reference`，从原始数据重训用 `python main.py full`。** [AI 使用声明与反思](AI_USAGE.md) · [复现核对记录](VERIFICATION.md)

## 1. 安装

推荐 64 位 Python 3.12，macOS 或 Linux。实测环境为 macOS 27.3.1、Apple Silicon、Python 3.12.14。原主实验采用 Linux、Python 3.12.3、PyTorch 2.14.0+cu130 和 RTX 5090。冷启动采用 CPU。所有入口都可以在 CPU 上运行，完整重训耗时较长。

[requirements.txt](requirements.txt) 固定 NumPy 1.26.4、pandas 2.2.3、SciPy 1.13.1、PyTorch 2.14.0、scikit-learn 1.5.2、Matplotlib 3.9.2 及相关依赖。无需 Notebook、LaTeX 或 C++ 编译器。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python main.py
```

首次拟合时会从 [MDP² Forest 作者仓库](https://github.com/wheels97/MDPP_Forest/tree/13ee9ff593ed0879ca27848b4b52614321daacbf/CTL) 获取固定提交的 5 个 Python 源文件，校验 SHA-256 后缓存在 `data/mdpp/CTL/`。可联网时先运行 `python main.py setup`，随后离线演示。已有该提交的本地副本时，设置 `export MDP2_SOURCE_DIR="/path/to/MDPP_Forest"`，路径指向含 `CTL/` 的目录。校验失败会停止运行。只运行 `reference` 时无需下载作者源码。

### 默认命令做什么？

首轮结束后打开 `results/demo/index.md`，实际路径会打印在终端。两个结果目录互相独立。

| 目录 | 输入和执行过程 | 适合检查的内容 |
|---|---|---|
| `results/demo/smoke/` | 读取随包合成 CSV，构造三档训练曝光，训练 DeepFM，拟合 MTEF、EHG、MeanShare、NL、FC，在验证集选参，评测和出图。随后运行缩小的两组模拟 | 从数据到预测、评估、汇总的完整通路。数字只用于自检 |
| `results/demo/reference/` | 读取全量实验的逐轮记录，重新配对计算差值、胜负、分组均值和模拟统计，生成论文对应表图 | 核对 V3 与海报数字。无需 KuaiRec、模型权重或网络 |

演示使用 96 名合成用户、600 个视频、15 个原始类别、5 个响应组。每人 300 条训练来源记录和 100 条独立评测记录。每人从 100 条中推荐 10 条，使用日志种子 42，后端训练 1 轮，森林使用 1 棵深度 1 的树。模拟演示使用两个种子、200 名用户、每森林 1 棵树及 3 次置换。演示用时在本机约十几秒，首次下载和字体缓存另计。

[合成数据](data/demo) 由 [demo.py](src/data/demo.py) 使用种子 20261229 生成，模拟热门程度、类别偏好、时间顺序和正负反馈，不含真实用户。`python -m src.data.demo` 可重建它。无需手工解压。

## 2. 数据与完整复现

### 获取 KuaiRec 2.0

[KuaiRec 项目说明](https://kuairec.com/) · [公开下载页](https://zenodo.org/records/18164998)。完整数据不随包分发。原始归档约 412 MiB。使用以下命令下载并解压，已有数据可直接指定目录。

```bash
mkdir -p data/raw
curl -fL https://zenodo.org/records/18164998/files/KuaiRec.zip -o data/raw/KuaiRec.zip
unzip -n data/raw/KuaiRec.zip -d data/raw
python main.py full
```

默认数据目录为 `data/raw/KuaiRec 2.0/data/`。主实验读取 `big_matrix.csv`、`small_matrix.csv`、`item_categories.csv`。冷启动只读取后两份文件。程序核对[原始 CSV 指纹](reports/kuairec_big/reference/sources.json)，不会依赖不同系统生成的压缩包字节完全一致。

### 运行方式

下面是独立入口，无需按顺序运行。每次都使用新目录。默认目录已存在且非空时自动加时间戳。手动指定的 `--output` 必须为空或尚未创建。

```bash
# 快速复算 V3 所有主要图表，完全离线
python main.py reference

# 只重建两套协议的全部曝光、配比、覆盖率和同池重合数，不训练后端
python main.py logs

# 真实数据的小规模检查，三档曝光、DeepFM、五个重排器
python main.py train --protocol main --seeds 42 --models deepfm
python main.py train --protocol cold --seeds 42 --models deepfm

# 从指定的原始数据目录重训两个协议及模拟，使用 CPU
python main.py full --data "data/raw/KuaiRec 2.0/data" --output results/paper-cpu

# 具备可用 CUDA 版 PyTorch 的机器上，主实验使用 GPU，冷启动仍用 CPU
python main.py full --device cuda --output results/paper-cuda

# 只运行完整模拟及复核，不需要 KuaiRec
python main.py simulation --output results/worlds
python -m src.simulation.run --verify --output results/worlds/simulation

# 自动化测试，先 setup 可同时运行作者源码的一致性检查
python main.py setup
python -m unittest discover -s tests -v
```

`train` 默认为两个协议、八个后端、三种日志政策、五个日志种子，可用 `--protocol main|cold|both`、`--seeds 42 71`、`--models deepfm din` 限定子集。`full` 固定完整网格，包含 240 次后端训练，并重新拟合两组模拟。神经网络、森林和 5,000 次用户重抽样是主要开销。建议预留数小时以上及多 GB 磁盘空间，具体用时随硬件变化。完整模拟在本机串行约 8 分钟。无需把模型、逐用户文件或 `results/` 提交到 Git。

## 3. 实验设计与可重复性

### 数据和共同候选池

| 设置 | 主实验 §5.1–5.3 | 视频冷启动 §5.4 |
|---|---|---|
| 训练来源 | Big Matrix，每个用户视频对保留最早一次。前 25% 构造历史，其余生成训练列表 | Small Matrix 有时间戳记录的前 25% 构造历史。后续去重，按全局时间 70/15/15 切分 |
| 每档每种子训练量 | 158,032 张列表、1,580,320 次展示，31 类 | 47,897 张列表、478,970 次展示，30 类 |
| 验证与测试 | Small Matrix 固定 705 名验证用户、706 名测试用户，每人 1,000 选 10 | 同一批 1,411 名用户在两个时间窗中分别评测，每人最多 1,000 选 10 |
| 后端检查点 | 用验证用户全部候选的 log loss 选最优轮次 | 用验证窗 107,880 条模拟展示的 log loss 选最优轮次 |

正反馈定义为 `watch_ratio >= 1`。主实验两个矩阵没有重合的用户视频对，时间范围有交叠，衡量已有历史的用户对其他视频的离线排序。历史熟悉度根据所有过去曝光统计。每位用户按时间组成 11–50 条视频的池，在同池中按均匀、熟悉度、熟悉度加热门三种政策各选 10 条。先分配类别席位，再在类内无放回抽样。训练日志保留原始类别，响应估计把历史曝光分布相似的类别聚成五组。

### 模型、决策与指标

- [八个后端](src/models) 为 Wide & Deep、DCN、DeepFM、AutoInt、DIN、DIEN、SASRec、Caser。各模型的结构参数在 [src/config](src/config)。训练用 AdamW、学习率 0.002、权重衰减 0.00001、批量 512 张列表，最多 5 轮，连续两轮未改善即停止。
- **Base** 直接取概率最高的十条。**MeanShare** 用训练列表的平均组占比作共同目标。**MDP²-NL、FC** 用整张列表的反馈学习用户目标配比，FC 额外考虑内部子集差异。三者都用目标份额减去原 Top-10 的份额作为组加分。
- **UpliftRec-MTEF** 比较相邻席位的组内反馈率。**EHG** 是课程扩展，比较两种席位数量下该组预期正反馈总数。相似用户数为 30，估计倾向的邻居数为 50，倾向下限为 0.01，每种席位至少 5 张列表。支持不足时 MTEF 加分为零，EHG 回退到一席响应，缺失时为零。
- 所有方法在同一份检查点、基础分和候选池上做一次调整。五个重排器分别按验证 NDCG@10 从 `0, .002, .005, .01, .025, .05, .1, .2, .4, 1` 中选权重，平局取较小值。零权重保留原排序。测试标签只用于最后评估。
- Recall@10 是找回的正例占池中正例的比例。NDCG@10 对靠前的命中赋予更高权重。先算逐用户得分，再按同条件做配对差、等权汇总。KuaiRec 分数统一放大 1,000 倍。模拟按每张列表的预期命中数计，不放大。

### 随机种子

[日志设置](src/config/UpliftRec.py)固定为 42、71、103、137、211。各政策逐池以 `[日志种子, 池序号]` 初始化，三档共用候选来源。主实验用 20261208 划分用户，保留原实验切分前已消耗的随机抽样顺序，每人以 `90000 + user_id` 固定候选。神经网络种子 42，CPU 线程数 2，森林的十棵深度 2 的树由种子 42 派生。配对用户 bootstrap 使用种子 42、5,000 次抽样。

[模拟实验](reports/simulation/README.md)完整实现画像、处理分配、反馈概率、候选质量和真实期望收益。分别模拟类别内部响应和整体配比响应，再改变用户理想配比的差异。每个种子使用同一组随机抽样，验证和测试用户各 500 人，按组内打乱的目标重新选参。训练分配、真值和种子可从本次模拟的 `draws.npz`、`evaluation.npz` 和 `design.json` 追溯。

## 4. 论文、海报与输出文件

以下路径相对于 `results/reference/` 或 `results/full/`。默认演示的论文复算位于 `results/demo/reference/`。每次运行的入口为 `index.md`，环境与命令参数在 `run.json`。CSV 保持未舍入精度，配图同时输出 PNG 和 PDF。

| 论文或海报位置 | 计算与汇总入口 | 主要输出 |
|---|---|---|
| §3–4，图 1，表 1、2、6 | [研究假设和配置](src/reporting/index.py) | `figure1_causal.pdf`、`table1_policies.csv`、`table2_methods.csv`、`table6_models.csv` |
| §5.2，图 2，海报同池抽样 | [曝光分配](src/data/exposure.py)、[日志统计](src/data/diagnostics.py)、[出图](src/reporting/exposure.py) | `kuairec_exposure_v3.pdf`、`figure2_exposure.csv`、`poster_pool.pdf`、`poster_positions.csv` |
| §5.3，表 3，附录 B.1 表 8，海报后端分解 | [协议构建](src/evaluation/kuairec_report.py)、[共享训练与评分](src/evaluation/full.py)、[结果聚合](src/reporting/results.py) | `main/table3_main.csv`、`main/table8_backends.csv`、`main/poster_backends.csv` |
| §5.4，表 4，附录 B.2 表 9 | 同上，协议为 `cold` | `cold/table4_cold.csv`、`cold/table9_backends.csv`、`section54_unseen_pct.csv` |
| §5.5，表 5，附录 C.3 表 13 | [随机分配及已知响应](src/simulation/design.py)、[真值评估](src/simulation/evaluate.py)、[模拟汇总](src/simulation/report.py) | `simulation/synthetic.csv`、`simulation/synthetic_contrasts.csv` |
| §5.6，图 3，附录 C.4 表 14 | [模拟入口](src/simulation/run.py)、[目标打乱与配对](src/simulation/evaluate.py) | `simulation/kuairec_personalization_v3.pdf`、`simulation/gradient.csv`、`simulation/gradient_contrasts.csv` |
| 附录 A.5 表 7 | [按用户配对与区间](src/reporting/paired.py) | `table7_intervals.csv`、两协议各自的 `paired_x1000.csv` |
| 附录 B.3，图 4、表 10 | [类别、重合数与支持率](src/reporting/exposure.py) | `kuairec_categories_v3.pdf`、`figure4_categories.csv`、`table10_logging.csv` |
| 附录 C.1–C.2，图 5、表 11–12 | [后端对照](src/reporting/results.py)、[图表排版](src/reporting/presentation.py) | `figure5_wins.pdf`、`table11_subsets.csv`、`table12_meanshare.csv` |

图 1 与表 2 表达研究假设。海报中的体育席位、示例命中率和目标配比属于教学示意。其他数值由对应输入计算。此处重绘统计图，版式可与论文和海报的排版不同。

## 5. 输入的来源与核对

论文附录 A.6 记录了[原实验快照 19d7a43](https://github.com/FSmisaka/Category_Exposure_Optimization_in_RecSys/tree/19d7a437f3975da7d99ce3563160c008efcd024d)及当时的分步命令。此版把它们合并到 `main.py`。旧命令只适用于该快照。本仓库无需以前的私有交接包。

- [主实验](reports/kuairec_big/README.md)和[冷启动](reports/kuairec_table5/README.md)各保留 720 行记录。复算时按种子、曝光、后端和方法校验配对，先相减再舍入。原始逐用户文件不公开分发，`reference` 核对点估计并读取归档用户区间。`train` 和 `full` 从新产生的逐用户记录重算区间。
- [曝光统计](reports/logging/README.md)保留按种子统计的展示次数、同池重合数和支持率。`logs` 可以从原始数据独立生成。模拟的逐种子记录和生成过程见[模拟目录](reports/simulation/README.md)。
- 从头训练时，`main/`、`cold/` 各保存 `protocol.json`、验证与测试候选池、`results_x1000.csv`、`users_x1000.csv.gz`。每轮在 `<seed>/<exposure>/<model>/` 保存 `best.pt`、`metrics.json`、`scores.npz`、`selected.npz` 和 `paired.npz`。按用户 ID 和视频 ID 可独立验证排名、权重及指标。
- 论文主实验跨全部条件的 NDCG@10 增益应约为 MeanShare 1.972、MTEF 1.485、EHG 2.396、NL 5.353、FC 5.753。冷启动中 MeanShare 约为 1.314。不同训练硬件可能改变基础概率、验证选参和结果，见[核对范围](VERIFICATION.md)。

后端实现参考 [fun-rec](https://github.com/datawhalechina/fun-rec/tree/5f7bd84d4403b5f92b6bedbd31e3984ef00a4572/src/funrec/models) 和 [Caser 实现](https://github.com/FSmisaka/Reasoning4GenRec-Reproduction/blob/a8cdd952b496851fe5de40aec211536f002638c6/src/models/caser.py)。类别响应参考 [UpliftRec](https://github.com/Jiaju-Chen/UpliftRec)，森林调用固定版本的 [MDP² Forest](https://github.com/wheels97/MDPP_Forest/tree/13ee9ff593ed0879ca27848b4b52614321daacbf)。
