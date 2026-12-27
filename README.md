# 推荐系统中的类别曝光优化

本项目利用 KuaiRec 和 KuaiRand 的真实用户反馈构建三档曝光日志，研究偏好和流行度如何影响训练数据及推荐效果。仓库提供日志构建、时间切分、八种推荐模型的训练与评测，并在 KuaiRec 上比较原排序与类别重排。

## 代码结构与运行入口

| 目录 | 职责 | 主要文件 |
| --- | --- | --- |
| [src/data](src/data) | 读取原始数据、分配类别名额、生成曝光日志并按时间切分 | `datasets.py`、`exposure.py`、`build.py`、`split.py` |
| [src/config](src/config) | 共用训练参数、各后端结构和重排参数 | `common.py`、各模型配置、`UpliftRec.py` |
| [src/models](src/models) | 八个视频打分模型和基于类别响应的重排 | 各后端实现、`UpliftRec.py` |
| [src/train](src/train) | 构造训练特征与历史序列、按验证损失保存最优模型 | `data.py`、`trainer.py` |
| [src/evaluation](src/evaluation) | 日志评测、共同候选池评测、实验汇总与绘图 | `evaluator.py`、`user_pool.py`、`kuairec_report.py`、`report_summary.py` |
| [overleaf](overleaf) | 课程提案、报告与海报，保留清华 Overleaf 项目目录结构 | [文稿入口与同步说明](overleaf/README.md) |

单独评测后端时，依次运行 `src.data.build`、`src.data.split`、`src.train.trainer` 和 `src.evaluation.evaluator`，在已展示的列表内计算排序指标。复现 KuaiRec 共同候选池 Top-10 实验时，准备好原始数据后直接运行 [一键复现入口](#复现曝光分析与重排实验)，它会自行构建独立的日志和检查点。

## 环境配置

在项目根目录创建虚拟环境。KuaiRec 重排实验使用 Python 3.12 和 CPU 运行。日志构建依赖 POSIX 文件锁，可在 macOS、Linux 或 WSL 中运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 下载原始数据

### KuaiRec

解压至 `data/raw/KuaiRec 2.0/data/`，程序读取 `small_matrix.csv` 和 `item_categories.csv`。 [KuaiRec 官网](https://kuairec.com/#data-descriptions) · [Zenodo 下载](https://zenodo.org/records/18164998)

```bash
mkdir -p data/raw
curl -fL https://zenodo.org/records/18164998/files/KuaiRec.zip -o data/raw/KuaiRec.zip
unzip data/raw/KuaiRec.zip -d data/raw
```

### KuaiRand

已有数据可将 `KuaiRand-1K` 和 `KuaiRand-27K` 链接到 `data/raw/`。两版解压后分别约 4.3 GB 和 46 GB。 [KuaiRand 官网](https://kuairand.com/#three-versions-and-suggestions) · [Zenodo 下载](https://zenodo.org/records/10439422)

```bash
mkdir -p data/raw
for version in 1K 27K; do
  archive="KuaiRand-${version}.tar.gz"
  curl -fL "https://zenodo.org/records/10439422/files/${archive}" -o "data/raw/${archive}" &&
    tar -xzf "data/raw/${archive}" -C data/raw
done
```

## 生成三档曝光日志

```bash
python -m src.data.build --dataset all
# 单个数据集用 kuairec、kuairand-1K 或 kuairand-27K 替换 all。
```

用历史互动矩阵计算类目偏好和流行度，先抽取类目配额，再在类目内抽取视频并回放真实反馈。三档共用候选池、随机种子和 $\kappa=50$。

KuaiRec 在每位用户的同一时间窗内按时间分池，默认从最多 50 条候选中展示 10 条。KuaiRand-1K 和 KuaiRand-27K 默认从最多 25 条中展示 5 条。可通过 `--pool-size` 和 `--top-n` 调整。

KuaiRec 取最早约 25% 的有效时间记录作历史，默认以 `watch_ratio >= 1` 为反馈。KuaiRand 用早期常规日志作历史，用随机日志的 `is_click` 回放。 [KuaiRand 字段说明](https://kuairand.com/#data-descriptions)

| 档位 | $\lambda_h$ 偏好 | $\lambda_g$ 类目流行度 | $\lambda_q$ 物品流行度 | 选取依据 |
| --- | ---: | ---: | ---: | --- |
| `uniform` | 0 | 0 | 0 | 均匀基线。各类目的期望份额相同，类目内视频等权。 |
| `preference` | 4 | 0 | 0 | 只考察用户偏好。历史互动占比相差 25 个百分点时，类目权重之比约为 2.72。 |
| `preference-popularity` | 4 | 0.5 | 0.5 | 固定偏好系数，加入热门倾斜。类目和物品各自的流行度权重为 $\sqrt{1+\text{历史互动数}}$。 |

自定义档位时，`--lambda-p` 同时设置 $\lambda_g$ 和 $\lambda_q$，也可分别用 `--lambda-g` 和 `--lambda-q`。

```bash
python -m src.data.build --dataset kuairand-1K --exposure custom --lambda-h 3 --lambda-p 0.25
```

结果写入 `data/processed/<数据集>/<档位>/`。`recommendation_logs.csv.gz` 按 `slate_id` 分组即为推荐列表，`metadata.json` 记录参数及时间边界。

## 切分训练、验证和测试集

```bash
python -m src.data.split --dataset all
# 只切分一个档位。
python -m src.data.split --dataset kuairec --exposure preference
```

按候选事件时间约 70%／15%／15% 定界，三档共享边界和列表 ID。每个用户–视频对只保留最早的回放记录，完整列表归入同一集合。可在构造时用 `--split-ratios` 调整边界比例。

同一用户可以出现在不同时间窗。每档生成 `train.csv.gz`、`validation.csv.gz` 和 `test.csv.gz`。重建日志后需重新切分。

## 训练和测试基线模型

特征交叉模型为 `wide_deep`、`dcn`、`deepfm`、`autoint`，序列模型为 `din`、`dien`、`sasrec`、`caser`。每个模型的超参数在 `src/config/<模型>.py`，共用训练参数在 [src/config/common.py](src/config/common.py)。

```bash
# 单次实验，训练和测试使用相同的选择参数。
python -m src.train.trainer --dataset kuairand-1K --exposure preference --model din
python -m src.evaluation.evaluator --dataset kuairand-1K --exposure preference --model din

# 训练和测试全部数据集、档位和模型。
python -m src.train.trainer --dataset all --exposure all --model all
python -m src.evaluation.evaluator --dataset all --exposure all --model all
```

各档单独训练，以验证集 LogLoss 选检查点。序列只使用目标列表之前的训练集正反馈。SASRec 和 Caser 用序列表示给日志中的候选视频打分，并用原始二元反馈训练。

- 检查点在 `checkpoint/<数据集>/<档位>/<模型>/best.pt`。
- 逐轮训练损失和验证 LogLoss 在 `results/<数据集>/<档位>/<模型>/train.json`。
- 测试指标在同目录的 `test.json`，含已展示视频上的 AUC、LogLoss，以及日志列表内的 NDCG@3 和 Recall@3。排序指标仅统计含正反馈的列表。

实现参考 [fun-rec](https://github.com/datawhalechina/fun-rec/tree/5f7bd84d4403b5f92b6bedbd31e3984ef00a4572/src/funrec/models) 与 [Reasoning4GenRec-Reproduction 的 Caser](https://github.com/FSmisaka/Reasoning4GenRec-Reproduction/blob/a8cdd952b496851fe5de40aec211536f002638c6/src/models/caser.py)。

## KuaiRec 共同候选池与类别重排

在验证窗和测试窗内，分别将每位用户有观看反馈的视频合为一个候选池（上限 1,000 条）。所有曝光档位、模型和种子共用同一窗口的候选视频及其反馈。每个后端先按预测概率选出 10 条，两种重排方法再从整个池中重选 10 条。

日志按 30 个原始类别生成。重排时用早期用户画像将这 30 类聚成 5 组，再从相似用户的训练列表估计每组占不同席位时的正反馈率。MTEF 按多给一席带来的组内正反馈率变化调整候选分数；EHG（Expected Hit Gain，预期命中数增量）按该组预期正反馈总条数的变化调整分数。[重排实现](src/models/UpliftRec.py)

MTEF 与 EHG 共用十档候选权重 `0, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 1`。对每个后端、曝光档位和日志种子，两种方法分别按验证集用户平均 NDCG@10 选权重，同分取较小值。测试集汇报同一张 Top-10 列表的 Recall@10 和 NDCG@10。[实验配置](src/config/UpliftRec.py)

### 复现曝光分析与重排实验

准备好 KuaiRec 原始数据后，在仓库根目录运行以下命令。该入口会依次生成和切分日志、训练后端、评测重排并汇总结果，默认覆盖三档曝光、八种后端和五个曝光种子（42、71、103、137、211），后端训练种子固定为 42。[复现脚本](src/evaluation/kuairec_report.py)

```bash
python -m src.evaluation.kuairec_report
```

已有该入口生成的日志和检查点时，可单独执行评测与汇总。

```bash
python -m src.evaluation.kuairec_report --stage evaluate
python -m src.evaluation.kuairec_report --stage summarize
```

首次运行可先用一个种子和一个后端验证完整流程。单独指定输出目录，方便保留完整实验的汇总结果。

```bash
python -m src.evaluation.kuairec_report --seeds 42 --models deepfm --output-dir results/quick_check
```

完整实验按种子保存到 `results/kuairec_report/<种子>/`。汇总文件位于 `results/kuairec_report/summary/`。

| 查看内容 | 文件 |
| --- | --- |
| 每百次训练曝光中，用户历史前 3、前 5 类和全局热门前 10%、前 20% 视频的出现次数 | `kuairec_familiar_popular.pdf`、`logging_rows.csv` |
| 原始类别份额和同池列表重合数 | `kuairec_exposure.pdf`、`logging_shares.csv`、`logging_overlaps.csv` |
| 主表、各后端均值和用户配对置信区间 | `main_table.csv`、`policy_means.csv`、`paired_intervals.csv` |
| 每轮实验的最优权重、测试得分和完整验证网格 | `policy_per_seed.csv`、`validation_grid.csv` |

原始数据、处理后的日志、模型检查点和运行结果分别存放在本地的 `data/`、`checkpoint/` 或 `results/` 下，由 Git 忽略。

## MDP² Forest 模拟与 KuaiRec 对照

实现采用 Yu 等人的 [MDP² Forest 作者仓库](https://github.com/wheels97/MDPP_Forest/tree/13ee9ff593ed0879ca27848b4b52614321daacbf)。请在本仓库根目录运行。下列命令将作者仓库放在项目外，固定到实验使用的版本。若已有对应快照，直接把 `--source-dir` 指到包含 `CTL/` 和 `Simulation.ipynb` 的目录。适配层会校验源码哈希。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/wheels97/MDPP_Forest.git ../MDPP_Forest-main
git -C ../MDPP_Forest-main checkout --detach 13ee9ff593ed0879ca27848b4b52614321daacbf
python -m src.evaluation.mdp2_simulation --source-dir ../MDPP_Forest-main --smoke
```

[模拟协议和完整结果](reports/mdp2_simulation/README.md)提供 50,000 样本的原规模命令。模拟实验不需要 KuaiRec。运行单元测试前可先将环境变量 `MDP2_SOURCE_DIR` 设为作者仓库路径，未设置时将跳过直接调用作者类的对照测试。

```bash
python -m unittest discover -s tests -v
```

### 使用本地训练的后端

准备好上文的 KuaiRec 数据。下面的快速示例训练一个后端，再在均匀曝光下跑 NL 和 FC。若已有相应的共同候选池评估输出，可以跳过第一行。

```bash
python -m src.evaluation.kuairec_report --seeds 42 --models deepfm --output-dir results/quick_check
python -m src.evaluation.mdp2_report --source-dir ../MDPP_Forest-main --runs results/quick_check --seeds 42 --exposures uniform --models deepfm --output-dir results/mdp2_quick
python -m src.evaluation.mdp2_report --verify-only --output-dir results/mdp2_quick
```

完整实验在上文 `python -m src.evaluation.kuairec_report` 完成后运行。使用已有匹配的权重、日志、评估元数据和原始数据时，无需重新训练后端。输出与原后端目录分开。

```bash
python -m src.evaluation.mdp2_report --source-dir ../MDPP_Forest-main
python -m src.evaluation.mdp2_report --verify-only
python reports/kuairec_table5/render.py --runs results/mdp2_report
```

重复同一条训练命令会校验输入、运行环境和树种子，复用已核验的逐树预测并重做排序。如果更换数据、模型清单或协议，请指定新的 `--output-dir`。校验脚本按清单逐组读取选中视频，检查成员资格、列表长度、唯一性、目标与实际份额偏差，并独立重算原榜和份额策略的指标。缺组时停止汇总。

### 查看参考实验

[KuaiRec Table 5 扩展与敏感性分析](reports/kuairec_table5/README.md)提供组内原始检查点的回放结果、硬配额对照、重训差异与解释边界。只想查看或重画原图时，不需要用户记录、私有权重或外部作者代码。

```bash
python reports/kuairec_table5/render.py
```

### KuaiRec Big → Small 静态留出实验

[复跑说明和配对结果](reports/kuairec_big/README.md)覆盖八个后端、三档曝光和五个日志种子。在固定的 Small 候选池上比较原始排序、MTEF、EHG、训练平均份额及 MDP² NL 和 FC。该设置与上面的 Small 时间划分实验分开报告。
