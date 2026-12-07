# 环境配置

在项目根目录使用 Python 3.11。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy torch
```

# 下载原始数据

## KuaiRec

解压至 `data/raw/KuaiRec 2.0/data/`，程序读取 `small_matrix.csv` 和 `item_categories.csv`。 [KuaiRec 官网](https://kuairec.com/#data-descriptions) · [Zenodo 下载](https://zenodo.org/records/18164998)

```bash
mkdir -p data/raw
curl -fL https://zenodo.org/records/18164998/files/KuaiRec.zip -o data/raw/KuaiRec.zip
unzip data/raw/KuaiRec.zip -d data/raw
```

## KuaiRand

已有数据可将 `KuaiRand-1K` 和 `KuaiRand-27K` 链接到 `data/raw/`。两版解压后分别约 4.3 GB 和 46 GB。 [KuaiRand 官网](https://kuairand.com/#three-versions-and-suggestions) · [Zenodo 下载](https://zenodo.org/records/10439422)

```bash
mkdir -p data/raw
for version in 1K 27K; do
  archive="KuaiRand-${version}.tar.gz"
  curl -fL "https://zenodo.org/records/10439422/files/${archive}" -o "data/raw/${archive}" &&
    tar -xzf "data/raw/${archive}" -C data/raw
done
```

# 生成三档曝光日志

```bash
python -m src.data.build --dataset all
# 单个数据集用 kuairec、kuairand-1K 或 kuairand-27K 替换 all。
```

用历史互动矩阵计算类目偏好和流行度，先抽取类目配额，再在类目内抽取视频并回放真实反馈。三档共用候选池、随机种子和 $\kappa=50$。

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

# 切分训练、验证和测试集

```bash
python -m src.data.split --dataset all
# 只切分一个档位。
python -m src.data.split --dataset kuairec --exposure preference
```

按候选事件时间约 70%／15%／15% 定界，三档共享边界和列表 ID。每个用户–视频对只保留最早的回放记录，完整列表归入同一集合。可在构造时用 `--split-ratios` 调整边界比例。

每档生成 `train.csv.gz`、`validation.csv.gz` 和 `test.csv.gz`。重建日志后需重新切分。

# 训练和测试基线模型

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
- 测试指标在同目录的 `test.json`，含 AUC、LogLoss、NDCG@3 和 Recall@3。排序指标仅统计含正反馈的列表。

实现参考 [fun-rec](https://github.com/datawhalechina/fun-rec/tree/5f7bd84d4403b5f92b6bedbd31e3984ef00a4572/src/funrec/models) 与 [Reasoning4GenRec-Reproduction 的 Caser](https://github.com/FSmisaka/Reasoning4GenRec-Reproduction/blob/a8cdd952b496851fe5de40aec211536f002638c6/src/models/caser.py)。

