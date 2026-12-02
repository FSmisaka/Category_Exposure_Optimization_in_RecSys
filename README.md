# 环境配置

```bash
python -m venv .venv
conda deactivate
source .venv/bin/activate
python -m pip install numpy pandas scipy
```

此后每次打开新终端，从项目根目录执行 `source .venv/bin/activate`，再运行下面的数据处理命令。

# 下载原始数据

## KuaiRec

官方包约 432 MB，解压后会出现 `data/raw/KuaiRec 2.0/data/`。项目依赖高覆盖的用户–视频反馈，本项目使用同一发行包中的 `small_matrix.csv`（1,411 名用户、3,327 个视频，覆盖率 99.6%）和 `item_categories.csv`。包中还提供稀疏的 `big_matrix.csv`。 [KuaiRec 官网](https://kuairec.com/#data-descriptions) · [Zenodo 下载](https://zenodo.org/records/18164998)

```bash
mkdir -p data/raw
curl -fL https://zenodo.org/records/18164998/files/KuaiRec.zip -o data/raw/KuaiRec.zip
unzip data/raw/KuaiRec.zip -d data/raw
```

## KuaiRand

从 Zenodo 下载两个压缩包并解压到该目录，得到 `data/raw/KuaiRand-1K/data/` 和 `data/raw/KuaiRand-27K/data/`。两份数据的 ID 各自编号，分别处理。1K 和 27K 解压后分别约 4.3 GB 和 46 GB。 [KuaiRand 官网](https://kuairand.com/#three-versions-and-suggestions) · [Zenodo 下载](https://zenodo.org/records/10439422)

```bash
mkdir -p data/raw
for version in 1K 27K; do
  archive="KuaiRand-${version}.tar.gz"
  curl -fL "https://zenodo.org/records/10439422/files/${archive}" -o "data/raw/${archive}" &&
    tar -xzf "data/raw/${archive}" -C data/raw
done
```

# 生成三档曝光日志

在项目根目录运行。

```bash
python -m src.data.build --dataset all
# 单独处理一个版本时，将 all 改为 kuairec、kuairand-1K 或 kuairand-27K。
```

1. **计算历史统计。** KuaiRec 按时间取最早约 25% 的记录作为训练历史。KuaiRand 用 4 月 8–21 日的常规日志作为训练历史，候选范围取随机日志中的用户和视频。对每个视频选第一个有效类目标签，缺失时归入 `unknown`。用稀疏矩阵记录每个用户–物品对的历史互动次数，保留低反馈互动。用户类目偏好为历史类目互动占比 $h_{u,c}=N_{u,c}/N_u$，无历史时取均匀分布。类目和物品流行度分别为 $g_c=\log(1+\sum_{i\in c}N_i)$ 和 $q_i=\log(1+N_i)$。
2. **构造两阶段曝光。** 计算 $\pi_u=\mathrm{softmax}(\lambda_h h_u+\lambda_g g)$，从 $\mathrm{Dirichlet}(\kappa\pi_u)$ 抽取类目比例，再用最大余数法取整成 Top-N 配额。候选不足时把剩余配额分给仍有候选的类目。在类目内按 $\exp(\lambda_q q_i)$ 加权无放回抽取视频。三档共用候选池、随机种子和 $\kappa=50$。
3. **回放真实反馈。** KuaiRec 从历史期后的稠密矩阵记录取反馈，默认用 `watch_ratio >= 1` 定义观看参与。KuaiRand 从官方随机曝光日志取反馈，以 `is_click` 为 `reward`，同时保留原始长观看、点赞和界面类型。`is_click` 在单列界面表示有效播放，在双列界面表示点击。最终日志记录模拟曝光的排序和实际类目份额，以及所选用户–视频对的原始反馈。 [KuaiRand 字段说明](https://kuairand.com/#data-descriptions)

| 曝光档位 | $\lambda_h$ | $\lambda_g$ | $\lambda_q$ | 含义 |
| --- | ---: | ---: | ---: | --- |
| `uniform` | 0 | 0 | 0 | 类目获得相同的期望份额，类目内视频等概率。实际份额受候选容量约束。 |
| `preference` | 4 | 0 | 0 | 更常曝光用户历史互动占比较高的类目。历史占比相差 25 个百分点时，类目软最大化的相对权重相差约 2.72 倍。 |
| `preference-popularity` | 4 | 0.5 | 0.5 | 保留个性化，同时向热门类目和热门视频倾斜。流行度系数 0.5 使相应权重随历史互动量的平方根增长。 |

开题报告分别定义类目流行度 $\lambda_g$ 和物品流行度 $\lambda_q$。用 `--lambda-p` 可一次设置两者，也可分别传 `--lambda-g` 和 `--lambda-q`。

```bash
python -m src.data.build --dataset kuairand-1K --exposure custom \
  --lambda-h 3 --lambda-p 0.25
```

每档结果位于 `data/processed/<数据集>/<档位>/`。`recommendation_logs.csv.gz` 每行是一条曝光，按 `slate_id` 聚合可得到 Top-N 列表。同一列表中，取每个类目的一个 `category_share` 值即可得到实际份额，未出现的类目份额为 0。`timestamp_ms` 是原始反馈时间，`slate_timestamp_ms` 是候选池内最晚的反馈时间，用于切分整个列表。

`interaction_counts.npz` 和 `category_preferences.npz` 可用 `scipy.sparse.load_npz` 读取，行序为 `users.csv`，列序分别为 `items.csv` 和 `categories.csv`。两张表也记录流行度，`metadata.json` 记录参数、时间边界、各段列表数量及实际曝光的平均历史偏好和流行度。

# 切分训练、验证和测试集

```bash
python -m src.data.split --dataset all
# 只切分一个档位。
python -m src.data.split --dataset kuairec --exposure preference
```

先保留回放期内每个用户–视频对最早的真实反馈，再按全局时间用约 70%／15%／15% 的候选事件确定训练、验证和测试边界。同一时刻归入同一段。每段内按用户和原始反馈时间组成最多 25 个候选的池，至少有 6 个候选才生成一条 Top-5 列表。因此最终列表数的比例可能偏离目标。三个档位共享时间边界和列表 ID，完整列表只进入一个集合，每个用户–视频对至多出现在一个集合。所需比例可在构造时用 `--split-ratios 0.7 0.15 0.15` 设置。

`split.py` 按已记录的边界生成每档的 `train.csv.gz`、`validation.csv.gz` 和 `test.csv.gz`。重新构造日志后，再运行一次切分命令。

时间划分只使用时间字段有效的记录。KuaiRec 官方包的 `small_matrix.csv` 有 181,992 条记录同时缺少 `timestamp`、`time` 和 `date`，这些记录已在构造时剔除。

