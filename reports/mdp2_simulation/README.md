# MDP² Forest 的六类模拟实验

本实验复跑 Yu 等人提供的 [Simulation.ipynb](https://github.com/wheels97/MDPP_Forest/blob/13ee9ff593ed0879ca27848b4b52614321daacbf/Simulation.ipynb) 数据生成与森林训练协议，补充样本外评价。模拟中的真实响应函数已知，因此能计算未观察到的份额策略的收益。KuaiRec 的固定观看反馈回放使用另一套评价口径。

## 运行

在项目根目录使用安装了项目依赖和 scikit-learn 的环境运行。将 `--source-dir` 指向同时含有 `CTL/` 和 `Simulation.ipynb` 的作者源码目录。以下示例假设目录在项目外，源码和 Notebook 均经 SHA-256 校验，允许换行格式差异。

```bash
python -m src.evaluation.mdp2_simulation --source-dir ../MDPP_Forest-main --smoke
python -m src.evaluation.mdp2_simulation --source-dir ../MDPP_Forest-main
python -m unittest discover -s tests -p "test_mdp2_simulation.py"
```

默认分别写入 `results/mdp2_simulation/smoke/` 和 `results/mdp2_simulation/full/`。可用 `--output-dir` 更换根目录。原样重跑可恢复已完成树。每个方法保留逐树检查点及拟合状态，`data.npz` 保存生成样本和切分，`eval_*.npz` 保存测试行号、真实最优份额、预测份额、响应、遗憾和平方误差，`summary.json` 汇总测试指标。

## 生成与评价

- 使用 Python 随机数按列生成年龄、性别、学历、城市和三个连续特征，再逐行独立抽取 6 个 0–100 的整数，除以该行总和。以年龄 ≤ 45、学历 > 1、x2 > 0.5 定义八组最优份额 B。
- 对应 Notebook 的第 3–27 号单元（从 0 计数）。原始特征写出行被注释，后面却会从 CSV 读取。这里在内存中完成等价的 pandas CSV 写读，保留原有浮点解析与响应求和次序。未执行任意 Notebook 代码。
- 固定实验种子 20261208，补齐原始代码中的未指定随机性。按 80/20 切分，切分种子 42。森林中每棵树使用完整训练池，内部验证比例 0.2，最小支持数 2，不额外做 bootstrap。原 Notebook 中 NL 和 FC 文件名可以指向同一组预测，本入口分别拟合两个作者类并按维平均份额。Oracle 只用于生成响应和评价。
- 对策略 p，响应为 `R(B,p) = sum_j [B_j² − max(B_j − p_j, 0)²]`。Policy Value 为平均响应，Mean Regret 为平均 `R(B,B) − R(B,p)`，MTSE 为平均 `sum_j (p_j − B_j)²`。

## 核验结果

原规模和小规模的生成数组均与直接抽取 Notebook 单元的实验记录逐元素相等。下表为从原规模存档逐样本重新计算的指标，基于单个实验种子，未声称恢复了作者当年的相同随机样本或论文图表。原规模 50,000 行，40,000 行训练，10,000 行测试，NL 和 FC 各 50 棵树，深度 4，均无失败树、无回退，全部预测满足份额约束。

| 策略 | Policy Value ↑ | Mean Regret ↓ | MTSE ↓ |
| --- | ---: | ---: | ---: |
| 均匀份额 | 0.207500 | 0.047500 | 0.088333 |
| 训练集平均份额 | 0.207420 | 0.047580 | 0.088423 |
| NL | 0.231535 | 0.023465 | 0.047845 |
| FC | 0.225233 | 0.029767 | 0.059050 |
| Oracle | 0.255000 | 0 | 0 |

小规模检查用 1,000 行、每个方法 2 棵树、深度 2。新入口首次运行和恢复运行的预测均与旧存档完全一致。NL、FC 的 Policy Value 分别为 0.198690、0.193213，均低于均匀份额的 0.207500。此处样本量和树预算一起改变，无法单独归因。
