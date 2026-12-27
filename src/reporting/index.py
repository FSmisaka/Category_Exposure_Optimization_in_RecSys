"""Assemble a portable Markdown entry point. All numerical cells come from data or config."""

from dataclasses import asdict
import json
from pathlib import Path

import pandas as pd

from src.config import MODELS
from src.data.exposure import PRESETS
from .exposure import save

LOG_REFERENCE = Path(__file__).resolve().parents[2] / "reports/logging"
LABELS = {
    "demo": "快速演示与论文复算",
    "reference": "从逐轮存档复算论文结果",
    "smoke": "合成数据流程自检（非论文结果）",
    "train": "KuaiRec 本次训练结果",
    "logs": "重新生成训练曝光",
    "full": "KuaiRec 与两项模拟的全量运行",
    "simulation": "响应机制和个性化模拟",
}


def design(out):
    """Figure 1 and Table 2 state hypotheses. Tables 1 and 6 are fitted model settings."""
    from matplotlib.figure import Figure

    pd.DataFrame([dict(policy=k, **asdict(v)) for k, v in PRESETS.items()]).to_csv(
        out / "table1_policies.csv", index=False)
    pd.DataFrame([dict(model=k, history_length=v.history_length, **v.architecture)
                  for k, v in MODELS.items()]).to_csv(out / "table6_models.csv", index=False)
    pd.DataFrame([
        ("UpliftRec", "Within-group hit rates at adjacent counts", "Within-group repetition"),
        ("MDP² Forest", "Profile-specific mix from list outcomes", "User-specific joint response"),
        ("MeanShare", "Mean of logged shares", "Common mix captured by logging"),
    ], columns=["method", "target", "hypothesis"]).to_csv(out / "table2_methods.csv", index=False)

    fig = Figure(figsize=(7.8, 1.85))
    ax = fig.subplots()
    ax.set_axis_off()
    for x, y, label, col in [(.5, .84, "History X and candidate pool A", "#405061"),
                             (.18, .17, "Category mix T", "#674994"),
                             (.82, .17, "List hit rate Y", "#0b816d")]:
        ax.text(x, y, label, color=col, ha="center", va="center", size=11,
                bbox=dict(boxstyle="round,pad=.60", fc=col + "11", ec=col))
    for left, right in [((.37, .69), (.19, .33)), ((.63, .69), (.81, .33)),
                        ((.30, .17), (.70, .17))]:
        ax.annotate("", xy=right, xytext=left, arrowprops=dict(
            arrowstyle="-|>", color="#0b816d" if left[1] == .17 else "#405061", lw=1.4))
    ax.text(.5, .23, "Effect of interest", ha="center", color="#0b816d")
    save(fig, out / "figure1_causal")


def _oov(out, mode):
    inputs, targets = [], []
    if mode == "reference":
        inputs.append(pd.read_csv(LOG_REFERENCE / "exposure.csv"))
        targets = pd.read_csv(LOG_REFERENCE / "cold_top10.csv").unseen_top10.tolist()
    else:
        for split in ("main", "cold"):
            path = out / split / "logging/exposure.csv"
            if path.exists():
                inputs.append(pd.read_csv(path))
        for path in sorted((out / "cold").glob("*/*/*/metrics.json")):
            targets.append(json.loads(path.read_text())["unseen_baseline_top10"])
    if inputs:
        table = pd.concat(inputs).groupby("split")[["unseen_candidates"]].mean()
        if targets:
            table.loc["cold", "unseen_baseline_top10"] = sum(targets) / len(targets)
        (100 * table).to_csv(out / "section54_unseen_pct.csv")


def _table(path):
    rows = pd.read_csv(path)
    title = "| " + " | ".join(rows.columns) + " |"
    result = [title, "| " + " | ".join(["---"] + ["---:"] * (len(rows.columns) - 1)) + " |"]
    for row in rows.itertuples(index=False, name=None):
        cells = ["—" if pd.isna(v) else f"{v:.3f}" if isinstance(v, float) else str(v)
                 for v in row]
        result.append("| " + " | ".join(cells) + " |")
    return "\n".join(result)


def write_index(out, mode):
    title = "# G05 · " + LABELS[mode]
    if mode == "demo":
        content = [title, "[快速演示](smoke/index.md) · 合成输入，从头训练一个后端和五种重排器，并运行缩小的模拟。",
                   "[论文数值](reference/index.md) · 从已归档的逐轮记录重算，不使用演示模型。"]
    else:
        design(out)
        _oov(out, mode)
        content = [title]
        if mode == "reference":
            content.append("从逐种子记录汇总，保留原始配对用户区间。此模式不重新训练，也不从汇总数反推用户。")
        if mode in ("train", "smoke", "full"):
            content.append("各协议本次使用的用户、种子、后端和训练设置见相应 protocol.json。")
        if (out / "main/table3_main.csv").exists() or (out / "cold/table4_cold.csv").exists():
            content.append("KuaiRec 得分和配对变化均乘 1,000。Base 为绝对值，其他方法为相对同一后端的增益。")
        for label, name in [
            ("主实验 · 表 3", "main/table3_main.csv"), ("冷启动 · 表 4", "cold/table4_cold.csv"),
            ("未见视频比例（%）", "section54_unseen_pct.csv"), ("训练曝光 · 表 10", "table10_logging.csv"),
            ("响应机制 · 表 5（每张列表，base 为期望命中数，其他列为增量）", "simulation/synthetic.csv"),
            ("个性化 · 表 14（每张列表的增量与配对差值）", "simulation/gradient.csv"),
        ]:
            if (out / name).exists():
                content += [f"## [{label}]({name})", _table(out / name)]
        if (out / "section54_unseen_pct.csv").exists():
            content.append("未见视频指该份训练日志中没有出现的视频。表中横线表示未统计。")
        content.append("## 表格明细和图形")
        for label, name in [
            ("主实验明细", "main/tables.md"), ("冷启动明细", "cold/tables.md"),
            ("合并附表", "tables.md"), ("模拟配对结果 · 表 13", "simulation/synthetic_contrasts.csv"),
            ("日志参数 · 表 1", "table1_policies.csv"), ("方法假设 · 表 2", "table2_methods.csv"),
            ("后端参数 · 表 6", "table6_models.csv"),
        ]:
            if (out / name).exists():
                content.append(f"- [{label}]({name})")
        for label, stem in [
            ("图 1　因果假设", "figure1_causal"), ("海报　同池抽样", "poster_pool"),
            ("图 2　训练曝光", "kuairec_exposure_v3"),
            ("图 3　个性化", "simulation/kuairec_personalization_v3"),
            ("图 4　类别曝光占比", "kuairec_categories_v3"),
            ("图 5　后端胜出次数", "figure5_wins" if (out / "figure5_wins.png").exists()
             else ("main/figure5_wins" if (out / "main").exists() else "cold/figure5_wins")),
        ]:
            if (out / f"{stem}.png").exists():
                content.append(f"[![{label}]({stem}.png)]({stem}.pdf)")
    (out / "index.md").write_text("\n\n".join(content) + "\n", encoding="utf-8")
