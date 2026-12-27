"""CSV keeps the unrounded numbers. Markdown follows the paper's displayed precision."""

import pandas as pd

from .paired import MODELS, RESPONSES

TITLES = {
    "table3_main": "表 3　主实验，按曝光策略汇总",
    "table4_cold": "表 4　冷启动，跨策略的平均增益",
    "table7_intervals": "表 7　配对增益、95% 用户区间和零权重次数",
    "table8_backends": "表 8　主实验，按曝光策略和后端分解",
    "table9_backends": "表 9　冷启动，按曝光策略和后端分解",
    "table11_subsets": "表 11　按是否显式输入类别分组的 NDCG@10",
    "table12_meanshare": "表 12　NDCG@10 对照，最小值、最大值和胜出次数按种子计算",
    "figure5_wins": "图 5　NDCG@10 高于同一后端原排序的次数",
    "poster_backends": "海报后端分解　NDCG@10，含 MeanShare",
}


def _wins_figure(output, wins):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    panels = list(wins.groupby("split", sort=False))
    rows = max(len(panel) for _, panel in panels)
    fig = Figure(figsize=(4.5 * len(panels), 1.1 + .36 * rows), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("wins", ["#f5f9f9", "#8cc6c0", "#005452"])
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    for ax, (split, panel) in zip(axes, panels):
        n = int(panel.fits.iloc[0])
        values = panel[RESPONSES].to_numpy()
        ax.pcolormesh(values, vmin=0, vmax=n, cmap=cmap, edgecolors="white", linewidth=1)
        ax.invert_yaxis()
        ax.set_xticks([.5, 1.5, 2.5, 3.5], RESPONSES)
        ax.set_yticks([i + .5 for i in range(len(panel))], panel.model.map(MODELS))
        ax.tick_params(length=0, pad=5, colors="#294255")
        ax.xaxis.tick_top()
        ax.set_frame_on(False)
        title = "(a)  Main experiment" if split == "main" else "(b)  Item cold start"
        ax.set_title(f"{title}  ·  wins out of {n}", color="#172f40", weight="bold", pad=10)
        for i, row in enumerate(values):
            for j, count in enumerate(row):
                ax.text(j + .5, i + .5, str(count), ha="center", va="center",
                        color="white" if count / n > .68 else "#102d3c",
                        weight="bold" if count / n >= 2 / 3 else "normal")
    fig.savefig(output / "figure5_wins.png", dpi=220)
    fig.savefig(output / "figure5_wins.pdf", metadata={"CreationDate": None})


def _format(row, key, name):
    x = row[key]
    if pd.isna(x):
        return "—"
    if not isinstance(x, float):
        return str(x)
    if key == "Base" or row.get("method") == "Base":
        return f"{x:.3f}" if name == "table11_subsets" else f"{x:.2f}"
    return f"{x:+.3f}" if round(x, 3) else "0.000"


def write_report(output, tables, sources):
    lines = ["# KuaiRec · V3 排序回放", "",
             "指标均取前十，数值乘以 1,000。Base 为原排序绝对分数。除单独注明的对照外，"
             "各方法均报告相对同一随机种子、曝光策略和后端的配对增益。CSV 保留未舍入值。", ""]
    for source in sources:
        label = "主实验" if source["split"] == "main" else "冷启动"
        if "details" in source:
            label = f"[{label}](<{source['details']}>)"
        lines.append(f"- {label}共 {source['fits']} 个条件，输入 `{source['csv']}`。")
        if source["intervals"] == "archived":
            lines.append(f"  用户区间引自 `{source['interval_csv']}`。已核对配对点估计。"
                         "存档不含逐用户记录，无法独立重抽样或复核逐用户排序。")
        elif source["intervals"] == "bootstrap":
            lines.append(f"  在各用户内平均配对差，再对 {source['users']} 位用户重抽样 "
                         f"{source['draws']} 次，随机种子 {source['bootstrap_seed']}。")
        else:
            lines.append("  未提供逐用户记录，用户区间留空。")
    lines += ["", "区间以已训练的模型和已选权重为条件。表 12 按种子列出的范围反映日志间差异。"]
    if len(sources) == 1:
        lines += ["", "正文复核可查阅[方法间配对比较和胜平负](paired_x1000.csv)，以及"
                  "[按后端子集、曝光策略和种子分解的 NDCG@10 增益](ndcg_checks.csv)。"
                  "后者的 with_category 组排除 SASRec 和 Caser。"]
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
        lines += ["", f"## {TITLES[name]}", ""]
        if name == "figure5_wins":
            _wins_figure(output, table)
            lines += ["![图 5，按后端统计提升次数](figure5_wins.png)", ""]
        lines += ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
        for row in table.to_dict("records"):
            lines.append("| " + " | ".join(_format(row, col, name) for col in row) + " |")
    (output / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
