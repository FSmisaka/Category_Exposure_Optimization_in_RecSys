"""Rebuild both figures and the LaTeX fragment from the original-checkpoint replay."""
import argparse
import csv
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runs", type=Path, help="Full output directory from mdp2_report")
args = parser.parse_args()
D = args.runs or H
OUT = D / "generated"
source = "LOCAL BACKEND CHECKPOINTS" if args.runs else "ORIGINAL BACKEND CHECKPOINTS"
OUT.mkdir(exist_ok=True)


def read(n):
    return pd.read_csv(D / n, float_precision="round_trip")


s = read("per_run.csv")
seeds = [42, 71, 103, 137, 211]
back = "wide_deep dcn deepfm autoint din dien sasrec caser".split()
headers = ["W&D", "DCN", "DeepFM", "AutoInt", "DIN", "DIEN", "SASRec", "Caser", "Mean"]
methods = ["baseline", "mtef", "ehg", "NL_guided", "FC_guided"]
labels = ["Base", "Δ MTEF", "Δ EHG", "Δ NL", "Δ FC"]
exps = ["uniform", "preference", "preference-popularity", "all"]
titles = ["Uniform", "Preference", "Pref. + pop.", "All three"]
metrics = ["recall10", "ndcg10"]
mt = ["Recall@10", "NDCG@10"]
s = s[s.method.isin(methods)]
stats = read("intervals_x1000.csv")
stats["method"] = stats["method"].replace(
    {"mtef": "MTEF", "ehg": "EHG", "NL_guided": "NL", "FC_guided": "FC"}
)
stats = stats[stats.method.isin(["MTEF", "EHG", "NL", "FC"])].set_index(["metric", "method"])
ref = pd.read_csv(H / "reference_cells.csv")
assert len(s) == 600 and set(s.method) == set(methods)
table = {}
winners = {}
rows = []
for metric in metrics:
    w = s[s.method.isin(methods)].pivot(
        index=["seed", "exposure", "backend"], columns="method", values=metric
    )
    assert (
        set(w.index) == set(pd.MultiIndex.from_product([seeds, exps[:3], back]))
        and not w.isna().any().any()
    )
    for e in exps:
        t = w if e == "all" else w.xs(e, level="exposure")
        a = t.sub(t.baseline, axis=0)
        a["baseline"] = t.baseline
        b = a.groupby("backend").mean().loc[back, methods].T * 1000
        b["mean"] = b.mean(axis=1)
        winners[metric, e] = b.loc[methods[1:]].max().values
        for i, m in enumerate(methods):
            if e == "all" and i == 0:
                continue
            v = b.loc[m].values
            table[metric, e, m] = v

            rows.append([mt[metrics.index(metric)], titles[exps.index(e)], labels[i], *v])
assert len(ref) == 198 and len(table) == 38
assert len(stats) == 8 and stats.index.is_unique
assert ((stats.lo <= stats.gain) & (stats.gain <= stats.hi)).all()
matches = 0
for k in ref.itertuples():
    val = table[k.metric, k.exposure, k.method][(back + ["mean"]).index(k.backend)]
    matches += int(round(val, int(k.printed_decimals)) == float(k.reported_x1000))
if not args.runs and matches != 198:
    raise ValueError("Reference replay mismatch")
for metric in metrics:
    for m, short in zip(methods[1:], ["MTEF", "EHG", "NL", "FC"]):
        assert (
            abs(
                stats.loc[(("Recall" if metric == metrics[0] else "NDCG"), short), "gain"]
                - table[metric, "all", m][-1]
            )
            < 1e-10
        )
with (OUT / "Table5_data.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Metric", "Logging", "Measure", *headers])
    writer.writerows(rows)


def formatnum(i, n):
    return f"{n:.2f}" if i == 0 else f"{n:+.3f}"


def isbest(metric, e, i, v):
    return np.isclose(winners[metric, e], v, atol=1e-12, rtol=0) & (v > 0) & (i > 0)


lines = [
    r"% Requires booktabs, graphicx, float. Insert with \input{Table5_extended.tex}.",
    r"\begin{table}[H]",
    r"\centering",
    r"\caption{KuaiRec test scores and paired reranking gains using the original backend checkpoints. All values are multiplied by 1,000. Base is the absolute Top-10 score. Each change is relative to the same backend. NL and FC use MDP$^2$ score guidance. Each condition averages five logging seeds. Mean weights the eight backends equally. Bold marks the largest positive gain among the four rerankers in each column and logging setting.}",
    r"\label{tab:kuairec-backends-mdp2}",
    r"\footnotesize",
    r"\setlength{\tabcolsep}{2.1pt}",
    r"\renewcommand{\arraystretch}{1.04}",
    r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
    r"\toprule",
    r"Logging & Measure & W\&D & DCN & DeepFM & AutoInt & DIN & DIEN & SASRec & Caser & Mean \\",
]
if args.runs:
    lines = [
        line.replace("the original backend checkpoints", "local backend checkpoints")
        for line in lines
    ]
for metric, metricname in zip(metrics, mt):
    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{11}{@{}l}{\textbf{" + metricname + r"} ($\times 1{,}000$)} \\",
        ]
    )
    for e, title in zip(exps, titles):
        if e != exps[0]:
            lines.append(r"\addlinespace[2pt]")
        for i in range(int(e == "all"), 5):
            v = table[metric, e, methods[i]]
            vals = []
            for n, win in zip(v, isbest(metric, e, i, v)):
                s1 = formatnum(i, n)
                txt = (r"$\mathbf{" + s1 + r"}$") if win else ("$" + s1 + "$")
                vals.append(txt)
            lines.append(
                " & ".join(
                    [
                        title if i == int(e == "all") else "",
                        labels[i].replace("Δ", r"$\Delta$"),
                        *vals,
                    ]
                )
                + r" \\"
            )
lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
(OUT / "Table5_extended.tex").write_text("\n".join(lines) + "\n", encoding="utf8")
mpl.rcParams.update(
    {
        "svg.fonttype": "path",
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": True,
        "text.usetex": False,
    }
)
ink = "#162D41"
cool = "#4B6272"
teal = "#006F68"
gray = "#BECFD4"
pale = "#EEF4F7"


def canvas(width, height):
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor="white")
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    a.axis("off")

    def txt(x, y, t, size=11, color=ink, bold=False, align="left", family="DejaVu Sans"):
        return a.text(
            x,
            y,
            t,
            color=color,
            fontsize=size,
            ha=align,
            va="center",
            fontweight="bold" if bold else "normal",
            fontfamily=family,
        )

    def line(x, y, z, r, c=gray, lw=0.7):
        a.plot([x, z], [y, r], lw=lw, c=c, solid_capstyle="butt")

    def rect(x, y, w, h, c):
        a.add_patch(Rectangle((x, y), w, h, color=c, linewidth=0))

    return fig, a, txt, line, rect


def render(fig, name):
    for fmt, dpi in [("png", 230), ("svg", 100)]:
        fig.savefig(OUT / (name + "." + fmt), format=fmt, dpi=dpi, facecolor="white")

    plt.close(fig)


fig, a, txt, line, rect = canvas(1330, 1535)
txt(40, 36, "TABLE 5   /   EXTENDED", 11, teal, True)
txt(1290, 36, "KUAIREC     •     " + source, 10, cool, True, "right")
txt(40, 85, "Top-10 performance by backend and logging policy", 23, ink, True)
txt(
    40,
    127,
    "Base gives the backend score. Each Δ gives the paired change after reranking. All scores and changes are multiplied by 1,000.",
    12,
    cool,
)
rect(40, 157, 1250, 39, ink)
txt(53, 176, "Logging", 11, "white", True)
txt(212, 176, "Measure", 11, "white", True)
xs = np.linspace(385, 1228, 9)
for x, label in zip(xs, headers):
    txt(x, 176, label, 11, "white", True, "center")
y = 196
for mi, metric in enumerate(metrics):
    rect(40, y, 1250, 39, "#DCEDEA")
    txt(53, y + 19, mt[mi], 14, teal, True)
    y += 39
    for e, title in zip(exps, titles):
        nrow = 5 - int(e == "all")
        if e == "all":
            rect(40, y, 1250, 30 * nrow, "#F0F5F8")
        rect(1175, y, 115, 30 * nrow, "#E8F4F1" if e != "all" else "#D8EDE8")
        txt(53, y + 15, title, 11.5, ink, True)
        for i in range(int(e == "all"), 5):
            v = table[metric, e, methods[i]]
            txt(212, y + 15, labels[i], 11.3, teal if i >= 3 else ink, i >= 3)
            for j, (x, n, win) in enumerate(zip(xs, v, isbest(metric, e, i, v))):
                value = formatnum(i, n).replace("-", "−")
                txt(
                    x,
                    y + 15,
                    value,
                    11.7,
                    teal if win else ink if i != 0 else cool,
                    win,
                    "center",
                )
            y += 30
        line(40, y, 1290, y, gray if e != "all" else ink, 0.75 if e != "all" else 1.1)
        if e != "all":
            y += 3
assert y == 1432, y
txt(
    40,
    y + 26,
    "Bold numbers mark the largest positive gain among the four rerankers in each column within a logging setting. NL and FC use MDP² score guidance.",
    10.7,
    cool,
)
txt(
    40,
    y + 53,
    "Each setting averages five logging seeds. All three averages the logging policies. Mean gives equal weight to the eight backends.",
    10.7,
    cool,
)
txt(
    40,
    y + 79,
    "1,411 evaluation users   •   8 backends   •   3 logging policies   •   5 logging seeds",
    10,
    teal,
    True,
)
render(fig, "Table5_extended")
fig, a, txt, line, rect = canvas(1270, 524)
txt(36, 34, "KUAIREC     /     TABLE 5 EXTENSION", 11, teal, True)
txt(1234, 34, source, 10, cool, True, "right")
txt(36, 84, "Average gain over Backend Top-10", 24, ink, True)
txt(
    36,
    124,
    "Each point shows the mean paired gain across 120 conditions. Horizontal lines show 95% user-bootstrap intervals.",
    12,
    cool,
)
rect(36, 165, 1198, 39, ink)
txt(51, 184, "Reranker", 11, "white", True)
ys = [233, 285, 337, 389]
for i, label in enumerate(["MTEF", "EHG", "MDP² NL", "MDP² FC"]):
    if i >= 2:
        rect(36, ys[i] - 26, 1198, 52, "#EFF8F6")
    txt(51, ys[i], label, 13, teal if i >= 2 else ink, True)
for j, (x0, x1, limit, step, metric) in enumerate(
    [(208, 575, 0.25, 0.05, "Recall"), (748, 1115, 1.6, 0.4, "NDCG")]
):
    txt(x0, 184, "Δ " + metric + "@10   (× 1,000)", 12, "white", True)
    txt(x1 + 85, 184, "Mean", 11, "white", True, "right")
    X = lambda z: x0 + (x1 - x0) * z / limit
    for v in np.arange(0, limit + 1e-6, step):
        x = X(v)
        line(x, 206, x, 415, cool if v == 0 else "#CFDDE1", 1.05 if v == 0 else 0.62)
        txt(
            x,
            434,
            ("0" if v == 0 else f"{v:.2f}" if j == 0 else f"{v:.1f}"),
            10,
            cool,
            False,
            "center",
        )
    for i, m in enumerate(["MTEF", "EHG", "NL", "FC"]):
        y = ys[i]
        val, lo, hi = stats.loc[(metric, m), ["gain", "lo", "hi"]]
        c = teal if i > 1 else "#466B92"
        line(X(lo), y, X(hi), y, c, 2)
        for z in [lo, hi]:
            line(X(z), y - 6, X(z), y + 6, c, 1.6)
        a.scatter(
            [X(val)],
            [y],
            s=90,
            facecolor=c,
            edgecolors="white",
            linewidths=1.2,
            zorder=5,
        )
        txt(x1 + 85, y, f"{val:+.3f}", 12, c, True, "right")
line(700, 207, 700, 416)
line(36, 460, 1234, 460)
txt(
    36,
    483,
    "Paired bootstrap over 1,411 users with 5,000 resamples, conditional on the fitted models. NL and FC use MDP² score guidance.",
    10.8,
    cool,
)
render(fig, "Table5_gains")
print(
    f"Matched {matches}/198 reference cells. Computed 144 additional cells and verified all eight plotted means."
)
