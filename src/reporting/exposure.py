"""Recreate paper Figures 2 and 4, Table 10 and the poster's 50-to-10 illustration."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from src.data.diagnostics import POLICIES, TOP_K

PURPLE, GREEN = "#65428D", "#07816A"
NAMES = dict(zip(POLICIES, ("Uniform", "Preference", "Pref. + popularity")))
SPLITS = {"main": "Main", "cold": "Item cold start"}


def save(fig, dest):
    for fmt in ("pdf", "png"):
        fig.savefig(dest.with_suffix("." + fmt), bbox_inches="tight", dpi=190)
    plt.close(fig)


def exposure_plot(frame, root):
    # Figure 2 uses all training displays in each log, then equal weight per seed.
    specs = [("Familiar categories", "familiar", (3, 5), PURPLE),
             ("Popular videos", "popular", (10, 20), GREEN)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True, layout="constrained")
    y = np.arange(len(frame))[::-1]
    for ax, (title, field, cuts, color) in zip(axes, specs):
        a, b = (frame[f"{field}_{cut}"].to_numpy() for cut in cuts)
        ax.hlines(y, a, b, lw=2.6, color=color, zorder=2)
        for x, cut, fill, align in [(a, cuts[0], "white", "right"), (b, cuts[1], color, "left")]:
            suffix = "%" if field == "popular" else ""
            ax.scatter(x, y, facecolors=fill, edgecolors=color, s=62, linewidth=1.8,
                       label=f"Top {cut}{suffix}", zorder=3)
            for value, height in zip(x, y):
                ax.annotate(f"{value:.2f}" if suffix else f"{value:.1f}", (value, height),
                            xytext=(-8 if align == "right" else 8, 0),
                            textcoords="offset points", ha=align, va="center", fontsize=9)
        ax.set_title(title, weight="bold", pad=9)
        ax.set_yticks(y, [NAMES[x] for x in frame.index])
        ax.set_ylim(-.6, len(y) - .42)
        ax.set_xlim(min(0, float(a.min() - b.max() * .23)), max(1, float(b.max() * 1.24)))
        ax.grid(axis="x", color="#E2E4EA")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_xlabel("Displays per 100", fontsize=9)
        ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.31))
    save(fig, root / "kuairec_exposure_v3")


def category_plot(cats, root):
    # Rank using the main protocol. An absent tag is distinct from zero exposures.
    counts = cats.groupby(["split", "seed", "exposure"]).displays.transform("sum")
    pivot = cats.assign(pct=100 * cats.displays / counts).pivot_table(
        index=["split", "exposure"], columns="category", values="pct", aggfunc="mean")
    keys = [(p, e) for p in SPLITS for e in POLICIES if (p, e) in pivot.index]
    pivot = pivot.loc[keys]
    first = keys[0][0]
    rank = pivot.loc[[k for k in keys if k[0] == first][-1]].sort_values(ascending=False)
    pivot = pivot[rank.index]
    pivot.to_csv(root / "figure4_categories.csv")
    fig, ax = plt.subplots(figsize=(11, len(keys) * .37 + 1.35), layout="constrained")
    values = pivot.to_numpy()
    im = ax.imshow(values, cmap="BuPu", interpolation="nearest", vmin=0, aspect="auto")
    ax.set_yticks(np.arange(len(keys)), [f"{SPLITS[p]}   ·   {NAMES[e]}" for p, e in keys])
    ax.set_xticks(np.arange(len(rank)), rank.index, fontsize=8)
    ax.set_xlabel("Category ID")
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    for row, col in np.argwhere(np.isnan(values)):
        ax.add_patch(Rectangle((col - .5, row - .5), 1, 1, hatch="///", ec=".6", fc="white"))
    for row in range(1, len(keys)):
        if keys[row][0] != keys[row - 1][0]:
            ax.axhline(row - .5, color="white", lw=3)
    if np.isnan(values).any():
        ax.set_title("Hatched cells indicate a category absent from the catalog", fontsize=9)
    fig.colorbar(im, ax=ax, label="Displays (%)", shrink=.88, pad=.015)
    save(fig, root / "kuairec_categories_v3")


def pool_plot(example, root):
    # Only offsets from the start of the first complete pool appear on the poster.
    example = example[example.seed == example.seed.min()]
    example.to_csv(root / "poster_positions.csv", index=False)
    groups = {name: set(g.offset) for name, g in example.groupby("exposure")}
    policies = [name for name in POLICIES if name in groups]
    fig, axes = plt.subplots(1, len(policies), figsize=(3.15 * len(policies), 2.27),
                             squeeze=False, layout="constrained")
    colors = ["#E1E5EB", PURPLE, GREEN]
    for ax, name in zip(axes[0], policies):
        grid = [0 if pos not in groups[name] else 1 if pos in groups.get("uniform", set())
                else 2 for pos in range(50)]
        ax.imshow(np.reshape(grid, (5, 10)), cmap=ListedColormap(colors), vmin=0, vmax=2)
        ax.set_title(NAMES[name], fontsize=11)
        ax.set_xticks(np.arange(11) - .5, [])
        ax.set_yticks(np.arange(6) - .5, [])
        ax.tick_params(length=0)
        ax.grid(color="white", linewidth=2)
        ax.spines[:].set_visible(False)
    labels = ["Not shown", "Also in uniform", "New vs. uniform"]
    fig.legend(handles=[Patch(fc=c, label=l) for c, l in zip(colors, labels)],
               loc="outside lower center", frameon=False, ncol=3, fontsize=9)
    save(fig, root / "poster_pool")


def render(inputs: list[Path], output: Path):
    """Common path for new logs and the portable seed-level reference extracts."""
    output.mkdir(exist_ok=True, parents=True)

    def read(name):
        files = [p / f"{name}.csv" for p in inputs if (p / f"{name}.csv").exists()]
        return pd.concat([pd.read_csv(f, dtype={"category": str}) for f in files],
                         ignore_index=True) if files else pd.DataFrame()

    logs, cats, pairs, positions = map(read, ("exposure", "categories", "overlap", "positions"))
    keys = ["split", "seed", "exposure"]
    totals = cats.groupby(keys).displays.sum()
    expected = logs.set_index(keys).lists.sort_index() * TOP_K
    if not totals.equals(expected) or not expected.index.is_unique:
        raise ValueError("Category totals must match each unique seed and policy")
    coverage = logs.pivot_table(index="split", columns="exposure", values="support_pct")
    coverage = coverage[[k for k in POLICIES if k in coverage.columns]]
    coverage = coverage.rename(columns=lambda k: "supported_pct_" + k)
    if not pairs.empty:
        shared = pairs.pivot_table(index="split", columns="pair", values="shared")
        cols = [k for k in ("U vs P", "P vs P+", "U vs P+") if k in shared]
        coverage = shared[cols].join(coverage)
    coverage.reindex([p for p in SPLITS if p in coverage.index]).to_csv(output / "table10_logging.csv")
    category_plot(cats, output)
    if "main" in set(logs.split):
        frame = logs[logs.split.eq("main")].groupby("exposure").mean(numeric_only=True)
        frame = frame.loc[[key for key in POLICIES if key in frame.index]].drop(columns="seed")
        frame.to_csv(output / "figure2_exposure.csv")
        exposure_plot(frame, output)
        if not positions.empty:
            example = positions[positions.split.eq("main")]
            if not example.empty:
                pool_plot(example, output)
