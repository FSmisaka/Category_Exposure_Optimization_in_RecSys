"""Unscaled expected hit gains, paired by seed before averaging."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.UpliftRec import WEIGHT_GRID

from .design import DEMO, FORESTS, STRENGTHS, Design

METHODS = ["mean", "mtef", "ehg", *FORESTS]
SHUFFLED = [m + "_perm" for m in FORESTS]


def validate_runs(worlds, gradient, design):
    """Reject incomplete seed grids and discrepancies at the shared endpoint."""
    methods = ["base", *METHODS]
    for frame, field, settings, expected in [
        (worlds, "world", ["slope", "joint"], methods),
        (gradient, "strength", STRENGTHS, methods + SHUFFLED),
    ]:
        index = frame.set_index(["seed", field, "method"]).index
        grid = pd.MultiIndex.from_product([design.seeds, settings, expected])
        if not index.is_unique or not index.sort_values().equals(grid.sort_values()):
            raise ValueError(f"Incomplete or duplicated {field} grid")
        if not frame.alpha.isin(WEIGHT_GRID).all() or not np.isfinite(frame.gain).all():
            raise ValueError(f"Invalid validation weight or gain in {field} grid")
    if not worlds.backend.eq("default").all():
        raise ValueError("The simulations use the quality ranking as the baseline")
    base = worlds[worlds.method.eq("base")].set_index(["seed", "world"]).expected_hits
    observed = worlds.set_index(["seed", "world"])
    np.testing.assert_allclose(observed.expected_hits - observed.gain,
                               base.reindex(observed.index), atol=1e-12, rtol=0)
    joint = worlds[worlds.world.eq("joint")].set_index(["seed", "method"]).sort_index()
    endpoint = gradient[gradient.strength.eq(1)].set_index(["seed", "method"]).loc[joint.index]
    np.testing.assert_allclose(joint[["alpha", "gain"]], endpoint[["alpha", "gain"]],
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(joint.expected_hits, endpoint.base + endpoint.gain,
                               atol=1e-12, rtol=0)


def write_report(worlds, gradient, output: Path, demo: bool):
    validate_runs(worlds, gradient, DEMO if demo else Design())
    worlds.to_csv(output / "synthetic_runs.csv", index=False)
    gradient.to_csv(output / "gradient_runs.csv", index=False)
    gains = worlds.pivot(index=["seed", "world"], columns="method", values="gain")
    gains["base"] = worlds[worlds.method.eq("base")].set_index(["seed", "world"]).expected_hits
    summary = gains.groupby("world").mean().loc[["slope", "joint"], ["base", *METHODS]]
    summary.to_csv(output / "synthetic.csv")
    paired = pd.DataFrame(index=gains.index.unique(level="seed"))
    for world in ("slope", "joint"):
        by_seed = gains.xs(world, level="world")
        for method in FORESTS:
            paired[f"{world}_ehg_vs_{method}"] = by_seed.ehg - by_seed[method]
    paired.to_csv(output / "synthetic_contrasts.csv")

    contrasts = gradient.pivot(index=["strength", "seed"], columns="method", values="gain")
    contrasts = contrasts[METHODS + SHUFFLED].copy()
    for m in FORESTS:
        contrasts[m + "_vs_mean"] = contrasts[m] - contrasts["mean"]
        contrasts[f"{m}_vs_{m}_perm"] = contrasts[m] - contrasts[m + "_perm"]
    contrasts.to_csv(output / "gradient_contrasts.csv")
    contrasts.groupby("strength").mean().to_csv(output / "gradient.csv")
    plot(contrasts, output, demo)


def plot(contrasts, output, demo):
    from matplotlib.figure import Figure

    styles = {
        "mean": ("MeanShare", "#687580", "D", "--"),
        "mtef": ("MTEF", "#8665a9", "v", ":"),
        "ehg": ("EHG", "#228063", "^", ":"),
        "NL": ("NL", "#19629d", "o", "-"),
        "FC": ("FC", "#c35618", "s", "-"),
    }
    by_strength = contrasts.groupby("strength")
    means, low, high = by_strength.mean(), by_strength.min(), by_strength.max()
    x = means.index.to_numpy()
    fig = Figure(figsize=(10.4, 4.2), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    titles = ["(a) Gain over the quality ranking", "(b) Gain over shuffled targets"]
    for panel, ax in enumerate(axes):
        ax.set_title(titles[panel], loc="left", pad=12, fontsize=12)
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.set_xlabel("Variation in ideal shares (η)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee6ea", lw=.7)
        ax.axhline(0, color="#89969c", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
        for method in (FORESTS if panel else METHODS):
            label, color, marker, style = styles[method]
            key = f"{method}_vs_{method}_perm" if panel else method
            if panel:
                ax.fill_between(x, low[key].to_numpy(), high[key].to_numpy(),
                                color=color, alpha=.15, linewidth=0)
            ax.plot(x, means[key], label=label, color=color, marker=marker, ls=style,
                    lw=2, markersize=6, markeredgecolor="white", markeredgewidth=.55)
    axes[0].set_ylabel("Expected extra hits per list")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=len(METHODS), frameon=False)
    if demo:
        fig.suptitle("Demo with reduced sample and forest size", fontsize=11, color="#914125")
    for ext in ("pdf", "png"):
        fig.savefig(output / f"kuairec_personalization_v3.{ext}", dpi=180)
