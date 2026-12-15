"""Section 5.2 exposure diagnostics and section 5.3 paired user-level comparisons."""

import json

import numpy as np
import pandas as pd
from scipy import sparse

from src.config.UpliftRec import TOP_K, WEIGHT_GRIDS
from src.config.common import EXPOSURES
from src.train.data import LoggedSplits
from src.train.runtime import atomic_target


def exposure_rates(folder, train):
    """Count familiar-category and popular-video displays per 100 training records."""
    users = pd.Index(pd.read_csv(folder / "users.csv").user_id)
    categories = pd.Index(pd.read_csv(folder / "categories.csv", dtype=str).category_id)
    shares = sparse.load_npz(folder / "category_preferences.npz").toarray()
    user_rows = users.get_indexer(train.user_id)
    category_cols = categories.get_indexer(train.category_id)
    if (user_rows < 0).any() or (category_cols < 0).any():
        raise ValueError(f"Training records and historical profiles disagree in {folder}")

    rates = {}
    ordered = np.sort(shares, axis=1)
    for k in (3, 5):
        # Categories tied at the boundary split the remaining top-k places equally.
        cutoff = ordered[:, -k, None]
        above, tied = shares > cutoff, shares == cutoff
        remaining = k - above.sum(axis=1)
        membership = above + tied * (remaining / tied.sum(axis=1))[:, None]
        rates[f"familiar_{k}"] = 100 * membership[user_rows, category_cols].mean()

    counts = pd.read_csv(folder / "items.csv").set_index("video_id").history_count
    displayed = counts.loc[train.video_id]
    for pct in (10, 20):
        cutoff = counts.quantile(1 - pct / 100, interpolation="higher")
        rates[f"popular_{pct}"] = 100 * (displayed >= cutoff).mean()
    return rates


def exposure_figure(shares, overlap, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = shares.pivot_table(index="exposure", columns="category", values="share").loc[list(EXPOSURES)]
    matrix = matrix.loc[:, matrix.iloc[-1].sort_values(ascending=False).index]
    labels = ("Uniform", "Preference", "Preference + popularity")
    fig, (categories, pairs) = plt.subplots(2, 1, figsize=(10.4, 4.8), layout="constrained")
    im = categories.imshow(100 * matrix, aspect="auto", cmap="Blues", vmin=0)
    categories.set(yticks=range(3), yticklabels=labels, xticks=range(matrix.shape[1]),
                   xticklabels=matrix.columns, xlabel="Original category ID")
    categories.tick_params(labelsize=8)
    categories.set_title("A    Share of training exposures by category", loc="left")
    fig.colorbar(im, ax=categories, label="Displayed videos (%)")
    means = overlap.groupby(["a", "b"], sort=False).mean_shared.mean()
    names = dict(zip(EXPOSURES, labels))
    bars = pairs.barh([f"{names[a]} / {names[b]}" for a, b in means.index], means, color="#387f83")
    pairs.invert_yaxis()
    pairs.set(xlim=(0, TOP_K), xlabel="Mean shared videos per 10-item slate")
    pairs.set_title("B    Videos selected from the same training pool", loc="left")
    pairs.bar_label(bars, fmt="%.2f", padding=4)
    with atomic_target(path) as tmp:
        fig.savefig(tmp)
    plt.close(fig)


def familiarity_figure(rows, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    means = rows.groupby("exposure").mean(numeric_only=True).loc[list(EXPOSURES)]
    with plt.rc_context({"font.family": "STIXGeneral", "font.size": 9, "pdf.fonttype": 42,
                         "axes.labelcolor": "#26323b", "text.color": "#26323b",
                         "xtick.color": "#48545d", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False}):
        fig, axes = plt.subplots(1, 2, figsize=(5.50, 1.66))
        fig.subplots_adjust(left=.205, right=.976, top=.72, bottom=.29, wspace=.22)
        panels = [
            ("(a)  Familiar categories", "familiar", (3, 5), ("Top 3", "Top 5"), "#27688A", 60, 15),
            ("(b)  Popular videos", "popular", (10, 20), ("Top 10%", "Top 20%"), "#A04A28", 12, 3),
        ]
        for ax, (title, key, thresholds, legend_labels, color, xmax, step) in zip(axes, panels):
            smaller, broader = (means[f"{key}_{t}"].to_numpy() for t in thresholds)
            ax.set_xlim(0, xmax + (.13 * xmax if key == "familiar" else 0))
            ax.set_ylim(-.50, 2.50)
            ax.set_xticks(np.arange(0, xmax + 1, step))
            ax.set_yticks([2, 1, 0])
            ax.set_yticklabels(["Uniform", "Preference", "Preference\n+ popularity"] if ax is axes[0] else [])
            ax.tick_params(axis="y", length=0, pad=7, labelsize=9.3, labelcolor="#273640")
            ax.tick_params(axis="x", length=2.5, width=.55, pad=3, labelsize=8.5)
            ax.spines["bottom"].set_color("#a6afb3")
            ax.spines["bottom"].set_linewidth(.55)
            ax.grid(axis="x", color="#e3e6e7", linewidth=.55)
            ax.set_axisbelow(True)
            for y, lo, hi in zip([2, 1, 0], smaller, broader):
                ax.plot([lo, hi], [y, y], color=color, lw=1.6, alpha=.72)
                for x, fill, offset in [(lo, "white", -5), (hi, color, 5)]:
                    ax.plot(x, y, "o", markerfacecolor=fill, markeredgecolor=color, markeredgewidth=1.15, markersize=5)
                    ax.annotate(format(x, ".1f" if key == "familiar" else ".2f"), (x, y),
                                xytext=(offset, 0), textcoords="offset points", va="center",
                                ha="right" if offset < 0 else "left", fontsize=8.4)
            ax.text(0, 1.47, title, transform=ax.transAxes, fontsize=11.2, weight="bold", va="top")
            handles = [Line2D([], [], ls="none", marker="o", ms=5, mec=color, mfc=fill, mew=1.15)
                       for fill in ["white", color]]
            ax.legend(handles, legend_labels, ncol=2, frameon=False, loc="lower left",
                      bbox_to_anchor=(0, 1.075), borderaxespad=0, borderpad=0, handlelength=.85,
                      columnspacing=1.0, handletextpad=.35, fontsize=8.8)
        fig.text(.590, .02, "Displays per 100 training exposures", ha="center", fontsize=9.5)
        with atomic_target(path) as tmp:
            fig.savefig(tmp)
        plt.close(fig)


def summarize(root, seeds, models):
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    logs = {"rows": [], "shares": [], "overlaps": []}
    rows, logged, trials, deltas = [], [], [], {}
    reference_users = reference_pools = None
    for seed in seeds:
        source = root / str(seed)
        env = json.loads((source / "environment.json").read_text())
        if reference_pools is None:
            reference_pools = env["pools"]
        if env["pools"] != reference_pools or seed != env["seed"]:
            raise ValueError("Seeds do not share identical evaluation pools")
        # Older evaluations did not save the four exposure rates in environment.json.
        for row in env["rows"]:
            folder = source / "data/kuairec" / row["exposure"]
            if "familiar_3" not in row and (folder / "train.csv.gz").is_file():
                log = LoggedSplits(folder)
                if log.build_id != env["build_id"]:
                    raise ValueError(f"Stale training log in {folder}")
                row.update(exposure_rates(folder, log.read("train")))
        for key in logs:
            logs[key].extend(dict(seed=seed, **entry) for entry in env[key])
        for exposure in EXPOSURES:
            for model in models:
                path = source / "evaluation" / exposure / model
                r = json.loads((path / "metrics.json").read_text())
                if env["build_id"] != r["build_id"]:
                    raise ValueError(f"Stale evaluation in {path}")
                if set(r["validation"]) != set(WEIGHT_GRIDS):
                    raise ValueError(f"Rerun --stage evaluate for the current protocol: {path}")
                with np.load(path / "paired.npz") as paired:
                    users = paired["user"]
                    if reference_users is None:
                        reference_users = users.copy()
                    if not np.array_equal(reference_users, users):
                        raise ValueError("Paired test users differ across conditions")
                    identity = dict(seed=seed, exposure=exposure, backend=model)
                    for entry in r["rows"]:
                        method = entry["method"]
                        scores = paired[method]
                        np.testing.assert_allclose(scores.mean(axis=1), [entry["recall10"], entry["ndcg10"]])
                        if method in WEIGHT_GRIDS:
                            grid = r["validation"][method]["grid"]
                            if tuple(row["alpha"] for row in grid) != WEIGHT_GRIDS[method]:
                                raise ValueError(f"Stale validation grid in {path}")
                            best = max(grid, key=lambda row: (row["ndcg10"], -row["alpha"]))
                            if best["alpha"] != entry["alpha"]:
                                raise ValueError(f"Test weight differs from validation winner in {path}")
                            trials.extend(dict(**identity, method=method, **row) for row in grid)
                            deltas.setdefault((exposure, model, method), []).append(scores - paired["baseline"])
                        rows.append(dict(**identity, **entry))
                    logged.append(dict(seed=seed, exposure=exposure, backend=model, **r["logged"]))

    def csv(name, frame):
        with atomic_target(out / name) as tmp:
            frame.to_csv(tmp, index=False)

    for key in logs:
        logs[key] = pd.DataFrame(logs[key])
        csv(f"logging_{key}.csv", logs[key])
    exposure_figure(logs["shares"], logs["overlaps"], out / "kuairec_exposure.pdf")
    if "familiar_3" in logs["rows"] and logs["rows"]["familiar_3"].notna().all():
        familiarity_figure(logs["rows"], out / "kuairec_familiar_popular.pdf")
    raw = pd.DataFrame(rows)
    csv("policy_per_seed.csv", raw)
    csv("backend_logged_tests.csv", pd.DataFrame(logged))
    csv("validation_grid.csv", pd.DataFrame(trials))
    metrics = ["recall10", "ndcg10"]
    means = raw.groupby(["exposure", "backend", "method"])[metrics].mean()
    csv("policy_means.csv", means.reset_index())
    environment = means.groupby(["exposure", "method"])[metrics].mean()
    overall = environment.groupby("method")[metrics].mean().reset_index().assign(exposure="all")
    csv("main_table.csv", pd.concat([environment.reset_index(), overall], ignore_index=True))

    # Keep each user's conditions together when resampling paired test differences.
    draws = np.random.default_rng(42).integers(len(reference_users), size=(2000, len(reference_users)))
    effects = {key: np.mean(values, axis=0) for key, values in deltas.items()}
    intervals = []
    subsets = {"all": models, "sasrec_caser": ("sasrec", "caser"),
               "other_six": [m for m in models if m not in ("sasrec", "caser")]}
    for method in WEIGHT_GRIDS:
        for subset, members in subsets.items():
            cells = [v for (_, model, name), v in effects.items() if name == method and model in members]
            if not cells:
                continue
            for metric, per_user in zip(metrics, np.mean(cells, axis=0)):
                lo, hi = np.quantile(per_user[draws].mean(axis=1), [.025, .975])
                intervals.append(dict(method=method, subset=subset, metric=metric,
                                      gain=per_user.mean(), lo=lo, hi=hi))
    csv("paired_intervals.csv", pd.DataFrame(intervals))
    print(f"Report outputs: {out} ({len(seeds)} logging seeds, {len(models)} backends)", flush=True)
