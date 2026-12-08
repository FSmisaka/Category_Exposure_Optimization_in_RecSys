"""Section 5.2 exposure diagnostics and section 5.3 paired user-level comparisons."""

import json

import numpy as np
import pandas as pd

from src.config.UpliftRec import TOP_K, WEIGHT_GRIDS
from src.config.common import EXPOSURES
from src.train.runtime import atomic_target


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
