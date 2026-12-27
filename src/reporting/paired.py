"""V3 Appendix A.5. Match within fits, then bootstrap the same viewers across fits."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

FIT = ["seed", "exposure", "model"]
KEY = [*FIT, "method"]
METRICS = ["Recall", "NDCG"]
NAMES = {"baseline": "Base", "mean_guided": "MeanShare", "mtef": "MTEF",
         "ehg": "EHG", "NL_guided": "NL", "FC_guided": "FC"}
METHODS = list(NAMES.values())
RESPONSES = METHODS[2:]
EXPOSURES = ["uniform", "preference", "preference-popularity"]
MODELS = {"wide_deep": "W&D", "dcn": "DCN", "deepfm": "DeepFM", "autoint": "AutoInt",
          "din": "DIN", "dien": "DIEN", "sasrec": "SASRec", "caser": "Caser"}
# Same numerical tie tolerance as the archived PR3 verify_uplift.py, in ×1,000 units.
TOL = 1e-10
DRAWS = 5000
BOOTSTRAP_SEED = 42


def _read(path, extra, raw_cold=False):
    """The archived cold-start input uses unscaled scores. Ignore any extra PR3 arms."""
    cols = [*KEY, extra, *METRICS]
    if raw_cold:
        data = pd.read_csv(path).rename(columns={
            "backend": "model", "recall10": "Recall", "ndcg10": "NDCG",
        })
        data = data.loc[data.method.isin(NAMES), cols].copy()
        data[METRICS] *= 1000
    else:
        data = pd.read_csv(path, usecols=cols, dtype={"user_id": str})
    data["method"] = data.method.map(NAMES)
    if data.empty or data.isna().any().any() or data.duplicated(
        KEY + (["user_id"] if extra == "user_id" else [])
    ).any():
        raise ValueError(f"Empty, missing, unknown method or duplicate key in {path}")
    scores = data[METRICS].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or scores.min() < -TOL or scores.max() > 1000 + TOL:
        raise ValueError(f"Expected finite scores in [0, 1000] in {path}")
    return data


def read_runs(path: Path, *, raw_cold=False, archived=False):
    """Reject incomplete cells. A balanced subgrid is allowed for smaller reruns."""
    runs = _read(path, "alpha", raw_cold)
    seeds = sorted(runs.seed.unique())
    logs = [e for e in EXPOSURES if e in runs.exposure.unique()]
    models = [m for m in MODELS if m in runs.model.unique()]
    if archived:
        seeds, logs, models = [42, 71, 103, 137, 211], EXPOSURES, list(MODELS)
    grid = pd.MultiIndex.from_product([seeds, logs, models, METHODS], names=KEY)
    runs = runs.set_index(KEY)
    if len(runs) != len(grid) or not grid.isin(runs.index).all():
        raise ValueError(f"Expected all six methods in each seed × exposure × model cell in {path}")
    runs = runs.reindex(grid)
    alpha = runs.alpha.unstack(sort=False)
    if not runs.alpha.between(0, 1).all() or (alpha.Base != 0).any():
        raise ValueError("Expected Base alpha = 0 and reranking alpha in [0, 1]")
    scores = {}
    for metric in METRICS:
        # Preserve the paper's backend and method order from the grid above.
        s = runs[metric].unstack(sort=False)
        if (s.sub(s.Base, axis=0).abs().where(alpha == 0) > TOL).any().any():
            raise ValueError(f"Zero alpha changed {metric}")
        scores[metric] = s
    return runs, scores


# Include all direct contrasts discussed in V3. Avoid treating exposure seeds as users.
PAIRS = ([(m, "Base") for m in METHODS[1:]] + [(m, "MeanShare") for m in RESPONSES]
         + list(product(["NL", "FC"], ["MTEF", "EHG"])) + [("EHG", "MTEF")])


def _bootstrap(path, runs):
    users = _read(path, "user_id")
    ids = users.user_id.unique()  # Preserve evaluation-pool order for the fixed RNG draw.
    n = len(ids)
    by_fit = users.groupby(KEY, sort=False)
    # Together with key uniqueness this also checks that all cells use the same viewers.
    if len(users) != len(runs) * n or not by_fit.size().reindex(runs.index).eq(n).all():
        raise ValueError("Expected the same test users for every method and fit")
    means = by_fit[METRICS].mean().reindex(runs.index)
    if not np.allclose(means, runs[METRICS], rtol=0, atol=TOL):
        raise ValueError("User means disagree with run scores")
    # With a complete grid, differencing viewer means equals averaging paired differences.
    avg = users.groupby(["user_id", "method"], sort=False)[METRICS].mean().unstack()
    avg = avg.reindex(ids)
    delta = np.column_stack([avg[k][m] - avg[k][b] for m, b in PAIRS for k in METRICS])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS) / n
    ci = np.quantile(weights @ delta, [.025, .975], axis=0).T
    return ci, n


def paired(runs, scores, *, user_path=None, archive=None):
    """Recompute all estimates and counts. Use archived bounds only for the reference."""
    rows = []
    for method, vs in PAIRS:
        for metric, s in scores.items():
            diff = s[method] - s[vs]
            by_seed = diff.groupby("seed").mean()
            rows.append(dict(method=method, vs=vs, metric=metric, delta=diff.mean(),
                             wins=(diff > TOL).sum(), ties=(diff.abs() <= TOL).sum(),
                             losses=(diff < -TOL).sum(), seed_sd=by_seed.std(),
                             seed_min=by_seed.min(), seed_max=by_seed.max(),
                             seed_wins=(by_seed > TOL).sum(), seeds=len(by_seed)))
    result = pd.DataFrame(rows)
    n = None
    bounds = ["low95", "high95"]
    result[bounds] = np.nan
    if user_path is not None:
        ci, n = _bootstrap(user_path, runs)
        result[bounds] = ci
    elif archive is not None:
        # Cold-start release stores the four Base comparisons with different names.
        saved = pd.read_csv(archive).rename(columns={"gain": "delta", "lo": "low95", "hi": "high95"})
        if "vs" not in saved:
            saved["vs"] = "Base"
        else:
            saved[["method", "vs"]] = saved[["method", "vs"]].replace(NAMES)
        keys = ["method", "vs", "metric"]
        saved = saved.set_index(keys, verify_integrity=True)
        result = result.set_index(keys)
        fields = [c for c in ["delta", "wins", "ties", "losses", "seed_sd"] if c in saved]
        if not np.allclose(result.loc[saved.index, fields], saved[fields], atol=TOL, rtol=0):
            raise ValueError(f"Archived comparisons disagree with run scores in {archive}")
        if not np.isfinite(saved[bounds]).all().all() or (saved.low95 > saved.high95).any():
            raise ValueError(f"Invalid bounds in {archive}")
        result.loc[saved.index, bounds] = saved[bounds]
        if result.loc[[(m, "Base", k) for m in RESPONSES for k in METRICS], bounds].isna().any().any():
            raise ValueError(f"Incomplete Table 7 bounds in {archive}")
        result = result.reset_index()
    return result, n
