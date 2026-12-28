"""Retune equal-fallback and response-level controls on the FC cross-replay subset.
Run from the repository root after the original cross experiment. No model fitting.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from check_personalization import DATA, OUT, SEEDS, MODELS, LOGS, GRID, ranker

METHODS = ("MTEF_zero", "EHG_first", "EHG_zero", "rate_first", "first_only")


def replay(root, control, model, pools, group, curve):
    rates = curve["rates"][:, np.argsort(curve["groups"])]
    np.testing.assert_array_equal(np.sort(curve["groups"]), np.arange(5))
    choices = {}
    for key, (users, items, hits) in pools.items():
        loc = np.searchsorted(curve["users"], users)
        np.testing.assert_array_equal(curve["users"][loc], users)
        r = rates[loc]
        score = np.load(root / model / (key + ".npy"))
        cats = group[items]
        order = np.argsort(-score, axis=1, kind="stable")[:, :10]
        original = np.take_along_axis(cats, order, axis=1)
        k = np.stack([(original == j).sum(1) for j in range(5)], 1)
        current = np.stack([(original == j).mean(1) for j in range(5)], 1)
        p0 = np.take_along_axis(r, k[..., None], 2)[..., 0]
        p0 = np.where(k == 0, 0., p0)
        p1 = np.take_along_axis(r, np.minimum(k+1, 10)[..., None], 2)[..., 0]
        ok = np.isfinite(p0) & np.isfinite(p1) & (k < 10)
        first = np.nan_to_num(r[..., 1], nan=0.)
        diff = p1 - p0
        bonus = [np.where(ok, diff, 0.), np.where(ok, p1 + k*diff, first),
                 np.where(ok, p1 + k*diff, 0.), np.where(ok, p1, first), first]
        ndcg = ranker(score, cats, hits, direct_bonus=True)
        if key == "validation":
            for name, b in zip(METHODS, bonus):
                choices[name] = max(GRID, key=lambda a: ndcg(b, a).mean())
        else:
            obs = np.stack([ndcg(b, choices[m]) for m, b in zip(METHODS, bonus)])
            with np.load(control / model / "paired.npz") as old:
                np.testing.assert_array_equal(old["user"], users)
                np.testing.assert_allclose(obs[:2], [old["mtef"][1], old["ehg"][1]], atol=1e-13, rtol=0)
                gains = 1000 * (obs - old["baseline"][1])
            return gains, choices, (~ok).mean(), (~ok).any(axis=1).mean()


def main():
    with np.load(DATA / "small.npz") as z:
        pools = {name: tuple(z[k][z["split"] == i] for k in ["users", "items", "reward"])
                 for i, name in enumerate(["validation", "test"])}
    rows, values = [], []
    for seed in SEEDS:
        for tag, log in LOGS.items():
            root = DATA / "fc_cross/full" / str(seed) / log
            control = DATA / "fc_cross/controls" / str(seed) / log
            with np.load(DATA / "logs" / str(seed) / (log + ".npz")) as z:
                group = z["groups"]
            with np.load(control / "response.npz") as saved:
                curve = dict(saved)
            for model in MODELS:
                v, choice, fallback, any_missing = replay(root, control, model, pools, group, curve)
                values.append(v)
                rows.append(dict(seed=seed, log=tag, model=model, fallback=fallback,
                                 any_missing=any_missing, **dict(zip(METHODS, v.mean(1))),
                                 **{"alpha_"+k: a for k, a in choice.items()}))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "bonus_cells.csv", index=False, float_format="%.9f")
    print(table.groupby("log")[["fallback", "any_missing", *METHODS]].mean().round(4).to_string())
    print(table[list(METHODS)].mean())
    rng = np.random.default_rng(20261227)
    users = rng.integers(706, size=(5000, 706), dtype=np.int32)
    seeds = rng.integers(5, size=(5000, 5))
    data = np.stack(values).reshape(5, 8, len(METHODS), 706).mean(axis=1)
    results = []
    for i, j in [(1, 0), (2, 0), (1, 2), (1, 3), (1, 4)]:
        diffs = data[:, i] - data[:, j]
        boot = np.stack([v[users].mean(axis=1) for v in diffs], axis=1)
        low, high = np.quantile(np.take_along_axis(boot, seeds, axis=1).mean(axis=1), [.025, .975])
        results.append(dict(method=METHODS[i], comparator=METHODS[j], estimate=diffs.mean(),
                            lower=low, upper=high, **{f"seed_{s}": v for s, v in zip(SEEDS, diffs.mean(1))}))
    summary = pd.DataFrame(results)
    summary.to_csv(OUT / "bonus_summary.csv", index=False, float_format="%.9f")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
