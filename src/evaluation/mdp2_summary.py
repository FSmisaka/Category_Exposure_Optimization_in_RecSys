"""Recompute KuaiRec metrics from selected IDs before aggregating matched runs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.UpliftRec import TOP_K, RESPONSE_GROUPS

TARGETS = ("NL", "FC", "mean", "uniform")
METHODS = [f"{m}_{mode}" for m in TARGETS for mode in ("guided", "quota")]


def reconstruct(ids, reward, selected, groups):
    """Locate each video in its user's ID-sorted pool and check all list constraints."""
    n = len(ids)
    if (
        selected.shape != (n, TOP_K)
        or (selected < 0).any()
        or (np.diff(np.sort(selected, axis=1), axis=1) <= 0).any()
    ):
        raise ValueError("List length, padding or duplicate video")
    # Encode (row, video) in a single sorted index. Padding sorts last.
    stride = int(ids.max()) + 2
    offset = np.arange(n, dtype=np.int64)[:, None] * stride
    keys = (np.where(ids < 0, stride - 1, ids) + offset).ravel()
    chosen = selected + offset
    pos = np.searchsorted(keys, chosen)
    if (
        selected.max() > ids.max()
        or (pos >= keys.size).any()
        or not np.array_equal(keys[pos], chosen)
    ):
        raise ValueError("Item outside its candidate pool")
    hits = reward.ravel()[pos] == 1
    positives = (reward == 1).sum(1)
    discount = 1 / np.log2(np.arange(2, TOP_K + 2))
    idcg = np.r_[0.0, discount.cumsum()][np.minimum(positives, TOP_K)]
    metrics = np.stack(
        [hits.sum(1) / positives.clip(min=1), (hits * discount).sum(1) / idcg.clip(min=1)]
    )
    labels = groups.ravel()[pos]
    actual = np.column_stack([(labels == g).mean(1) for g in range(RESPONSE_GROUPS)])
    return metrics, actual


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_run(folder, pool, groups):
    metrics = read_json(folder / "metrics.json")
    rows = {r["method"]: r for r in metrics["rows"]}
    required = {"baseline", "mtef", "ehg", *METHODS}
    if set(rows) != required or len(rows) != len(metrics["rows"]):
        raise ValueError(f"Missing or duplicated method at {folder}")
    with np.load(folder / "selected.npz") as lists, np.load(
        folder / "paired.npz"
    ) as paired, np.load(folder / "shares.npz") as shares:
        for data in (lists, paired, shares):
            np.testing.assert_array_equal(pool["user"], data["user"])
        for name in ["baseline", *METHODS]:
            values, actual = reconstruct(pool["ids"], pool["reward"], lists[name], groups)
            np.testing.assert_allclose(values, paired[name], atol=1e-14, rtol=0)
            if name != "baseline":
                np.testing.assert_allclose(actual, shares[name], atol=1e-14, rtol=0)
                target = shares[name.split("_")[0]]
                np.testing.assert_allclose(
                    np.abs(actual - target).sum(1).mean() / 2, rows[name]["share_tv"]
                )
        values = {k: paired[k] for k in rows}
        for name, x in values.items():
            if x.shape != (2, len(pool["user"])) or not np.isfinite(x).all():
                raise ValueError(f"Invalid paired metrics at {folder}")
            np.testing.assert_allclose(
                x.mean(1), [rows[name]["recall10"], rows[name]["ndcg10"]], atol=1e-14, rtol=0
            )
    return rows, values


def summarize(root):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    runs = manifest["runs"]
    if not runs or set(runs.values()) != {"completed"}:
        raise ValueError("Refusing to summarize incomplete runs")
    reference, records, totals = None, [], {}
    for key in sorted(runs):
        seed, exposure, model = key.split("/")
        with np.load(root / seed / "test_pool.npz") as f:
            pool = {k: f[k] for k in f.files}
        if reference is None:
            reference = pool
            if len(np.unique(pool["user"])) != len(pool["user"]):
                raise ValueError("Duplicate user")
        for field in reference:
            np.testing.assert_array_equal(pool[field], reference[field])
        with np.load(root / seed / exposure / "groups.npz") as f:
            rows, values = verify_run(root / key, pool, f["test"])
        for name, row in rows.items():
            records.append(dict(seed=int(seed), exposure=exposure, backend=model, **row))
            totals[name] = totals.get(name, 0.0) + (values[name] - values["baseline"])
    # Draw users, after pairing and averaging across all logging conditions.
    n = len(reference["user"])
    rng = np.random.default_rng(manifest["bootstrap_seed"])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=manifest["bootstrap_draws"]) / n
    summary = []
    for name, total in totals.items():
        if name == "baseline":
            continue
        for metric, delta in zip(("Recall", "NDCG"), total * 1000 / len(runs)):
            lo, hi = np.percentile(weights @ delta, [2.5, 97.5])
            summary.append(dict(method=name, metric=metric, gain=delta.mean(), lo=lo, hi=hi))
    pd.DataFrame(records).to_csv(root / "per_run.csv", index=False)
    result = pd.DataFrame(summary)
    result.to_csv(root / "intervals_x1000.csv", index=False)
    print(f"Verified {len(runs)} conditions, {n} users. Paired gains x1000")
    print(result.to_string(index=False))
