"""Rebuild the six-share Simulation.ipynb protocol without executing notebook code."""
import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

NOTEBOOK_SHA256 = "895d58652ff3c1ad71eb5126366cc9a43974a30015ae31052db1ee4d588a10a1"
SEED = 20261208
FEATURES = ["age", "sex", "degree", "city", "x1", "x2", "x3"]
CATEGORIES = ["yingshi", "meishi", "youxi", "shenghuo", "huwai", "yanzhi"]


def _roundtrip(frame):
    # The original generator saves and rereads CSVs. Preserve pandas float parsing.
    return pd.read_csv(StringIO(frame.to_csv(index=False)))


def oracle(X):
    young, educated, interested = X[:, 0] <= 45, X[:, 2] > 1, X[:, 5] > 0.5
    return np.column_stack([
        np.where(educated, 0.25, 0.05), np.where(interested, 0.25, 0.05),
        np.where(young, 0.35, 0.05), np.where(young, 0.05, 0.35),
        np.where(educated, 0.05, 0.25), np.where(interested, 0.05, 0.25),
    ])


def response(B, policy):
    return (B**2 - np.maximum(B - policy, 0)**2).sum(axis=1)


def _logged_response(b, t):
    # Cell 24 sums category pairs in this order. Match its scalar rounding,
    # including which member of each pair is evaluated first.
    total = 0.0
    for i, j in ((2, 3), (0, 4), (1, 5)):
        if b[i] < b[j]:
            i, j = j, i
        total += (-(t[i] - b[i])**2 if t[i] <= b[i] else 0) + b[i]**2 + (
            -(t[j] - b[j])**2 if t[j] <= b[j] else 0
        ) + b[j]**2
    return total


def generate(n, seed=SEED):
    """Sample columns first, then six integer doses per row, as in cells 3--17."""
    rng = random.Random(seed)
    columns = [[rng.randint(lo, hi) for _ in range(n)]
               for lo, hi in ((8, 70), (0, 1), (0, 4), (0, 4))]
    for _ in range(3):
        draws = (rng.randint(0, 200) for _ in range(n))
        columns.append([min(1, max(0, (x - 30) / 150)) for x in draws])
    features = _roundtrip(pd.DataFrame(np.array(columns, dtype=float).T, columns=FEATURES))
    raw = np.array([[rng.randint(0, 100) for _ in range(6)] for _ in range(n)])
    totals = raw.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        raise ValueError("Zero total dose in the notebook draw")
    doses = _roundtrip(pd.DataFrame(raw / totals, columns=CATEGORIES))
    data = pd.concat([features, doses], axis=1)
    optimal = oracle(features.to_numpy())
    data["y"] = [_logged_response(b, t) for b, t in zip(optimal, doses.to_numpy())]
    data = _roundtrip(data)
    X, T, Y = data[FEATURES].to_numpy(), data[CATEGORIES].to_numpy(), data["y"].to_numpy()
    np.testing.assert_allclose(Y, response(optimal, T), atol=2e-15, rtol=0)
    train, test = train_test_split(np.arange(n), test_size=0.2, random_state=42)
    return dict(X=X, T=T, Y=Y, B=optimal, train=train, test=test)


def evaluate(output, name, policy, data):
    test = data["test"]
    B = data["B"][test]
    if (policy.shape != B.shape or not np.isfinite(policy).all() or (policy < 0).any()
            or not np.allclose(policy.sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise ValueError(f"Invalid {name} policy")
    value = response(B, policy)
    regret = response(B, B) - value
    mtse = ((policy - B)**2).sum(axis=1)
    np.savez_compressed(output / f"eval_{name}.npz", row_ids=test, B=B, policy=policy,
                        value=value, regret=regret, mtse=mtse, logged_response=data["Y"][test])
    return dict(users=len(test), policy_value=float(value.mean()),
                mean_regret=float(regret.mean()), mtse=float(mtse.mean()))


def run(source_dir, output_dir, smoke):
    from src.models.mdp2 import fit_forest

    notebook = (source_dir / "Simulation.ipynb").read_bytes().replace(b"\r\n", b"\n")
    if sha256(notebook).hexdigest() != NOTEBOOK_SHA256:
        raise ValueError("Unexpected Simulation.ipynb snapshot")
    n, trees, depth = (1000, 2, 2) if smoke else (50000, 50, 4)
    output = output_dir / ("smoke" if smoke else "full")
    output.mkdir(parents=True, exist_ok=True)
    data = generate(n)
    train, test = data["train"], data["test"]
    X, T, Y = data["X"], data["T"], data["Y"]
    np.savez_compressed(output / "data.npz", **data)
    results = {}
    manifest = dict(samples=n, trees=trees, depth=depth, seed=SEED, split_seed=42,
                    min_size=2, notebook_sha256=NOTEBOOK_SHA256, metrics=results)
    for name, policy in [
        ("uniform", np.full((len(test), 6), 1 / 6)),
        ("training_mean", np.tile(T[train].mean(axis=0), (len(test), 1))),
        ("oracle", data["B"][test]),
    ]:
        results[name] = evaluate(output, name, policy, data)

    for method in ("NL", "FC"):
        print(f"{method}: {trees} trees, {len(train)} training rows", flush=True)
        policy = fit_forest(X[train], T[train], Y[train], X[test], method=method,
                            source_dir=source_dir, output_dir=output / method,
                            trees=trees, depth=depth, min_size=2, seed=SEED)
        results[method] = evaluate(output, method, policy, data)
    text = json.dumps(manifest, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results/mdp2_simulation"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.source_dir, args.output_dir, args.smoke)
