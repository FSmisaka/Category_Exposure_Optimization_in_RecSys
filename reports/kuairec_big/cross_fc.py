"""Cross two sets of FC targets with frozen Big -> Small backbone scores.

Run from the Big replay directory. Only the aggregate CSVs can leave results/.
"""
import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

import uplift_big
from run_big import get_pool, test_eval
from verify_all import SEEDS, read, sha
from src.config.UpliftRec import WEIGHT_GRID
from src.evaluation.mdp2_ranking import guided_positions
from src.evaluation.user_pool import rank_metrics


POLICY = {"P": "preference", "H": "preference-popularity"}
MODELS = ("sasrec", "caser", "wide_deep", "deepfm")
ROOT = Path("fc_cross")


def fit_controls(seeds):
    """Estimate MTEF and EHG from the same log used by each backbone."""
    uplift_big.out = ROOT / "controls"
    uplift_big.out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=uplift_big.out) as tmp:
        uplift_big.common = Path(tmp)
        uplift_big.prepare(uplift_big.common)
        for job in product(seeds, POLICY.values()):
            result = uplift_big.run(job, MODELS, ROOT / "full")
            if result["status"] != "ok":
                raise RuntimeError(result["error"])


def read_targets(seed):
    logs = Path("logs") / str(seed)
    manifest = read(logs / "manifest.json")
    targets, shared = {}, None
    for key, exposure in POLICY.items():
        path = logs / f"{exposure}.npz"
        assert sha(path) == manifest["logs"][exposure]["sha256"]
        with np.load(path) as log:
            fields = {k: log[k] for k in ("owners", "time", "groups", "features")}
        if shared is None:
            shared = fields
        for name, array in fields.items():
            np.testing.assert_array_equal(array, shared[name])
        forest = ROOT / "full" / str(seed) / exposure / "forests" / "FC"
        status = read(forest / "manifest.json")
        assert status["status"] == "completed" and status["completed_trees"] == 10
        assert status["fallback_count"] == 0
        file = forest / "forest_prediction.npz"
        assert sha(file) == status["prediction_sha256"]
        with np.load(file) as z:
            targets[key] = z["policy"]
        assert targets[key].shape == (len(fields["features"]), 5)
    return shared, targets, manifest


def replay(seed, model, backend, pools, shared, targets, manifest):
    """Use each backend's own scores, histories and top ten in both columns."""
    folder = Path(str(seed)) / POLICY[backend] / model
    src, controls = ROOT / "full" / folder, ROOT / "controls" / folder
    meta, alt = read(src / "metrics.json"), read(controls / "metrics.json")
    spec = meta["spec"]
    assert (spec["seed"], spec["model"], spec["exposure"]) == (seed, model, POLICY[backend])
    assert spec["logs"] == manifest["logs"][POLICY[backend]]["sha256"] == alt["log"]
    assert spec["small"] == sha("small.npz") and meta["slates"] == 158032
    assert sha(src / "best.pt") == meta["checkpoint"] == alt["checkpoint"]
    scores = {}
    for split, pool in pools.items():
        path = src / f"{split}.npy"
        assert sha(path) == alt["scores"][split]
        scores[split] = np.load(path)
        assert scores[split].shape == pool.ids.shape and np.isfinite(scores[split]).all()
    dest = ROOT / "paired" / folder
    dest.mkdir(exist_ok=True, parents=True)
    users = pd.RangeIndex(len(shared["features"]))
    # test_eval checks every returned list and independently recalculates both metrics.
    result = test_eval(dest, pools, scores, shared, targets, users)
    rows = {r["method"]: r for r in result["rows"]}
    test = pools["test"]
    order = np.argsort(-scores["test"], axis=1, kind="stable")
    ordered, labels, groups = [np.take_along_axis(a, order, 1)
                               for a in (scores["test"], test.reward, shared["groups"][test.ids])]
    native = rows[backend + "_guided"]["alpha"]
    output, effects = [], []
    with (np.load(dest / "paired.npz") as cross, np.load(dest / "selected.npz") as picks,
          np.load(src / "paired.npz") as matched, np.load(controls / "paired.npz") as other):
        for pair in (cross, matched, other):
            np.testing.assert_array_equal(pair["user"], test.user)
            np.testing.assert_array_equal(pair["baseline"], matched["baseline"])
        np.testing.assert_array_equal(cross[backend + "_guided"], matched["FC_guided"])
        base = cross["baseline"][1]
        for fc, target in targets.items():
            name = fc + "_guided"
            grid = result["grid"][name]
            assert [g["alpha"] for g in grid] == list(WEIGHT_GRID)
            assert rows[name]["alpha"] == max(grid, key=lambda g: (g["ndcg10"], -g["alpha"]))["alpha"]
            ndcg = cross[name][1]
            gain = (ndcg - base) * 1000
            # Sensitivity check: swap the target only, holding the matched alpha fixed.
            ix = guided_positions(ordered, groups, target[test.user], native)
            fixed = rank_metrics(np.take_along_axis(labels, ix, axis=1), labels)[1]
            if fc == backend:
                np.testing.assert_array_equal(fixed, ndcg)
            changed = (np.sort(picks[name], 1) != np.sort(picks["baseline"], 1)).any(1)
            output.append(dict(seed=seed, model=model, backend=backend, fc=fc,
                               alpha=rows[name]["alpha"], base=base.mean() * 1000,
                               reranked=ndcg.mean() * 1000, gain=gain.mean(),
                               vs_mtef=(ndcg - other["mtef"][1]).mean() * 1000,
                               vs_ehg=(ndcg - other["ehg"][1]).mean() * 1000,
                               fixed_alpha_gain=(fixed - base).mean() * 1000,
                               set_change_rate=changed.mean()))
            effects.append(gain)
    return output, np.stack(effects)


def contrasts(gains):
    """Axes are backbone log, FC log, then paired units. Positive means lost gain."""
    pp, ph = gains[0]
    hp, hh = gains[1]
    return {
        "total_drop": pp - hh,
        "backbone_drop_given_P_fc": pp - hp,
        "backbone_drop_given_H_fc": ph - hh,
        "fc_drop_given_P_backbone": pp - ph,
        "fc_drop_given_H_backbone": hp - hh,
        "backbone_drop": ((pp - hp) + (ph - hh)) / 2,
        "fc_drop": ((pp - ph) + (hp - hh)) / 2,
        "interaction": (pp - ph) - (hp - hh),
    }


def summarize(gains, seeds):
    # [seed, model, backbone log, FC log, user]. Keep all paired cells together.
    by_seed = gains.mean(axis=1).transpose(1, 2, 0, 3)
    rng = np.random.default_rng(42)
    draws = rng.integers(gains.shape[-1], size=(5000, gains.shape[-1]), dtype=np.int32)
    # All backbones see the same users and seeds. Resample each of these two
    # dimensions independently, using identical indices in the four cells.
    seed_draws = rng.integers(len(seeds), size=(len(draws), len(seeds)))
    rows = []
    for key, diffs in contrasts(by_seed).items():
        by_draw = np.column_stack([s[draws].mean(axis=1) for s in diffs])
        lo, hi = np.quantile(by_draw.mean(axis=1), [.025, .975])
        joint = np.take_along_axis(by_draw, seed_draws, axis=1).mean(axis=1)
        both_lo, both_hi = np.quantile(joint, [.025, .975])
        per_seed = dict(zip((f"seed_{i}" for i in seeds), diffs.mean(axis=1)))
        rows.append(dict(contrast=key, estimate=diffs.mean(), user_low=lo, user_high=hi,
                         joint_low=both_lo, joint_high=both_hi, **per_seed))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    parser.add_argument("--fit-controls", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not __debug__:
        parser.error("Use distinct logging seeds and enable assertions.")
    torch.set_num_threads(1)
    if args.fit_controls:
        fit_controls(args.seeds)
    pools = {k: get_pool(k) for k in ("validation", "test")}
    assert not len(np.intersect1d(pools["validation"].user, pools["test"].user))
    records, effects = [], []
    for seed in args.seeds:
        shared, targets, manifest = read_targets(seed)
        for model, backend in product(MODELS, POLICY):
            rows, gains = replay(seed, model, backend, pools, shared, targets, manifest)
            records.extend(rows)
            effects.append(gains)
        print("Verified all four cells for seed", seed, flush=True)
    data = pd.DataFrame(records)
    assert not data.duplicated(["model", "seed", "backend", "fc"]).any()
    gains = np.stack(effects).reshape(len(args.seeds), len(MODELS), 2, 2, -1)
    summary = summarize(gains, args.seeds)
    out = ROOT / ("summary" if args.seeds == SEEDS else "subset_" + "_".join(map(str, args.seeds)))
    out.mkdir(exist_ok=True)
    data.to_csv(out / "cells_x1000.csv", index=False, float_format="%.9f")
    summary.to_csv(out / "contrasts_x1000.csv", index=False, float_format="%.9f")
    print(data.drop(columns="seed").groupby(["backend", "fc"], sort=False)
          .mean(numeric_only=True).round(3).to_string())
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
