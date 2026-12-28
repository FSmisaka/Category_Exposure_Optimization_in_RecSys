"""Exploratory replay on the local FC cross experiment. No model fitting or networking.
Run from the repository root with NumPy and pandas. Outputs contain aggregate metrics only.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("results/kuairec_big")
OUT = Path(__file__).resolve().parent
SEEDS = [42, 71, 103, 137, 211]
MODELS = ["sasrec", "caser", "wide_deep", "deepfm"]
LOGS = {"P": "preference", "H": "preference-popularity"}
GRID = (0., .002, .005, .01, .025, .05, .1, .2, .4, 1.)
D = 1 / np.log2(np.arange(2, 12))
SHUFFLES = 20


def ranker(scores, groups, labels, direct_bonus=False):
    # A common offset per group cannot move its 11th item into the top ten.
    # Keep the full backend order among retained candidates to match ties.
    order = np.argsort(-scores, axis=1, kind="stable")
    g = np.take_along_axis(groups, order, 1)
    keep = np.zeros_like(g, dtype=bool)
    for j in range(5):
        mask = g == j
        keep |= mask & (mask.cumsum(1) <= 10)
    width = keep.sum(1).max()
    pos = np.zeros((len(scores), width), dtype=int)
    rows, cols = np.nonzero(keep)
    slots = keep.cumsum(1)[rows, cols] - 1
    pos[rows, slots] = order[rows, cols]
    scores = np.take_along_axis(scores, pos, 1)
    scores[np.arange(width)[None, :] >= keep.sum(1)[:, None]] = -np.inf
    gs = np.take_along_axis(groups, pos, 1)
    y = np.take_along_axis(labels, pos, 1)
    current = np.stack([(gs[:, :10] == j).mean(1) for j in range(5)], 1)
    ideal = np.r_[0., D.cumsum()][labels.sum(1).astype(int).clip(0, 10)].clip(min=1.)

    def ndcg(targets, alpha):
        bonus = np.take_along_axis(targets if direct_bonus else targets - current, gs, 1)
        ix = np.argsort(-(scores + alpha * bonus), axis=1, kind="stable")[:, :10]
        return (np.take_along_axis(y, ix, 1) * D).sum(1) / ideal
    return ndcg


def one_fit(folder, pools, map_group, policy, perm, reference):
    curves = {}
    for key, (users, videos, hits) in pools.items():
        evaluate = ranker(np.load(folder / (key + ".npy")), map_group[videos], hits)
        native = policy[users]
        if key == "validation":
            for a in GRID:
                true_score = evaluate(native, a).mean()
                random_score = (np.mean([evaluate(native[ix], a).mean() for ix in perm[key]])
                                if a else true_score)
                curves[a] = [true_score, random_score]
            a_native, a_rand = [max(GRID, key=lambda a: curves[a][i]) for i in (0, 1)]
        else:
            with np.load(folder / "paired.npz") as saved:
                np.testing.assert_array_equal(users, saved["user"])
                base = saved["baseline"][1]
                matched = evaluate(native, a_native)
                np.testing.assert_allclose(evaluate(native, 0.), base, atol=1e-13, rtol=0)
                np.testing.assert_allclose(matched, saved["FC_guided"][1], atol=1e-13, rtol=0)
                assert a_native == reference.alpha
                assert abs((matched - base).mean() * 1000 - reference.gain) < 1e-7
                mean = saved["mean_guided"][1]
            def shuffled(alpha):
                return np.mean([evaluate(native[ix], alpha) for ix in perm[key]], axis=0)
            retuned = shuffled(a_rand)
            frozen = shuffled(a_native) if a_native != a_rand else retuned
            gains = 1000 * (np.stack([matched, retuned, frozen, mean]) - base)
            return a_native, a_rand, gains


def summarize(rows, effects):
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "personalization_cells.csv", index=False, float_format="%.9f")
    # Reuse the same user and seed indices across methods, models and policies.
    rng = np.random.default_rng(20261227)
    users = rng.integers(706, size=(5000, 706), dtype=np.int32)
    seeds = rng.integers(5, size=(5000, 5))
    records = []
    for label, mask in [
        ("All", np.ones(len(table), dtype=bool)), ("P", table.log == "P"), ("H", table.log == "H"),
        ("SASRec+Caser", table.model.isin(MODELS[:2])), ("WideDeep+DeepFM", table.model.isin(MODELS[2:])),
    ]:
        z = np.stack([effects[mask & (table.seed == s)].mean(0) for s in SEEDS])
        diffs = z[:, 0] - z[:, 1]
        boot = np.stack([v[users].mean(1) for v in diffs], axis=1)
        bounds = np.quantile(np.take_along_axis(boot, seeds, axis=1).mean(1), [.025, .975])
        rec = dict(subset=label, n=int(mask.sum()), FC=z[:, 0].mean(), shuffled=z[:, 1].mean(),
                   mean_share=z[:, 3].mean(), matched_minus_shuffled=diffs.mean(),
                   lower=bounds[0], upper=bounds[1], fixed_alpha=(z[:, 0] - z[:, 2]).mean())
        rec.update({f"seed_{s}": v for s, v in zip(SEEDS, diffs.mean(1))})
        records.append(rec)
    summary = pd.DataFrame(records)
    print(summary.round(4).to_string(index=False))
    summary.to_csv(OUT / "personalization_summary.csv", index=False, float_format="%.9f")


def main():
    with np.load(DATA / "small.npz") as small:
        pools = {name: tuple(small[k][small["split"] == i] for k in ["users", "items", "reward"])
                 for i, name in enumerate(["validation", "test"])}
    assert not np.intersect1d(pools["validation"][0], pools["test"][0]).size
    refs = pd.read_csv("reports/kuairec_big/fc_cross/cells_x1000.csv")
    refs = refs[refs.fc == refs.backend].set_index(["seed", "backend", "model"])
    rows, effects = [], []
    for seed in SEEDS:
        # Separate shuffles per split, shared across the methods and logs for this seed.
        rng = np.random.default_rng([20261227, seed])
        perm = {key: [rng.permutation(len(p[0])) for _ in range(SHUFFLES)] for key, p in pools.items()}
        for tag, log in LOGS.items():
            root = DATA / "fc_cross/full" / str(seed) / log
            with np.load(DATA / "logs" / str(seed) / (log + ".npz")) as z:
                groups = z["groups"]
            with np.load(root / "forests/FC/forest_prediction.npz") as z:
                targets = z["policy"]
            for model in MODELS:
                a, b, scores = one_fit(root / model, pools, groups, targets, perm,
                                       refs.loc[(seed, tag, model)])
                effects.append(scores)
                fc, rnd, frozen, common = scores.mean(axis=1)
                rows.append(dict(seed=seed, log=tag, model=model, alpha=a, shuffled_alpha=b,
                                 FC=fc, shuffled=rnd, mean_share=common, matched_minus_shuffled=fc-rnd,
                                 fixed_alpha=fc-frozen))
        print(f"Verified original rankings and replayed shuffled targets for seed {seed}", flush=True)
    summarize(rows, np.stack(effects))


if __name__ == "__main__":
    main()
