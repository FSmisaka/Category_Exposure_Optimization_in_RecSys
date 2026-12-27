"""§5.2 and Appendix B.3: aggregate actual training displays, never test labels."""

from pathlib import Path
import itertools

import numpy as np
import pandas as pd

from src.config.UpliftRec import FIT, TOP_K
from src.data.exposure import PRESETS
from src.models.UpliftRec import UpliftRec

POLICIES = tuple(PRESETS)
SHORT = dict(zip(POLICIES, ("U", "P", "P+")))


def support(protocol, train):
    """Fraction of (viewer, group, positive dose) cells with >= 5 neighboring lists."""
    model = UpliftRec.fit_log(train, TOP_K, protocol.catalog, protocol.preferences,
                              category_groups=protocol.mapping, **FIT)
    viewers = np.unique(np.concatenate([p.user for p in protocol.pools.values()]))
    return np.mean([np.isfinite(model.estimate_response(u)[0][:, 1:]).mean() for u in viewers])


def rates(protocol, train):
    """Count familiar-group and popular-video displays using pre-log counts only."""
    h = protocol.preferences
    rows = h.index.get_indexer(train.user_id)
    cols = h.columns.get_indexer(train.category_id)
    index = protocol.catalog.index.get_indexer(train.video_id)
    if min(rows.min(), cols.min(), index.min()) < 0:
        raise ValueError("Unmatched user, item or category")
    a = h.to_numpy()
    order = np.sort(a, axis=1)
    result = {}
    for k in (3, 5):
        # Tied categories split the remaining slots, even for a uniform profile.
        above, tied = a > order[:, -k, None], a == order[:, -k, None]
        fraction = (k - above.sum(axis=1)) / tied.sum(axis=1)
        membership = above + tied * fraction[:, None]
        result[f"familiar_{k}"] = 100 * membership[rows, cols].mean()
    counts = np.asarray(protocol.counts.sum(axis=0)).ravel()
    for pct in (10, 20):
        # Include all videos tied at the empirical threshold.
        threshold = np.quantile(counts, 1 - pct / 100, method="higher")
        result[f"popular_{pct}"] = 100 * (counts[index] >= threshold).mean()
    return result


def record(output, split, seed, exposure, protocol, train, support_fraction):
    """Save one seed and policy. Keep IDs locally only for same-pool comparisons."""
    root = Path(output) / "logging" / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    ids = train.video_id.to_numpy().reshape(-1, TOP_K)
    owners = train.user_id.to_numpy().reshape(-1, TOP_K)
    if not np.all(owners == owners[:, :1]) or np.any(np.diff(np.sort(ids), axis=1) == 0):
        raise ValueError("Each logged list must be one viewer's ten distinct videos")
    if not 0 <= support_fraction <= 1:
        raise ValueError("Expected a coverage fraction in [0,1]")
    prefix = root / exposure
    test = protocol.pools["test"].ids
    unseen = ~np.isin(test[test >= 0], ids)
    summary = dict(split=split, seed=seed, exposure=exposure, lists=len(ids),
                   unseen_candidates=unseen.mean(),
                   users=train.user_id.nunique(), support_pct=100 * support_fraction,
                   **rates(protocol, train))
    pd.DataFrame([summary]).to_csv(prefix.with_suffix(".csv"), index=False)
    categories = train.category_id.value_counts().reindex(protocol.preferences.columns, fill_value=0)
    pd.DataFrame(dict(split=split, seed=seed, exposure=exposure,
                      category=categories.index, displays=categories.values)).to_csv(
        root / f"{exposure}_categories.csv", index=False)
    np.savez_compressed(prefix.with_suffix(".npz"), users=owners[:, 0], items=ids)
    if protocol.example_pool is not None:
        row, pool = protocol.example_pool
        chosen = np.flatnonzero(np.isin(pool, ids[row]))
        if len(chosen) != TOP_K:
            raise ValueError("Example is not aligned with its source pool")
        pd.DataFrame(dict(split=split, seed=seed, exposure=exposure, row=row,
                          offset=chosen)).to_csv(root / f"{exposure}_positions.csv", index=False)


def collect(output):
    """Produce portable seed-level records for both reference and new runs."""
    root = Path(output) / "logging"
    summaries, categories, comparisons, positions = [], [], [], []
    for folder in sorted(root.iterdir(), key=lambda p: p.name):
        if not folder.is_dir():
            continue
        items, users = {}, None
        for name in POLICIES:
            file = folder / f"{name}.csv"
            if not file.exists():
                continue
            row = pd.read_csv(file)
            summaries.append(row)
            categories.append(pd.read_csv(folder / f"{name}_categories.csv", dtype={"category": str}))
            example = folder / f"{name}_positions.csv"
            if example.exists():
                positions.append(pd.read_csv(example))
            with np.load(folder / f"{name}.npz") as arr:
                if users is not None and not np.array_equal(users, arr["users"]):
                    raise ValueError("Policy comparison requires matching training pools")
                users = arr["users"]
                items[name] = arr["items"]
        for a, b in itertools.combinations(items, 2):
            common = (items[a][:, :, None] == items[b][:, None, :]).any(axis=2)
            comparisons.append(dict(split=row.split.iat[0], seed=int(folder.name),
                                    pair=f"{SHORT[a]} vs {SHORT[b]}", shared=common.sum(1).mean()))
    if not summaries:
        raise ValueError("No logging diagnostics found")
    for name, frames in (("exposure", summaries), ("categories", categories),
                         ("positions", positions), ("overlap", [pd.DataFrame(comparisons)])):
        if frames and not frames[0].empty:
            pd.concat(frames, ignore_index=True).to_csv(root / f"{name}.csv", index=False)


def replay(data, output, split, seeds):
    """Recompute the exposure diagnostics without fitting neural backends."""
    from src.evaluation.kuairec_report import prepare_protocol

    protocol = prepare_protocol(data, split)
    for seed in seeds:
        for policy in POLICIES:
            print(f"Logging {split}, seed={seed}, {policy}", flush=True)
            train, _ = protocol.log(seed, policy)
            record(output, split, seed, policy, protocol, train, support(protocol, train))
    collect(output)
