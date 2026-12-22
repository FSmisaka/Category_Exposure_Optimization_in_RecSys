"""KuaiRec slate inputs and downstream rerankers for fixed MDP² response groups."""

import numpy as np
import pandas as pd
from scipy import sparse

from src.config.UpliftRec import RESPONSE_GROUPS, TOP_K, WEIGHT_GRID
from src.evaluation.user_pool import rank_metrics
from src.models.mdp2.adapter import validate_policy


def training_arrays(folder, train, mapping):
    """Build one observation per training slate; no validation/test feedback."""
    group_order = list(dict.fromkeys(mapping.values()))
    if len(group_order) != RESPONSE_GROUPS:
        raise ValueError("Unexpected number of groups")
    groups = {key: group_order.index(group) for key, group in mapping.items()}
    categories = pd.read_csv(folder / "categories.csv", dtype={"category_id": str}).category_id
    users = pd.Index(pd.read_csv(folder / "users.csv").user_id)
    prefs = sparse.load_npz(folder / "category_preferences.npz").toarray()
    counts = np.asarray(sparse.load_npz(folder / "interaction_counts.npz").sum(axis=1)).ravel()
    group_ids = np.array([groups[k] for k in categories])
    grouped = np.column_stack([prefs[:, group_ids == g].sum(1) for g in range(RESPONSE_GROUPS)])
    features = np.column_stack([grouped, np.log1p(counts)]).astype(np.float64)
    logged_users = train.user_id.to_numpy().reshape(-1, TOP_K)
    index = users.get_indexer(logged_users[:, 0])
    if (index < 0).any() or not (logged_users == logged_users[:, :1]).all():
        raise ValueError("Unknown user or mixed-user training slate")
    doses = train.category_id.map(groups).to_numpy().reshape(-1, TOP_K)
    treatment = np.column_stack([(doses == g).mean(1) for g in range(RESPONSE_GROUPS)])
    outcome = train.reward.to_numpy().reshape(-1, TOP_K).mean(1)
    return users, groups, (features[index], treatment, outcome, features)


def guided_positions(scores, groups, target, alpha):
    """Inputs are in stable backend order, with -inf for padding."""
    current = np.stack([(groups[:, :TOP_K] == g).mean(1) for g in range(target.shape[1])], axis=1)
    bonus = np.take_along_axis(target - current, np.maximum(groups, 0), axis=1)
    return np.argsort(-(scores + alpha * bonus), axis=1, kind="stable")[:, :TOP_K]


def quota_positions(groups, target):
    """Assign seats by largest deficit, respecting capacity and fixed group order."""
    capacity = np.stack([(groups == g).sum(1) for g in range(target.shape[1])], axis=1)
    if (capacity.sum(1) < TOP_K).any():
        raise ValueError("Not enough distinct candidates for the requested list")
    quota = np.zeros_like(capacity)
    for _ in range(TOP_K):
        gap = np.where(quota < capacity, TOP_K * target - quota, -np.inf)
        quota[np.arange(len(groups)), gap.argmax(1)] += 1
    selected = np.zeros_like(groups, dtype=bool)
    for g in range(target.shape[1]):
        mask = groups == g
        selected |= mask & (mask.cumsum(1) <= quota[:, g, None])
    return np.where(selected)[1].reshape(len(groups), TOP_K)


def choose_weight(rows):
    return max(rows, key=lambda r: (r["ndcg10"], -r["alpha"]))["alpha"]


def evaluate_targets(pools, scores, candidate_groups, users, targets):
    """Pick alpha on validation before replaying the chosen policy on test."""
    grid, rows, paired, selected, shares = {}, [], {}, {}, {}
    for split in ("validation", "test"):
        pool = pools[split]
        idx = users.get_indexer(pool.user)
        if (idx < 0).any():
            raise ValueError("No policy for some pool users")
        order = np.argsort(-scores[split], axis=1, kind="stable")
        score, group, labels, ids = (
            np.take_along_axis(x, order, axis=1)
            for x in (scores[split], candidate_groups[split], pool.reward, pool.ids)
        )
        if split == "test":
            selected["baseline"] = ids[:, :TOP_K]
            paired["baseline"] = np.stack(rank_metrics(labels[:, :TOP_K], labels))
        for method, matrix in targets.items():
            target = validate_policy(matrix[idx], (len(idx), RESPONSE_GROUPS))
            if split == "test":
                shares[method] = target
            for mode in ("guided",) if split == "validation" else ("guided", "quota"):
                name = f"{method}_{mode}"
                weights = WEIGHT_GRID
                if split == "test":
                    weights = (choose_weight(grid[name]) if mode == "guided" else 1.0,)
                for alpha in weights:
                    ix = (
                        guided_positions(score, group, target, alpha)
                        if mode == "guided"
                        else quota_positions(group, target)
                    )
                    hits = np.take_along_axis(labels, ix, axis=1)
                    if (hits < 0).any():
                        raise ValueError("Selected padding")
                    metrics = np.stack(rank_metrics(hits, labels))
                    row = dict(
                        method=name,
                        alpha=alpha,
                        recall10=float(metrics[0].mean()),
                        ndcg10=float(metrics[1].mean()),
                    )
                    if split == "validation":
                        grid.setdefault(name, []).append(row)
                    else:
                        rows.append(row)
                        paired[name] = metrics
                        selected[name] = np.take_along_axis(ids, ix, axis=1)
                        realized = np.take_along_axis(group, ix, axis=1)
                        actual = np.column_stack(
                            [(realized == g).mean(1) for g in range(RESPONSE_GROUPS)]
                        )
                        shares[name] = actual
                        row["share_tv"] = float(np.abs(actual - target).sum(1).mean() / 2)
    return rows, paired, selected, shares, grid
