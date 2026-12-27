"""Shared scores and validation-only selection for the five KuaiRec rerankers."""

import numpy as np

from src.config.UpliftRec import RESPONSE_GROUPS, TOP_K, WEIGHT_GRID
from src.evaluation.user_pool import rank_metrics
from src.models.UpliftRec import marginal_scores
from src.models.mdp2.adapter import validate_policy


def training_arrays(protocol, train):
    """Build one forest observation per training slate, retaining PR3 group order."""
    mapping = protocol.mapping
    order = (list(range(RESPONSE_GROUPS)) if protocol.metadata["split"] == "main"
             else list(dict.fromkeys(mapping.values())))
    groups = {key: order.index(value) for key, value in mapping.items()}
    group_ids = np.array([groups[k] for k in protocol.preferences.columns])
    prefs = protocol.preferences.to_numpy()
    counts = np.asarray(protocol.counts.sum(axis=1)).ravel()
    grouped = np.column_stack([prefs[:, group_ids == g].sum(1) for g in range(RESPONSE_GROUPS)])
    features = np.column_stack([grouped, np.log1p(counts)])
    rows = protocol.users.get_indexer(train.user_id.iloc[::TOP_K])
    if (rows < 0).any():
        raise ValueError("Unknown training viewer")
    doses = train.category_id.map(groups).to_numpy().reshape(-1, TOP_K)
    treatment = np.column_stack([(doses == g).mean(1) for g in range(RESPONSE_GROUPS)])
    outcome = train.reward.to_numpy().reshape(-1, TOP_K).mean(1)
    return order, (features[rows], treatment, outcome, features)


def choose_weight(rows):
    return max(rows, key=lambda row: (row["ndcg10"], -row["alpha"]))["alpha"]


def evaluate(pools, scores, curves, users, targets):
    """Use the same stable backend order for every method and every weight."""
    rows, paired, selected, grid = [], {}, {}, {}
    for split in ("validation", "test"):
        pool = pools[split]
        rates, groups = curves[split]
        idx = users.get_indexer(pool.user)
        if (idx < 0).any():
            raise ValueError("No policy for some pool users")
        order = np.argsort(-scores[split], axis=1, kind="stable")
        score, group, labels, ids = (
            np.take_along_axis(x, order, axis=1)
            for x in (scores[split], groups, pool.reward, pool.ids)
        )
        if split == "test":
            selected["baseline"] = ids[:, :TOP_K]
            base = paired["baseline"] = np.stack(rank_metrics(labels[:, :TOP_K], labels))
            rows.append(dict(method="baseline", alpha=0., recall10=base[0].mean(),
                             ndcg10=base[1].mean()))

        seats = np.column_stack([(group[:, :TOP_K] == g).sum(1) for g in range(RESPONSE_GROUPS)])
        bonuses = {name: marginal_scores(rates, seats, name) for name in ("mtef", "ehg")}
        for name, matrix in targets.items():
            target = validate_policy(matrix[idx], (len(idx), RESPONSE_GROUPS))
            bonuses[f"{name}_guided"] = target - seats / TOP_K

        for method, bonus in bonuses.items():
            # Padded slots keep score -inf. Stable ties inherit the backend order.
            adjustment = np.take_along_axis(bonus, np.maximum(group, 0), axis=1)
            weights = WEIGHT_GRID if split == "validation" else (choose_weight(grid[method]),)
            for alpha in weights:
                ix = np.argsort(-(score + alpha * adjustment), axis=1, kind="stable")[:, :TOP_K]
                hits = np.take_along_axis(labels, ix, axis=1)
                if (hits < 0).any():
                    raise ValueError("Selected padding")
                values = np.stack(rank_metrics(hits, labels))
                row = dict(alpha=alpha, recall10=values[0].mean(), ndcg10=values[1].mean())
                if split == "validation":
                    grid.setdefault(method, []).append(row)
                else:
                    rows.append(dict(method=method, **row))
                    paired[method] = values
                    selected[method] = np.take_along_axis(ids, ix, axis=1)
                    if alpha == 0 and not np.array_equal(selected[method], selected["baseline"]):
                        raise ValueError("Zero-weight reranking changed the original list")
    return rows, paired, selected, grid


def verify_lists(pool, selected, paired):
    """Recompute test metrics from raw video IDs, independently of score ordering."""
    order = np.argsort(pool.ids, axis=1)
    ids, reward = (np.take_along_axis(x, order, axis=1) for x in (pool.ids, pool.reward))
    for name, picks in selected.items():
        if (picks.shape != (len(ids), TOP_K) or (picks < 0).any()
                or (np.diff(np.sort(picks, axis=1), axis=1) <= 0).any()):
            raise ValueError("Invalid list length, padding or duplicate video")
        pos = np.stack([np.searchsorted(row, choice) for row, choice in zip(ids, picks)])
        if (pos >= ids.shape[1]).any() or not np.array_equal(np.take_along_axis(ids, pos, 1), picks):
            raise ValueError("Video outside the candidate pool")
        scores = np.stack(rank_metrics(np.take_along_axis(reward, pos, 1), reward))
        np.testing.assert_allclose(scores, paired[name], rtol=0, atol=1e-13)
