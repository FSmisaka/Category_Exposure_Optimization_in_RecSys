"""Validate a single weight per policy and measure paired test gains."""
from itertools import product

import numpy as np

from src.config.UpliftRec import WEIGHT_GRID
from src.models.UpliftRec import marginal_scores

from .design import Draws, FORESTS, GROUPS, TOP_K, probability


def count_seats(groups):
    return np.stack([(groups == g).sum(axis=-1) for g in range(GROUPS)], axis=-1)


def oracle(quality, favorite, strength):
    """Enumerate 1,001 feasible allocations, taking the best videos per group."""
    allocations = np.array([
        (*a, TOP_K - sum(a)) for a in product(range(TOP_K + 1), repeat=GROUPS - 1)
        if sum(a) <= TOP_K
    ])
    cumulative = np.cumsum(-np.sort(-quality, axis=-1), axis=-1)
    cumulative = np.pad(cumulative, ((0, 0), (0, 0), (1, 0)))
    hits = sum(cumulative[:, g, allocations[:, g]] for g in range(GROUPS))
    for g, indicator in enumerate(np.eye(GROUPS)):
        p = probability(allocations, indicator, strength)
        hits[favorite[:, g] == 1] += (allocations * p).sum(axis=1)
    return hits.max(axis=1)


def value(quality, groups, favorite, strength, bonuses, alpha):
    """One expected hit count per viewer, averaged across target permutations.

    quality and groups are already in baseline order. A group bonus is fixed
    at that order's top-ten composition, never recomputed on a partial list.
    """
    if alpha == 0:
        selected = groups[None, :, :TOP_K]
        item_sum = quality[None, :, :TOP_K].sum(axis=-1)
    else:
        item_bonus = np.take_along_axis(bonuses, groups[None], axis=-1)
        adjusted = quality[None] + alpha * item_bonus
        pos = np.argsort(-adjusted, axis=-1, kind="stable")[..., :TOP_K]
        selected = np.take_along_axis(groups[None], pos, axis=-1)
        item_sum = np.take_along_axis(quality[None], pos, axis=-1).sum(axis=-1)
    seats = count_seats(selected)
    expected = (seats * probability(seats, favorite, strength)).sum(axis=-1) + item_sum
    return expected.mean(axis=0)


def evaluate(draws: Draws, strength, rates, targets):
    """Select on the first half only. For shuffles, average *before* tuning."""
    n = len(draws.profiles)
    half = n // 2
    raw = draws.quality.reshape(n, -1)
    order = np.argsort(-raw, axis=1, kind="stable")
    quality = np.take_along_axis(raw, order, axis=1)
    groups = order // TOP_K
    initial = count_seats(groups[:, :TOP_K])
    bonuses = {"base": np.zeros_like(draws.profiles)}
    for name in ("mtef", "ehg"):
        bonuses[name] = marginal_scores(rates, initial, name)
    for name, target in targets.items():
        bonuses[name] = target - initial / TOP_K
    if strength is not None:
        for name in FORESTS:
            bonuses[name + "_perm"] = targets[name][draws.permutations] - initial / TOP_K

    validation, chosen, test = [], [], []
    for bonus in bonuses.values():
        bonus = bonus[None] if bonus.ndim == 2 else bonus
        scores = [
            value(quality[:half], groups[:half], draws.favorite[:half], strength,
                  bonus[:, :half], alpha).mean()
            for alpha in WEIGHT_GRID
        ]
        # The grid is ascending, so argmax breaks ties toward the smaller weight.
        best = WEIGHT_GRID[np.argmax(scores)]
        validation.append(scores)
        chosen.append(best)
        test.append(value(quality[half:], groups[half:], draws.favorite[half:], strength,
                          bonus[:, half:], best))

    optimum = oracle(draws.quality[half:], draws.favorite[half:], strength)
    if not np.all(np.asarray(test) <= optimum + 1e-10):
        raise ValueError("An evaluated policy exceeds the exhaustive optimum")
    return dict(methods=list(bonuses), validation=np.array(validation),
                alpha=chosen, test=np.stack(test), oracle=optimum)
