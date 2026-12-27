"""Table 1 and Appendix A.3: allocate ten seats, then sample videos without replacement."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


@dataclass(frozen=True)
class Weights:
    lambda_h: float
    lambda_g: float
    lambda_q: float


PRESETS = {
    "uniform": Weights(0, 0, 0),
    "preference": Weights(4, 0, 0),
    "preference-popularity": Weights(4, 0.5, 0.5),
}


def category_quotas(sampled, expected, capacity, top_n, rng):
    """Largest-remainder apportionment with redistribution from full categories."""
    if top_n > capacity.sum():
        raise ValueError("Not enough candidates to fill the requested slate")
    quotas = np.zeros(len(capacity), dtype=np.int64)
    left = top_n
    while left:
        eligible = np.flatnonzero(quotas < capacity)
        remaining_capacity = capacity[eligible] - quotas[eligible]
        weights = sampled[eligible]
        if weights.sum() == 0:
            weights = expected[eligible]
        if weights.sum() == 0:
            weights = np.ones(len(eligible))
        ideal = left * (weights / weights.sum())
        full = ideal >= remaining_capacity
        if full.any():
            quotas[eligible[full]] += remaining_capacity[full]
            left -= int(remaining_capacity[full].sum())
            continue
        whole = ideal.astype(np.int64)
        quotas[eligible] += whole
        left -= int(whole.sum())
        if left:
            # Random tie breaking avoids giving lower category IDs priority.
            order = np.lexsort((rng.random(len(eligible)), -(ideal - whole)))
            quotas[eligible[order[:left]]] += 1
        break
    return quotas


def select_items(categories, preference, category_popularity, item_popularity, weights,
                 kappa, top_n, rng):
    scores = weights.lambda_h * preference + weights.lambda_g * category_popularity
    expected = softmax(scores)
    # Independent Gamma draws normalized to sum to one give a Dirichlet draw.
    # Apportionment normalizes the weights over categories with remaining capacity.
    alpha = np.maximum(kappa * expected, np.finfo(float).tiny)
    sampled = rng.gamma(alpha)
    capacity = np.bincount(categories, minlength=len(preference))
    quotas = category_quotas(sampled, expected, capacity, top_n, rng)

    # Gumbel top-k is equivalent to successive draws with exp(score) weights
    # and renormalization after each draw, without exponentiating large scores.
    item_scores = weights.lambda_q * item_popularity + rng.gumbel(size=len(categories))
    indices = []
    for category in np.flatnonzero(quotas):
        pool = np.flatnonzero(categories == category)
        order = np.argsort(-item_scores[pool])
        indices.extend(pool[order[:quotas[category]]])
    rng.shuffle(indices)
    return np.asarray(indices, dtype=np.intp), quotas, expected
