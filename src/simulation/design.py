"""Shared draws and potential outcomes from the KuaiRec_AB simulation.

The order of the random draws matches study/synthetic.py and study/gradient.py.
Every response world reuses the same allocation, candidates and uniform draws.
"""
from dataclasses import dataclass

import numpy as np

from src.config.UpliftRec import LOG_SEEDS, RESPONSE_GROUPS as GROUPS, TOP_K

FORESTS = ("NL", "FC")
STRENGTHS = (0., .25, .5, .75, 1.)
DRAW_STREAM = 18212
SHUFFLE_STREAM = 75416


@dataclass(frozen=True)
class Design:
    seeds: tuple[int, ...] = LOG_SEEDS
    users: int = 1000
    lists: int = 20
    trees: int = 10
    shuffles: int = 20


DEMO = Design(seeds=LOG_SEEDS[:2], users=200, trees=1, shuffles=3)


@dataclass(frozen=True)
class Draws:
    profiles: np.ndarray
    favorite: np.ndarray
    user: np.ndarray
    allocation_prob: np.ndarray
    counts: np.ndarray
    quality: np.ndarray
    uniform: np.ndarray
    permutations: np.ndarray


def generate(seed: int, design: Design) -> Draws:
    """Independent randomized treatment for every list, including zero doses."""
    n, lists = design.users, design.lists
    rng = np.random.default_rng([DRAW_STREAM, seed])
    profiles = rng.dirichlet(np.ones(GROUPS), size=n)
    favorite = np.eye(GROUPS)[profiles.argmax(axis=1)]
    user = np.repeat(np.arange(n), lists)
    allocation_prob = rng.dirichlet(np.ones(GROUPS), size=n * lists)
    counts = rng.multinomial(TOP_K, allocation_prob)
    quality = rng.uniform(-.06, .06, (n, GROUPS, TOP_K))
    uniform = rng.random((n * lists, GROUPS, TOP_K))

    # Each shuffle keeps validation and test targets in their own halves.
    permutations = []
    for j in range(design.shuffles):
        pr = np.random.default_rng([SHUFFLE_STREAM, seed, j])
        half = n // 2
        permutations.append(np.r_[pr.permutation(half), half + pr.permutation(n - half)])
    return Draws(profiles, favorite, user, allocation_prob, counts, quality,
                 uniform, np.stack(permutations))


def ideal_mix(favorite, strength):
    """Preferred shares in the whole-list world at heterogeneity eta."""
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between zero and one")
    # Use the original endpoint expression to preserve floating-point rounding.
    if strength == 1:
        return .1 + .5 * favorite
    return .2 + strength * (.5 * favorite - .1)


def probability(counts, favorite, strength):
    """Conditional hit probability per displayed group, excluding quality.

    strength=None denotes the category-level response. Numeric strengths denote
    whole-list responses shared by all videos on the list.
    """
    if strength is None:
        slope = .032 * favorite - .022 * (1 - favorite)
        return .48 + (counts - 1) * slope
    gap = counts / TOP_K - ideal_mix(favorite, strength)
    common = .65 - .42 * np.sum(gap ** 2, axis=-1, keepdims=True)
    return np.broadcast_to(common, counts.shape)


def outcomes(draws: Draws, strength):
    """Return training probabilities and binary hits aggregated within group."""
    p = probability(draws.counts, draws.favorite[draws.user], strength)
    displayed = np.arange(TOP_K) < draws.counts[..., None]
    hits = ((draws.uniform < p[..., None]) & displayed).sum(axis=-1)
    return p, hits
