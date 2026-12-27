"""Fit the same local response curves and NL/FC trees as the ranking study."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.config.UpliftRec import FIT
from src.models.UpliftRec import UpliftRec, _weighted_observations
from src.models.mdp2 import fit_forest

from .design import Design, Draws, FORESTS, GROUPS, TOP_K


def fit_targets(draws: Draws, hits, design: Design, source_dir, output):
    """Forest covariates and outcomes contain training information only."""
    features = np.column_stack([
        draws.profiles, np.full(design.users, np.log1p(design.lists * TOP_K))
    ])
    treatment = draws.counts / TOP_K
    outcome = hits.sum(axis=1) / TOP_K
    mean = np.broadcast_to(treatment.mean(axis=0), draws.profiles.shape)
    targets = {"mean": mean}
    for method in FORESTS:
        targets[method] = fit_forest(
            features[draws.user], treatment, outcome, features, method=method,
            source_dir=source_dir, output_dir=output / method, trees=design.trees,
            depth=2, min_size=1, seed=42,
        )
    return targets


def fit_rates(draws: Draws, hits, design: Design):
    """Positive doses contribute group rates. Zero doses count in propensities."""
    tree = cKDTree(draws.profiles / np.linalg.norm(draws.profiles, axis=1, keepdims=True))
    i, g = np.where(draws.counts > 0)
    size = draws.counts[i, g]
    observations = _weighted_observations(
        pd.DataFrame({"size": size, "mean": hits[i, g] / size}),
        draws.user[i], g, np.full(design.users, design.lists), TOP_K, GROUPS, tree,
        FIT["propensity_neighbors"], FIT["propensity_floor"],
    )
    model = UpliftRec(
        width=TOP_K, categories=np.arange(GROUPS), items=None,
        profiles=pd.DataFrame(tree.data), tree=tree, observations=observations,
        response_neighbors=FIT["response_neighbors"], min_slates=FIT["min_slates"],
    )
    return np.stack([model.estimate_response(u)[0] for u in range(design.users)])
