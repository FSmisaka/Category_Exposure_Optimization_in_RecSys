"""Estimate local group responses from displayed training slates and rerank a shared pool."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial import cKDTree

from src.config.UpliftRec import RESPONSE_GROUPS


def cluster_profiles(preferences, categories, counts):
    """Cluster categories using only users with recorded history."""
    features = preferences.T.copy()
    features -= features.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(features, axis=1)
    available = norms > 1e-12
    if available.sum() < RESPONSE_GROUPS:
        raise ValueError("Too few categories with varying prehistory to form the response groups")
    groups = np.zeros(len(categories), dtype=int)
    groups[available] = cut_tree(linkage(features[available] / norms[available, None],
                                         method="ward"), n_clusters=[RESPONSE_GROUPS]).ravel()
    # A category with no varying historical signal has no correlation estimate.
    mass = np.bincount(groups[available], weights=np.asarray(counts)[available])
    groups[~available] = np.argmax(mass)
    return dict(zip(categories, groups.tolist()))


def _positive_int(value, name):
    if not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _neighbors(tree, profiles, k):
    # On unit-length profiles Euclidean distance gives cosine-similarity order.
    _, indices = tree.query(profiles, k=min(k, tree.n))
    return indices.reshape(len(profiles), -1)


def _weighted_observations(grouped, user_rows, category_rows, num_slates, width,
                           n_categories, tree, propensity_neighbors, propensity_floor):
    """For each user/category/dose, store raw support and the two IPW sums."""
    cols = category_rows * width + grouped["size"].to_numpy() - 1
    shape = (len(num_slates), n_categories * width)
    counts = sparse.csr_matrix((np.ones(len(cols)), (user_rows, cols)), shape=shape)
    outcomes = sparse.csr_matrix((grouped["mean"].to_numpy(), (user_rows, cols)), shape=shape)

    # Estimate P(realized dose | profile) over whole training slates. A slate
    # that omitted a category contributes to the denominator as a zero dose.
    weights = counts.copy()
    for start in range(0, tree.n, 128):
        stop = min(start + 128, tree.n)
        nearby = _neighbors(tree, tree.data[start:stop], propensity_neighbors)
        rows = np.repeat(np.arange(stop - start), nearby.shape[1])
        neighborhood = sparse.csr_matrix((np.ones(nearby.size), (rows, nearby.ravel())),
                                         shape=(stop - start, tree.n))
        pooled = neighborhood @ counts
        totals = num_slates[nearby].sum(axis=1)
        # Only evaluate propensities at doses actually observed for the user.
        block_rows, block_cols = counts[start:stop].nonzero()
        observed = np.asarray(pooled[block_rows, block_cols]).ravel()
        prob = observed / totals[block_rows]
        weights.data[counts.indptr[start]:counts.indptr[stop]] = 1 / np.maximum(prob, propensity_floor)
    return counts, outcomes.multiply(weights).tocsr(), counts.multiply(weights).tocsr()


class UpliftRec:
    """Fit local dose-response estimates on one logging environment."""

    def __init__(self, *, width, categories, items, profiles, tree, observations,
                 response_neighbors, min_slates):
        self.width = width
        self.categories = categories
        self._items = items
        self._profiles = profiles
        self._tree = tree
        self._counts, self._outcomes, self._weights = observations
        self._response_neighbors = response_neighbors
        self._min_slates = min_slates

    @classmethod
    def fit_log(cls, train, width, catalog, preferences, *, response_neighbors=30,
                propensity_neighbors=50, propensity_floor=.01, min_slates=5, category_groups=None):
        """Fit from exposures only. Neighbor profiles retain the original category resolution."""
        for name, value in (("response_neighbors", response_neighbors),
                            ("propensity_neighbors", propensity_neighbors), ("min_slates", min_slates)):
            _positive_int(value, name)
        if not 0 < propensity_floor <= 1:
            raise ValueError("propensity_floor must be in (0, 1]")
        users, categories = preferences.index, preferences.columns
        profiles = preferences.to_numpy()
        items = catalog.rename("category_id").to_frame()
        train = train[["slate_id", "user_id", "video_id", "category_id", "reward"]].copy()
        if (profiles.shape != (len(users), len(categories)) or not np.isfinite(profiles).all()
                or not users.is_unique or not categories.is_unique or not items.index.is_unique):
            raise ValueError("Invalid profile dimensions, values or catalog identifiers")
        profiles = profiles / np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-12)
        profiles = pd.DataFrame(profiles, index=users)
        if not items["category_id"].isin(categories).all() or not np.array_equal(
                items["category_id"].reindex(train["video_id"]).to_numpy(), train["category_id"]):
            raise ValueError("Category metadata and training log disagree")
        if category_groups is not None:
            groups = pd.Series(category_groups).reindex(categories)
            if groups.isna().any():
                raise ValueError("Every category must have a response group")
            categories = pd.Index(groups.unique())
            items["category_id"] = items["category_id"].map(groups)
            train["category_id"] = train["category_id"].map(groups)
        item_groups = pd.Series(categories.get_indexer(items["category_id"]), index=items.index)
        if train.duplicated(["slate_id", "video_id"]).any():
            raise ValueError("Duplicate video in a training slate")
        grouped = train.groupby(["user_id", "slate_id", "category_id"])["reward"].agg(
            ["size", "mean"]).reset_index()
        exposure_counts = train.groupby("user_id").size() // width
        tree = cKDTree(profiles.loc[exposure_counts.index].to_numpy())
        observations = _weighted_observations(
            grouped, exposure_counts.index.get_indexer(grouped["user_id"]),
            categories.get_indexer(grouped["category_id"]), exposure_counts.to_numpy(),
            width, len(categories), tree, propensity_neighbors, propensity_floor)
        return cls(width=width, categories=categories, items=item_groups,
                   profiles=profiles, tree=tree, observations=observations,
                   response_neighbors=response_neighbors, min_slates=min_slates)

    def estimate_response(self, user_id):
        """Return (rate, slate_count) matrices indexed by category row and seats 0..N.

        Category rows follow self.categories. Missing rates are NaN, including
        dose zero; a supported observed rate of zero remains exactly zero.
        """
        shape = (len(self.categories), self.width + 1)
        rate = np.full(shape, np.nan)
        support = np.zeros(shape, dtype=np.int64)
        if user_id not in self._profiles.index:
            return rate, support
        profile = self._profiles.loc[[user_id]].to_numpy()
        near = _neighbors(self._tree, profile, self._response_neighbors)[0]

        def totals(matrix):
            return np.asarray(matrix[near].sum(axis=0)).reshape(shape[0], self.width)

        support[:, 1:] = totals(self._counts)
        # Across all categories, each slate contributes exactly width seats.
        total_slates = (support[:, 1:] @ np.arange(1, self.width + 1)).sum() // self.width
        support[:, 0] = total_slates - support[:, 1:].sum(axis=1)
        np.divide(totals(self._outcomes), totals(self._weights), out=rate[:, 1:],
                  where=support[:, 1:] >= self._min_slates)
        return rate, support

    def candidate_groups(self, ids):
        """Map raw video IDs to response rows. A padded candidate uses -1."""
        groups = self._items.reindex(ids.ravel()).fillna(-1).to_numpy(int).reshape(ids.shape)
        if np.any((groups < 0) & (ids >= 0)):
            raise ValueError("Candidate missing from the training catalog")
        return groups


def marginal_scores(rates, seats, method):
    """One group bonus per user, evaluated once at the baseline seat counts.

    rates has dimensions user x group x dose. A group's zero-seat total is zero.
    At dose zero, the report also uses a structural zero reference for MTEF.
    """
    width = rates.shape[-1] - 1
    current = np.take_along_axis(rates, seats[..., None], axis=-1)[..., 0]
    current = np.where(seats == 0, 0., current)
    following = np.take_along_axis(rates, np.minimum(seats + 1, width)[..., None], axis=-1)[..., 0]
    supported = (seats < width) & np.isfinite(current) & np.isfinite(following)
    change = following - current
    if method == "mtef":
        return np.where(supported, change, 0.)
    if method == "ehg":
        first = np.nan_to_num(rates[..., 1], nan=0.)
        return np.where(supported, following + seats * change, first)
    raise ValueError(f"Unknown reranker: {method}")
