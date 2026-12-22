"""Replay Top-10 policies on one labeled KuaiRec pool per user and time window."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from src.config.UpliftRec import TOP_K, USER_POOL_LIMIT, WEIGHT_GRIDS
from src.config import MODELS
from src.data.datasets import PAIR, TIME, kuai_rec
from src.models.UpliftRec import reranked_positions
from src.train.data import SLATE_TIME, feature_ids


@dataclass
class Pool:
    user: np.ndarray
    time: np.ndarray
    ids: np.ndarray
    reward: np.ndarray

    def fingerprint(self):
        digest = sha256()
        for array in (self.user, self.time, self.ids, self.reward):
            digest.update(array.tobytes())
        return digest.hexdigest()


def user_pools(raw_dir, metadata):
    events, *_ = kuai_rec(raw_dir, None, metadata["watch_threshold"],
                          history_end=metadata["history_end_ms_exclusive"])
    events = events.sort_values(TIME, kind="stable").drop_duplicates(PAIR)
    boundaries = metadata["split_boundaries_ms"]
    windows = np.searchsorted(boundaries, events[TIME], side="right")
    result = {}
    for number, split in enumerate(("validation", "test"), 1):
        groups = events.loc[windows == number].groupby("user_id", sort=True)
        sizes = groups.size()
        sizes = sizes[sizes > TOP_K]
        if sizes.empty or sizes.max() > USER_POOL_LIMIT:
            raise ValueError(f"{split}: unexpected size for the one-pool-per-user protocol")
        shape = (len(sizes), int(sizes.max()))
        times = np.empty(len(sizes), np.int64)
        ids = np.full(shape, -1, np.int64)
        rewards = np.full(shape, -1, np.int8)
        for row, uid in enumerate(sizes.index):
            group = groups.get_group(uid)
            ordered = group.sort_values("video_id")
            length = len(ordered)
            ids[row, :length] = ordered.video_id
            rewards[row, :length] = ordered.reward
            times[row] = group[TIME].iloc[-1]
        result[split] = Pool(sizes.index.to_numpy(np.int64), times, ids, rewards)
    return result


@torch.inference_mode()
def base_scores(model, net, pool, vocab, catalog, history):
    length = MODELS[model].history_length
    past = None
    if length:
        past = history.before(pd.DataFrame({"user_id": pool.user, SLATE_TIME: pool.time}), length)[0]
    scores = np.full(pool.ids.shape, -np.inf)
    for start in range(0, len(pool.user), 128):
        batch = slice(start, start + 128)
        items = pool.ids[batch]
        users = np.broadcast_to(pool.user[batch, None], items.shape)
        categories = catalog.reindex(items.ravel()).to_numpy()
        fields = np.stack((feature_ids(users.ravel(), vocab["user_id"]),
                           feature_ids(items.ravel(), vocab["video_id"]),
                           feature_ids(categories, vocab["category_id"])), axis=-1)
        fields = torch.from_numpy(fields.reshape(*items.shape, 3))
        logits = net(fields, past[batch] if length else None).numpy()
        scores[batch] = np.where(items >= 0, expit(logits.astype(float)), -np.inf)
    if not np.isfinite(scores[pool.ids >= 0]).all():
        raise ValueError("Non-finite candidate score")
    return scores


def rank_metrics(top, labels):
    positives = np.maximum(labels, 0).sum(axis=1)
    discount = 1 / np.log2(np.arange(2, TOP_K + 2))
    ideal = np.r_[0., discount.cumsum()][positives.clip(max=TOP_K)]
    return top.sum(1) / positives.clip(min=1), (top * discount).sum(1) / ideal.clip(min=1.)


def evaluate(model, net, pools, vocab, catalog, history, curves):
    scores = {name: base_scores(model, net, pool, vocab, catalog, history)
              for name, pool in pools.items()}
    return evaluate_scores(pools, curves, scores)


def evaluate_scores(pools, curves, scores_by_split):
    """Reuse one set of backend scores across rerankers."""
    rows, paired, chosen = [], {}, {}
    for split in ("validation", "test"):
        pool = pools[split]
        rates, groups = curves[split]
        scores = scores_by_split[split]
        # Candidates start in video-ID order. Stable ties after adjustment inherit baseline order.
        order = np.argsort(-scores, axis=1, kind="stable")
        scores, groups, labels = (np.take_along_axis(a, order, axis=1)
                                  for a in (scores, groups, pool.reward))
        if split == "test":
            base = np.stack(rank_metrics(labels[:, :TOP_K], labels))
            paired = {"user": pool.user, "baseline": base}
            rows.append(dict(method="baseline", alpha=0., recall10=base[0].mean(), ndcg10=base[1].mean()))
        for method, grid in WEIGHT_GRIDS.items():
            weights = grid if split == "validation" else (chosen[method]["alpha"],)
            trials = []
            for alpha, ix in reranked_positions(scores, groups, rates, method, weights):
                top = np.take_along_axis(labels, ix, axis=1)
                if (top < 0).any():
                    raise ValueError("Padding selected in a top-ten list")
                values = np.stack(rank_metrics(top, labels))
                recall, ndcg = values.mean(axis=1)
                record = dict(alpha=alpha, recall10=recall, ndcg10=ndcg)
                if split == "validation":
                    trials.append(record)
                else:
                    paired[method] = values
                    rows.append(dict(method=method, **record))
            if split == "validation":
                best = max(trials, key=lambda row: (row["ndcg10"], -row["alpha"]))
                chosen[method] = dict(alpha=best["alpha"], grid=trials)
    return rows, paired, chosen
