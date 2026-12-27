"""Replay Top-10 policies on one labeled KuaiRec pool per user and time window."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from src.config.UpliftRec import TOP_K
from src.config import MODELS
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
