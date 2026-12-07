"""Binary feedback and within-slate ranking metrics."""

import numpy as np
import torch
from scipy.stats import rankdata


@torch.inference_mode()
def predict(model, slates, batch_size, device):
    model.eval()
    scores = []
    for offset in range(0, len(slates), batch_size):
        fields, history, _, _ = slates.batch(slice(offset, offset + batch_size), device)
        scores.append(model(fields, history).cpu())
    return torch.cat(scores).numpy()


def log_loss(scores, rewards):
    if not np.isfinite(scores).all():
        raise ValueError("Model produced non-finite scores")
    scores = scores.astype(np.float64, copy=False)
    return float(np.logaddexp(0, np.where(rewards == 1, -scores, scores)).mean())


def metrics(scores, rewards, rank_k):
    loss = log_loss(scores, rewards)
    positives = int(rewards.sum())
    negatives = rewards.size - positives
    auc = None
    if positives and negatives:
        ranks = rankdata(scores.ravel())
        auc = (ranks[rewards.ravel() == 1].sum() - positives * (positives + 1) / 2)
        auc = float(auc / (positives * negatives))

    k = min(rank_k, rewards.shape[1])
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    ranked_scores = np.take_along_axis(scores, order, axis=1)
    # Average across all possible orders within score ties.
    tied = ranked_scores[:, :, None] == scores[:, None, :]
    expected_hits = (tied * rewards[:, None, :]).sum(axis=-1) / tied.sum(axis=-1)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    per_slate = rewards.sum(axis=1).astype(np.int64)
    eligible = per_slate > 0
    ideal_dcg = discounts.cumsum()[np.minimum(per_slate[eligible], k) - 1]
    return {
        "log_loss": loss,
        "auc": auc,
        "rank_k": k,
        "ndcg_at_k": float((expected_hits[eligible] @ discounts / ideal_dcg).mean())
        if eligible.any() else None,
        "recall_at_k": float((expected_hits[eligible].sum(axis=1) / per_slate[eligible]).mean())
        if eligible.any() else None,
        "n_rows": int(rewards.size),
        "n_slates": len(rewards),
        "positive_slates": int(eligible.sum()),
    }
