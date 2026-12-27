"""Batched validation logits and binary log loss for backend selection."""

import numpy as np
import torch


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
