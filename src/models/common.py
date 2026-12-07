"""Layers shared by the baseline models."""

import torch
from torch import nn

from src.config.common import EMBEDDING_INIT_STD


USER, ITEM, CATEGORY = range(3)


def mlp(input_dim, hidden_units, dropout):
    layers = []
    for width in hidden_units:
        layers.extend((nn.Linear(input_dim, width), nn.ReLU(), nn.Dropout(dropout)))
        input_dim = width
    return nn.Sequential(*layers)


def item_embedding(size, width):
    table = nn.Embedding(size, width, padding_idx=0)
    nn.init.normal_(table.weight, std=EMBEDDING_INIT_STD)
    with torch.no_grad():
        table.weight[0].zero_()
    return table


def masked_attention(scores, valid):
    masked = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
    return masked.softmax(dim=-1) * valid


class Fields(nn.Module):
    def __init__(self, sizes, width):
        super().__init__()
        self.embeddings = nn.ModuleList(item_embedding(size, width) for size in sizes)

    def forward(self, fields):
        return torch.stack(
            [table(fields[..., index]) for index, table in enumerate(self.embeddings)], dim=-2
        )


class LinearFields(Fields):
    def __init__(self, sizes):
        super().__init__(sizes, 1)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, fields):
        return super().forward(fields).sum(dim=(-2, -1)) + self.bias


class SequenceScorer(nn.Module):
    """Score logged candidates by dot product with the shared item embedding."""

    def __init__(self, sizes, embedding_dim):
        super().__init__()
        self.items = item_embedding(sizes[ITEM], embedding_dim)
        self.item_bias = nn.Embedding(sizes[ITEM], 1, padding_idx=0)
        nn.init.zeros_(self.item_bias.weight)

    def score(self, state, candidates):
        return (state[:, None, :] * self.items(candidates)).sum(dim=-1) + (
            self.item_bias(candidates).squeeze(-1)
        )
