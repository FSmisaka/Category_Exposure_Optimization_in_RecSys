"""Wide & Deep with a sparse user-category cross and a deep tower."""

import torch
from torch import nn

from .common import CATEGORY, USER, Fields, LinearFields, mlp


class WideDeep(nn.Module):
    def __init__(self, sizes, embedding_dim, hidden_units, dropout, cross_buckets):
        super().__init__()
        self.fields = Fields(sizes, embedding_dim)
        self.linear = LinearFields(sizes)
        self.deep = mlp(len(sizes) * embedding_dim, hidden_units, dropout)
        self.output = nn.Linear(hidden_units[-1], 1)
        self.cross = nn.Embedding(cross_buckets + 1, 1, padding_idx=0)
        nn.init.zeros_(self.cross.weight)
        self.cross_buckets = cross_buckets
        self.category_size = sizes[CATEGORY]

    def forward(self, fields, history=None):
        user, category = fields[..., USER], fields[..., CATEGORY]
        bucket = (user * self.category_size + category) % self.cross_buckets + 1
        bucket = torch.where((user != 0) & (category != 0), bucket, 0)
        deep = self.output(self.deep(self.fields(fields).flatten(-2))).squeeze(-1)
        return self.linear(fields) + self.cross(bucket).squeeze(-1) + deep
