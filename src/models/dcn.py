"""DCN v1 with parallel cross and deep branches."""

import torch
from torch import nn

from .common import Fields, LinearFields, mlp


class DCN(nn.Module):
    def __init__(self, sizes, embedding_dim, hidden_units, dropout, cross_layers):
        super().__init__()
        width = len(sizes) * embedding_dim
        self.fields = Fields(sizes, embedding_dim)
        self.deep = mlp(width, hidden_units, dropout)
        self.cross = nn.ModuleList(nn.Linear(width, 1, bias=False) for _ in range(cross_layers))
        self.cross_bias = nn.Parameter(torch.zeros(cross_layers, width))
        self.linear = LinearFields(sizes)
        self.output = nn.Linear(width + hidden_units[-1], 1)

    def forward(self, fields, history=None):
        base = self.fields(fields).flatten(-2)
        crossed = base
        for layer, bias in zip(self.cross, self.cross_bias):
            crossed = crossed + base * layer(crossed) + bias
        combined = torch.cat((crossed, self.deep(base)), dim=-1)
        return self.linear(fields) + self.output(combined).squeeze(-1)
