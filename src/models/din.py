"""Target-aware local activation and pooling over past positive items."""

import torch
from torch import nn

from .common import ITEM, Fields, LinearFields, masked_attention, mlp


class DIN(nn.Module):
    def __init__(self, sizes, embedding_dim, hidden_units, dropout, attention_units):
        super().__init__()
        self.fields = Fields(sizes, embedding_dim)
        self.linear = LinearFields(sizes)
        self.attention = nn.Sequential(
            mlp(4 * embedding_dim, attention_units, dropout),
            nn.Linear(attention_units[-1], 1),
        )
        self.output = nn.Sequential(
            mlp((len(sizes) + 1) * embedding_dim, hidden_units, dropout),
            nn.Linear(hidden_units[-1], 1),
        )
        self.scale = embedding_dim ** -0.5

    def forward(self, fields, history):
        embedded = self.fields(fields)
        keys = self.fields.embeddings[ITEM](history)
        queries, keys_per_item = torch.broadcast_tensors(
            embedded[..., ITEM, None, :], keys[:, None, :, :]
        )
        pairs = torch.cat((queries, keys_per_item, queries - keys_per_item,
                           queries * keys_per_item), dim=-1)
        scores = self.attention(pairs).squeeze(-1) * self.scale
        weights = masked_attention(scores, history[:, None, :] != 0)
        interest = weights @ keys
        inputs = torch.cat((embedded.flatten(-2), interest), dim=-1)
        return self.linear(fields) + self.output(inputs).squeeze(-1)
