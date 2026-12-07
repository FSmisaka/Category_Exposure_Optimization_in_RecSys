"""Caser's vertical and horizontal sequence convolutions."""

import torch
from torch import nn

from .common import ITEM, SequenceScorer


class Caser(SequenceScorer):
    def __init__(self, sizes, embedding_dim, dropout, max_history,
                 horizontal_filters, vertical_filters):
        super().__init__(sizes, embedding_dim)
        self.vertical = nn.Conv2d(1, vertical_filters, (max_history, 1))
        self.horizontal = nn.ModuleList(
            nn.Conv2d(1, horizontal_filters, (length, embedding_dim))
            for length in range(1, max_history + 1)
        )
        self.output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(vertical_filters * embedding_dim + horizontal_filters * max_history,
                      embedding_dim),
            nn.ReLU(),
        )

    def forward(self, fields, history):
        lengths = (history != 0).sum(dim=1, keepdim=True)
        steps = history.shape[1]
        indices = torch.arange(steps, device=history.device) - steps + lengths
        left_padded = history.gather(1, indices.clamp_min(0)).masked_fill(indices < 0, 0)
        embedded = self.items(left_padded).unsqueeze(1)
        vertical = self.vertical(embedded).flatten(1)
        horizontal = [conv(embedded).relu().amax(dim=(2, 3)) for conv in self.horizontal]
        state = self.output(torch.cat((vertical, *horizontal), dim=-1)) * (lengths > 0)
        return self.score(state, fields[..., ITEM])
