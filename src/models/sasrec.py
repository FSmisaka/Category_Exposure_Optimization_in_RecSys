"""Causal self-attention with a shared input and output item embedding."""

import torch
from torch import nn
from torch.nn import functional as F

from .common import ITEM, SequenceScorer


class SASRecBlock(nn.Module):
    def __init__(self, width, heads, ffn_dim, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.dropout_rate = dropout
        self.norm_attention = nn.LayerNorm(width)
        self.norm_ffn = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, ffn_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ffn_dim, width)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, states):
        batch, steps, width = states.shape
        qkv = self.qkv(self.norm_attention(states))
        queries, keys, values = qkv.reshape(
            batch, steps, 3, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4).unbind()
        output = F.scaled_dot_product_attention(
            queries, keys, values, is_causal=True,
            dropout_p=self.dropout_rate if self.training else 0.0,
        )
        output = output.transpose(1, 2).reshape(batch, steps, width)
        states = states + self.dropout(self.attention_output(output))
        return states + self.dropout(self.feedforward(self.norm_ffn(states)))


class SASRec(SequenceScorer):
    def __init__(self, sizes, embedding_dim, dropout, attention_layers, heads,
                 ffn_dim, max_history):
        super().__init__(sizes, embedding_dim)
        if embedding_dim % heads:
            raise ValueError("SASRec embedding_dim must be divisible by heads")
        self.positions = nn.Embedding(max_history, embedding_dim)
        self.blocks = nn.Sequential(*[
            SASRecBlock(embedding_dim, heads, ffn_dim, dropout) for _ in range(attention_layers)
        ])
        self.norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, fields, history):
        valid = history != 0
        positions = torch.arange(history.shape[1], device=history.device)
        states = self.dropout(self.items(history) + self.positions(positions))
        states = self.norm(self.blocks(states))
        # Histories are right-padded, so a real position never attends to padding.
        lengths = valid.sum(dim=1)
        rows = torch.arange(len(history), device=history.device)
        last = states[rows, (lengths - 1).clamp_min(0)] * (lengths[:, None] > 0)
        return self.score(last, fields[..., ITEM])
