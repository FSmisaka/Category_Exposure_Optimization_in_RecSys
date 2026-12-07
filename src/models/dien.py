"""DIEN interest extraction, next-behavior supervision, and AUGRU evolution."""

import torch
from torch import nn
from torch.nn import functional as F

from .common import ITEM, Fields, LinearFields, masked_attention, mlp


class AUGRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input_gates = nn.Linear(width, 3 * width)
        self.state_gates = nn.Linear(width, 3 * width, bias=False)

    def forward(self, interests, attention):
        projected = self.input_gates(interests)
        batch, candidates, _ = attention.shape
        state = interests.new_zeros(batch, candidates, interests.shape[-1])
        for current, weight in zip(projected.unbind(dim=1), attention.unbind(dim=-1)):
            reset_x, update_x, candidate_x = current[:, None, :].chunk(3, dim=-1)
            reset_h, update_h, candidate_h = self.state_gates(state).chunk(3, dim=-1)
            reset = (reset_x + reset_h).sigmoid()
            update = (update_x + update_h).sigmoid() * weight.unsqueeze(-1)
            candidate = (candidate_x + reset * candidate_h).tanh()
            state = state + update * (candidate - state)
        return state


class DIEN(nn.Module):
    def __init__(self, sizes, embedding_dim, hidden_units, dropout, gru_dim,
                 auxiliary_units, auxiliary_weight):
        super().__init__()
        self.fields = Fields(sizes, embedding_dim)
        self.linear = LinearFields(sizes)
        self.extractor = nn.GRU(embedding_dim, gru_dim, batch_first=True)
        self.query = nn.Linear(embedding_dim, gru_dim, bias=False)
        self.evolution = AUGRU(gru_dim)
        self.auxiliary = nn.Sequential(
            mlp(gru_dim + embedding_dim, auxiliary_units, dropout),
            nn.Linear(auxiliary_units[-1], 1),
        )
        self.output = nn.Sequential(
            mlp(len(sizes) * embedding_dim + gru_dim, hidden_units, dropout),
            nn.Linear(hidden_units[-1], 1),
        )
        self.auxiliary_weight = auxiliary_weight

    def logits_and_interests(self, fields, history):
        embedded = self.fields(fields)
        behavior = self.fields.embeddings[ITEM](history)
        interests, _ = self.extractor(behavior)
        scores = self.query(embedded[..., ITEM, :]) @ interests.transpose(1, 2)
        attention = masked_attention(scores, history[:, None, :] != 0)
        evolved = self.evolution(interests, attention)
        inputs = torch.cat((embedded.flatten(-2), evolved), dim=-1)
        logits = self.output(inputs).squeeze(-1) + self.linear(fields)
        return logits, interests, behavior

    def forward(self, fields, history):
        logits, _, _ = self.logits_and_interests(fields, history)
        return logits

    def training_loss(self, fields, history, negatives, labels):
        logits, interests, behavior = self.logits_and_interests(fields, history)
        previous = interests[:, :-1, :]
        negative = self.fields.embeddings[ITEM](negatives[:, 1:])
        positive_score = self.auxiliary(torch.cat((previous, behavior[:, 1:, :]), dim=-1))
        negative_score = self.auxiliary(torch.cat((previous, negative), dim=-1))
        valid = (history[:, 1:] != 0) & (negatives[:, 1:] != 0)
        terms = (F.softplus(-positive_score) + F.softplus(negative_score)).squeeze(-1)
        auxiliary_loss = (terms * valid).sum() / valid.sum().clamp_min(1)
        return F.binary_cross_entropy_with_logits(logits, labels) + (
            self.auxiliary_weight * auxiliary_loss
        )
