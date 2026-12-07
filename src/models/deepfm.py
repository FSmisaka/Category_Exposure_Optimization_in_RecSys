"""DeepFM with embeddings shared by the FM and deep branches."""

from torch import nn

from .common import Fields, LinearFields, mlp


class DeepFM(nn.Module):
    def __init__(self, sizes, embedding_dim, hidden_units, dropout):
        super().__init__()
        self.fields = Fields(sizes, embedding_dim)
        self.linear = LinearFields(sizes)
        self.deep = mlp(len(sizes) * embedding_dim, hidden_units, dropout)
        self.output = nn.Linear(hidden_units[-1], 1)

    def forward(self, fields, history=None):
        embedded = self.fields(fields)
        fm = 0.5 * (embedded.sum(dim=-2).square() - embedded.square().sum(dim=-2)).sum(dim=-1)
        deep = self.output(self.deep(embedded.flatten(-2))).squeeze(-1)
        return self.linear(fields) + fm + deep
