"""AutoInt with residual multi-head attention over categorical fields."""

from torch import nn

from .common import Fields, LinearFields


class AutoInt(nn.Module):
    def __init__(self, sizes, embedding_dim, dropout, attention_layers, heads):
        super().__init__()
        self.fields = Fields(sizes, embedding_dim)
        self.blocks = nn.ModuleList(
            nn.MultiheadAttention(embedding_dim, heads, dropout=dropout, batch_first=True)
            for _ in range(attention_layers)
        )
        self.residual = nn.ModuleList(
            nn.Linear(embedding_dim, embedding_dim, bias=False) for _ in self.blocks
        )
        self.linear = LinearFields(sizes)
        self.output = nn.Linear(len(sizes) * embedding_dim, 1)

    def forward(self, fields, history=None):
        interactions = self.fields(fields).flatten(0, -3)
        for attention, residual in zip(self.blocks, self.residual):
            update, _ = attention(interactions, interactions, interactions, need_weights=False)
            interactions = (update + residual(interactions)).relu()
        logits = self.output(interactions.flatten(1)).reshape(fields.shape[:-1])
        return self.linear(fields) + logits
