from .common import ModelConfig


CONFIG = ModelConfig({
    "embedding_dim": 16,
    "dropout": 0.1,
    "hidden_units": (64, 32),
    "gru_dim": 16,
    "auxiliary_units": (32, 16),
    "auxiliary_weight": 0.1,
}, history_length=10)
