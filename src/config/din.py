from .common import ModelConfig


CONFIG = ModelConfig({
    "embedding_dim": 16,
    "dropout": 0.1,
    "hidden_units": (64, 32),
    "attention_units": (32, 16),
}, history_length=10)
