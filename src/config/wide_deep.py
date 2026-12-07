from .common import ModelConfig


CONFIG = ModelConfig({
    "embedding_dim": 16,
    "hidden_units": (64, 32),
    "dropout": 0.1,
    "cross_buckets": 16384,
})
