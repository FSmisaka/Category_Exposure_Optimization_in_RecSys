from .common import ModelConfig


HISTORY_LENGTH = 10

CONFIG = ModelConfig({
    "embedding_dim": 16,
    "dropout": 0.1,
    "max_history": HISTORY_LENGTH,
    "attention_layers": 2,
    "heads": 2,
    "ffn_dim": 32,
}, history_length=HISTORY_LENGTH)
