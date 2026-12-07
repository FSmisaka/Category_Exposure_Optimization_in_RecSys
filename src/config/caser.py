from .common import ModelConfig


HISTORY_LENGTH = 10

CONFIG = ModelConfig({
    "embedding_dim": 16,
    "dropout": 0.1,
    "max_history": HISTORY_LENGTH,
    "horizontal_filters": 8,
    "vertical_filters": 4,
}, history_length=HISTORY_LENGTH)
