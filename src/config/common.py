"""Shared experiment defaults and model configuration structure."""

from dataclasses import dataclass

from src.data.datasets import DATASETS
from src.data.exposure import PRESETS


EXPOSURES = tuple(PRESETS)

TRAINING = {
    "epochs": 5,
    "patience": 2,
    "batch_size": 512,  # slates per batch
    "learning_rate": 0.002,
    "weight_decay": 1e-5,
    "seed": 42,
    "cpu_threads": 2,
}
RANK_K = 3
EMBEDDING_INIT_STD = 0.05

DEFAULT_PROCESSED = "data/processed"
DEFAULT_CHECKPOINT = "checkpoint"
DEFAULT_RESULTS = "results"


@dataclass(frozen=True)
class ModelConfig:
    architecture: dict
    history_length: int = 0


def selected(value, options):
    return tuple(options) if value == "all" else (value,)
