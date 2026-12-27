"""Shared experiment defaults and model configuration structure."""

from dataclasses import dataclass

TRAINING = {
    "epochs": 5,
    "patience": 2,
    "batch_size": 512,  # slates per batch
    "learning_rate": 0.002,
    "weight_decay": 1e-5,
    "seed": 42,
    "cpu_threads": 2,
}
EMBEDDING_INIT_STD = 0.05


@dataclass(frozen=True)
class ModelConfig:
    architecture: dict
    history_length: int = 0
