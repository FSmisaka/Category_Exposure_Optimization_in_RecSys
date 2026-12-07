"""Run options and publication of complete training artifacts."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.config import MODELS
from src.config.common import (DATASETS, DEFAULT_CHECKPOINT, DEFAULT_PROCESSED, DEFAULT_RESULTS,
                               EXPOSURES)


def add_run_options(parser):
    parser.add_argument("--dataset", required=True, choices=(*DATASETS, "all"))
    parser.add_argument("--exposure", default="all", choices=(*EXPOSURES, "all"))
    parser.add_argument("--model", required=True, choices=(*MODELS, "all"))
    parser.add_argument("--processed-dir", type=Path, default=Path(DEFAULT_PROCESSED))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--results-dir", type=Path, default=Path(DEFAULT_RESULTS))
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda", "mps"))


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    return torch.device(name)


@contextmanager
def atomic_target(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as temp:
        temporary = Path(temp) / path.name
        yield temporary
        temporary.replace(path)


def write_result(path, report):
    with atomic_target(path) as temporary:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
