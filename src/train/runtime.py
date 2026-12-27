"""Choose the training device and publish complete training artifacts atomically."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def device_for(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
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
