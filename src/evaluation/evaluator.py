"""Evaluate trained baseline checkpoints on the held-out logged exposures."""

import argparse
import json

import torch

from src.config import MODELS
from src.config.common import DATASETS, EXPOSURES, RANK_K, TRAINING, selected
from src.models import MODEL_CLASSES
from src.train.data import LoggedSplits, TrainHistory, fit_vocab, prepare, vocab_sizes
from src.train.runtime import add_run_options, device_for, write_result

from .metrics import metrics, predict


def evaluate_exposure(dataset, exposure, models, args, device):
    logged = LoggedSplits(args.processed_dir / dataset / exposure)
    train, test = (logged.read(split) for split in ("train", "test"))
    vocab = fit_vocab(train)
    prepared = {}
    for name in models:
        path = args.checkpoint_dir.joinpath(dataset, exposure, name, "best.pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["dataset"], checkpoint["exposure"], checkpoint["model"]) != (
            dataset, exposure, name
        ):
            raise ValueError(f"{path}: checkpoint belongs to a different run")
        if checkpoint["build_id"] != logged.build_id or checkpoint["vocab"] != vocab:
            raise ValueError(f"{path}: train the model again on the current split")
        length = checkpoint["history_length"]
        if length not in prepared:
            histories = TrainHistory(train, vocab["video_id"]) if length else None
            prepared[length] = prepare(test, vocab, logged.width, length, histories)
        data = prepared[length]
        model = MODEL_CLASSES[name](vocab_sizes(vocab), **checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        scores = predict(model, data, checkpoint["training_config"]["batch_size"], device)
        result = metrics(scores, data.rewards.numpy(), RANK_K)
        report = args.results_dir.joinpath(dataset, exposure, name, "test.json")
        write_result(report, {
            "dataset": dataset, "exposure": exposure, "model": name,
            "build_id": checkpoint["build_id"], "run_id": checkpoint["run_id"],
            "best_epoch": checkpoint["best_epoch"], **result,
        })
        print(f"{dataset}/{exposure}/{name}  {json.dumps(result, allow_nan=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    args = parser.parse_args()
    torch.set_num_threads(TRAINING["cpu_threads"])
    try:
        device = device_for(args.device)
        for dataset in selected(args.dataset, DATASETS):
            for exposure in selected(args.exposure, EXPOSURES):
                evaluate_exposure(dataset, exposure, selected(args.model, MODELS), args, device)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
