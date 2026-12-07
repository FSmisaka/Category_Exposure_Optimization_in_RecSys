"""Train feature-crossing and sequential models on logged exposure slates."""

import argparse
from uuid import uuid4

import torch
from torch.nn import functional as F

from src.config import MODELS
from src.config.common import DATASETS, EXPOSURES, TRAINING, selected
from src.evaluation.metrics import log_loss, predict
from src.models import MODEL_CLASSES

from .data import LoggedSplits, TrainHistory, fit_vocab, prepare, vocab_sizes
from .runtime import add_run_options, atomic_target, device_for, write_result


def train_one(name, train, validation, vocab, params, device):
    torch.manual_seed(params["seed"])
    shuffle = torch.Generator().manual_seed(params["seed"])
    model = MODEL_CLASSES[name](vocab_sizes(vocab), **MODELS[name].architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                  weight_decay=params["weight_decay"])
    batch_size = params["batch_size"]
    validation_rewards = validation.rewards.numpy()
    best, best_state, best_epoch = float("inf"), None, 0
    history = []
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        training_loss = 0.0
        for indices in torch.randperm(len(train), generator=shuffle).split(batch_size):
            fields, past, negatives, rewards = train.batch(indices, device)
            optimizer.zero_grad(set_to_none=True)
            if name == "dien":
                loss = model.training_loss(fields, past, negatives, rewards)
            else:
                loss = F.binary_cross_entropy_with_logits(model(fields, past), rewards)
            loss.backward()
            optimizer.step()
            training_loss += loss.detach() * len(indices)
        valid_loss = log_loss(predict(model, validation, batch_size, device), validation_rewards)
        mean_loss = float(training_loss.cpu()) / len(train)
        history.append({"epoch": epoch, "train_loss": mean_loss, "validation_log_loss": valid_loss})
        print(f"  epoch {epoch}  train={mean_loss:.5f}  validation={valid_loss:.5f}", flush=True)
        if valid_loss < best:
            best, best_epoch = valid_loss, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        if epoch - best_epoch >= params["patience"]:
            break
    return best_state, {
        "best_epoch": best_epoch,
        "validation_log_loss": best,
        "epochs": history,
    }


def train_exposure(dataset, exposure, models, args, params, device):
    logged = LoggedSplits(args.processed_dir / dataset / exposure)
    train, validation = (logged.read(split) for split in ("train", "validation"))
    vocab = fit_vocab(train)
    prepared = {}
    for name in models:
        print(f"{dataset}/{exposure}/{name}", flush=True)
        config = MODELS[name]
        length = config.history_length
        if length not in prepared:
            histories = TrainHistory(train, vocab["video_id"]) if length else None
            prepared[length] = tuple(
                prepare(frame, vocab, logged.width, length, histories)
                for frame in (train, validation)
            )
        train_slates, validation_slates = prepared[length]
        weights, result = train_one(name, train_slates, validation_slates, vocab, params, device)
        identity = {
            "model": name, "dataset": dataset, "exposure": exposure,
            "build_id": logged.build_id, "run_id": uuid4().hex, "best_epoch": result["best_epoch"],
        }
        checkpoint = args.checkpoint_dir.joinpath(dataset, exposure, name, "best.pt")
        report = args.results_dir.joinpath(dataset, exposure, name, "train.json")
        with atomic_target(checkpoint) as temporary:
            torch.save({
                **identity, "state_dict": weights, "history_length": length, "vocab": vocab,
                "model_config": config.architecture, "training_config": params,
            }, temporary)
        write_result(report, {
            **identity, **result, "model_config": config.architecture, "training_config": params,
            "history_length": length,
        })
        print(f"  best epoch {result['best_epoch']}  {checkpoint}  {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser)
    parser.add_argument("--epochs", type=int, default=TRAINING["epochs"])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    params = {**TRAINING, "epochs": args.epochs}
    torch.set_num_threads(params["cpu_threads"])
    try:
        device = device_for(args.device)
        for dataset in selected(args.dataset, DATASETS):
            for exposure in selected(args.exposure, EXPOSURES):
                train_exposure(dataset, exposure, selected(args.model, MODELS), args, params, device)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
