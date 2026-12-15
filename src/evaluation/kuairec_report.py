"""Build, train, evaluate and summarize the KuaiRec report from raw data."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import MODELS
from src.config.UpliftRec import FIT, LOG_POOL_SIZE, LOG_SEEDS, TOP_K
from src.config.common import EXPOSURES, RANK_K, TRAINING
from src.data.build import build_dataset, dataset_lock
from src.data.exposure import PRESETS
from src.data.split import split_exposure
from src.models import MODEL_CLASSES
from src.models.UpliftRec import UpliftRec, history_groups
from src.train.data import LoggedSplits, TrainHistory, fit_vocab, prepare, vocab_sizes
from src.train.runtime import atomic_target, write_result
from src.train.trainer import train_exposure

from .metrics import metrics, predict
from .report_summary import exposure_rates, summarize
from .user_pool import evaluate, user_pools


def build(args, root, seed):
    options = argparse.Namespace(raw_dir=args.raw_dir, output_dir=root / "data", seed=seed,
                                 history_fraction=.25, watch_threshold=1, kappa=50, top_n=TOP_K,
                                 pool_size=LOG_POOL_SIZE, split_ratios=(.70, .15, .15))
    build_dataset("kuairec", options, PRESETS)
    dataset = options.output_dir / "kuairec"
    with dataset_lock(dataset):
        for exposure in EXPOSURES:
            split_exposure(dataset / exposure)


def training(root, models):
    paths = argparse.Namespace(processed_dir=root / "data", checkpoint_dir=root / "checkpoint",
                               results_dir=root / "training")
    for exposure in EXPOSURES:
        train_exposure("kuairec", exposure, models, paths, TRAINING, torch.device("cpu"))


def evaluate_seed(args, root, seed):
    folders = root / "data/kuairec"
    first = LoggedSplits(folders / EXPOSURES[0])
    meta = first.metadata
    if (meta["seed"], meta["top_n"], meta["pool_size"], meta["watch_threshold"],
        meta["history_fraction"], meta["split_ratios"], meta["kappa"]) != (
            seed, TOP_K, LOG_POOL_SIZE, 1, .25, [.70, .15, .15], 50):
        raise ValueError("Build the logs with the report settings before evaluation")
    pools = user_pools(args.raw_dir, meta)
    mapping = history_groups(first.folder)
    users = np.union1d(pools["validation"].user, pools["test"].user)
    log_stats, shares, overlap = [], [], []
    videos, identities = {}, None
    for exposure in EXPOSURES:
        folder = folders / exposure
        log = LoggedSplits(folder)
        if log.build_id != first.build_id or log.metadata["exposure"] != exposure:
            raise ValueError("The three logging environments must come from the same build")
        train = log.read("train")
        keys = train.iloc[::TOP_K][["slate_id", "user_id", "slate_timestamp_ms"]].to_numpy()
        if identities is not None and not np.array_equal(keys, identities):
            raise ValueError("Cannot compare misaligned training slates")
        identities = keys
        videos[exposure] = train.video_id.to_numpy().reshape(-1, TOP_K)
        fractions = train.category_id.value_counts(normalize=True)
        for category in mapping:
            shares.append(dict(exposure=exposure, category=category, share=fractions.get(category, 0.)))
        log_stats.append({
            "exposure": exposure,
            **log.metadata["splits"]["train"],
            "reward_pct": 100 * train.reward.mean(),
            "top_share": fractions.max(),
            **exposure_rates(folder, train),
        })
        response = UpliftRec.fit(folder, category_groups=mapping, **FIT)
        rates = np.stack([response.estimate_response(uid)[0] for uid in users])
        curves = {name: (rates[np.searchsorted(users, p.user)], response.candidate_groups(p.ids))
                  for name, p in pools.items()}
        vocab = fit_vocab(train)
        history = TrainHistory(train, vocab["video_id"])
        catalog = pd.read_csv(folder / "items.csv", dtype={"category_id": str}).set_index("video_id").category_id
        logged_test = log.read("test")
        logged_tensors = {}
        for model in args.models:
            config = MODELS[model]
            path = root / "checkpoint/kuairec" / exposure / model / "best.pt"
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if (ck["build_id"], ck["vocab"], ck["training_config"], ck["model_config"],
                ck["dataset"], ck["model"], ck["exposure"]) != (
                    log.build_id, vocab, TRAINING, config.architecture, "kuairec", model, exposure):
                raise ValueError(f"Checkpoint does not match the report run: {path}")
            net = MODEL_CLASSES[model](vocab_sizes(vocab), **config.architecture).eval()
            net.load_state_dict(ck["state_dict"])
            rows, paired, validation = evaluate(model, net, pools, vocab, catalog, history, curves)
            length = config.history_length
            if length not in logged_tensors:
                logged_tensors[length] = prepare(logged_test, vocab, TOP_K, length, history if length else None)
            data = logged_tensors[length]
            scores = predict(net, data, TRAINING["batch_size"], torch.device("cpu"))
            logged = metrics(scores, data.rewards.numpy(), RANK_K)
            dest = root / "evaluation" / exposure / model
            with atomic_target(dest / "paired.npz") as tmp:
                np.savez_compressed(tmp, **paired)
            write_result(dest / "metrics.json", dict(build_id=log.build_id, rows=rows,
                         validation=validation, logged=logged, checkpoint_run=ck["run_id"]))
            print(f"Evaluated {seed}/{exposure}/{model}", flush=True)
    for a, b in combinations(EXPOSURES, 2):
        shared = (videos[a][:, :, None] == videos[b][:, None, :]).any(axis=2).sum(axis=1)
        overlap.append(dict(a=a, b=b, mean_shared=shared.mean()))
    pool_info = {}
    for split, p in pools.items():
        sizes = (p.ids >= 0).sum(axis=1)
        pool_info[split] = dict(hash=p.fingerprint(), users=len(sizes), minimum=int(sizes.min()),
                                median=float(np.median(sizes)), maximum=int(sizes.max()))
    write_result(root / "environment.json", dict(seed=seed, build_id=first.build_id, pools=pool_info,
                 response_groups=mapping, rows=log_stats, shares=shares, overlaps=overlap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "build", "train", "evaluate", "summarize"), default="all")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/kuairec_report"))
    parser.add_argument("--seeds", nargs="+", type=int, default=LOG_SEEDS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        parser.error("Use distinct nonnegative logging seeds and distinct model names")
    torch.set_num_threads(TRAINING["cpu_threads"])
    for seed in args.seeds:
        root = args.output_dir / str(seed)
        if args.stage in ("all", "build"):
            build(args, root, seed)
        if args.stage in ("all", "train"):
            training(root, args.models)
        if args.stage in ("all", "evaluate"):
            evaluate_seed(args, root, seed)
    if args.stage in ("all", "summarize"):
        summarize(args.output_dir, args.seeds, args.models)


if __name__ == "__main__":
    main()
