"""Build aligned recommendation logs from observed feedback."""

import argparse
import csv
import fcntl
import gzip
import json
import math
import re
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy import sparse

from src.config.UpliftRec import LOG_POOL_SIZE, TOP_K

from .datasets import (DATASETS, FEEDBACK, PAIR, TIME, interaction_counts, kuai_rand,
                       kuai_rec, primary_category, time_boundary)
from .exposure import PRESETS, Weights, select_items


SPLITS = ("train", "validation", "test")
LOG_FILE = "recommendation_logs.csv.gz"
LOG_COLUMNS = (
    "slate_id", "slate_timestamp_ms", "user_id", "position", "video_id", TIME,
    "category_id", "category_quota", "category_share", "expected_category_share", *FEEDBACK,
)
METADATA = "metadata.json"
SPLIT_METADATA = "split_metadata.json"


@contextmanager
def dataset_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".processing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_features(output, counts, users, catalog, category_ids, item_category,
                  item_counts, category_counts, preference):
    sparse.save_npz(output / "interaction_counts.npz", counts)
    sparse.save_npz(output / "category_preferences.npz", sparse.csr_matrix(preference))
    users.to_frame(index=False).to_csv(output / "users.csv", index=False)
    pd.DataFrame({
        "video_id": catalog,
        "category_id": category_ids[item_category],
        "history_count": item_counts,
        "item_popularity": np.log1p(item_counts),
    }).to_csv(output / "items.csv", index=False)
    pd.DataFrame({
        "category_id": category_ids,
        "history_count": category_counts,
        "category_popularity": np.log1p(category_counts),
    }).to_csv(output / "categories.csv", index=False)


def candidate_batches(feedback, bounds, top_n, pool_size):
    time = feedback[TIME].to_numpy()
    windows = np.searchsorted(bounds, time, side="right")
    for (window, user), events in feedback.groupby([windows, "user_id"], sort=True):
        if len(events) <= top_n:
            continue
        # Balance consecutive batches so a large pool does not leave a tiny tail.
        groups = math.ceil(len(events) / pool_size)
        if len(events) < groups * (top_n + 1):
            groups = len(events) // (top_n + 1)
            events = events.iloc[:groups * pool_size]
        for indices in np.array_split(np.arange(len(events)), groups):
            yield int(window), int(user), events.iloc[indices]


def generate_logs(staged, settings, batches, catalog, item_category, category_ids,
                  items_q, categories_g, preference, users, args):
    metrics = {name: np.zeros((len(SPLITS), 4)) for name in settings}
    available_categories = np.zeros(len(SPLITS), dtype=int)
    with ExitStack() as stack:
        writers = {}
        for name in settings:
            handle = stack.enter_context(gzip.open(staged / name / LOG_FILE, "wt",
                                                   encoding="utf-8", newline="", compresslevel=3))
            writers[name] = csv.writer(handle)
            writers[name].writerow(LOG_COLUMNS)
        for slate_id, (window, user, batch) in enumerate(batches):
            item_ids = batch["video_id"].to_numpy()
            item_indices = catalog.get_indexer(item_ids)
            item_categories = item_category[item_indices]
            available_categories[window] += len(np.unique(item_categories))
            item_q = items_q[item_indices]
            user_preference = preference[users.get_loc(user)]
            timestamp = batch[TIME].to_numpy()
            feedback = batch[FEEDBACK].to_numpy(dtype=float)
            for name, weights in settings.items():
                rng = np.random.default_rng([args.seed, slate_id])
                selected, quotas, expected = select_items(
                    item_categories, user_preference, categories_g, item_q, weights,
                    args.kappa, args.top_n, rng,
                )
                selected_categories = item_categories[selected]
                metrics[name][window] += (
                    1, user_preference[selected_categories].mean(),
                    categories_g[selected_categories].mean(), item_q[selected].mean(),
                )
                for position, idx in enumerate(selected, 1):
                    category = item_categories[idx]
                    quota = quotas[category]
                    reward, ratio, *signals = feedback[idx]
                    writers[name].writerow((
                        slate_id, timestamp[-1], user, position, item_ids[idx], timestamp[idx],
                        category_ids[category], quota, quota / args.top_n, expected[category],
                        int(reward), "" if np.isnan(ratio) else ratio,
                        *("" if np.isnan(value) else int(value) for value in signals),
                    ))
    return metrics, available_categories


def summarize(metrics, top_n):
    result = {}
    for split, (count, mean_h, mean_g, mean_q) in zip(SPLITS, metrics):
        if not count:
            raise ValueError(f"No eligible slates in {split}. Try a smaller --top-n "
                             "or adjust --split-ratios.")
        result[split] = {
            "slates": int(count),
            "rows": int(count) * top_n,
            "mean_h": mean_h / count,
            "mean_g": mean_g / count,
            "mean_q": mean_q / count,
        }
    return result


def publish_build(staged, output, names):
    for name in names:
        source = staged / name
        target = output / name
        target.mkdir(exist_ok=True)
        (target / METADATA).unlink(missing_ok=True)
        if (target / SPLIT_METADATA).exists():
            (target / SPLIT_METADATA).unlink()
            for split in SPLITS:
                (target / f"{split}.csv.gz").unlink(missing_ok=True)
        for file in source.iterdir():
            if file.name != METADATA:
                file.replace(target / file.name)
        (source / METADATA).replace(target / METADATA)


def build_dataset(dataset, args, settings):
    print(f"构建 {dataset}", flush=True)
    if dataset == "kuairec":
        data = kuai_rec(args.raw_dir, args.history_fraction, args.watch_threshold)
    else:
        data = kuai_rand(args.raw_dir, dataset)
    feedback, catalog, tags, history, history_end, reward_type = data
    feedback = feedback.sort_values(TIME, kind="stable").drop_duplicates(PAIR)
    train_ratio, validation_ratio, _ = args.split_ratios
    bounds = [time_boundary(feedback[TIME], fraction)
              for fraction in (train_ratio, train_ratio + validation_ratio)]
    if bounds[0] >= bounds[1]:
        raise ValueError("Training and validation end at the same timestamp")

    users = pd.Index(np.sort(feedback["user_id"].unique()), name="user_id")
    item_category, category_ids = pd.factorize(tags.map(primary_category), sort=True)
    counts = interaction_counts(history, users, catalog)
    item_counts = np.asarray(counts.sum(axis=0)).ravel()
    membership = sparse.csr_matrix(
        (np.ones(len(catalog), dtype=np.int64), (np.arange(len(catalog)), item_category)),
        shape=(len(catalog), len(category_ids)),
    )
    per_user_counts = (counts @ membership).toarray()
    category_counts = per_user_counts.sum(axis=0)
    user_totals = per_user_counts.sum(axis=1, keepdims=True)
    preference = np.divide(per_user_counts, user_totals,
                           out=np.full(per_user_counts.shape, 1 / len(category_ids)),
                           where=user_totals > 0)
    print(f"  历史互动 {int(item_counts.sum()):,}，可回放用户-视频对 {len(feedback):,}", flush=True)
    output = args.output_dir / dataset
    with dataset_lock(output), TemporaryDirectory(prefix=".build-", dir=output) as temp:
        staged = Path(temp)
        build_id = uuid4().hex
        for name in settings:
            (staged / name).mkdir()
            save_features(staged / name, counts, users, catalog, category_ids, item_category,
                          item_counts, category_counts, preference)
        batches = candidate_batches(feedback, bounds, args.top_n, args.pool_size)
        metrics, available = generate_logs(
            staged, settings, batches, catalog, item_category, category_ids,
            np.log1p(item_counts), np.log1p(category_counts), preference, users, args,
        )
        for name, weights in settings.items():
            summary = summarize(metrics[name], args.top_n)
            for window, split in enumerate(SPLITS):
                summary[split]["mean_pool_categories"] = available[window] / summary[split]["slates"]
            write_json(staged / name / METADATA, {
                "build_id": build_id, "dataset": dataset, "exposure": name, **asdict(weights),
                "kappa": args.kappa, "seed": args.seed, "top_n": args.top_n,
                "pool_size": args.pool_size, "history_end_ms_exclusive": history_end,
                "history_fraction": args.history_fraction if dataset == "kuairec" else None,
                "split_boundaries_ms": bounds, "split_ratios": args.split_ratios,
                "reward_type": reward_type,
                "watch_threshold": args.watch_threshold if dataset == "kuairec" else None,
                "historical_events": int(item_counts.sum()), "splits": summary,
            })
        publish_build(staged, output, settings)
    print(f"  已写入 {output}，每档 {int(next(iter(metrics.values()))[:, 0].sum()):,} 个列表",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=(*DATASETS, "all"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--top-n", type=int)
    parser.add_argument("--pool-size", type=int)
    parser.add_argument("--kappa", type=float, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-fraction", type=float, default=0.25)
    parser.add_argument("--watch-threshold", type=float, default=1)
    parser.add_argument("--split-ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15),
                        metavar=("TRAIN", "VALIDATION", "TEST"))
    parser.add_argument("--exposure", default="all",
                        help="Use all presets, one preset, or a custom directory name with weights")
    parser.add_argument("--lambda-h", type=float)
    parser.add_argument("--lambda-p", type=float, help="Set both lambda-g and lambda-q")
    parser.add_argument("--lambda-g", type=float)
    parser.add_argument("--lambda-q", type=float)
    args = parser.parse_args()
    if (args.seed < 0 or not math.isfinite(args.kappa) or args.kappa <= 0
            or not 0 < args.history_fraction < 1 or not math.isfinite(args.watch_threshold)
            or args.watch_threshold < 0):
        parser.error("Invalid seed, kappa, history fraction, or watch threshold")
    if any(not 0 < ratio < 1 for ratio in args.split_ratios) or not math.isclose(
        sum(args.split_ratios), 1
    ):
        parser.error("--split-ratios must contain three positive fractions summing to 1")

    values = (args.lambda_h, args.lambda_p, args.lambda_g, args.lambda_q)
    custom = any(value is not None for value in values)
    if custom:
        if (args.exposure == "all" or args.exposure in PRESETS
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.exposure)):
            parser.error("Provide a distinct --exposure directory name for custom weights")
        if any(value is not None and (not math.isfinite(value) or value < 0) for value in values):
            parser.error("Lambda weights must be finite and nonnegative")
        if args.lambda_p is not None and (args.lambda_g is not None or args.lambda_q is not None):
            parser.error("Use either --lambda-p or --lambda-g/--lambda-q")
        settings = {args.exposure: Weights(
            args.lambda_h or 0, args.lambda_g or args.lambda_p or 0,
            args.lambda_q or args.lambda_p or 0,
        )}
    elif args.exposure == "all":
        settings = PRESETS
    elif args.exposure in PRESETS:
        settings = {args.exposure: PRESETS[args.exposure]}
    else:
        parser.error("A custom exposure requires lambda weights")

    for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
        try:
            options = argparse.Namespace(**vars(args))
            if options.top_n is None:
                options.top_n = TOP_K if dataset == "kuairec" else 5
            if options.pool_size is None:
                options.pool_size = LOG_POOL_SIZE if dataset == "kuairec" else 25
            if options.top_n < 1 or options.pool_size <= options.top_n:
                parser.error("--pool-size must exceed a positive --top-n")
            build_dataset(dataset, options, settings)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"{dataset}: {exc}\n")


if __name__ == "__main__":
    main()
