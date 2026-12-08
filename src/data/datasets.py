"""Read the official releases and keep feedback on its original time axis."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


DATASETS = ("kuairec", "kuairand-1K", "kuairand-27K")
PAIR = ["user_id", "video_id"]
TIME = "timestamp_ms"
FEEDBACK = ["reward", "watch_ratio", "is_click", "is_like", "long_view", "tab"]


def release_data(raw_root, dataset, filename):
    aliases = {
        "kuairec": ("KuaiRec 2.0", "kuairec", "KuaiRec"),
        "kuairand-1K": ("KuaiRand-1K", "kuairand-1K"),
        "kuairand-27K": ("KuaiRand-27K", "kuairand-27K"),
    }
    for name in aliases[dataset]:
        release = raw_root / name
        for folder in (release / "data", release):
            if (folder / filename).is_file():
                return folder
    raise FileNotFoundError(f"{filename} is missing under {raw_root / aliases[dataset][0]}")


def time_boundary(timestamps, fraction):
    values = timestamps.to_numpy(dtype=np.int64, copy=True)
    index = int(len(values) * fraction)
    if index == 0 or index >= len(values):
        raise ValueError("Too few events to find a chronological boundary")
    boundary = int(np.partition(values, index)[index])
    if boundary == values.min():
        raise ValueError("Too few distinct timestamps to find a chronological boundary")
    return boundary


def kuai_rec(raw_root: Path, history_fraction, watch_threshold, *, history_end=None):
    path = release_data(raw_root, "kuairec", "small_matrix.csv")
    raw = pd.read_csv(path / "small_matrix.csv", usecols=PAIR + ["timestamp", "watch_ratio"])
    raw = raw.loc[np.isfinite(raw["timestamp"])].copy()
    raw[TIME] = (raw.pop("timestamp") * 1000).round().astype(np.int64)
    if history_end is None:
        history_end = time_boundary(raw[TIME], history_fraction)
    history = raw.loc[raw[TIME] < history_end, PAIR]
    feedback = raw.loc[(raw[TIME] >= history_end) & np.isfinite(raw["watch_ratio"])].copy()
    feedback["reward"] = (feedback["watch_ratio"] >= watch_threshold).astype(np.int8)
    catalog = pd.Index(np.sort(raw["video_id"].unique()), name="video_id")
    tags = pd.read_csv(path / "item_categories.csv", usecols=["video_id", "feat"])
    return (
        feedback.reindex(columns=PAIR + [TIME] + FEEDBACK),
        catalog,
        tags.set_index("video_id")["feat"].reindex(catalog),
        iter((history,)),
        history_end,
        "watch_ratio_threshold",
    )


def kuai_rand(raw_root: Path, dataset):
    size = dataset.split("-")[1].lower()
    random_file = f"log_random_4_22_to_5_08_{size}.csv"
    path = release_data(raw_root, dataset, random_file)
    columns = PAIR + ["time_ms", "play_time_ms", "duration_ms", "is_click", "is_like",
                      "long_view", "tab", "is_rand"]
    raw = pd.read_csv(path / random_file, usecols=columns).rename(columns={"time_ms": TIME})
    feedback = raw.loc[raw["is_rand"].eq(1) & raw["is_click"].isin([0, 1])].copy()
    if feedback.empty:
        raise ValueError(f"No usable randomized feedback in {random_file}")
    feedback["reward"] = feedback["is_click"]
    feedback["watch_ratio"] = feedback["play_time_ms"] / feedback["duration_ms"].where(
        feedback["duration_ms"] > 0
    )
    catalog = pd.Index(np.sort(feedback["video_id"].unique()), name="video_id")
    tags = read_rand_tags(path / f"video_features_basic_{size}.csv", catalog)
    history_end = int(feedback[TIME].min())
    stem = f"log_standard_4_08_to_4_21_{size}"
    names = [f"{stem}.csv"] if size == "1k" else [f"{stem}_part{part}.csv" for part in (1, 2)]
    paths = [path / name for name in names]
    for file in paths:
        if not file.is_file():
            raise FileNotFoundError(file)
    return (
        feedback[PAIR + [TIME] + FEEDBACK],
        catalog,
        tags,
        rand_history(paths, history_end),
        history_end,
        "is_click",
    )


def read_rand_tags(path, catalog):
    # The released files start with the randomized video IDs. Stop once all
    # catalog IDs have been found instead of reading unrelated item features.
    matches = []
    found = set()
    for chunk in pd.read_csv(path, usecols=["video_id", "tag"], dtype={"tag": "string"},
                             chunksize=250_000):
        subset = chunk.loc[chunk["video_id"].isin(catalog)]
        matches.append(subset)
        found.update(subset["video_id"])
        if len(found) == len(catalog):
            break
    return (pd.concat(matches).drop_duplicates("video_id")
            .set_index("video_id")["tag"].reindex(catalog))


def rand_history(paths, end):
    for file in paths:
        print(f"  统计历史互动 {file.name}", flush=True)
        for frame in pd.read_csv(file, usecols=PAIR + ["time_ms"], chunksize=1_000_000):
            yield frame.loc[frame["time_ms"] < end, PAIR]


def interaction_counts(history, users, catalog):
    """CSR cells count historical events for an original (user, video) pair."""
    shape = (len(users), len(catalog))
    counts = sparse.csr_matrix(shape, dtype=np.int64)
    for events in history:
        rows = users.get_indexer(events["user_id"])
        columns = catalog.get_indexer(events["video_id"])
        keep = (rows >= 0) & (columns >= 0)
        values = np.ones(keep.sum(), dtype=np.int64)
        counts += sparse.csr_matrix((values, (rows[keep], columns[keep])), shape=shape)
    return counts


def primary_category(tag):
    # Both releases represent category IDs as ordered, potentially multi-valued tags.
    for part in str(tag).strip("[] ").split(","):
        part = part.strip()
        if part.isascii() and part.isdigit():
            return str(int(part))
    return "unknown"
