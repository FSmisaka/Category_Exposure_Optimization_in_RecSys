"""Prepare the two KuaiRec protocols once, then vary only the training log."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.config.UpliftRec import LOG_POOL_SIZE, TOP_K, USER_POOL_LIMIT
from src.data.datasets import PAIR, TIME, interaction_counts, primary_category, time_boundary
from src.data.exposure import PRESETS, select_items
from src.models.UpliftRec import cluster_profiles
from src.train.data import SLATE_TIME
from .user_pool import Pool

REFERENCE = Path(__file__).resolve().parents[2] / "reports/kuairec_big/reference/sources.json"
SPLIT_SEED = 20261208


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _events(path, *, keep_missing=False):
    frame = pd.read_csv(path, usecols=PAIR + ["timestamp", "watch_ratio"],
                        dtype=dict(user_id="int32", video_id="int32"))
    if not keep_missing:
        frame = frame.loc[np.isfinite(frame.timestamp)]
        frame[TIME] = (frame.pop("timestamp") * 1000).round().astype(np.int64)
    if not np.isfinite(frame.watch_ratio).all() or (frame[PAIR] < 0).any().any():
        raise ValueError(f"Invalid feedback or identifiers in {path}")
    frame["reward"] = (frame.pop("watch_ratio") >= 1).astype(np.int8)
    return frame


def _main_pools(big, small, demo):
    """Reproduce the archived random user partition, including the prior RNG draws."""
    if small.duplicated(PAIR).any():
        raise ValueError("Duplicate user-video pairs in the Small Matrix")
    rng = np.random.default_rng(SPLIT_SEED)
    if not demo:
        # The old pilot consumed these draws before the split. This percentile
        # never determines the history cutoff or the actual training records.
        late = np.bincount(big.user_id[big[TIME] >= np.quantile(big[TIME], .7)])
        eligible = np.flatnonzero(late >= 25)
        for uid in np.sort(rng.choice(eligible, 1500, replace=False)):
            rng.permutation(late[uid])

    small = small.sort_values("timestamp", kind="stable", na_position="last")
    grouped = small.groupby("user_id", sort=True)
    users = grouped.size().index.to_numpy(np.int64)
    validation = rng.permutation(users)[:len(users) // 2]
    size = USER_POOL_LIMIT
    if demo:
        size = min(size, int(grouped.size().min()) // TOP_K * TOP_K)
    if size <= TOP_K or len(users) < 2 or grouped.size().min() < size:
        raise ValueError("Insufficient Small Matrix candidates or viewers")
    ids = np.empty((len(users), size), dtype=np.int64)
    reward = np.empty_like(ids, dtype=np.int8)
    big_users, big_videos = big.user_id.to_numpy(), big.video_id.to_numpy()
    for row, (uid, group) in enumerate(grouped):
        start, stop = np.searchsorted(big_users, [uid, uid + 1])
        if start == stop or np.isin(group.video_id, big_videos[start:stop]).any():
            raise ValueError("Main protocol needs shared viewers and disjoint user-video pairs")
        order = np.random.default_rng(90000 + int(uid)).permutation(len(group))[:size]
        ids[row] = group.video_id.to_numpy()[order]
        reward[row] = group.reward.to_numpy()[order]

    # This is a static warm-user query. All logged training histories are available.
    times = np.full(len(users), np.iinfo(np.int64).max)
    val = np.isin(users, validation)
    return {name: Pool(users[mask], times[mask], ids[mask], reward[mask])
            for name, mask in (("validation", val), ("test", ~val))}


def _cold_pool(events):
    """Keep each viewer's entire window in ascending ID order, padding with -1."""
    groups = events.groupby("user_id", sort=True)
    sizes = groups.size()
    sizes = sizes[sizes > TOP_K]
    if sizes.empty or sizes.max() > USER_POOL_LIMIT:
        raise ValueError("Unexpected cold-start pool size")
    shape = (len(sizes), int(sizes.max()))
    times = np.empty(len(sizes), np.int64)
    ids = np.full(shape, -1, np.int64)
    reward = np.full(shape, -1, np.int8)
    for row, (uid, size) in enumerate(sizes.items()):
        group = groups.get_group(uid)
        times[row] = group[TIME].iloc[-1]
        ordered = group.sort_values("video_id")
        ids[row, :size] = ordered.video_id
        reward[row, :size] = ordered.reward
    return Pool(sizes.index.to_numpy(np.int64), times, ids, reward)


@dataclass
class Batches:
    """Chronological source pools, stored as offsets into contiguous arrays."""

    owners: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    videos: np.ndarray
    times: np.ndarray
    reward: np.ndarray

    @classmethod
    def build(cls, events, users, catalog):
        # Stable user ordering preserves each viewer's chronological tie break.
        events = events.sort_values("user_id", kind="stable")
        sizes = events.groupby("user_id", sort=True).size()
        owners, starts, ends = [], [], []
        offset = 0
        for uid, length in sizes.items():
            if length > TOP_K:
                batches = (length + LOG_POOL_SIZE - 1) // LOG_POOL_SIZE
                width, extra = divmod(length, batches)
                for i in range(batches):
                    owners.append(users.get_loc(uid))
                    starts.append(offset + i * width + min(i, extra))
                    ends.append(starts[-1] + width + int(i < extra))
            offset += length
        if not owners:
            raise ValueError("No eligible chronological logging pools")
        videos = catalog.index.get_indexer(events.video_id)
        if (videos < 0).any():
            raise ValueError("Unmapped source video")
        return cls(np.array(owners), np.array(starts), np.array(ends), videos,
                   events[TIME].to_numpy(), events.reward.to_numpy())


@dataclass
class Protocol:
    users: pd.Index
    catalog: pd.Series
    counts: sparse.csr_matrix
    preferences: pd.DataFrame
    mapping: dict
    pools: dict[str, Pool]
    train: Batches
    validation: Batches | None
    metadata: dict

    @property
    def example_pool(self):
        b = self.train
        full = np.flatnonzero(b.ends - b.starts == LOG_POOL_SIZE)
        if not len(full):
            return None
        index = int(full[0])
        ids = b.videos[b.starts[index]:b.ends[index]]
        return index, self.catalog.index.to_numpy()[ids]

    def _draw(self, batches, seed, weights, offset=0):
        codes = self.preferences.columns.get_indexer(self.catalog)
        preferences = self.preferences.to_numpy()
        counts = np.asarray(self.counts.sum(axis=0)).ravel()
        q = np.log1p(counts)
        g = np.log1p(np.bincount(codes, weights=counts, minlength=preferences.shape[1]))
        selected = np.empty((len(batches.owners), TOP_K), dtype=np.int64)
        for row, owner in enumerate(batches.owners):
            start, stop = batches.starts[row], batches.ends[row]
            videos = batches.videos[start:stop]
            rng = np.random.default_rng([seed, offset + row])
            chosen, _, _ = select_items(codes[videos], preferences[owner], g, q[videos],
                                         weights, 50, TOP_K, rng)
            selected[row] = start + chosen
        items = batches.videos[selected]
        if (np.diff(np.sort(items, axis=1), axis=1) == 0).any():
            raise ValueError("Duplicate video in a logged slate")
        return pd.DataFrame({
            "user_id": self.users.to_numpy()[batches.owners].repeat(TOP_K),
            "video_id": self.catalog.index.to_numpy()[items.ravel()],
            "category_id": self.catalog.to_numpy()[items.ravel()],
            "slate_id": (offset + np.arange(len(items))).repeat(TOP_K),
            "position": np.tile(np.arange(1, TOP_K + 1), len(items)),
            SLATE_TIME: batches.times[batches.ends - 1].repeat(TOP_K),
            TIME: batches.times[selected.ravel()],
            "reward": batches.reward[selected.ravel()],
        })

    def log(self, seed, exposure):
        """Return training displays and the observations for checkpoint selection."""
        weights = PRESETS[exposure]
        train = self._draw(self.train, seed, weights)
        if self.validation is not None:
            # In the original logger slate IDs continue across the window boundary.
            validation = self._draw(self.validation, seed, weights, len(self.train.owners))
        else:
            p = self.pools["validation"]
            width = p.ids.shape[1]
            validation = pd.DataFrame({
                "user_id": p.user.repeat(width), "video_id": p.ids.ravel(),
                "category_id": self.catalog.reindex(p.ids.ravel()).to_numpy(),
                SLATE_TIME: p.time.repeat(width), "reward": p.reward.ravel(),
            })
        return train, validation


def prepare_protocol(data: Path, split: str, *, demo=False) -> Protocol:
    if split not in ("main", "cold"):
        raise ValueError("split must be 'main' or 'cold'")
    names = ["item_categories.csv", "small_matrix.csv"]
    if split == "main":
        names.append("big_matrix.csv")
    hashes = {name: fingerprint(data / name) for name in names}
    if not demo:
        expected = json.loads(REFERENCE.read_text(encoding="utf-8"))["source"]
        for name, digest in hashes.items():
            if expected[name] != digest:
                raise ValueError(f"Expected the original KuaiRec 2.0 release for {name}")
    catalog = (pd.read_csv(data / "item_categories.csv").set_index("video_id")
               .sort_index().feat.map(primary_category).rename("category_id"))
    metadata = dict(split=split, sha256=hashes, demo=demo)
    validation = None
    if split == "main":
        big = _events(data / "big_matrix.csv")
        # Sorting by time before deduplication keeps the earliest observation.
        order = np.lexsort((big.video_id, big[TIME], big.user_id))
        big = big.iloc[order].drop_duplicates(PAIR, ignore_index=True)
        end = time_boundary(big[TIME], .25)
        history = big.loc[big[TIME] < end, PAIR]
        users = pd.Index(big.user_id.unique(), name="user_id")
        pools = _main_pools(big, _events(data / "small_matrix.csv", keep_missing=True), demo)
        metadata.update(train_pairs=len(big), split_seed=SPLIT_SEED)
        train = Batches.build(big.loc[big[TIME] >= end], users, catalog)
    else:
        raw = _events(data / "small_matrix.csv")
        end = time_boundary(raw[TIME], .25)
        history = raw.loc[raw[TIME] < end, PAIR]
        # Deduplicate only after reserving the timestamped prehistory.
        events = raw.loc[raw[TIME] >= end].sort_values(TIME, kind="stable").drop_duplicates(PAIR)
        catalog = catalog.reindex(np.sort(raw.video_id.unique())).fillna("unknown")
        users = pd.Index(np.sort(events.user_id.unique()), name="user_id")
        bounds = [time_boundary(events[TIME], f) for f in (.7, .85)]
        windows = np.searchsorted(bounds, events[TIME], side="right")
        train = Batches.build(events.loc[windows == 0], users, catalog)
        validation = Batches.build(events.loc[windows == 1], users, catalog)
        pools = {name: _cold_pool(events.loc[windows == i])
                 for i, name in enumerate(("validation", "test"), 1)}
        metadata.update(split_boundaries_ms=bounds)

    counts = interaction_counts((history,), users, catalog.index)
    codes, categories = pd.factorize(catalog, sort=True)
    membership = sparse.csr_matrix((np.ones(len(codes), dtype=np.int64),
                                    (np.arange(len(codes)), codes)))
    by_user = (counts @ membership).toarray()
    totals = by_user.sum(axis=1)
    shares = by_user / totals[:, None].clip(min=1)
    shares[totals == 0] = 1 / len(categories)
    mapping = cluster_profiles(shares[totals > 0], categories, by_user.sum(axis=0))
    preferences = pd.DataFrame(shares, index=users, columns=categories)
    metadata.update(history_end_ms_exclusive=end, historical_events=int(counts.sum()),
                    training_slates=len(train.owners), training_users=len(np.unique(train.owners)),
                    response_groups=mapping)
    if not demo:
        expected = (158032, 31, 705, 706) if split == "main" else (47897, 30, 1411, 1411)
        observed = (len(train.owners), len(mapping), len(pools["validation"].user),
                    len(pools["test"].user))
        if observed != expected or (validation is not None and len(validation.owners) != 10788):
            raise ValueError(f"Unexpected KuaiRec split dimensions: {observed}")
    return Protocol(users, catalog, counts, preferences, mapping, pools, train, validation, metadata)
