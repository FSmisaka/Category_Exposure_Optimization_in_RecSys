"""Logged candidate lists, train-only vocabularies, and chronological histories."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


FIELDS = ("user_id", "video_id", "category_id")
SLATE_TIME = "slate_timestamp_ms"
EVENT_TIME = "timestamp_ms"
COLUMNS = (*FIELDS, "slate_id", "position", SLATE_TIME, EVENT_TIME, "reward")


class LoggedSplits:
    def __init__(self, folder):
        self.folder = folder
        self.metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "split_metadata.json").read_text(encoding="utf-8"))
        self.build_id = self.metadata["build_id"]
        self.width = self.metadata["top_n"]
        if manifest["source_build_id"] != self.build_id:
            raise ValueError(f"{folder}: rerun the data split for the current build")
        self.counts = manifest["splits"]

    def read(self, split):
        path = self.folder / f"{split}.csv.gz"
        frame = pd.read_csv(path, usecols=COLUMNS, dtype={"category_id": str})
        frame.sort_values(["slate_id", "position"], inplace=True, ignore_index=True)
        if frame.empty or len(frame) != self.counts[split] or len(frame) % self.width:
            raise ValueError(f"{path}: unexpected number of rows")
        # Fixed-width batches come directly from build.py's complete slates.
        for field in ("slate_id", "user_id", SLATE_TIME):
            blocks = frame[field].to_numpy().reshape(-1, self.width)
            if not (blocks == blocks[:, :1]).all():
                raise ValueError(f"{path}: inconsistent {field} within a slate")
        slate_ids = frame["slate_id"].to_numpy()[::self.width]
        positions = frame["position"].to_numpy().reshape(-1, self.width)
        if len(np.unique(slate_ids)) != len(slate_ids) or not (
            positions == np.arange(1, self.width + 1)
        ).all():
            raise ValueError(f"{path}: duplicate slates or inconsistent positions")
        if not frame["reward"].isin([0, 1]).all():
            raise ValueError(f"{path}: reward must be binary")
        return frame


def fit_vocab(train):
    return {field: pd.Index(train[field].unique()).sort_values().tolist() for field in FIELDS}


def feature_ids(values, vocabulary):
    # Index zero represents padding and IDs absent from the training set.
    return pd.Index(vocabulary).get_indexer(values) + 1


def vocab_sizes(vocab):
    return tuple(len(vocab[field]) + 1 for field in FIELDS)


class TrainHistory:
    def __init__(self, train, vocabulary):
        # The auxiliary negative is a displayed, zero-reward item in the same
        # historical slate as the positive. Slate time denotes feedback availability.
        events = train.sort_values(["user_id", SLATE_TIME, EVENT_TIME, "video_id"])
        positives = events.loc[events["reward"].eq(1)]
        negatives = (events.loc[events["reward"].eq(0)].drop_duplicates("slate_id")
                     .set_index("slate_id")["video_id"])
        values = np.column_stack((
            positives[SLATE_TIME].to_numpy(),
            feature_ids(positives["video_id"], vocabulary),
            feature_ids(positives["slate_id"].map(negatives), vocabulary),
        ))
        self.events = {user: values[rows] for user, rows in positives.groupby("user_id").indices.items()}

    def before(self, slate_rows, length):
        histories = np.zeros((len(slate_rows), length, 2), dtype=np.int64)
        time = slate_rows[SLATE_TIME].to_numpy()
        steps = np.arange(length)
        for user, slots in slate_rows.groupby("user_id").indices.items():
            events = self.events.get(user)
            if events is None:
                continue
            stop = np.searchsorted(events[:, 0], time[slots], side="left")
            indices = (stop - length).clip(min=0)[:, None] + steps
            valid = indices < stop[:, None]
            histories[slots] = events[indices.clip(max=len(events) - 1), 1:] * valid[:, :, None]
        return torch.from_numpy(histories[:, :, 0].copy()), torch.from_numpy(histories[:, :, 1].copy())


@dataclass
class Slates:
    fields: torch.Tensor
    rewards: torch.Tensor
    history: torch.Tensor
    negatives: torch.Tensor

    def __len__(self):
        return len(self.rewards)

    def batch(self, indices, device):
        values = (self.fields, self.history, self.negatives, self.rewards)
        return tuple(value[indices].to(device) for value in values)


def prepare(frame, vocab, width, length, train_history=None):
    indices = np.column_stack([feature_ids(frame[field], vocab[field]) for field in FIELDS])
    fields = torch.from_numpy(indices.reshape(-1, width, len(FIELDS)))
    rewards = torch.from_numpy(frame["reward"].to_numpy(dtype=np.float32).reshape(-1, width))
    if length:
        history, negatives = train_history.before(frame.iloc[::width], length)
    else:
        history = negatives = torch.empty((len(fields), 0), dtype=torch.long)
    return Slates(fields, rewards, history, negatives)
