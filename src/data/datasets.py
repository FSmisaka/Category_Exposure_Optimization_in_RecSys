"""Read the official releases and keep feedback on its original time axis."""

import numpy as np
from scipy import sparse


PAIR = ["user_id", "video_id"]
TIME = "timestamp_ms"


def time_boundary(timestamps, fraction):
    values = timestamps.to_numpy(dtype=np.int64, copy=True)
    index = int(len(values) * fraction)
    if index == 0 or index >= len(values):
        raise ValueError("Too few events to find a chronological boundary")
    boundary = int(np.partition(values, index)[index])
    if boundary == values.min():
        raise ValueError("Too few distinct timestamps to find a chronological boundary")
    return boundary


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
    # KuaiRec stores ordered tags. The first numeric one defines the primary category.
    for part in str(tag).strip("[] ").split(","):
        part = part.strip()
        if part.isascii() and part.isdigit():
            return str(int(part))
    return "unknown"
