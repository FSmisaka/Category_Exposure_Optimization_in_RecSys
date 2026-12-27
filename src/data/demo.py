"""Small, entirely synthetic KuaiRec-shaped fixture. No real viewers or checkpoints."""

from pathlib import Path
import gzip
import shutil

import numpy as np
import pandas as pd

SEED = 20261229
FIXTURE = Path(__file__).resolve().parents[2] / "data" / "demo"
FILES = ("big_matrix.csv", "small_matrix.csv", "item_categories.csv")


def generate(folder):
    """Create disjoint pairs, skewed exposure, repeated categories and binary outcomes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    n_users, n_items, n_categories = 96, 600, 15
    group = np.arange(n_items) % n_categories
    # Latent quality affects completion. Popularity and the viewer's preferred
    # categories affect what was available for logging, before 50-to-10 sampling.
    quality = rng.normal(0, .8, size=n_items)
    popularity = rng.lognormal(0, .6, size=n_items)
    tags = pd.DataFrame(dict(video_id=np.arange(n_items), feat=[f"[{g}]" for g in group]))
    big, small = [], []
    for uid in range(n_users):
        interest = rng.normal(0, 1, size=n_categories)[group]
        weights = popularity * np.exp(interest * .7)
        order = rng.choice(n_items, 400, replace=False, p=weights / weights.sum())
        for target, videos in ((big, order[:300]), (small, order[300:])):
            # Stagger histories so the global first quarter is a genuine time split.
            timestamps = 1596000000 + np.arange(len(videos)) * 120 + uid
            ratio = np.exp(.35 * (quality[videos] + interest[videos] +
                                   rng.normal(size=len(videos)) - .4))
            target.append(pd.DataFrame(dict(user_id=uid, video_id=videos,
                                             timestamp=timestamps, watch_ratio=ratio.round(5))))
    for name, frame in zip(FILES, (pd.concat(big), pd.concat(small), tags)):
        frame.to_csv(folder / (name + ".gz"), index=False,
                     compression={"method": "gzip", "mtime": 0}, lineterminator="\n")


def unpack(folder):
    """Read the bundled fixture through the same raw CSV entry point as KuaiRec."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        with gzip.open(FIXTURE / (name + ".gz"), "rb") as src, (folder / name).open("wb") as dst:
            shutil.copyfileobj(src, dst)
    return folder


if __name__ == "__main__":
    generate(FIXTURE)
