"""Materialize time-based train, validation, and test splits for exposure logs."""

import argparse
import gzip
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .build import LOG_FILE, METADATA, SPLIT_METADATA, SPLITS, dataset_lock, write_json
from .datasets import DATASETS


def split_exposure(folder):
    metadata = json.loads((folder / METADATA).read_text(encoding="utf-8"))
    boundaries = metadata["split_boundaries_ms"]
    expected = [metadata["splits"][split]["rows"] for split in SPLITS]
    counts = [0] * len(SPLITS)
    log = folder / LOG_FILE
    with TemporaryDirectory(prefix=".split-", dir=folder) as temp:
        staged = Path(temp)
        names = [f"{split}.csv.gz" for split in SPLITS]
        columns = pd.read_csv(log, nrows=0).columns
        with ExitStack() as stack:
            output = [
                stack.enter_context(gzip.open(staged / name, "wt", encoding="utf-8",
                                              newline="", compresslevel=3))
                for name in names
            ]
            for stream in output:
                pd.DataFrame(columns=columns).to_csv(stream, index=False)
            # Read fields as text so splitting leaves all feedback and IDs intact.
            for batch in pd.read_csv(log, dtype=str, keep_default_na=False, chunksize=200_000):
                window = np.searchsorted(boundaries, batch["slate_timestamp_ms"].astype(np.int64),
                                         side="right")
                for index, stream in enumerate(output):
                    partition = batch.loc[window == index]
                    counts[index] += len(partition)
                    partition.to_csv(stream, index=False, header=False)
        if counts != expected:
            raise ValueError(f"{log} has {counts} rows per split, expected {expected}")
        write_json(staged / SPLIT_METADATA, {
            "source_build_id": metadata["build_id"],
            "split_boundaries_ms": boundaries,
            "splits": dict(zip(SPLITS, counts)),
        })
        (folder / SPLIT_METADATA).unlink(missing_ok=True)
        for name in names:
            (staged / name).replace(folder / name)
        (staged / SPLIT_METADATA).replace(folder / SPLIT_METADATA)
    print(f"{folder}  train={counts[0]:,}  validation={counts[1]:,}  test={counts[2]:,}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=(*DATASETS, "all"))
    parser.add_argument("--exposure", default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
        folder = args.output_dir / dataset
        try:
            with dataset_lock(folder):
                if args.exposure == "all":
                    exposures = sorted(path for path in folder.iterdir()
                                       if (path / METADATA).is_file())
                else:
                    exposures = [folder / args.exposure]
                if not exposures:
                    raise FileNotFoundError(f"No built exposures found in {folder}")
                for exposure in exposures:
                    split_exposure(exposure)
        except (ValueError, OSError, KeyError) as exc:
            parser.exit(1, f"{dataset}: {exc}\n")


if __name__ == "__main__":
    main()
