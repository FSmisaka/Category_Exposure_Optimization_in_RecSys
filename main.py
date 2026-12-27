"""Single entry point for G05. See README.md for the protocol and output map."""

import argparse
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time

# Keep raw reruns headless and avoid oversubscribing the forest's numerical kernels.
os.environ["MPLBACKEND"] = "Agg"
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from src.config import MODELS
from src.config.UpliftRec import LOG_SEEDS
from src.data.exposure import PRESETS

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "KuaiRec 2.0" / "data"
SPLITS = ("main", "cold")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="demo",
                        choices=["demo", "reference", "train", "full", "logs", "simulation", "setup"],
                        help="demo runs a small fit and a separate offline reproduction")
    parser.add_argument("--data", default=RAW, type=Path, help="directory containing KuaiRec CSVs")
    parser.add_argument("--output", type=Path, help="new/empty output directory")
    parser.add_argument("--protocol", choices=(*SPLITS, "both"), default="both")
    parser.add_argument("--seeds", type=int, nargs="+", help="logging seeds (train/logs)")
    parser.add_argument("--models", choices=tuple(MODELS), nargs="+", help="backend subset (train)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                        help="main protocol only; cold start always uses the original CPU setting")
    args = parser.parse_args()
    if args.mode != "train" and args.models:
        parser.error("--models is only available with train")
    if args.mode not in ("train", "logs") and (args.seeds or args.protocol != "both"):
        parser.error("Use train or logs for a subset. full always runs both complete protocols.")
    if args.mode not in ("train", "full") and args.device != "cpu":
        parser.error("--device applies only to train and full")
    if args.seeds and (min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Supply unique nonnegative logging seeds")
    if args.models and len(set(args.models)) != len(args.models):
        parser.error("Backend names must be distinct")
    return args


def output_dir(mode, requested):
    """Never reuse a directory of results, even after a failed run."""
    path = requested or ROOT / "results" / mode
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        if requested:
            raise FileExistsError(f"Choose an empty --output directory: {path}")
        path = path.with_name(mode + datetime.now().strftime("-%Y%m%d-%H%M%S-%f"))
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def reference(out):
    """Re-aggregate archived observations. No training, downloading or paper parsing."""
    from src.reporting import exposure, results
    from src.simulation.run import reference as simulations

    results.reference(out)
    exposure.render([ROOT / "reports/logging"], out)
    simulations(out / "simulation")


def train(args, out, *, demo=False):
    from src.data import diagnostics
    from src.data.demo import unpack
    from src.evaluation.full import run
    from src.reporting import exposure, results

    splits = ("main",) if demo else SPLITS if args.protocol == "both" else (args.protocol,)
    seeds = (42,) if demo else args.seeds or LOG_SEEDS
    models = ("deepfm",) if demo else args.models or tuple(MODELS)
    raw = unpack(out / "input") if demo else args.data
    for split in splits:
        folder = out / split
        if args.mode == "logs":
            diagnostics.replay(raw, folder, split, seeds)
            continue
        run(raw, folder, split, seeds=seeds, models=models, demo=demo,
            device=args.device if split == "main" else "cpu")
        diagnostics.collect(folder)
        results.render(folder / "results_x1000.csv", folder, split, folder / "users_x1000.csv.gz")
    if len(splits) == 2 and args.mode != "logs":
        results.combine(out / "main", out / "cold", out)
    exposure.render([out / name / "logging" for name in splits], out)


def main():
    args = parse_args()
    from src.models.mdp2 import source_dir
    from src.models.mdp2.upstream import REVISION
    if args.mode == "setup":
        print("Verified", source_dir())
        return
    if args.mode in ("train", "full", "logs") and not (args.data / "small_matrix.csv").is_file():
        raise SystemExit(f"KuaiRec CSVs not found under {args.data}. See README or use --data.")
    start = time.monotonic()
    out = output_dir(args.mode, args.output)
    print(f"Output: {out}", flush=True)
    from src.reporting.index import write_index
    from src.simulation.run import run as simulate

    config = dict(mode=args.mode, python=platform.python_version(), os=platform.platform(),
                  packages={p: version(p) for p in ("torch", "numpy", "pandas", "scipy",
                                                    "scikit-learn", "matplotlib", "joblib",
                                                    "threadpoolctl")},
                  policies={name: asdict(preset) for name, preset in PRESETS.items()},
                  forest_revision=REVISION, arguments=vars(args))
    manifest = out / "run.json"
    manifest.write_text(json.dumps(config, default=str, indent=2) + "\n", encoding="utf-8")
    if args.mode in ("demo", "reference"):
        paper = out / "reference" if args.mode == "demo" else out
        reference(paper)
        write_index(paper, "reference")
        print(f"Archived-record reproduction: {paper / 'index.md'}", flush=True)
    if args.mode == "demo":
        smoke = out / "smoke"
        train(args, smoke, demo=True)
        simulate(smoke / "simulation", demo=True)
        write_index(smoke, "smoke")
    if args.mode in ("train", "full", "logs"):
        train(args, out)
    if args.mode in ("full", "simulation"):
        simulate(out / "simulation")
    if args.mode != "reference":
        write_index(out, args.mode)
    config.update(status="complete", seconds=round(time.monotonic() - start, 2))
    manifest.write_text(json.dumps(config, default=str, indent=2) + "\n", encoding="utf-8")
    print(f"Finished in {config['seconds']} s. Open {out / 'index.md'}")


if __name__ == "__main__":
    main()
