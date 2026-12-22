"""Evaluate MDP² against the same KuaiRec checkpoint, candidates and scores as Table 5."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import MODELS
from src.config.common import EXPOSURES, TRAINING
from src.config.UpliftRec import FIT, LOG_SEEDS, RESPONSE_GROUPS, TOP_K, LOG_POOL_SIZE
from src.models import MODEL_CLASSES
from src.models.mdp2 import fit_forest
from src.models.UpliftRec import history_groups, UpliftRec
from src.train.data import LoggedSplits, TrainHistory, fit_vocab, vocab_sizes
from src.train.runtime import atomic_target, write_result
from .mdp2_ranking import training_arrays, evaluate_targets
from .user_pool import user_pools, base_scores, evaluate_scores
from .mdp2_summary import summarize


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_arrays(path, **values):
    with atomic_target(path) as tmp:
        np.savez_compressed(tmp, **values)


def evaluate_backend(
    root, exposure, model, log, pools, inputs, curves, groups, users, targets, dest
):
    vocab, catalog, history = inputs
    config = MODELS[model]
    path = root / "checkpoint/kuairec" / exposure / model / "best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    identity = dict(
        build_id=log.build_id,
        vocab=vocab,
        training_config=TRAINING,
        model_config=config.architecture,
        model=model,
        dataset="kuairec",
        exposure=exposure,
    )
    if any(ck[k] != v for k, v in identity.items()):
        raise ValueError(f"Checkpoint mismatch at {path}")
    recorded = load(root / "evaluation" / exposure / model / "metrics.json")
    if recorded["checkpoint_run"] != ck["run_id"]:
        raise ValueError(f"Stale evaluation for {path}")
    net = MODEL_CLASSES[model](vocab_sizes(vocab), **config.architecture).eval()
    net.load_state_dict(ck["state_dict"])
    scores = {
        k: base_scores(model, net, pool, vocab, catalog, history) for k, pool in pools.items()
    }
    base, reference, chosen = evaluate_scores(pools, curves, scores)
    rows, paired, selected, shares, grid = evaluate_targets(pools, scores, groups, users, targets)
    if not np.array_equal(reference["baseline"], paired["baseline"]):
        raise ValueError("MDP and reference backends disagree")
    save_arrays(dest / "paired.npz", **{**reference, **paired})
    save_arrays(dest / "selected.npz", user=pools["test"].user, **selected)
    save_arrays(dest / "shares.npz", user=pools["test"].user, **shares)
    write_result(
        dest / "metrics.json",
        dict(
            checkpoint_run=ck["run_id"],
            build_id=log.build_id,
            rows=base + rows,
            validation=grid,
            reference_validation=chosen,
        ),
    )


def evaluate_seed(args, seed, status):
    root = args.runs / str(seed)
    env = load(root / "environment.json")
    first = LoggedSplits(root / "data/kuairec" / EXPOSURES[0])
    expected = dict(
        seed=seed,
        top_n=TOP_K,
        pool_size=LOG_POOL_SIZE,
        history_fraction=0.25,
        split_ratios=[0.70, 0.15, 0.15],
        watch_threshold=1,
        kappa=50,
    )
    if any(first.metadata[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected KuaiRec logging protocol for {seed}")
    pools = user_pools(args.raw_dir, first.metadata)
    if any(p.fingerprint() != env["pools"][k]["hash"] for k, p in pools.items()):
        raise ValueError(f"Pool fingerprint mismatch for {seed}")
    mapping = history_groups(first.folder)
    if env["response_groups"] != mapping:
        raise ValueError("History groups differ from the baseline run")
    out = args.output_dir / str(seed)
    save_arrays(
        out / "test_pool.npz",
        user=pools["test"].user,
        ids=pools["test"].ids,
        reward=pools["test"].reward,
    )
    for exposure in args.exposures:
        folder = root / "data/kuairec" / exposure
        log = LoggedSplits(folder)
        if log.build_id != env["build_id"] or log.metadata["exposure"] != exposure:
            raise ValueError(f"Incompatible logs at {folder}")
        train = log.read("train")
        users, labels, arrays = training_arrays(folder, train, mapping)
        dest = out / exposure
        print(f"Training {seed}/{exposure} on {len(arrays[0])} slates", flush=True)
        write_result(
            dest / "inputs.json",
            dict(
                build_id=log.build_id,
                category_to_group=labels,
                pool_fingerprints=env["pools"],
                training_slates=len(arrays[0]),
            ),
        )
        targets = {}
        for method in ("NL", "FC"):
            targets[method] = fit_forest(
                *arrays,
                method=method,
                source_dir=args.source_dir,
                output_dir=dest / "forests" / method,
            )
        targets["mean"] = np.tile(arrays[1].mean(0), (len(users), 1))
        targets["uniform"] = np.full((len(users), RESPONSE_GROUPS), 1 / RESPONSE_GROUPS)
        vocab = fit_vocab(train)
        history = TrainHistory(train, vocab["video_id"])
        catalog = (
            pd.read_csv(folder / "items.csv", dtype={"category_id": str})
            .set_index("video_id")
            .category_id
        )
        item_groups = catalog.map(labels)
        response = UpliftRec.fit(folder, category_groups=mapping, **FIT)
        pool_users = np.union1d(pools["validation"].user, pools["test"].user)
        rates = np.stack([response.estimate_response(uid)[0] for uid in pool_users])
        curves, groups = {}, {}
        for k, pool in pools.items():
            curves[k] = (
                rates[np.searchsorted(pool_users, pool.user)],
                response.candidate_groups(pool.ids),
            )
            g = (
                item_groups.reindex(pool.ids.ravel())
                .fillna(-1)
                .to_numpy(int)
                .reshape(pool.ids.shape)
            )
            if not np.array_equal(g < 0, pool.ids < 0):
                raise ValueError("Unmapped candidates in pool")
            groups[k] = g
        save_arrays(dest / "groups.npz", test=groups["test"])
        for model in args.models:
            key = f"{seed}/{exposure}/{model}"
            evaluate_backend(
                root,
                exposure,
                model,
                log,
                pools,
                (vocab, catalog, history),
                curves,
                groups,
                users,
                targets,
                dest / model,
            )
            status["runs"][key] = "completed"
            write_result(args.output_dir / "manifest.json", status)
            print(f"Scored {key}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="External MDPP_Forest checkout")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--runs", type=Path, default=Path("results/kuairec_report"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/mdp2_report"))
    parser.add_argument("--seeds", nargs="+", type=int, default=LOG_SEEDS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--exposures", nargs="+", choices=EXPOSURES, default=EXPOSURES)
    parser.add_argument(
        "--verify-only", action="store_true", help="Use the saved manifest and lists"
    )
    args = parser.parse_args()
    if args.verify_only:
        summarize(args.output_dir)
        return
    if not args.source_dir:
        parser.error("--source-dir is required to train")
    if args.runs.resolve() == args.output_dir.resolve():
        parser.error("Keep the backend and MDP results separate")
    if min(args.seeds) < 0 or any(
        len(set(x)) != len(x) for x in (args.seeds, args.exposures, args.models)
    ):
        parser.error("Provide distinct seeds, exposures and models, with nonnegative seeds")
    torch.set_num_threads(TRAINING["cpu_threads"])
    runs = {
        f"{s}/{e}/{m}": "pending" for s in args.seeds for e in args.exposures for m in args.models
    }
    status = dict(runs=runs, bootstrap_seed=42, bootstrap_draws=5000)
    manifest = args.output_dir / "manifest.json"
    if manifest.exists() and set(load(manifest)["runs"]) != set(runs):
        parser.error("Use a separate --output-dir for a different comparison")
    write_result(manifest, status)
    try:
        for seed in args.seeds:
            evaluate_seed(args, seed, status)
        summarize(args.output_dir)
    except Exception as exc:
        status["error"] = str(exc)
        write_result(manifest, status)
        raise


if __name__ == "__main__":
    main()
