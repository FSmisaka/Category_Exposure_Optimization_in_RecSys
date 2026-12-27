"""Train each KuaiRec backend once per log and evaluate all six policies on its scores."""

from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch

from src.config import MODELS
from src.config.common import TRAINING
from src.config.UpliftRec import FIT, LOG_SEEDS, TOP_K, WEIGHT_GRID
from src.data.diagnostics import record
from src.data.exposure import PRESETS
from src.models import MODEL_CLASSES
from src.models.mdp2 import fit_forest, source_dir
from src.models.UpliftRec import UpliftRec
from src.train.data import TrainHistory, fit_vocab, prepare, vocab_sizes
from src.train.runtime import atomic_target, device_for, write_result
from src.train.trainer import train_one

from .kuairec_report import fingerprint, prepare_protocol
from .mdp2_ranking import evaluate, training_arrays, verify_lists
from .user_pool import base_scores


def _save(path, **arrays):
    with atomic_target(path) as tmp:
        np.savez_compressed(tmp, **arrays)


def _pool_info(pool):
    sizes = (pool.ids >= 0).sum(1)
    return dict(sha256=pool.fingerprint(), users=len(sizes), minimum=int(sizes.min()),
                median=float(np.median(sizes)), maximum=int(sizes.max()))


def _policies(protocol, train, dest, source, forest_options):
    """Fit response curves, MeanShare and both forests once for all backends."""
    order, arrays = training_arrays(protocol, train)
    response = UpliftRec.fit_log(train, TOP_K, protocol.catalog, protocol.preferences,
                                 category_groups=protocol.mapping, **FIT)
    # Align the response rows with the forest columns even for an inactive first tag.
    index = response.categories.get_indexer(order)
    if (index < 0).any():
        raise ValueError("Response and forest groups differ")
    users = np.union1d(protocol.pools["validation"].user, protocol.pools["test"].user)
    rates = np.stack([response.estimate_response(uid)[0][index] for uid in users])
    supported = float(np.isfinite(rates[:, :, 1:]).mean())
    curves = {}
    for name, pool in protocol.pools.items():
        groups = response.candidate_groups(pool.ids)
        groups = np.where(groups < 0, -1, np.argsort(index)[groups])
        curves[name] = rates[np.searchsorted(users, pool.user)], groups
    _save(dest / "response.npz", user=users, rates=rates, groups=order)

    targets = {"mean": np.tile(arrays[1].mean(0), (len(protocol.users), 1))}
    for method in ("NL", "FC"):
        targets[method] = fit_forest(
            *arrays, method=method, source_dir=source,
            output_dir=dest / "forests" / method, **forest_options,
        )
    _save(dest / "targets.npz", user=protocol.users.to_numpy(), groups=order, **targets)
    return curves, targets, supported


def _backend(protocol, train, validation, curves, targets, model, folder, device,
             params, vocab, history, prepared):
    config = MODELS[model]
    length = config.history_length
    if length not in prepared:
        prepared[length] = tuple(prepare(frame, vocab, TOP_K, length, history)
                                 for frame in (train, validation))
    weights, fit = train_one(model, *prepared[length], vocab, params, device)
    if not np.isfinite(fit["validation_log_loss"]):
        raise ValueError(f"No finite checkpoint for {model}")
    checkpoint = folder / "best.pt"
    with atomic_target(checkpoint) as tmp:
        torch.save(dict(model=model, state_dict=weights, vocab=vocab, best_epoch=fit["best_epoch"],
                        model_config=config.architecture, training_config=params), tmp)

    # As in the archived runs, score both pools on CPU from the best frozen state.
    net = MODEL_CLASSES[model](vocab_sizes(vocab), **config.architecture).eval()
    net.load_state_dict(weights)
    scores = {name: base_scores(model, net, pool, vocab, protocol.catalog, history)
              for name, pool in protocol.pools.items()}
    _save(folder / "scores.npz", **scores)
    rows, paired, selected, grid = evaluate(protocol.pools, scores, curves, protocol.users, targets)
    test = protocol.pools["test"]
    verify_lists(test, selected, paired)
    _save(folder / "selected.npz", user=test.user, **selected)
    _save(folder / "paired.npz", user=test.user, **paired)
    oov = ~np.isin(test.ids[test.ids >= 0], vocab["video_id"])
    top_oov = ~np.isin(selected["baseline"], vocab["video_id"])
    write_result(folder / "metrics.json", dict(
        checkpoint_sha256=fingerprint(checkpoint), fit=fit, validation=grid, test=rows,
        unseen_candidates=float(oov.mean()), unseen_baseline_top10=float(top_oov.mean()),
    ))
    return rows, paired


def run(data: Path, output: Path, split: str, *, seeds=LOG_SEEDS, models=tuple(MODELS),
        exposures=tuple(PRESETS), device="cpu", demo=False) -> pd.DataFrame:
    """Run one protocol from raw CSVs in a fresh directory, returning scores ×1,000."""
    data, output = Path(data), Path(output)
    seeds, models, exposures = tuple(seeds), tuple(models), tuple(exposures)
    if (any(not values or len(set(values)) != len(values) for values in (seeds, models, exposures))
            or any(not isinstance(s, int) or s < 0 for s in seeds)
            or set(models).difference(MODELS) or set(exposures).difference(PRESETS)):
        raise ValueError("Use distinct nonnegative seeds, known backends and logging policies")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use a fresh protocol output directory: {output}")
    device = device_for(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    params = dict(TRAINING)
    forest_options = dict(trees=10, depth=2, seed=42, min_size=1)
    if demo:
        params["epochs"] = 1
        forest_options.update(trees=1, depth=1)
    torch.set_num_threads(params["cpu_threads"])
    print(f"Preparing KuaiRec {split} from {data}", flush=True)
    protocol = prepare_protocol(data, split, demo=demo)
    source = source_dir()
    output.mkdir(parents=True, exist_ok=True)
    write_result(output / "protocol.json", dict(
        **protocol.metadata, seeds=seeds, models=models, exposures=exposures,
        device=str(device), training=params, forest=forest_options, uplift=FIT, grid=WEIGHT_GRID,
        pools={name: _pool_info(p) for name, p in protocol.pools.items()},
        runtime=dict(python=platform.python_version(), numpy=np.__version__,
                     torch=torch.__version__, pandas=pd.__version__, cuda=torch.version.cuda,
                     device_name=torch.cuda.get_device_name(device) if device.type == "cuda"
                     else platform.machine()),
    ))
    for name, pool in protocol.pools.items():
        _save(output / f"{name}_pool.npz", **vars(pool))

    runs, viewers = [], []
    for seed in seeds:
        conditions = {}
        for exposure in exposures:
            dest = output / str(seed) / exposure
            print(f"{split}/{seed}/{exposure}: logging and fitting rerankers", flush=True)
            train, validation = protocol.log(seed, exposure)
            # Preserve all eight training fields, including ordering, without object arrays.
            _save(dest / "training.npz", **{
                key: column.to_numpy(dtype=str) if key == "category_id" else column.to_numpy()
                for key, column in train.items()
            })
            curves, targets, supported = _policies(protocol, train, dest, source, forest_options)
            record(output, split, seed, exposure, protocol, train, supported)
            conditions[exposure] = dict(support_fraction=supported, training_displays=len(train),
                                        validation_displays=len(validation),
                                        training_sha256=fingerprint(dest / "training.npz"))
            write_result(output / str(seed) / "environment.json", dict(seed=seed, logs=conditions))
            vocab = fit_vocab(train)
            history = TrainHistory(train, vocab["video_id"])
            prepared = {}
            for model in models:
                print(f"{split}/{seed}/{exposure}/{model}", flush=True)
                rows, paired = _backend(protocol, train, validation, curves, targets, model,
                                        dest / model, device, params, vocab, history, prepared)
                for row in rows:
                    method = row["method"]
                    keys = dict(seed=seed, exposure=exposure, model=model, method=method)
                    runs.append(dict(**keys, alpha=row["alpha"], Recall=1000 * row["recall10"],
                                     NDCG=1000 * row["ndcg10"]))
                    viewers.append(pd.DataFrame(dict(
                        **keys, user_id=protocol.pools["test"].user,
                        Recall=1000 * paired[method][0], NDCG=1000 * paired[method][1],
                    )))
    results = pd.DataFrame(runs)
    with atomic_target(output / "users_x1000.csv.gz") as tmp:
        pd.concat(viewers, ignore_index=True).to_csv(tmp, index=False)
    with atomic_target(output / "results_x1000.csv") as tmp:
        results.to_csv(tmp, index=False)
    return results
