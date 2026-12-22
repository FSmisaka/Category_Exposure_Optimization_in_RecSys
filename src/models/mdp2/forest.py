"""One complete-pool author tree per seed. Checkpoints store predictions, not pickles."""
import hashlib
import json
import platform
from pathlib import Path
import traceback

import numpy as np
import scipy
import sklearn

from .adapter import AuthorTree, validate_policy, verify_source


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path, policy):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, policy=policy)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fingerprint(a):
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def seeds_for(seed, trees):
    seeds = np.random.SeedSequence(seed).generate_state(trees).tolist()
    if not seeds or len(set(seeds)) != trees:
        raise ValueError("Forest requires at least one tree and distinct seeds")
    return seeds


def fit_forest(
    X, T, Y, Xeval, *, method, source_dir, output_dir, trees=10, depth=2, min_size=1, seed=42
):
    """Fit NL or FC and return mean shares for the ordered Xeval rows.

    Use a distinct output directory per method and experiment. Failed trees are
    retried with the same seed. A corrupt or stale completed checkpoint is an error.
    """
    X, T, Y, Xeval = (np.asarray(a, dtype=np.float64) for a in (X, T, Y, Xeval))
    if method not in ("NL", "FC") or T.ndim != 2 or Xeval.ndim != 2 or not len(Xeval):
        raise ValueError("Expected NL or FC, T[n,k] and nonempty Xeval[m,d]")
    shape = (len(Xeval), T.shape[1])
    root = Path(output_dir)
    seeds = seeds_for(seed, trees)
    spec = dict(
        method=method,
        trees=trees,
        max_depth=depth,
        min_size=min_size,
        seed=seed,
        tree_seeds=seeds,
        split_size=0.2,
        weight=0.5,
        bootstrap=False,
        source=verify_source(source_dir),
        runtime=[platform.python_version(), np.__version__, scipy.__version__, sklearn.__version__],
        inputs={k: _fingerprint(v) for k, v in dict(X=X, T=T, Y=Y, Xeval=Xeval).items()},
        adapter_sha256=hashlib.sha256(
            Path(__file__).with_name("adapter.py").read_bytes()
        ).hexdigest(),
    )
    root.mkdir(exist_ok=True, parents=True)
    info = root / "spec.json"
    if info.exists():
        if _read(info) != spec:
            raise ValueError(f"Different forest inputs/configuration at {root}")
    elif any(root.glob("tree_*")):
        raise ValueError(f"Missing checkpoint metadata at {root}")
    else:
        _write(info, spec)
    manifest = root / "manifest.json"
    predictions = []
    state = np.random.get_state()
    status = dict(method=method, expected_trees=trees, fallback_count=0)
    _write(manifest, dict(status, status="running"))
    try:
        for i, tree_seed in enumerate(seeds):
            meta = root / f"tree_{i:03d}.json"
            path = meta.with_suffix(".npz")
            record = _read(meta) if meta.exists() else {}
            if record.get("status") == "completed":
                if (
                    record["seed"] != tree_seed
                    or record["index"] != i
                    or record["prediction_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
                ):
                    raise ValueError(f"Checkpoint mismatch at {path}")
                with np.load(path, allow_pickle=False) as z:
                    policy = validate_policy(z["policy"], shape)
            else:
                tree = AuthorTree(
                    method, source_dir, seed=tree_seed, depth=depth, min_size=min_size
                )
                policy = tree.fit(X, T, Y).predict(Xeval)
                _write(
                    meta,
                    dict(
                        status="completed",
                        index=i,
                        seed=tree_seed,
                        prediction_sha256=_save(path, policy),
                        summary=tree.summary,
                    ),
                )
            predictions.append(policy)
        mean = validate_policy(np.mean(predictions, axis=0), shape)
        digest = _save(root / "forest_prediction.npz", mean)
        _write(
            manifest,
            dict(status, status="completed", completed_trees=trees, prediction_sha256=digest),
        )
        return mean
    except Exception:
        _write(
            manifest,
            dict(
                status,
                status="failed",
                completed_trees=len(predictions),
                index=i,
                seed=tree_seed,
                error=traceback.format_exc(),
            ),
        )
        raise
    finally:
        # CausalTree uses np.random.seed; do not perturb downstream callers.
        np.random.set_state(state)
