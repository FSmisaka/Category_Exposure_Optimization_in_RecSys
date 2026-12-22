"""Continuous-treatment interface to the unmodified MDP² Forest snapshot."""
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

# The two modules use relative imports. Pin their helpers too and ignore CRLF.
SUFFIX = {"NL": "Nl_Weigh", "FC": "FC"}
UTIL = "7fb7ef9dbc815a3921ec3abdb04e8cae9e3dfa2e3fce1b9456fd2d335a47d844"
HASHES = {
    "__init__.py": sha256(b"").hexdigest(),
    "CTL_MT_testNl_Weigh.py": "1b1222a4f40526a2a8ec588168b3d22817b261b9e15cbaef481710cdd156afa9",
    "CTL_MT_testFC.py": "9c2b3df87859af52aed06ffcb5cd20c47f3c7a1090deaa36d9f6547edb539c6b",
    "ct_util_MT_testNl_Weigh.py": UTIL,
    "ct_util_MT_testFC.py": UTIL,
}


def _verified_bytes(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != HASHES[path.name]:
        raise ValueError(f"MDP² source SHA-256 mismatch: {path}")
    return data


def verify_source(source_dir):
    for filename in HASHES:
        _verified_bytes(Path(source_dir) / "CTL" / filename)
    return dict(HASHES)


def _load_tree(source_dir, method):
    """Execute exactly the bytes checked above, without importing CTL from sys.path."""
    if method not in SUFFIX:
        raise ValueError("method must be NL or FC")
    for prefix in ("ct_util_MT_test", "CTL_MT_test"):
        name = prefix + SUFFIX[method]
        path = Path(source_dir) / "CTL" / (name + ".py")
        data = _verified_bytes(path)
        private_name = f"{__package__}.{name}"
        if private_name not in sys.modules:
            mod = ModuleType(private_name)
            mod.__file__ = str(path)
            mod.__package__ = __package__
            exec(compile(data, str(path), "exec"), mod.__dict__)
            sys.modules[private_name] = mod
    return sys.modules[private_name].CausalTree


def validate_policy(policy, shape):
    policy = np.asarray(policy, dtype=float)
    if policy.shape != shape or policy.ndim != 2:
        raise ValueError(f"Policy shape {policy.shape}, expected {shape}")
    valid = (np.isfinite(policy) & (policy >= 0)).all(axis=1)
    valid &= np.isclose(policy.sum(axis=1), 1, atol=1e-10, rtol=0)
    if not valid.all():
        raise ValueError(f"Invalid policy at rows {np.flatnonzero(~valid)[:10].tolist()}")
    return policy


def policy_matrix(policies, k):
    output = np.zeros((len(policies), k))
    for i, policy in enumerate(policies):
        if not isinstance(policy, dict):
            raise ValueError(f"Expected a policy dictionary at row {i}")
        for key, value in policy.items():
            if not isinstance(key, (int, np.integer)) or not 0 <= key < k:
                raise ValueError(f"Invalid category index {key}")
            output[i, key] = value
    return validate_policy(output, output.shape)


class _Diagnostics:
    """Observe node support and objective failures without changing RNG calls."""

    def fit_r(self, rows, labels, treatment, *args, **kwargs):
        self.support.append(
            {
                "rows": len(rows),
                "unique_doses": [len(np.unique(t)) for t in treatment.T],
                "zeros": (treatment == 0).sum(axis=0).tolist(),
                "ones": (treatment == 1).sum(axis=0).tolist(),
            }
        )
        return super().fit_r(rows, labels, treatment, *args, **kwargs)

    def objective_cont(self, *args, **kwargs):
        self.objective_calls += 1
        result = super().objective_cont(*args, **kwargs)
        if not np.isfinite(result[1]):
            self.invalid_objectives += 1
        return result


class AuthorTree:
    """Preserve author splitting, category search and policy inheritance."""

    def __init__(self, method, source_dir, *, seed=42, depth=2, min_size=1):
        self.original = _load_tree(source_dir, method)
        self.params = dict(
            seed=seed,
            cont=True,
            max_depth=depth,
            split_size=0.2,
            min_size=min_size,
            weight=0.5,
            quantile=True,
            weight_pick=True,
            honest=False,
            val_honest=False,
        )

    def fit(self, X, T, Y):
        X, T, Y = (np.asarray(x, dtype=np.float64) for x in (X, T, Y))
        if X.ndim != 2 or T.ndim != 2 or not len(X) or Y.shape != (len(X),):
            raise ValueError("Expected nonempty X[n,d], T[n,k], Y[n]")
        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError("Non-finite feature or outcome")
        self.k = T.shape[1]
        self.features = X.shape[1]
        validate_policy(T, (len(X), self.k))

        class ObservedTree(_Diagnostics, self.original):
            pass

        tree = self.tree = ObservedTree(tnums=self.k, **self.params)
        tree.support = []
        tree.objective_calls = tree.invalid_objectives = 0
        tree.fit(X, Y, T)  # author argument order
        # Check even leaves that no evaluation user visits.
        pending = [tree.root]
        leaves = []
        nodes = 0
        while pending:
            node = pending.pop()
            nodes += 1
            if node.leaf:
                leaves.append(node.treat_split)
            else:
                pending.extend((node.true_branch, node.false_branch))
        policy_matrix(leaves, self.k)
        self.summary = dict(
            source_class=self.original.__module__.split(".")[-1] + ".CausalTree",
            params=dict(tnums=self.k, **self.params),
            nodes=nodes,
            leaves=len(leaves),
            objective_calls=tree.objective_calls,
            invalid_objectives=tree.invalid_objectives,
            node_support=tree.support,
            fallback_count=0,
        )
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.features or not np.isfinite(X).all():
            raise ValueError("Check evaluation feature dimensions and values")
        _, policies = self.tree.predict(X)
        return validate_policy(policy_matrix(policies, self.k), (len(X), self.k))
