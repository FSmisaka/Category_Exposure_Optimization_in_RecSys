"""Small deterministic checks. Set MDP2_SOURCE_DIR to the external repository root."""
import importlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.models.mdp2 import AuthorTree, fit_forest, verify_source
from src.models.mdp2.adapter import policy_matrix
from src.models.mdp2.forest import seeds_for

LOCAL = Path(__file__).resolve().parents[1] / "data/mdpp"
SOURCE = os.getenv("MDP2_SOURCE_DIR") or (str(LOCAL) if (LOCAL / "CTL").is_dir() else None)


class PolicyTests(unittest.TestCase):
    def test_fixed_order_and_no_repair(self):
        np.testing.assert_array_equal(policy_matrix([{2: 0.7, 0: 0.3}], 3), [[0.3, 0, 0.7]])
        for policy in [{0: 0.7}, {2: 1}, {0: -1, 1: 2}, {1: np.nan}, -np.inf]:
            with self.subTest(value=policy), self.assertRaises(ValueError):
                policy_matrix([policy], 2)

    def test_distinct_seeds(self):
        self.assertEqual(seeds_for(42, 3), [3444837047, 2669555309, 2046530742])
        with self.assertRaises(ValueError):
            seeds_for(42, 0)

    def test_wrong_source_fails_before_import(self):
        with TemporaryDirectory() as directory:
            ctl = Path(directory) / "CTL"
            ctl.mkdir()
            (ctl / "__init__.py").write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_source(directory)


@unittest.skipUnless(SOURCE, "Set MDP2_SOURCE_DIR to check the original NL and FC classes")
class AuthorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_source(SOURCE)
        rng = np.random.default_rng(924)
        cls.X = rng.normal(size=(700, 3))
        cls.T = rng.dirichlet(np.ones(5), 700)
        cls.Y = 0.5 + 0.3 * cls.T[:, 0] + 0.1 * cls.X[:, 0]

    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())

    def test_adapter_and_rng_match_direct_call(self):
        for method, module in [("NL", "CTL_MT_testNl_Weigh"), ("FC", "CTL_MT_testFC")]:
            with self.subTest(method=method), patch.object(sys, "path", [SOURCE, *sys.path]):
                original = importlib.import_module("CTL." + module)
                self.assertEqual(
                    Path(original.__file__).resolve().parent, Path(SOURCE).resolve() / "CTL"
                )
                np.random.seed(987)
                before = np.random.get_state()
                direct = original.CausalTree(
                    seed=231,
                    cont=True,
                    tnums=5,
                    max_depth=2,
                    min_size=2,
                    split_size=0.2,
                    weight=0.5,
                    quantile=True,
                    weight_pick=True,
                    honest=False,
                    val_honest=False,
                )
                direct.fit(self.X, self.Y, self.T)
                policies = direct.predict(self.X)[1]
                expected = [[p.get(j, 0) for j in range(5)] for p in policies]
                after = np.random.get_state()
                np.random.set_state(before)
                adapter = AuthorTree(method, SOURCE, seed=231, depth=2, min_size=2)
                actual = adapter.fit(self.X, self.T, self.Y).predict(self.X)
                np.testing.assert_array_equal(expected, actual)
                current = np.random.get_state()
                np.testing.assert_array_equal(after[1], current[1])
                self.assertEqual(after[2:], current[2:])

    def test_explicit_mean_restart_and_tampering(self):
        # This fixture checks averaging and restart, not KuaiRec performance.
        for method in ["NL", "FC"]:
            with self.subTest(method=method), TemporaryDirectory() as folder:
                settings = dict(
                    method=method,
                    source_dir=SOURCE,
                    output_dir=folder,
                    trees=3,
                    depth=1,
                    seed=925,
                    min_size=2,
                )

                def run(eval_x):
                    return fit_forest(self.X, self.T, self.Y, eval_x, **settings)

                x = self.X[:31]
                actual = run(x)
                preds = []
                for seed in seeds_for(925, 3):
                    model = AuthorTree(method, SOURCE, seed=seed, depth=1, min_size=2)
                    preds.append(model.fit(self.X, self.T, self.Y).predict(x))
                np.testing.assert_array_equal(actual, np.mean(preds, axis=0))
                with patch.object(
                    AuthorTree, "fit", side_effect=AssertionError("unexpected refit")
                ):
                    np.testing.assert_array_equal(actual, run(x))
                with self.assertRaisesRegex(ValueError, "Different forest"):
                    run(x[::-1])
                (Path(folder) / "tree_000.npz").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                    run(x)
                record = json.loads((Path(folder) / "manifest.json").read_text())
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["fallback_count"], 0)


if __name__ == "__main__":
    unittest.main()
