"""Stable order, validation isolation and independent checks of selected IDs."""

import unittest

import numpy as np
import pandas as pd

from src.config.UpliftRec import WEIGHT_GRID
from src.evaluation.mdp2_ranking import choose_weight, evaluate, verify_lists
from src.evaluation.user_pool import Pool


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([[*range(12), -1]])
        self.groups = np.array([[0] * 10 + [1, 2, -1]])
        self.scores = np.array([[0.5] * 10 + [0.49, 0.48, -np.inf]])
        self.target = np.array([[0.0, 1.0, 0.0, 0.0, 0.0]])
        self.users = pd.Index([5])

    def pool(self, labels):
        return Pool(self.users.to_numpy(), np.array([0]), self.ids, np.array([[*labels, -1]]))

    def replay(self, validation, test):
        pools = {"validation": self.pool(validation), "test": self.pool(test)}
        rates = np.full((1, 5, 11), np.nan)
        curves = dict.fromkeys(pools, (rates, self.groups))
        targets = dict.fromkeys(("mean", "NL", "FC"), self.target)
        return evaluate(pools, dict.fromkeys(pools, self.scores), curves, self.users, targets)

    def test_stable_ties_zero_weights_and_empty_pool_rewards(self):
        rows, paired, picks, grid = self.replay([0] * 12, [0] * 12)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(grid), 5)
        for row in rows:
            self.assertEqual(row["alpha"], 0)
            np.testing.assert_array_equal(picks[row["method"]][0], np.arange(10))
            np.testing.assert_array_equal(paired[row["method"]], np.zeros((2, 1)))
        trials = [dict(ndcg10=1.0, alpha=a) for a in (1.0, 0.1, 0.0)]
        self.assertEqual(choose_weight(trials), 0.0)

    def test_selection_uses_validation_only(self):
        validation = [0] * 10 + [1, 0]
        a = self.replay(validation, [1] * 10 + [0, 0])
        b = self.replay(validation, validation)
        self.assertEqual(a[3], b[3])
        for method, trials in a[3].items():
            self.assertEqual(tuple(t["alpha"] for t in trials), WEIGHT_GRID)
            np.testing.assert_array_equal(a[2][method], b[2][method])
        self.assertGreater(choose_weight(a[3]["NL_guided"]), 0)
        self.assertNotEqual(a[1]["NL_guided"][1, 0], b[1]["NL_guided"][1, 0])

    def test_list_verifier(self):
        pool = self.pool([1] + [0] * 9 + [1, 0])
        expected = {"test": np.array([[.5], [1 / (1 + 1 / np.log2(3))]])}
        verify_lists(pool, {"test": self.ids[:, :10]}, expected)
        for bad in (0, 99, -1):
            with self.assertRaises(ValueError):
                verify_lists(pool, {"test": np.array([[*range(9), bad]])}, expected)
