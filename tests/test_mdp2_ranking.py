"""Ranking invariants, validation isolation and independent ID-based verification."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.evaluation.mdp2_ranking import (
    choose_weight,
    evaluate_targets,
    guided_positions,
    quota_positions,
)
from src.evaluation.mdp2_summary import reconstruct, summarize
from src.evaluation.user_pool import Pool


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.groups = np.array([[0] * 10 + [1, 2, -1]])
        self.scores = np.array([[0.5] * 10 + [0.49, 0.48, -np.inf]])
        self.target = np.array([[0.0, 1.0, 0.0, 0.0, 0.0]])

    def test_ties_and_capacity(self):
        base = guided_positions(self.scores, self.groups, self.target, 0.0)
        np.testing.assert_array_equal(base[0], np.arange(10))
        # Once group 1 is exhausted, both other available groups get seats.
        quota = quota_positions(self.groups, self.target)
        np.testing.assert_array_equal(quota[0], [*range(8), 10, 11])
        with self.assertRaises(ValueError):
            quota_positions(self.groups[:, :8], self.target)
        rows = [dict(ndcg10=1.0, alpha=a) for a in (1.0, 0.1, 0.0)]
        self.assertEqual(choose_weight(rows), 0.0)

    def test_selection_uses_validation_only(self):
        def replay(test):
            def pool(reward):
                return Pool(
                    np.array([5]),
                    np.array([0]),
                    np.array([[*range(12), -1]]),
                    np.array([[*reward, -1]]),
                )

            pools = {"validation": pool([0] * 10 + [1, 0]), "test": pool(test)}
            return evaluate_targets(
                pools,
                dict.fromkeys(pools, self.scores),
                dict.fromkeys(pools, self.groups),
                pd.Index([5]),
                {"NL": self.target},
            )

        a = replay([1] * 10 + [0, 0])
        b = replay([0] * 10 + [1, 0])
        self.assertGreater(a[0][0]["alpha"], 0)
        self.assertEqual(a[0][0]["alpha"], b[0][0]["alpha"])
        np.testing.assert_array_equal(a[2]["NL_guided"], b[2]["NL_guided"])
        self.assertNotEqual(a[0][0]["ndcg10"], b[0][0]["ndcg10"])

    def test_list_verifier(self):
        ids = np.array([[*range(12), -1]])
        reward = np.array([[1] + [0] * 9 + [1, 0, -1]])
        scores, shares = reconstruct(ids, reward, ids[:, :10], self.groups)
        self.assertEqual(scores[0, 0], 0.5)
        self.assertAlmostEqual(scores[1, 0], 1 / (1 + 1 / np.log2(3)))
        self.assertEqual(shares[0, 0], 1.0)
        for bad in (0, 99, -1):
            with self.assertRaises(ValueError):
                reconstruct(ids, reward, np.array([[*range(9), bad]]), self.groups)

    def test_no_partial_summary(self):
        with TemporaryDirectory() as path:
            (Path(path) / "manifest.json").write_text('{"runs":{"42/uniform/dcn":"pending"}}')
            with self.assertRaisesRegex(ValueError, "incomplete"):
                summarize(Path(path))
