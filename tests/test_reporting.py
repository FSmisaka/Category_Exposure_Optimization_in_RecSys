"""V3 offline result checks. No training, raw data or external forest dependency."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.reporting.results import reference, render


class ReportingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scores = self.root / "scores.csv"
        self.users = self.root / "users.csv.gz"
        self.report = self.root / "report"

    def fixture(self):
        # Two seeds, one backend, four viewers. For FC the first user's gain
        # changes from +9 to -5. Resampling the eight rows would give a different CI.
        rows = []
        methods = ["baseline", "mean_guided", "mtef", "ehg", "NL_guided", "FC_guided"]
        for seed in [11, 22]:
            for m in methods:
                gain = [0] * 4
                if m == "FC_guided":
                    gain = [9, 0, 4, 3] if seed == 11 else [-5, 0, 4, 3]
                if m == "mean_guided":
                    gain = [2] * 4
                for i, delta in enumerate(gain):
                    rows.append([seed, "uniform", "sasrec", m, i, 20 + delta, 800 + delta])
        users = pd.DataFrame(rows, columns=[
            "seed", "exposure", "model", "method", "user_id", "Recall", "NDCG",
        ])
        users.to_csv(self.users, index=False)
        runs = users.groupby(["seed", "exposure", "model", "method"], as_index=False)[
            ["Recall", "NDCG"]
        ].mean()
        runs["alpha"] = np.where(runs.method.isin(["mean_guided", "FC_guided"]), .1, 0)
        runs.sample(frac=1, random_state=21).to_csv(self.scores, index=False)
        return runs, users

    def test_reference_and_combined_figure(self):
        reference(self.report)
        t3 = pd.read_csv(self.report / "main/table3_main.csv").set_index("method")
        t4 = pd.read_csv(self.report / "cold/table4_cold.csv").set_index("metric")
        t7 = pd.read_csv(self.report / "table7_intervals.csv")
        t8 = pd.read_csv(self.report / "main/table8_backends.csv")
        t9 = pd.read_csv(self.report / "cold/table9_backends.csv")
        t12 = pd.read_csv(self.report / "table12_meanshare.csv")
        wins = pd.read_csv(self.report / "figure5_wins.csv")
        self.assertEqual((len(t8), len(t9), len(t7), len(t12), len(wins)), (38, 38, 8, 8, 16))
        self.assertEqual(wins.model.iloc[0], "wide_deep")
        self.assertEqual(wins[wins.split == "main"].FC.sum(), 79)
        self.assertEqual(t7.zero_alpha.tolist(), [23, 39, 17, 22, 18, 27, 24, 22])
        self.assertAlmostEqual(t3.loc["FC", "NDCG_all"], 5.753, places=3)
        self.assertAlmostEqual(t4.loc["NDCG", "MeanShare"], 1.314, places=3)
        # Direct contrast from unrounded scores, not the difference of printed gains.
        fc = t12[(t12.split == "main") & (t12.method == "FC")].iloc[0]
        self.assertAlmostEqual(fc.vs_MeanShare, 3.782, places=3)
        self.assertEqual(fc.seed_wins, 5)
        self.assertTrue((self.report / "figure5_wins.pdf").read_bytes().startswith(b"%PDF"))
        self.assertIn("存档", (self.report / "tables.md").read_text(encoding="utf-8"))

    def test_bootstrap_averages_conditions_within_viewer(self):
        self.fixture()
        render(self.scores, self.report, "cold", self.users)
        t7 = pd.read_csv(self.report / "table7_intervals.csv").set_index("method")
        fc = t7.loc["FC"]
        self.assertEqual(fc.NDCG, 2.25)
        self.assertEqual(fc.fits, 2)
        rng = np.random.default_rng(42)
        draws = rng.multinomial(4, [.25] * 4, 5000) @ [2, 0, 4, 3] / 4
        np.testing.assert_allclose([fc.NDCG_lo, fc.NDCG_hi], np.quantile(draws, [.025, .975]))
        target = pd.read_csv(self.report / "table12_meanshare.csv").set_index("method")
        self.assertEqual(target.loc["FC", "seed_wins"], 1)

    def test_absent_users_leave_bounds_empty(self):
        self.fixture()
        render(self.scores, self.report, "main")
        t7 = pd.read_csv(self.report / "table7_intervals.csv")
        self.assertTrue(t7.filter(regex="_(lo|hi)$").isna().all().all())

    def test_reject_invalid_pairs_and_unmatched_viewers(self):
        runs, users = self.fixture()
        changed = runs.copy()
        changed.loc[changed.method == "mtef", "NDCG"] += 1
        for data in [changed, runs.iloc[:-1], pd.concat([runs, runs.iloc[:1]])]:
            with self.subTest(n=len(data)), self.assertRaises(ValueError):
                data.to_csv(self.scores, index=False)
                render(self.scores, self.report, "main")
        runs.to_csv(self.scores, index=False)
        users.loc[0, "user_id"] = 99
        users.to_csv(self.users, index=False)
        with self.assertRaisesRegex(ValueError, "same test users"):
            render(self.scores, self.report, "main", self.users)
        users.loc[0, ["user_id", "Recall"]] = [0, 0]
        users.to_csv(self.users, index=False)
        with self.assertRaisesRegex(ValueError, "User means"):
            render(self.scores, self.report, "main", self.users)
