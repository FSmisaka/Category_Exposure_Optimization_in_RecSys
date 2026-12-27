"""Both KuaiRec protocols use the bundled synthetic CSVs without external services."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config.UpliftRec import TOP_K, WEIGHT_GRID
from src.data.demo import unpack
from src.evaluation.full import run
from src.evaluation.kuairec_report import prepare_protocol
from src.train.trainer import train_one


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = unpack(self.root / "raw")

    def test_main_disjoint_viewers_matched_logs_and_static_loss(self):
        p = prepare_protocol(self.raw, "main", demo=True)
        val, test = p.pools["validation"], p.pools["test"]
        self.assertFalse(np.intersect1d(val.user, test.user).size)
        train, loss = p.log(42, "uniform")
        alt, other_loss = p.log(42, "preference")
        pd.testing.assert_frame_equal(loss, other_loss)
        np.testing.assert_array_equal(loss.video_id.to_numpy(), val.ids.ravel())
        for field in ("slate_id", "user_id", "slate_timestamp_ms"):
            np.testing.assert_array_equal(train[field], alt[field])
        self.assertTrue((train.video_id != alt.video_id).any())
        self.assertEqual(train.groupby("slate_id").video_id.nunique().min(), TOP_K)

    def test_cold_chronology_and_logged_validation(self):
        p = prepare_protocol(self.raw, "cold", demo=True)
        train, loss = p.log(42, "uniform")
        val, test = p.pools["validation"], p.pools["test"]
        left, right = p.metadata["split_boundaries_ms"]
        self.assertLess(train.timestamp_ms.max(), left)
        self.assertGreaterEqual(loss.timestamp_ms.min(), left)
        self.assertLess(loss.timestamp_ms.max(), right)
        self.assertGreaterEqual(test.time.min(), right)
        self.assertEqual(loss.slate_id.min(), len(train) // TOP_K)
        self.assertLess(len(loss), (val.ids >= 0).sum())
        for row in test.ids:
            self.assertTrue((np.diff(row[row >= 0]) > 0).all())

    def test_fresh_output_and_release_guard(self):
        with self.assertRaises(FileExistsError):
            run(self.raw, self.raw, "main", demo=True)
        with self.assertRaisesRegex(ValueError, "KuaiRec 2.0"):
            prepare_protocol(self.raw, "main")

    def test_one_checkpoint_per_backend_and_paired_csv(self):
        # The separate forest tests exercise the pinned sources. Keep this test offline.
        def forest(x, treatment, y, users, **kwargs):
            return np.tile(treatment.mean(0), (len(users), 1))

        out = self.root / "output"
        with patch("src.evaluation.full.source_dir", return_value=self.root), \
                patch("src.evaluation.full.fit_forest", side_effect=forest) as forests, \
                patch("src.evaluation.full.train_one", wraps=train_one) as fit:
            results = run(self.raw, out, "main", demo=True, seeds=(42,),
                          models=("deepfm", "sasrec"), exposures=("uniform",))
        self.assertEqual(forests.call_count, 2)
        self.assertEqual(fit.call_count, 2)
        self.assertEqual(len(results), 12)
        keys = ["seed", "exposure", "model", "method"]
        viewers = pd.read_csv(out / "users_x1000.csv.gz")
        self.assertFalse(viewers.duplicated(keys + ["user_id"]).any())
        mean = viewers.groupby(keys, sort=False)[["Recall", "NDCG"]].mean()
        pd.testing.assert_frame_equal(mean, results.set_index(keys)[["Recall", "NDCG"]])
        for model in ("deepfm", "sasrec"):
            path = out / "42" / "uniform" / model
            report = json.loads((path / "metrics.json").read_text())
            self.assertEqual(len(report["validation"]), 5)
            for trials in report["validation"].values():
                self.assertEqual(tuple(t["alpha"] for t in trials), WEIGHT_GRID)
            with np.load(path / "paired.npz") as values:
                self.assertEqual(set(values.files), {"user", *results.method})
