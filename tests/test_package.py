"""F3 checks: bundled data, logging diagnostics and a truly offline reference run."""

from pathlib import Path
import json
import os
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

import main
from src.config.UpliftRec import LOG_SEEDS, TOP_K
from src.data.demo import FILES, generate, unpack
from src.data.diagnostics import POLICIES, collect, record, support
from src.evaluation.kuairec_report import prepare_protocol


class PackageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_demo_is_regenerable(self):
        path = unpack(self.root / "demo")
        generate(self.root / "regenerated")
        for name in FILES:
            saved = pd.read_csv(path / name)
            generated = pd.read_csv(self.root / "regenerated" / (name + ".gz"))
            pd.testing.assert_frame_equal(saved, generated)

    def test_same_pool_diagnostics(self):
        path = unpack(self.root / "demo")
        p = prepare_protocol(path, "main", demo=True)
        rows = {}
        for policy in POLICIES:
            train, _ = p.log(LOG_SEEDS[0], policy)
            rows[policy] = train.video_id.to_numpy().reshape(-1, TOP_K)
            record(self.root, "main", LOG_SEEDS[0], policy, p, train, support(p, train))
        collect(self.root)
        logs = self.root / "logging"
        stats = pd.read_csv(logs / "exposure.csv")
        self.assertTrue(stats.familiar_3.le(stats.familiar_5).all())
        self.assertTrue(stats.popular_10.le(stats.popular_20).all())
        overlap = pd.read_csv(logs / "overlap.csv").set_index("pair")
        expected = np.mean([len(set(a) & set(b)) for a, b in zip(rows["uniform"], rows["preference"])])
        self.assertAlmostEqual(expected, overlap.loc["U vs P", "shared"])

    def test_offline_reference(self):
        out = self.root / "paper"
        with patch("sys.argv", ["main.py", "reference", "--output", str(out)]), \
                patch("src.models.mdp2.upstream.urlopen", side_effect=AssertionError("No network")):
            main.main()
        self.assertEqual(json.loads((out / "run.json").read_text())["status"], "complete")
        for file in out.rglob("*.md"):
            for relative in re.findall(r"\]\(([^)]+)\)", file.read_text(encoding="utf-8")):
                self.assertTrue((file.parent / relative.strip("<>")).is_file(), relative)
        for num in range(1, 15):
            if num in (5, 13, 14):
                name = {5: "synthetic", 13: "synthetic_contrasts", 14: "gradient"}[num]
                self.assertTrue((out / "simulation" / f"{name}.csv").exists())
            else:
                self.assertTrue(list(out.rglob(f"table{num}_*.csv")), num)
        self.assertTrue((out / "poster_pool.png").is_file())
        with self.assertRaises(FileExistsError):
            main.output_dir("reference", out)
