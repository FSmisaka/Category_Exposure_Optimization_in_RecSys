"""Check the ordering of the four cells and the paired user resampling."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

# Big replay scripts are also copied to a standalone directory by replay.sh.
scripts = Path(__file__).resolve().parents[1] / "reports" / "kuairec_big"
with patch.object(sys, "path", [str(scripts), *sys.path]):
    from cross_fc import contrasts, summarize


class CrossedFCTests(unittest.TestCase):
    def test_swap_one_component_at_a_time(self):
        for matrix, backend, forest, interaction in [
            ([[8, 8], [2, 2]], 6, 0, 0),
            ([[8, 2], [8, 2]], 0, 6, 0),
            ([[9, 4], [2, 1]], 5, 3, 4),
        ]:
            effects = contrasts(np.array(matrix))
            self.assertEqual(effects["backbone_drop"], backend)
            self.assertEqual(effects["fc_drop"], forest)
            self.assertEqual(effects["total_drop"], backend + forest)
            self.assertEqual(effects["interaction"], interaction)

    def test_pairs_stay_together_across_models_and_seeds(self):
        # Arbitrary user offsets cancel in every difference. Resampling each
        # cell independently would produce a nonzero interval width here.
        scores = np.broadcast_to([1., -5., 3., 20.], (2, 2, 2, 2, 4)).copy()
        scores[0, :, 0, :, :] += 3
        scores[1, :, 0, :, :] -= 1
        scores[:, 0, :, 0, :] += 4
        table = summarize(scores, [42, 71]).set_index("contrast")
        self.assertEqual(table.loc["backbone_drop", "seed_42"], 3)
        self.assertEqual(table.loc["backbone_drop", "seed_71"], -1)
        self.assertEqual(table.loc["fc_drop", "estimate"], 2)
        for field in ("estimate", "user_low", "user_high"):
            self.assertEqual(table.loc["total_drop", field], 3)
        self.assertEqual(table.loc["total_drop", "joint_low"], 1)
        self.assertEqual(table.loc["total_drop", "joint_high"], 5)
