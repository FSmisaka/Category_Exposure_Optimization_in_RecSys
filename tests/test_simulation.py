"""Small, offline checks for the five-group simulations in V3."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.config.UpliftRec import WEIGHT_GRID
from src.simulation.design import Design, generate, ideal_mix, outcomes, probability
from src.simulation.evaluate import evaluate, oracle
from src.simulation.fit import fit_rates
from src.simulation.report import validate_runs
from src.simulation.run import reference


class DesignTests(unittest.TestCase):
    def test_shared_assignments_and_permutations(self):
        design = Design(users=16, lists=3)
        draws = generate(71, design)
        np.testing.assert_array_equal(draws.counts.sum(axis=1), 10)
        np.testing.assert_allclose(draws.allocation_prob.sum(axis=1), 1.)
        np.testing.assert_array_equal(draws.counts, generate(71, design).counts)
        for permutation in draws.permutations:
            np.testing.assert_array_equal(np.sort(permutation[:8]), np.arange(8))
            np.testing.assert_array_equal(np.sort(permutation[8:]), np.arange(8, 16))
        for strength in (None, 0., .5, 1.):
            p, hits = outcomes(draws, strength)
            for i, g in np.ndindex(draws.counts.shape):
                uniforms = draws.uniform[i, g, :draws.counts[i, g]]
                self.assertEqual(hits[i, g], (uniforms < p[i, g]).sum())

    def test_known_responses_and_optimum(self):
        favorite = np.eye(5)
        k = np.full((5, 5), 2)
        slopes = probability(k, favorite, None)
        np.testing.assert_allclose(slopes.diagonal(), .48 + .032)
        np.testing.assert_allclose(slopes[favorite == 0], .48 - .022)
        np.testing.assert_allclose(ideal_mix(favorite, 0), .2)
        np.testing.assert_allclose(ideal_mix(favorite, 1), .1 + .5 * favorite)
        np.testing.assert_allclose(probability(k, favorite, 0), .65)
        np.testing.assert_allclose(probability(k, favorite, 1), .65 - .42 * (.4**2 + 4 * .1**2))
        quality = np.zeros((5, 5, 10))
        np.testing.assert_allclose(oracle(quality, favorite, 1), 10 * .65)
        np.testing.assert_allclose(oracle(quality, favorite, None), 10 * (.48 + 9 * .032))

    def test_shuffled_tuning_excludes_test_viewers(self):
        design = Design(users=40, lists=10, shuffles=4)
        draws = generate(103, design)
        rates = fit_rates(draws, outcomes(draws, .75)[1], design)
        targets = {"NL": draws.profiles, "FC": np.roll(draws.profiles, 1, axis=1)}
        results = evaluate(draws, .75, rates, targets)
        half = design.users // 2
        quality = draws.quality.copy()
        quality[half:] *= -1
        changed = evaluate(replace(draws, quality=quality), .75, rates, targets)
        np.testing.assert_array_equal(results["validation"], changed["validation"])
        self.assertEqual(results["alpha"], changed["alpha"])
        self.assertEqual(results["alpha"][0], 0.)
        self.assertFalse(np.array_equal(results["test"], changed["test"]))

        # Independently enumerate each validation permutation, then select once.
        curves = []
        for order in draws.permutations:
            permuted = dict(targets, NL=targets["NL"][order])
            single = evaluate(draws, .75, rates, permuted)
            curves.append(single["validation"][single["methods"].index("NL")])
        expected = np.mean(curves, axis=0)
        j = results["methods"].index("NL_perm")
        np.testing.assert_allclose(results["validation"][j], expected)
        self.assertEqual(results["alpha"][j], WEIGHT_GRID[expected.argmax()])

    def test_unshuffled_methods_match_original_seed(self):
        # Exercises the full-size generator, IPW estimator, grid and quality ranking
        # without depending on the external CTL files or fitting a forest.
        design = Design()
        draws = generate(42, design)
        hits = outcomes(draws, None)[1]
        rates = fit_rates(draws, hits, design)
        mean = np.broadcast_to((draws.counts / 10).mean(axis=0), draws.profiles.shape)
        values = evaluate(draws, None, rates, {"mean": mean})
        path = Path(__file__).resolve().parents[1] / "reports/simulation/synthetic_runs.csv"
        runs = pd.read_csv(path)
        expected = runs[(runs.seed == 42) & (runs.world == "slope")].set_index("method")
        actual = values["test"].mean(axis=1)
        np.testing.assert_allclose(actual, expected.loc[values["methods"], "expected_hits"],
                                   rtol=0, atol=1e-12)


class ReferenceTests(unittest.TestCase):
    def test_archived_results_and_contrasts(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            reference(output)
            worlds = pd.read_csv(output / "synthetic_runs.csv")
            gradient = pd.read_csv(output / "gradient_runs.csv")
            paired = pd.read_csv(output / "synthetic_contrasts.csv")
            summary = pd.read_csv(output / "gradient.csv")
            self.assertEqual((len(worlds), len(gradient)), (60, 200))
            for method in ("NL", "FC"):
                self.assertTrue((paired[f"slope_ehg_vs_{method}"] > 0).all())
                self.assertTrue((paired[f"joint_ehg_vs_{method}"] < 0).all())
                np.testing.assert_allclose(summary[f"{method}_vs_{method}_perm"],
                                           summary[method] - summary[method + "_perm"])
            self.assertTrue((output / "kuairec_personalization_v3.pdf").read_bytes().startswith(b"%PDF"))
            with self.assertRaises(ValueError):
                validate_runs(worlds.iloc[:-1], gradient, Design())
            with self.assertRaises(ValueError):
                validate_runs(worlds, pd.concat([gradient, gradient.head(1)]), Design())


if __name__ == "__main__":
    unittest.main()
