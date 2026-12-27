"""Reproduce the response-mechanism and personalization experiments (V3 §§5.5–5.6)."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.UpliftRec import FIT, WEIGHT_GRID

from .design import (
    DEMO, DRAW_STREAM, FORESTS, GROUPS, SHUFFLE_STREAM, STRENGTHS, TOP_K, Design, generate,
    ideal_mix, outcomes,
)
from .report import SHUFFLED, write_report

ARCHIVE = Path(__file__).resolve().parents[2] / "reports" / "simulation"


def _output_dir(output):
    output = Path(output)
    if output.resolve() == ARCHIVE:
        raise ValueError("Choose an output directory separate from the reference inputs")
    output.mkdir(parents=True, exist_ok=True)
    return output


def run_seed(output: Path, seed: int, design: Design, source: Path):
    """One shared randomized log. Refit all estimators for each outcome model."""
    from .evaluate import evaluate
    from .fit import fit_rates, fit_targets

    draws = generate(seed, design)
    root = output / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "draws.npz", **vars(draws))
    rows = []
    for strength in (None, *STRENGTHS):
        name = "slope" if strength is None else f"joint_{strength:.2f}"
        print(f"Simulation  seed={seed}  {name}", flush=True)
        folder = root / name
        p, hits = outcomes(draws, strength)
        targets = fit_targets(draws, hits, design, source, folder)
        rates = fit_rates(draws, hits, design)
        results = evaluate(draws, strength, rates, targets)
        truth = {} if strength is None else {"ideal_mix": ideal_mix(draws.favorite, strength)}
        np.savez_compressed(folder / "evaluation.npz", probability=p, hits=hits,
                            rates=rates, **truth, **targets, **results)

        base = results["test"][0]
        for method, alpha, test in zip(results["methods"], results["alpha"], results["test"]):
            row = dict(seed=seed, world="slope" if strength is None else "joint",
                       strength=strength, method=method, alpha=alpha, base=base.mean(),
                       expected_hits=test.mean(), gain=(test - base).mean(),
                       oracle=results["oracle"].mean(), regret=(results["oracle"] - test).mean())
            if strength is not None and method in targets:
                gap = targets[method] - truth["ideal_mix"]
                row["target_tv"] = np.abs(gap[design.users // 2:]).sum(axis=1).mean() / 2
            rows.append(row)
    return rows


def run(output: Path, demo: bool = False):
    """Write tables and the two-panel figure to output, keeping all model checkpoints."""
    from src.models import mdp2

    output = _output_dir(output)
    design = DEMO if demo else Design()
    source = mdp2.source_dir()
    mode = "demo" if demo else "full"
    settings = dict(mode=mode, **asdict(design), groups=GROUPS, slots=TOP_K,
                    strengths=STRENGTHS, draw_stream=DRAW_STREAM, shuffle_stream=SHUFFLE_STREAM,
                    forest_seed=42, forest_depth=2, forests=FORESTS, uplift=FIT,
                    validation_users=design.users // 2, weights=WEIGHT_GRID)
    (output / "design.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    rows = []
    for seed in design.seeds:
        rows.extend(run_seed(output / mode, seed, design, source))
    # The joint eta=1 fit belongs in both experiments. Reuse its exact values.
    runs = pd.DataFrame(rows)
    worlds = runs[(runs.world.eq("slope") | runs.strength.eq(1))
                  & ~runs.method.isin(SHUFFLED)].copy()
    worlds["backend"] = "default"
    gradient = runs[runs.world.eq("joint")]
    write_report(worlds[["seed", "world", "backend", "method", "alpha", "expected_hits",
                         "gain", "oracle", "regret"]],
                 gradient[["seed", "strength", "method", "alpha", "gain", "base", "target_tv"]],
                 output, demo)


def reference(output: Path):
    """Recompute the V3 summaries from archived, unrounded per-seed records."""
    output = _output_dir(output)
    worlds = pd.read_csv(ARCHIVE / "synthetic_runs.csv", float_precision="round_trip")
    gradient = pd.read_csv(ARCHIVE / "gradient_runs.csv", float_precision="round_trip")
    write_report(worlds, gradient, output, demo=False)
    (output / "design.json").write_text(
        json.dumps(dict(mode="reference", inputs="reports/simulation"), indent=2) + "\n",
        encoding="utf-8",
    )


def verify(output: Path):
    """Compare each new full-run estimate with its archived counterpart."""
    output = Path(output)
    settings = json.loads((output / "design.json").read_text(encoding="utf-8"))
    if settings["mode"] != "full":
        raise ValueError("Verification requires a full simulation run")
    for name, keys in (
        ("synthetic_runs.csv", ["seed", "world", "backend", "method"]),
        ("gradient_runs.csv", ["seed", "strength", "method"]),
    ):
        expected = pd.read_csv(ARCHIVE / name, float_precision="round_trip").set_index(keys)
        actual = pd.read_csv(output / name, float_precision="round_trip").set_index(keys)
        expected = expected.sort_index()
        actual = actual[expected.columns].sort_index()
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=0, atol=1e-12)
        error = np.abs(actual - expected).to_numpy().max()
        print(f"{name}  {len(actual)} rows  max absolute difference {error:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/simulation"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true")
    modes.add_argument("--reference", action="store_true")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.output)
    elif args.reference:
        reference(args.output)
    else:
        run(args.output, args.demo)
