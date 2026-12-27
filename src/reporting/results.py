"""Rebuild the real-data tables in final_report_v3.tex §§5.3–5.4, A.5, B and C.

render() consumes freshly computed PR3-style scores. Only reference() reads the
archived user intervals. Neither path reads numbers from the paper or poster.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .paired import (
    BOOTSTRAP_SEED, DRAWS, EXPOSURES, METHODS, METRICS, MODELS, RESPONSES, TOL,
    paired, read_runs,
)
from .presentation import write_report

ROOT = Path(__file__).resolve().parents[2]
MAIN_REFERENCE = ROOT / "reports/kuairec_big/reference"
COLD_REFERENCE = ROOT / "reports/kuairec_table5"
SHARED = ["table7_intervals", "table11_subsets", "table12_meanshare", "figure5_wins"]


def _backend_tables(split, scores):
    """Tables 3, 4, 8, 9 and poster. Only Base rows carry absolute scores."""
    summary = pd.DataFrame(index=METHODS)
    detail = []
    for metric, s in scores.items():
        display = s.sub(s.Base, axis=0)
        display["Base"] = s.Base
        logs = [e for e in EXPOSURES if e in s.index.unique("exposure")]
        for log in [*logs, "all"]:
            cells = display if log == "all" else display.xs(log, level="exposure")
            means = cells.groupby("model", sort=False).mean()
            if log == "all" and metric == "NDCG":
                poster = means.reset_index()  # Poster includes MeanShare.
            summary[f"{metric}_{log}"] = means.mean()
            # V3 Appendix B omits MeanShare and the pooled Base row.
            names = RESPONSES if log == "all" else ["Base", *RESPONSES]
            block = means[names].T
            block["mean"] = block.mean(axis=1)
            detail.append(block.rename_axis("method").reset_index().assign(metric=metric, exposure=log))
    backends = pd.concat(detail, ignore_index=True)
    first = ["metric", "exposure", "method"]
    backends = backends[first + [c for c in backends if c not in first]]
    if split == "main":
        return {"table3_main": summary.rename_axis("method").reset_index(),
                "table8_backends": backends, "poster_backends": poster}
    cold = summary.loc[METHODS[1:], [f"{k}_all" for k in METRICS]].T
    cold.index = METRICS
    return {"table4_cold": cold.rename_axis("metric").reset_index(),
            "table9_backends": backends, "poster_backends": poster}


def _appendix(split, runs, scores, contrasts):
    # Table 7 counts validation decisions, including alpha=0 ties, once per fit.
    intervals = pd.DataFrame(index=RESPONSES)
    base = contrasts[contrasts.vs == "Base"].set_index(["metric", "method"])
    for metric in METRICS:
        intervals[[metric, metric + "_lo", metric + "_hi"]] = base.loc[metric, ["delta", "low95", "high95"]]
    intervals["zero_alpha"] = runs.alpha.eq(0).groupby("method").sum()
    intervals["fits"] = len(scores["NDCG"])

    # Figure 5 and Table 11 use equal weighting of fits within a backend.
    ndcg = scores["NDCG"]
    delta = ndcg[RESPONSES].sub(ndcg.Base, axis=0)
    wins = delta.gt(TOL).groupby("model", sort=False).sum()
    wins["fits"] = ndcg.groupby("model").size()
    subset = delta.assign(Base=ndcg.Base).groupby("model").mean()[["Base", *RESPONSES]]
    without_category = [m for m in ["sasrec", "caser"] if m in subset.index]
    group = np.where(subset.index.isin(without_category),
                     ", ".join(MODELS[m] for m in without_category), "Other")
    subsets = subset.groupby(group).mean().sort_index(ascending=False)
    subsets["backends"] = subset.groupby(group).size()

    # Table 12 ranges and wins summarize seed means, not confidence limits.
    target = contrasts[(contrasts.metric == "NDCG") & (contrasts.vs == "MeanShare")]
    target = target.set_index("method").rename(columns={"delta": "vs_MeanShare"})
    target["vs_Base"] = base.loc["NDCG", "delta"]
    target = target[["vs_Base", "vs_MeanShare", "seed_min", "seed_max", "seed_wins", "seeds"]]
    tables = {
        "table7_intervals": intervals.rename_axis("method"),
        "table11_subsets": subsets.rename_axis("subset"),
        "table12_meanshare": target,
        "figure5_wins": wins,
    }
    for name in tables:
        tables[name] = tables[name].reset_index()
        tables[name].insert(0, "split", split)
    return tables


def _source(path):
    resolved = Path(path).resolve()
    return str(resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved)


def _ndcg_checks(ndcg):
    """§5.3 and C.2. Keep the seed and policy detail behind the subset comparisons."""
    delta = ndcg[METHODS[1:]].sub(ndcg.Base, axis=0)
    category = ~delta.index.get_level_values("model").isin(["sasrec", "caser"])
    parts = []
    for subset, rows in [("all", delta), ("with_category", delta[category]),
                         ("without_category", delta[~category])]:
        if rows.empty:
            continue
        for log in [*rows.index.unique("exposure"), "all"]:
            cells = rows if log == "all" else rows.xs(log, level="exposure")
            gains = cells.groupby("seed").mean()
            gains.loc["all"] = gains.mean()
            for method in RESPONSES:
                parts.append(pd.DataFrame(dict(
                    subset=subset, exposure=log, backends=cells.index.unique("model").size,
                    method=method, vs_Base=gains[method],
                    vs_MeanShare=gains[method] - gains.MeanShare,
                )))
    return pd.concat(parts).rename_axis("seed").reset_index()


def _report(csv_path, output, split, *, user_path=None, archive=None):
    if split not in ("main", "cold"):
        raise ValueError("Expected split 'main' or 'cold'")
    output = Path(output)
    if output.resolve() in (MAIN_REFERENCE, COLD_REFERENCE):
        raise ValueError("Choose an output directory separate from the reference inputs")
    runs, scores = read_runs(csv_path, raw_cold=split == "cold" and archive is not None,
                             archived=archive is not None)
    contrasts, users = paired(runs, scores, user_path=user_path, archive=archive)
    tables = _backend_tables(split, scores)
    tables.update(_appendix(split, runs, scores, contrasts))
    info = dict(split=split, csv=_source(csv_path), fits=len(scores["NDCG"]),
                seeds=runs.index.unique("seed").tolist(),
                exposures=runs.index.unique("exposure").tolist(),
                models=runs.index.unique("model").tolist(),
                input_scale=1 if split == "cold" and archive is not None else 1000,
                output_scale=1000, intervals="unavailable")
    if user_path is not None:
        info.update(intervals="bootstrap", user_csv=_source(user_path), users=users,
                    draws=DRAWS, bootstrap_seed=BOOTSTRAP_SEED)
    if archive is not None:
        info.update(intervals="archived", interval_csv=_source(archive))
    output.mkdir(parents=True, exist_ok=True)
    contrasts.to_csv(output / "paired_x1000.csv", index=False)
    _ndcg_checks(scores["NDCG"]).to_csv(output / "ndcg_checks.csv", index=False)
    (output / "reporting.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    write_report(output, tables, [info])


def render(csv_path: Path, output: Path, split: str, user_path: Path | None = None):
    """Read seed,exposure,model,method,alpha,Recall,NDCG (×1,000) from a CSV.

    Optional per-user CSV[.gz] uses user_id in place of alpha and the same scale.
    Preserve evaluation-pool user order to reproduce a particular bootstrap draw.
    A missing user file leaves CI columns empty, even for a reference-like grid.
    """
    _report(csv_path, output, split, user_path=user_path)


def combine(main_output: Path, cold_output: Path, output: Path):
    """Together present the split-specific rows of Tables 7, 11, 12 and Figure 5."""
    folders = [Path(main_output), Path(cold_output)]
    info = [json.loads((p / "reporting.json").read_text(encoding="utf-8")) for p in folders]
    if [r["split"] for r in info] != ["main", "cold"]:
        raise ValueError("Expected main and cold outputs in that order")
    tables = {name: pd.concat([pd.read_csv(p / f"{name}.csv") for p in folders], ignore_index=True)
              for name in SHARED}
    output = Path(output)
    if output.resolve() in [p.resolve() for p in folders]:
        raise ValueError("Write the combined report separately from the single-split reports")
    output.mkdir(parents=True, exist_ok=True)
    for row, folder in zip(info, folders):
        row["details"] = Path(os.path.relpath(folder / "tables.md", output)).as_posix()
    write_report(output, tables, info)


def reference(output: Path):
    """V3 Appendix A.6. Recompute from archived runs, checking the saved CI estimates."""
    main, cold = MAIN_REFERENCE, COLD_REFERENCE
    output = Path(output)
    _report(main / "results_x1000.csv", output / "main", "main", archive=main / "paired_x1000.csv")
    _report(cold / "per_run.csv", output / "cold", "cold", archive=cold / "intervals_x1000.csv")
    combine(output / "main", output / "cold", output)
