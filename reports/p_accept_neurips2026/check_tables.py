"""Recompute table 4 and apply exactly the same definition to the temporal split."""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent
LOGS = ["uniform", "preference", "preference-popularity"]
MODELS = ["wide_deep", "dcn", "deepfm", "autoint", "din", "dien", "sasrec", "caser"]


def describe(part, setting, group):
    x = part.groupby(["model", "exposure"]).mean()
    gap = x[["NL_guided", "FC_guided"]].min(axis=1) - x[["mtef", "ehg"]].max(axis=1)
    stats = {"wins": (gap > 0).groupby("exposure").sum()}
    for m in ["FC", "NL"]:
        for u in ["mtef", "ehg"]:
            stats[f"{m}_minus_{u}"] = (x[m + "_guided"] - x[u]).groupby("exposure").median()
    details = pd.DataFrame(stats).loc[LOGS].reset_index()
    details.insert(0, "sample", group)
    details.insert(0, "setting", setting)
    return details, gap.unstack().loc[:, LOGS]


def main():
    main_data = pd.read_csv("reports/kuairec_big/reference/results_x1000.csv")
    cold = pd.read_csv("reports/kuairec_table5/per_run.csv").rename(columns={"backend": "model"})
    cold["NDCG"] = 1000 * cold.ndcg10
    rows, margins = [], []
    for setting, raw in [("main", main_data), ("cold", cold)]:
        data = raw.pivot(index=["model", "exposure", "seed"], columns="method", values="NDCG")
        assert len(data) == 120 and data.notna().all().all()
        tab, gap = describe(data, setting, "all")
        rows.append(tab)
        margins.append(gap.loc[MODELS].add_prefix(setting + "_"))
        for column in ["seed", "model"]:
            x = data.index.get_level_values(column)
            for name in x.unique():
                rows.append(describe(data[x != name], setting, f"drop_{name}")[0])
        rows.append(describe(data[~data.index.get_level_values("model").isin(MODELS[-2:])],
                             setting, "other_six")[0])
        for s, part in data.groupby("seed"):
            rows.append(describe(part, setting, f"only_{s}")[0])
        for subset in [MODELS, MODELS[:-2]]:
            z = data.loc[subset]
            print(setting, len(subset), "FC vs MeanShare", (z.FC_guided - z.mean_guided).mean(),
                  "EHG vs MTEF", (z.ehg - z.mtef).mean())
        print(tab.round(3).to_string(index=False))
    pd.concat(rows, ignore_index=True).to_csv(OUT / "trend_sensitivity.csv", index=False, float_format="%.9f")
    pd.concat(margins, axis=1).to_csv(OUT / "backend_margins.csv", float_format="%.9f")


if __name__ == "__main__":
    main()
