"""Exploratory tables of a dataset in the paper's schema: correlations, box-plot statistics, missing values.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Data Collection (exploratory data analysis, p. 23), Data Processing (missing values and box
    plots with the IQR rule, pp. 23-24) and Feature Selection (correlation heatmap, p. 24).

Writes results/tables/eda_<dataset>_{correlation,boxplots,missing}.csv, which figures.py draws.

    python eda.py --data data --datasets india
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from loans import DATASETS, PAPER_CATEGORICAL, PAPER_NUMERIC, TARGET, load


def boxplot_stats(frame: pd.DataFrame, numeric) -> pd.DataFrame:
    """Quartiles, 1.5 IQR whiskers and outlier counts per attribute and outcome (Tukey box plot)."""
    rows = []
    for col in numeric:
        for outcome in (0, 1):
            v = frame.loc[frame[TARGET] == outcome, col].dropna()
            q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
            lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            inside = v[(v >= lo) & (v <= hi)]
            rows.append(dict(attribute=col, outcome=outcome, n=len(v), q1=q1, median=med, q3=q3,
                             whisker_low=inside.min(), whisker_high=inside.max(),
                             outliers=int(((v < lo) | (v > hi)).sum()), p01=v.quantile(0.01), p99=v.quantile(0.99)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data", help="folder holding the dataset CSV files")
    ap.add_argument("--datasets", nargs="+", default=["india"], choices=list(DATASETS))
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in args.datasets:
        frame, info = load(key, args.data)
        numeric = [c for c in PAPER_NUMERIC if c in frame]
        categorical = [c for c in PAPER_CATEGORICAL if c in frame]
        frame[numeric + [TARGET]].corr().to_csv(out / f"eda_{key}_correlation.csv", float_format="%.6f")
        boxplot_stats(frame, numeric).to_csv(out / f"eda_{key}_boxplots.csv", index=False, float_format="%.6f")
        missing = frame[numeric + categorical].isna().mean().rename("missing_share").rename_axis("attribute")
        missing.reset_index().to_csv(out / f"eda_{key}_missing.csv", index=False, float_format="%.6f")
        print(f"{key}: {info['rows']} rows, default share {info['default_share']:.3f}, tables in {out}")


if __name__ == "__main__":
    main()
