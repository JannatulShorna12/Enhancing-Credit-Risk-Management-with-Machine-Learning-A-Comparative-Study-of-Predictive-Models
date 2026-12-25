"""Build every results table in results/tables/ from the stored run outputs. No model fitting.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Results, Table 1 (p. 26): published values next to every re-run. Bootstrap intervals,
    threshold sweeps, calibration, score distributions, seed spread, protocol gaps, SHAP
    importance and learning curves extend the paper.

Inputs are the files run.py writes (runs/*.json, predictions/*.csv.gz, shap/, learning_curves/).
--inputs copies them, the logs and the per-kernel records (kernels/*.json) in from other folders
first (on Kaggle: the mounted outputs of the run kernels).

    python report.py --results results --bootstrap 1000
"""
from __future__ import annotations

import argparse
import json
import shutil
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from loans import DATASETS
from metrics import bootstrap_counts, weighted_auc, weighted_threshold_metrics
from paper import MODELS, TABLE1, implied_default_share

ALL = MODELS + ["STACK"]
VARIANT_ORDER = ["corrected", "corrected_n10000", "paper_literal", "improved"]
DATASET_ORDER = ["india", "loan2025", "laotse", "lendingclub"]
SCORE_METRICS = ["accuracy", "precision", "recall", "f1", "auc"]
THRESHOLDS = np.round(np.arange(0, 1.0001, 0.01), 2)
COPY = ("runs/*.json", "predictions/*.csv.gz", "shap/*.csv.gz", "learning_curves/*.csv", "logs/*.log",
        "kernels/*.json")


def variant(rec) -> str:
    n = rec["config"].get("n_rows")
    return rec["config"]["protocol"] + (f"_n{n}" if n else "")


def collect(inputs, results: Path, include_quick: bool):
    for d in map(Path, inputs):
        if not d.exists() or d.resolve() == results.resolve():
            continue
        for pattern in COPY:
            for path in d.rglob(pattern):
                if "_quick" in path.name and not include_quick:
                    continue
                target = results / pattern.split("/")[0] / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)


def load_runs(results: Path, include_quick: bool):
    records = []
    for path in sorted((results / "runs").glob("*.json")):
        if path.stem.endswith("_quick") and not include_quick:
            continue
        records.append(json.loads(path.read_text()))
    return records


def predictions(results: Path, rec) -> pd.DataFrame:
    return pd.read_csv(results / "predictions" / f"{rec['tag']}.csv.gz")


def thresholds_of(rec) -> dict:
    out = {name: res["test"]["threshold"] for name, res in rec["models"].items()}
    if rec.get("oracle"):
        out["ORACLE"] = rec["oracle"]["threshold_from_train"]["threshold"]
    return out


def long_table(records) -> pd.DataFrame:
    rows = []
    for rec in records:
        base = dict(dataset=rec["config"]["dataset"], variant=variant(rec), seed=rec["config"]["seed"])
        for name, res in rec["models"].items():
            rows.append({**base, "model": name, **res["test"], "cv_auc": res.get("cv_auc_mean", np.nan)})
        rows.append({**base, "model": "ALWAYS_NO", **rec["baseline_majority"]})
        if rec.get("oracle"):
            rows.append({**base, "model": "ORACLE", **rec["oracle"]["threshold_from_train"]})
    return pd.DataFrame(rows)


def summarise(long: pd.DataFrame) -> pd.DataFrame:
    cols = ["accuracy", "precision", "recall", "f1", "auc", "pr_auc", "balanced_accuracy", "brier"]
    g = long.groupby(["dataset", "variant", "model"], sort=False)[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).join(g.size().rename("n_seeds"))
    return out.reset_index()


def bootstrap_tables(records, results: Path, n_boot: int):
    """95 % percentile intervals from n_boot resamples of each run's test rows.

    by_run: the interval of each run. by_group: the interval of the mean over seeds (resample b of every
    seed averaged), the uncertainty of the numbers in summary.csv. diffs: paired AUC difference of each
    model against the model with the highest mean AUC, on the same resampled rows."""
    by_run, store = [], {}
    for rec in records:
        pred = predictions(results, rec)
        y, n = pred["y"].to_numpy(), len(pred)
        W = bootstrap_counts(n, n_boot, np.random.default_rng(zlib.crc32(rec["tag"].encode())))
        key = (rec["config"]["dataset"], variant(rec))
        for name, thr in thresholds_of(rec).items():
            s = pred[name].to_numpy()
            values = dict(auc=weighted_auc(y, s, W), **weighted_threshold_metrics(y, s, thr, W))
            for metric in SCORE_METRICS:
                v = values[metric]
                store.setdefault(key + (name, metric), []).append(v)
                by_run.append(dict(dataset=key[0], variant=key[1], seed=rec["config"]["seed"], model=name,
                                   metric=metric, ci_low=np.percentile(v, 2.5), ci_high=np.percentile(v, 97.5)))
    by_group, diffs = [], []
    for (dataset, var, name, metric), arrays in store.items():
        mean_b = np.mean(arrays, axis=0)
        by_group.append(dict(dataset=dataset, variant=var, model=name, metric=metric, n_seeds=len(arrays),
                             n_boot=n_boot, ci_low=np.percentile(mean_b, 2.5),
                             ci_high=np.percentile(mean_b, 97.5)))
    groups = {(d, v) for d, v, _, _ in store}
    for dataset, var in sorted(groups):
        models = [m for m in ALL if (dataset, var, m, "auc") in store]
        mean_auc = {m: float(np.mean(store[(dataset, var, m, "auc")])) for m in models}
        top = max(models, key=mean_auc.get)
        ref = np.array(store[(dataset, var, top, "auc")])
        for m in models:
            d = np.mean(np.array(store[(dataset, var, m, "auc")]) - ref, axis=0)
            lo, hi = np.percentile(d, [2.5, 97.5])
            diffs.append(dict(dataset=dataset, variant=var, model=m, reference=top,
                              auc_difference=mean_auc[m] - mean_auc[top], ci_low=lo, ci_high=hi,
                              interval_excludes_zero=bool(hi < 0 or lo > 0)))
    return pd.DataFrame(by_run), pd.DataFrame(by_group), pd.DataFrame(diffs)


def curve_tables(records, results: Path):
    """Threshold sweep (means over seeds), reliability bins and score histograms (pooled over seeds)."""
    sweep, calib, hist = {}, {}, {}
    edges = np.linspace(0, 1, 11)
    for rec in records:
        pred = predictions(results, rec)
        y = pred["y"].to_numpy().astype(bool)
        key = (rec["config"]["dataset"], variant(rec))
        for name in thresholds_of(rec):
            s = pred[name].to_numpy()
            pos, neg = np.sort(s[y]), np.sort(s[~y])
            tp = len(pos) - np.searchsorted(pos, THRESHOLDS, side="left")
            fp = len(neg) - np.searchsorted(neg, THRESHOLDS, side="left")
            tn = len(neg) - fp
            prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
            rec_ = tp / max(len(pos), 1)
            f1 = np.where(prec + rec_ > 0, 2 * prec * rec_ / np.maximum(prec + rec_, 1e-12), 0.0)
            sweep.setdefault(key + (name,), []).append(
                np.vstack([prec, rec_, f1, (tp + tn) / len(s), (tp + fp) / len(s)]))
            b = np.clip(np.digitize(s, edges[1:-1]), 0, 9)
            for k in range(10):
                m = b == k
                c = calib.setdefault(key + (name, k), [0, 0.0, 0])
                c[0] += int(m.sum())
                c[1] += float(s[m].sum())
                c[2] += int(y[m].sum())
            for cls, mask in ((0, ~y), (1, y)):
                counts, _ = np.histogram(s[mask], bins=50, range=(0, 1))
                h = hist.setdefault(key + (name, cls), np.zeros(50))
                h += counts
    rows = []
    for (dataset, var, name), mats in sweep.items():
        arr = np.array(mats)
        mean, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros_like(arr[0])
        for i, t in enumerate(THRESHOLDS):
            rows.append(dict(dataset=dataset, variant=var, model=name, threshold=t, precision=mean[0, i],
                             recall=mean[1, i], f1=mean[2, i], f1_sd=sd[2, i], accuracy=mean[3, i],
                             flagged_share=mean[4, i], n_seeds=len(arr)))
    sweep_df = pd.DataFrame(rows)
    calib_df = pd.DataFrame([dict(dataset=d, variant=v, model=m, bin=k, bin_low=edges[k], bin_high=edges[k + 1],
                                  n=c[0], mean_score=c[1] / c[0] if c[0] else np.nan,
                                  observed_default_rate=c[2] / c[0] if c[0] else np.nan)
                             for (d, v, m, k), c in calib.items()])
    width = 1 / 50
    hist_df = pd.DataFrame([dict(dataset=d, variant=v, model=m, outcome=cls, bin_low=round(i * width, 2), count=int(c))
                            for (d, v, m, cls), h in hist.items() for i, c in enumerate(h)])
    return sweep_df, calib_df, hist_df


def protocol_gap(summary) -> pd.DataFrame:
    rows = []
    for dataset in summary.dataset.unique():
        sub = summary[summary.dataset == dataset].set_index(["variant", "model"])
        if not {"corrected", "paper_literal"} <= set(sub.index.get_level_values(0)):
            continue
        for model in ALL:
            for metric in SCORE_METRICS:
                try:
                    a = sub.loc[("corrected", model), f"{metric}_mean"]
                    b = sub.loc[("paper_literal", model), f"{metric}_mean"]
                except KeyError:
                    continue
                rows.append(dict(dataset=dataset, model=model, metric=metric, corrected=a, paper_literal=b,
                                 gap=b - a))
    return pd.DataFrame(rows)


def rank_agreement(summary) -> pd.DataFrame:
    rows = []
    paper = np.array([TABLE1[m]["auc"] for m in MODELS])
    for (dataset, var), sub in summary[summary.model.isin(MODELS)].groupby(["dataset", "variant"], sort=False):
        if len(sub) < len(MODELS):
            continue
        ours = sub.set_index("model").loc[MODELS, "auc_mean"].to_numpy()
        rows.append(dict(dataset=dataset, variant=var, spearman_auc=float(spearmanr(paper, ours).statistic),
                         best_model_ours=MODELS[int(np.argmax(ours))], best_model_paper="LGBM"))
    return pd.DataFrame(rows)


def reweighted(long, dataset, var, share) -> pd.DataFrame:
    """Each run's measured recall and specificity, re-weighted to a test set with `share` defaults.

    Arithmetic on the measured confusion matrices, not a measurement on other data:
    precision = r*pi / (r*pi + (1-s)(1-pi)), accuracy = r*pi + s*(1-pi), F1 from that precision and r.
    """
    sub = long[(long.dataset == dataset) & (long.variant == var) & long.model.isin(ALL)].copy()
    r = sub.tp / (sub.tp + sub.fn)
    s = sub.tn / (sub.tn + sub.fp)
    sub["recall_"] = r
    sub["spec_"] = s
    sub["prec_"] = r * share / (r * share + (1 - s) * (1 - share))
    sub["acc_"] = r * share + s * (1 - share)
    sub["f1_"] = 2 * sub.prec_ * r / (sub.prec_ + r)
    return sub


def reweight_table(long, share) -> pd.DataFrame:
    sub = reweighted(long, "india", "corrected", share)
    g = sub.groupby("model", sort=False)[["recall_", "spec_", "prec_", "acc_", "f1_"]]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).reset_index()
    out.insert(1, "default_share", share)
    return out


def shap_table(records) -> pd.DataFrame:
    rows = []
    for rec in records:
        for name in ("XGB", "LGBM"):
            for feature, v in rec["models"].get(name, {}).get("shap_mean_abs", {}).items():
                rows.append(dict(dataset=rec["config"]["dataset"], variant=variant(rec), seed=rec["config"]["seed"],
                                 model=name, feature=feature, mean_abs_shap=v))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keys = ["dataset", "variant", "model"]
    parts = []
    for key, grp in df.groupby(keys, sort=False):
        wide = grp.pivot(index="feature", columns="seed", values="mean_abs_shap")
        selected = wide.notna().sum(axis=1)
        wide = wide.fillna(0.0)  # a feature that a seed's selection dropped contributes nothing in that seed
        parts.append(pd.DataFrame(dict(zip(keys, key), feature=wide.index, mean=wide.mean(axis=1).to_numpy(),
                                       sd=wide.std(axis=1).to_numpy(), min=wide.min(axis=1).to_numpy(),
                                       max=wide.max(axis=1).to_numpy(), n_seeds=wide.shape[1],
                                       n_selected=selected.to_numpy())))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", nargs="*", default=[], help="folders to collect run outputs from first")
    ap.add_argument("--results", default="results")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--include-quick", action="store_true", help="also use --quick smoke runs (probe)")
    args = ap.parse_args()
    results = Path(args.results)
    tables = results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    collect(args.inputs, results, args.include_quick)
    records = load_runs(results, args.include_quick)
    if not records:
        raise SystemExit("no run records found")
    order = {v: i for i, v in enumerate(VARIANT_ORDER)}
    records.sort(key=lambda r: (DATASET_ORDER.index(r["config"]["dataset"]), order[variant(r)], r["config"]["seed"]))

    def save(df, name):
        df.to_csv(tables / name, index=False, float_format="%.6f")

    long = long_table(records)
    save(long, "all_metrics.csv")
    summary = summarise(long)
    save(summary, "summary.csv")
    by_run, by_group, diffs = bootstrap_tables(records, results, args.bootstrap)
    save(by_run, "bootstrap_by_run.csv")
    save(by_group, "bootstrap.csv")
    save(diffs, "auc_differences.csv")
    sweep, calib, hist = curve_tables(records, results)
    save(sweep, "threshold_sweep.csv")
    save(calib, "calibration.csv")
    save(hist, "score_histograms.csv")
    save(protocol_gap(summary), "protocol_gap.csv")
    save(rank_agreement(summary), "rank_agreement.csv")
    pi = float(np.mean([implied_default_share(m) for m in MODELS]))
    if ((long.dataset == "india") & (long.variant == "corrected")).any():
        save(reweight_table(long, pi), "reweighted_to_paper_share.csv")
    save(shap_table(records), "shap_importance.csv")
    curves = [pd.read_csv(p).assign(tag=p.stem) for p in sorted((results / "learning_curves").glob("*.csv"))
              if args.include_quick or "_quick" not in p.name]
    if curves:
        save(pd.concat(curves, ignore_index=True), "learning_curve.csv")

    save(pd.DataFrame([dict(model=m, **TABLE1[m], implied_default_share=implied_default_share(m))
                       for m in MODELS]), "paper_table1.csv")
    shares = [dict(dataset=r["config"]["dataset"], variant=variant(r), seed=r["config"]["seed"],
                   n_train=r["split"]["n_train"], n_test=r["split"]["n_test"],
                   test_default_share=r["split"]["test_default_share"],
                   synthetic_test_rows=r["split"]["synthetic_test_rows"],
                   test_rows_duplicating_train=r["split"]["test_rows_duplicating_train"],
                   n_features=r["preprocessing"]["n_features"], runtime_sec=r["runtime_sec"],
                   code=r["environment"]["code"]) for r in records]
    save(pd.DataFrame(shares), "splits.csv")
    chosen = [dict(dataset=r["config"]["dataset"], variant=variant(r), seed=r["config"]["seed"], model=name,
                   cv_auc=res["cv_auc_mean"], params=json.dumps(res["best_params"], sort_keys=True),
                   fit_sec=res["fit_sec"])
              for r in records for name, res in r["models"].items() if "best_params" in res]
    save(pd.DataFrame(chosen), "selected_models.csv")
    prep = [dict(dataset=r["config"]["dataset"], variant=variant(r), seed=r["config"]["seed"],
                 n_features=r["preprocessing"]["n_features"], selected=" ".join(r["preprocessing"]["selected"]),
                 engineered=" ".join(r["preprocessing"]["engineered"])) for r in records]
    save(pd.DataFrame(prep), "preprocessing.csv")
    used = {r["config"]["dataset"]: r["data"] for r in records}
    save(pd.DataFrame([dict(dataset=k, title=DATASETS[k].title, kaggle=DATASETS[k].kaggle, file=DATASETS[k].filename,
                            sha256=DATASETS[k].sha256, licence=DATASETS[k].licence, rows_raw=used[k]["rows_raw"],
                            rows=used[k]["rows"], default_share=used[k]["default_share"],
                            mapping="; ".join(f"{a}: {b}" for a, b in DATASETS[k].notes.items()))
                       for k in DATASET_ORDER if k in used]), "datasets.csv")
    print(f"wrote {len(list(tables.glob('*.csv')))} tables from {len(records)} runs to {tables}")


if __name__ == "__main__":
    main()
