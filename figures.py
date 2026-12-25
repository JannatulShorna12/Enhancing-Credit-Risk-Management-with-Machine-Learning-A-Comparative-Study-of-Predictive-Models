"""Draw every figure in figures/ from results/. Plotting only: no model fitting, no data access.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Results, Chart 1 (p. 26): figure 01 redraws it from the published values; figures 02-05
    put the published values next to each re-run. Model Evaluation (p. 25): ROC and
    precision-recall curves and confusion matrices. Data Processing and Feature Selection
    (pp. 23-24): box plots and the correlation heatmap. The other figures extend the paper.

Inputs are the tables report.py and eda.py write (results/tables/), the prediction files and the
SHAP values. Colours follow the entity: each protocol keeps one colour in every figure, the paper's
published values are grey.

    python figures.py --results results --out figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from paper import METRICS, MODEL_NAMES, MODELS, TABLE1  # noqa: E402

BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
PAPER_GREY, OTHER_GREY = "#b4b4b4", "#c8c8c8"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#dcebfc", "#84b9f3", "#257de0", "#0e3d7e"])
BEE = LinearSegmentedColormap.from_list("bee", ["#a9cdf7", "#5a9de9", "#257de0", "#174f99", "#0b2a55"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#b8282a"])
ALL = MODELS + ["STACK"]
VARIANTS = ["corrected", "paper_literal", "improved", "corrected_n10000"]
VARIANT_COLOR = dict(corrected=BLUE, paper_literal=ORANGE, improved=GREEN, corrected_n10000=YELLOW)
VARIANT_LABEL = dict(corrected="Corrected protocol (leak-free)", paper_literal="Paper-literal (SMOTE before split)",
                     improved="Improved model (new work)", corrected_n10000="Corrected, 10,000-row subset")
DATASETS = ["india", "loan2025", "laotse", "lendingclub"]
DATASET_COLOR = dict(india=BLUE, loan2025=ORANGE, laotse=GREEN, lendingclub=YELLOW)
DATASET_LABEL = dict(india="India CIBIL 2026 (main, synthetic)", loan2025="Loan Prediction 2025 (synthetic)",
                     laotse="Credit Risk Dataset (simulated)", lendingclub="LendingClub 2007-2010 (real)")
METRIC_LABEL = dict(accuracy="Accuracy", precision="Precision", recall="Recall", f1="F1", auc="AUC-ROC")

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


class Tables:
    def __init__(self, results: Path):
        self.results = results
        self.dir = results / "tables"

    def get(self, name):
        path = self.dir / name
        return pd.read_csv(path) if path.exists() else None


def _lc(label):
    return label[:1].lower() + label[1:]


def _title(fig, text, size=10):
    fig.suptitle(text, x=0.01, ha="left", fontsize=size)


def _save(fig, path, made):
    fig.savefig(path)
    plt.close(fig)
    made.append(path.name)


def _row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= df[k].to_numpy() == v
    return df[m]


def _interval(boot, dataset, var, model, metric, scale):
    if boot is None:
        return np.nan, np.nan
    r = _row(boot, dataset=dataset, variant=var, model=model, metric=metric)
    return (r.ci_low.iloc[0] * scale, r.ci_high.iloc[0] * scale) if len(r) else (np.nan, np.nan)


# ----- 01-05: Chart 1 ---------------------------------------------------------------------------------
def chart1_published(path, made):
    """Chart 1 (p. 26) from the published values: horizontal bars, AUC drawn on the % axis as x100."""
    fig, ax = plt.subplots(figsize=(8, 6.8), layout="constrained")
    colors = dict(accuracy=BLUE, precision=ORANGE, recall=GREEN, f1=YELLOW, auc="#6a4ce2")
    y = np.arange(len(MODELS))
    h = 0.16
    for k, metric in enumerate(METRICS):
        vals = [TABLE1[m][metric] * (100 if metric == "auc" else 1) for m in MODELS]
        ax.barh(y + (k - 2) * h, vals, h * 0.9, color=colors[metric],
                label=METRIC_LABEL[metric] + (" (x100)" if metric == "auc" else " (%)"))
        for yi, v in zip(y + (k - 2) * h, vals):
            ax.text(v + 0.6, yi, f"{v / 100:.2f}" if metric == "auc" else f"{v:.1f}", va="center", fontsize=6.5,
                    color=TEXT2)
    ax.set_yticks(y, [MODEL_NAMES[m] for m in MODELS])
    ax.set_xlim(0, 105)
    ax.set_xlabel("Published value")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    _title(fig, "Chart 1 of the paper, redrawn from Table 1 (p. 26)")
    _save(fig, path, made)


def chart1_vs(summary, boot, dataset, var, path, made, title):
    sub = _row(summary, dataset=dataset, variant=var).set_index("model")
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 5, figsize=(14, 4.4), layout="constrained", sharey=True)
    y = np.arange(len(MODELS))
    n_seeds = int(sub.n_seeds.max())
    for ax, metric in zip(axes, METRICS):
        scale = 1 if metric == "auc" else 100
        paper = [TABLE1[m][metric] for m in MODELS]
        ours = np.array([sub.loc[m, f"{metric}_mean"] * scale if m in sub.index else np.nan for m in MODELS])
        ci = np.array([_interval(boot, dataset, var, m, metric, scale) for m in MODELS])
        err = np.nan_to_num(np.vstack([ours - ci[:, 0], ci[:, 1] - ours]))
        ax.barh(y + 0.2, paper, 0.38, color=PAPER_GREY, label="Paper, Table 1 (single split)")
        ax.barh(y - 0.2, ours, 0.38, color=VARIANT_COLOR[var], xerr=err,
                error_kw=dict(ecolor=TEXT, lw=0.8, capsize=1.5),
                label=f"This study: mean of {n_seeds} seeds, 95 % bootstrap interval")
        ax.set_title(METRIC_LABEL[metric] + ("" if metric == "auc" else " (%)"), fontsize=9)
        ax.set_xlim(0, 1.05 if metric == "auc" else 105)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [MODEL_NAMES[m] for m in MODELS], fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    _title(fig, title)
    _save(fig, path, made)


# ----- 06-10: protocols, datasets, intervals, seeds -------------------------------------------------------
def grouped(summary, boot, groups, key, labels, colors, metric, ax, fixed, oracle=None):
    x = np.arange(len(ALL))
    n = len(groups) + 1
    w = 0.84 / n
    scale = 1 if metric == "auc" else 100
    ax.bar(x - 0.42 + w / 2, [TABLE1.get(m, {}).get(metric, np.nan) for m in ALL], w * 0.92, color=PAPER_GREY,
           label="Paper, Table 1")
    for i, g in enumerate(groups):
        sel = dict(fixed, **{key: g})
        sub = _row(summary, **sel).set_index("model")
        vals = np.array([sub.loc[m, f"{metric}_mean"] * scale if m in sub.index else np.nan for m in ALL])
        ci = np.array([_interval(boot, sel["dataset"], sel["variant"], m, metric, scale) for m in ALL])
        err = np.nan_to_num(np.vstack([vals - ci[:, 0], ci[:, 1] - vals]))
        ax.bar(x - 0.42 + w / 2 + (i + 1) * w, vals, w * 0.92, color=colors[g], label=labels[g], yerr=err,
               error_kw=dict(ecolor=TEXT, lw=0.6, capsize=1))
    if oracle is not None:
        ax.axhline(oracle * scale, color=TEXT, lw=1, ls="--")
        ax.text(len(ALL) - 0.5, oracle * scale, "oracle: generator probability (corrected split)",
                va="bottom", ha="right", fontsize=7.5)
    ax.set_xticks(x, [MODEL_NAMES[m].replace(" ", "\n", 1) for m in ALL], fontsize=7.5)
    ax.set_ylim(0, 1.05 if scale == 1 else 105)
    ax.set_ylabel(METRIC_LABEL[metric] + ("" if scale == 1 else " (%)"))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def protocols_figure(summary, boot, path, made):
    variants = [v for v in VARIANTS if len(_row(summary, dataset="india", variant=v))]
    if len(variants) < 2:
        return
    oracle = _row(summary, dataset="india", variant="corrected", model="ORACLE")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.4), layout="constrained")
    for ax, metric in zip(axes, ("auc", "f1")):
        o = oracle[f"{metric}_mean"].iloc[0] if len(oracle) else None
        grouped(summary, boot, variants, "variant", VARIANT_LABEL, VARIANT_COLOR, metric, ax, dict(dataset="india"), o)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    _title(fig, "India CIBIL 2026: each protocol against Table 1 (mean of seeds, 95 % bootstrap interval)")
    _save(fig, path, made)


def datasets_figure(summary, boot, path, made):
    present = [d for d in DATASETS if len(_row(summary, dataset=d, variant="corrected"))]
    if len(present) < 2:
        return
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.4), layout="constrained")
    for ax, metric in zip(axes, ("auc", "f1")):
        grouped(summary, boot, present, "dataset", DATASET_LABEL, DATASET_COLOR, metric, ax,
                dict(variant="corrected"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    _title(fig, "Corrected protocol on every dataset against Table 1 (mean of seeds, 95 % bootstrap interval)")
    _save(fig, path, made)


def gap_figure(gap, path, made):
    sub = _row(gap, dataset="india") if gap is not None else None
    if sub is None or sub.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained", sharey=True)
    y = np.arange(len(ALL))
    for ax, metric in zip(axes, ("accuracy", "f1", "auc")):
        s = _row(sub, metric=metric).set_index("model")
        scale = 1 if metric == "auc" else 100
        vals = [s.loc[m, "gap"] * scale if m in s.index else np.nan for m in ALL]
        ax.barh(y, vals, 0.6, color=ORANGE)
        for yi, v in ((yi, v) for yi, v in zip(y, vals) if np.isfinite(v)):
            ax.text(v, yi, f" {v:+.3f}" if scale == 1 else f" {v:+.1f}", va="center", fontsize=7)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_title(f"{METRIC_LABEL[metric]}: paper-literal minus corrected" + ("" if scale == 1 else " (points)"),
                     fontsize=8.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.margins(x=0.25)
    axes[0].set_yticks(y, [MODEL_NAMES[m] for m in ALL], fontsize=8)
    _title(fig, "Score inflation from SMOTE before the split (India CIBIL 2026, mean of seeds)")
    _save(fig, path, made)


def interval_figure(summary, boot, path, made):
    variants = [v for v in VARIANTS if len(_row(summary, dataset="india", variant=v))]
    if boot is None or not variants:
        return
    fig, ax = plt.subplots(figsize=(8, 6.2), layout="constrained")
    y = np.arange(len(ALL))[::-1]
    off = np.linspace(0.32, -0.32, len(variants) + 1)
    ax.plot([TABLE1[m]["auc"] for m in MODELS], y[:len(MODELS)] + off[0], "D", color=PAPER_GREY, ms=5.5, mec=TEXT2,
            mew=0.5, label="Paper, Table 1")
    for k, var in enumerate(variants, start=1):
        sub = _row(summary, dataset="india", variant=var).set_index("model")
        for yi, m in zip(y, ALL):
            if m not in sub.index:
                continue
            lo, hi = _interval(boot, "india", var, m, "auc", 1)
            ax.plot([lo, hi], [yi + off[k]] * 2, color=VARIANT_COLOR[var], lw=1.6)
            ax.plot(sub.loc[m, "auc_mean"], yi + off[k], "o", color=VARIANT_COLOR[var], ms=4.5,
                    label=VARIANT_LABEL[var] if m == ALL[0] else None)
    ax.set_yticks(y, [MODEL_NAMES[m] for m in ALL])
    ax.set_xlabel("AUC-ROC (mean of seeds, 95 % bootstrap interval)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    _title(fig, "AUC-ROC with 95 % bootstrap intervals, India CIBIL 2026")
    _save(fig, path, made)


def seed_figure(long, path, made):
    if long is None:
        return
    variants = [v for v in ("corrected", "paper_literal", "improved") if len(_row(long, dataset="india", variant=v))]
    if not variants:
        return
    fig, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 4.2), layout="constrained",
                             squeeze=False)
    rng = np.random.default_rng(0)
    for ax, var in zip(axes[0], variants):
        sub = _row(long, dataset="india", variant=var)
        for i, m in enumerate(ALL):
            v = sub[sub.model == m].auc.to_numpy()
            ax.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, "o", color=VARIANT_COLOR[var], ms=4, alpha=0.85,
                    mec="white", mew=0.4)
            if m in TABLE1:
                ax.plot(i, TABLE1[m]["auc"], "D", color=PAPER_GREY, ms=5, mec=TEXT2, mew=0.5)
        ax.set_xticks(range(len(ALL)), ALL, fontsize=7.5)
        ax.set_title(VARIANT_LABEL[var], fontsize=9)
        ax.set_ylim(0.5, 1.0)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0][0].set_ylabel("Test AUC-ROC of each seed")
    axes[0][0].plot([], [], "D", color=PAPER_GREY, mec=TEXT2, mew=0.5, label="Paper, Table 1")
    axes[0][0].plot([], [], "o", color=TEXT2, label="One seed (split and model seed)")
    fig.legend(loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    _title(fig, "Seed to seed spread of AUC-ROC, India CIBIL 2026")
    _save(fig, path, made)


# ----- 11-18: curves, confusion, thresholds, calibration, scores ----------------------------------------
HIGHLIGHT = {"LGBM": dict(color=ORANGE, lw=1.6, label="LightGBM (the paper's best model)"),
             "STACK": dict(color=BLUE, lw=1.8, label="Stacking ensemble"),
             "ORACLE": dict(color=TEXT, lw=1.3, ls="--", label="Oracle (generator probability)")}


def roc_pr_figure(pred, path, made, title):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    y = pred["y"].to_numpy()
    others = [c for c in MODELS if c in pred and c not in HIGHLIGHT]
    for i, c in enumerate(others + [c for c in HIGHLIGHT if c in pred]):
        kw = HIGHLIGHT.get(c, dict(color=OTHER_GREY, lw=0.9,
                                   label="Other single models (" + ", ".join(others) + ")" if i == 0 else None))
        fpr, tpr, _ = roc_curve(y, pred[c])
        prec, rec, _ = precision_recall_curve(y, pred[c])
        a.plot(fpr, tpr, **kw)
        b.plot(rec, prec, **{**kw, "label": None})
    a.plot([0, 1], [0, 1], color=GRID, lw=1)
    b.axhline(y.mean(), color=GRID, lw=1)
    a.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    b.set(xlabel="Recall", ylabel="Precision", title="Precision-recall", ylim=(0, 1.02))
    for ax in (a, b):
        ax.grid(color=GRID, lw=0.5)
    fig.legend(frameon=False, fontsize=8, ncol=4, loc="outside lower center")
    _title(fig, title)
    _save(fig, path, made)


def confusion_figure(long, dataset, var, path, made, title):
    if long is None:
        return
    sub = _row(long, dataset=dataset, variant=var, seed=0)
    names = [m for m in ALL if m in set(sub.model)]
    if not names:
        return
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8), layout="constrained")
    for k, (ax, name) in enumerate(zip(axes.ravel(), names)):
        t = sub[sub.model == name].iloc[0]
        cm = np.array([[t.tn, t.fp], [t.fn, t.tp]]).astype(int)
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap=SEQ, vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            share = v / cm[i].sum()
            ax.text(j, i, f"{v}\n{share:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if share > 0.6 else TEXT)
        ax.set_xticks([0, 1], ["no default", "default"], fontsize=7)
        ax.set_yticks([0, 1], ["no default", "default"] if k % 4 == 0 else ["", ""], fontsize=7)
        ax.tick_params(length=0)
        ax.set_title(MODEL_NAMES[name], fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.supxlabel("Predicted (threshold 0.5)", fontsize=9)
    fig.supylabel("Actual", fontsize=9)
    _title(fig, title)
    _save(fig, path, made)


def threshold_figure(sweep, path, made):
    sub = _row(sweep, dataset="india", variant="corrected") if sweep is not None else None
    if sub is None or sub.empty:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    others = [m for m in MODELS if m not in HIGHLIGHT]
    for i, m in enumerate(others + [m for m in HIGHLIGHT if m in set(sub.model)]):
        s = sub[sub.model == m]
        kw = HIGHLIGHT.get(m, dict(color=OTHER_GREY, lw=0.9,
                                   label="Other single models (" + ", ".join(others) + ")" if i == 0 else None))
        a.plot(s.threshold, s.f1, **kw)
    for m in ("STACK", "LGBM"):
        s = sub[sub.model == m]
        if s.empty:
            continue
        color = HIGHLIGHT[m]["color"]
        b.plot(s.threshold, s.precision, color=color, ls="-", lw=1.4, label=f"Precision, {MODEL_NAMES[m]}")
        b.plot(s.threshold, s.recall, color=color, ls="--", lw=1.4, label=f"Recall, {MODEL_NAMES[m]}")
    for ax in (a, b):
        ax.axvline(0.5, color=TEXT2, lw=0.8, ls=":")
        ax.text(0.505, 0.97, "0.5 (threshold used)", fontsize=7, color=TEXT2, va="top",
                transform=ax.get_xaxis_transform())
        ax.set_xlabel("Decision threshold on the test scores")
        ax.grid(color=GRID, lw=0.5)
        ax.set_ylim(0, 1)
    a.set_ylabel("F1 (mean of seeds)")
    b.set_ylabel("Precision or recall (mean of seeds)")
    handles, labels = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, frameon=False, fontsize=7.5, ncol=4, loc="outside lower center")
    _title(fig, "Threshold sweep, corrected protocol, India CIBIL 2026 "
                "(descriptive: no threshold is chosen on test data)")
    _save(fig, path, made)


def calibration_figure(calib, path, made):
    if calib is None:
        return
    sub = calib[(calib.dataset == "india") & calib.variant.isin(["corrected", "improved"])]
    if sub.empty:
        return
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 6), layout="constrained", sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), ALL):
        for var in ("corrected", "improved"):
            s = sub[(sub.model == m) & (sub.variant == var) & (sub.n >= 20)]
            ax.plot(s.mean_score, s.observed_default_rate, "o-", color=VARIANT_COLOR[var], ms=3, lw=1.2,
                    label=VARIANT_LABEL[var] if m == ALL[0] else None)
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.8, ls=":", label="Perfect calibration" if m == ALL[0] else None)
        ax.set_title(MODEL_NAMES[m], fontsize=8.5)
        ax.grid(color=GRID, lw=0.5)
    for ax in axes[-1]:
        ax.set_xlabel("Mean predicted probability", fontsize=8)
    fig.supylabel("Observed default rate", fontsize=9)
    fig.legend(frameon=False, fontsize=8, ncol=3, loc="outside lower center")
    _title(fig, "Calibration on the test splits, India CIBIL 2026 (all seeds pooled; 10 equal-width bins, bins with "
                "20+ rows shown)\nThe corrected protocol trains on SMOTE-balanced folds; the improved model trains "
                "without SMOTE")
    _save(fig, path, made)


def score_figure(hist, path, made):
    sub = _row(hist, dataset="india", variant="corrected") if hist is not None else None
    if sub is None or sub.empty:
        return
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.6), layout="constrained", sharex=True)
    width = float(np.diff(np.sort(sub.bin_low.unique()))[0])
    edges = np.linspace(0, 1, int(round(1 / width)) + 1)
    for ax, m in zip(axes.ravel(), ALL):
        for outcome in (0, 1):
            s = sub[(sub.model == m) & (sub.outcome == outcome)]
            counts = np.zeros(len(edges) - 1)
            np.add.at(counts, np.clip(np.round(s.bin_low.to_numpy() / width).astype(int), 0, len(counts) - 1),
                      s["count"].to_numpy())
            dens = counts / max(counts.sum(), 1)
            if outcome == 0:
                ax.stairs(dens, edges, fill=True, color=BLUE, alpha=0.45, lw=0,
                          label="No default" if m == ALL[0] else None)
            else:
                ax.stairs(dens, edges, color=ORANGE, lw=1.4, label="Default" if m == ALL[0] else None)
        ax.axvline(0.5, color=TEXT2, lw=0.8, ls=":")
        ax.set_title(MODEL_NAMES[m], fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.5)
    for ax in axes[-1]:
        ax.set_xlabel("Predicted probability of default", fontsize=8)
    fig.supylabel("Share of rows of that outcome", fontsize=9)
    fig.legend(frameon=False, fontsize=8, ncol=2, loc="outside lower center")
    _title(fig, "Score distributions by actual outcome, corrected protocol, India CIBIL 2026 (test rows of all seeds)")
    _save(fig, path, made)


# ----- 19-22: SHAP and learning curves ----------------------------------------------------------------
def shap_importance_figure(shap, var, path, made, top=15):
    sub = _row(shap, dataset="india", variant=var) if shap is not None and not shap.empty else None
    if sub is None or sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    for ax, m in zip(axes, ("LGBM", "XGB")):
        s = sub[sub.model == m].sort_values("mean").tail(top)
        if s.empty:
            ax.axis("off")
            continue
        err = np.vstack([s["mean"] - s["min"], s["max"] - s["mean"]]) if "min" in s else None
        ax.barh(s.feature, s["mean"], xerr=err, color=VARIANT_COLOR[var],
                error_kw=dict(ecolor=TEXT, lw=0.7, capsize=1.5))
        ax.set_title(MODEL_NAMES[m], fontsize=9)
        ax.set_xlabel("Mean |SHAP value| on test rows (log-odds)")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    n = int(sub.n_seeds.max())
    dropped = "n_selected" in sub and bool((sub.n_selected < sub.n_seeds).any())
    note = " (0 in a seed whose feature selection dropped the feature)" if dropped else ""
    _title(fig, f"TreeSHAP feature importance, {_lc(VARIANT_LABEL[var])}, India CIBIL 2026\n"
                f"Bar: mean over {n} seeds{note}; whiskers: lowest to highest seed")
    _save(fig, path, made)


def beeswarm_figure(results, path, made, top=12):
    files = sorted((results / "shap").glob("india_corrected_seed0*.csv.gz"))
    if not files:
        return
    df = pd.read_csv(files[0])
    df = df[df.model == "LGBM"]
    feats = [c[5:] for c in df.columns if c.startswith("shap:")]
    order = sorted(feats, key=lambda f: df[f"shap:{f}"].abs().mean())[-top:]
    fig, ax = plt.subplots(figsize=(8.5, 5.6), layout="constrained")
    rng = np.random.default_rng(0)
    for i, f in enumerate(order):
        v, x = df[f"shap:{f}"].to_numpy(), df[f"x:{f}"].to_numpy()
        sc = ax.scatter(v, i + rng.uniform(-0.3, 0.3, len(v)), c=x, cmap=BEE, vmin=0, vmax=1, s=7, alpha=0.85,
                        linewidths=0)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(range(len(order)), order, fontsize=7.5)
    ax.set_xlabel("SHAP value (log-odds of default); right = pushes towards default")
    fig.colorbar(sc, ax=ax, shrink=0.7, label="Feature value after Min-Max scaling (low to high)")
    _title(fig, f"LightGBM TreeSHAP values of {len(df)} test rows, corrected protocol, seed 0, India CIBIL 2026")
    _save(fig, path, made)


def learning_figure(curve, path, made):
    if curve is None or curve.empty:
        return
    sub = curve[curve.tag.str.startswith("india_corrected_seed")]
    if sub.empty:
        return
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.6), layout="constrained", sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), MODELS):
        g = sub[sub.model == m].groupby("n_train")
        for metric, color in (("auc", BLUE), ("f1", ORANGE)):
            mean, sd = g[metric].mean(), g[metric].std().fillna(0)
            ax.plot(mean.index, mean, "o-", color=color, ms=3, lw=1.3,
                    label=f"{METRIC_LABEL[metric]} (mean ± sd over seeds)" if m == MODELS[0] else None)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.18, lw=0)
        ax.set_xscale("log")
        ax.set_title(MODEL_NAMES[m], fontsize=8.5)
        ax.grid(color=GRID, lw=0.5)
        ax.set_ylim(0, 1)
    sizes = np.sort(sub.n_train.unique())
    ticks = [sizes[0]]
    for v in sizes[1:]:
        if np.log(v / ticks[-1]) >= 0.5:
            ticks.append(v)
    for ax in axes.ravel():
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xticks(ticks, [f"{v:,}" for v in ticks], fontsize=7)
    axes.ravel()[-1].axis("off")
    axes[0, -1].xaxis.set_tick_params(labelbottom=True)
    for ax in list(axes[-1, :-1]) + [axes[0, -1]]:
        ax.set_xlabel("Training rows (log scale)", fontsize=8)
    fig.supylabel("Test score", fontsize=9)
    fig.legend(frameon=False, fontsize=8, ncol=2, loc="outside lower center")
    _title(fig, "Learning curves, corrected protocol, India CIBIL 2026 (same test split per seed; preprocessing "
                "and SMOTE refitted on each subset)")
    _save(fig, path, made)


# ----- 23-24: exploratory data analysis ----------------------------------------------------------------
def eda_figures(t: Tables, made, prefix):
    corr = t.get("eda_india_correlation.csv")
    if corr is not None:
        corr = corr.set_index(corr.columns[0])
        cols = list(corr.columns)
        fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
        im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
        names = [c.replace("_", " ") for c in cols]
        ax.set_xticks(range(len(cols)), names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(cols)), names, fontsize=7)
        for (i, j), v in np.ndenumerate(corr.to_numpy()):
            label = f"{v:.2f}".replace("-0.00", "0.00")
            ax.text(j, i, label, ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 0.6 else TEXT)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
        ax.set_title("Correlation of the paper's numerical attributes and Default Status, India CIBIL 2026",
                     fontsize=8.5, loc="left")
        _save(fig, prefix / "23_eda_india_correlation.png", made)
    box = t.get("eda_india_boxplots.csv")
    if box is not None:
        attrs = list(dict.fromkeys(box.attribute))
        fig, axes = plt.subplots(1, len(attrs), figsize=(2.1 * len(attrs), 3.6), layout="constrained")
        for ax, a in zip(np.atleast_1d(axes), attrs):
            s = box[box.attribute == a].sort_values("outcome")
            scale = 1e6 if s[["whisker_high", "q3"]].abs().to_numpy().max() >= 1e5 else 1
            stats = [dict(med=r.median / scale, q1=r.q1 / scale, q3=r.q3 / scale, whislo=r.whisker_low / scale,
                          whishi=r.whisker_high / scale, fliers=[]) for r in s.itertuples()]
            bp = ax.bxp(stats, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color=TEXT))
            for patch, color in zip(bp["boxes"], (BLUE, ORANGE)):
                patch.set_facecolor(color)
                patch.set_alpha(0.75)
            share = [f"{r.outliers / r.n:.1%}" for r in s.itertuples()]
            ax.set_xticks([1, 2], [f"no default\n{share[0]} out", f"default\n{share[1]} out"], fontsize=6.5)
            ax.set_title(a.replace("_", " ") + (" (millions)" if scale > 1 else ""), fontsize=8)
            ax.grid(axis="y", color=GRID, lw=0.5)
        _title(fig, "Box plots by outcome, India CIBIL 2026 (whiskers 1.5 IQR; share of IQR outliers under each "
                    "box; the pipeline caps at the 1st/99th percentiles)", 9)
        _save(fig, prefix / "24_eda_india_boxplots.png", made)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = Tables(results)
    summary, boot, long = t.get("summary.csv"), t.get("bootstrap.csv"), t.get("all_metrics.csv")
    if summary is None:
        raise SystemExit(f"{t.dir / 'summary.csv'} not found: run report.py first")
    made = []
    chart1_published(out / "01_chart1_published.png", made)
    for k, var in enumerate(VARIANTS, start=2):
        chart1_vs(summary, boot, "india", var, out / f"0{k}_chart1_india_{var}.png", made,
                  f"Paper's Table 1 against this study. {VARIANT_LABEL[var]}, India CIBIL 2026")
    protocols_figure(summary, boot, out / "06_protocols_india.png", made)
    gap_figure(t.get("protocol_gap.csv"), out / "07_protocol_gap_india.png", made)
    interval_figure(summary, boot, out / "08_auc_intervals_india.png", made)
    seed_figure(long, out / "09_seed_stability_india.png", made)
    datasets_figure(summary, boot, out / "10_datasets.png", made)
    for k, var in ((11, "corrected"), (12, "paper_literal"), (13, "improved")):
        paths = sorted((results / "predictions").glob(f"india_{var}_seed0*.csv.gz"))
        if paths:
            roc_pr_figure(pd.read_csv(paths[0]), out / f"{k}_roc_pr_india_{var}.png", made,
                          f"Test-set curves, seed 0, {_lc(VARIANT_LABEL[var])}, India CIBIL 2026")
    confusion_figure(long, "india", "corrected", out / "14_confusion_india_corrected.png", made,
                     "Confusion matrices, seed 0, corrected protocol, India CIBIL 2026")
    confusion_figure(long, "india", "paper_literal", out / "15_confusion_india_paper_literal.png", made,
                     "Confusion matrices, seed 0, paper-literal protocol (test split includes synthetic SMOTE rows), "
                     "India CIBIL 2026")
    threshold_figure(t.get("threshold_sweep.csv"), out / "16_threshold_sweep_india_corrected.png", made)
    calibration_figure(t.get("calibration.csv"), out / "17_calibration_india.png", made)
    score_figure(t.get("score_histograms.csv"), out / "18_score_distributions_india_corrected.png", made)
    shap = t.get("shap_importance.csv")
    shap_importance_figure(shap, "corrected", out / "19_shap_importance_india_corrected.png", made)
    shap_importance_figure(shap, "improved", out / "20_shap_importance_india_improved.png", made)
    beeswarm_figure(results, out / "21_shap_beeswarm_india_corrected.png", made)
    learning_figure(t.get("learning_curve.csv"), out / "22_learning_curve_india.png", made)
    eda_figures(t, made, out)
    print(f"wrote {len(made)} figures to {out}")


if __name__ == "__main__":
    main()
