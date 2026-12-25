"""One scoring function for every model, baseline and oracle, and the bootstrap. Default (1) is positive.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Model Evaluation (p. 25): accuracy, precision, recall, F1, AUC-ROC and the confusion matrix.
    The bootstrap intervals extend the paper, which reports single numbers.

A score equal to the threshold counts as "default". ROC AUC counts tied scores as one half, as
scikit-learn does; weighted_auc() reproduces roc_auc_score() exactly, including ties.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)


def classification_metrics(y, score, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both = len(np.unique(y)) == 2
    return dict(
        accuracy=float((tp + tn) / len(y)),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        auc=float(roc_auc_score(y, score)) if both else float("nan"),
        pr_auc=float(average_precision_score(y, score)) if both else float("nan"),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        brier=float(np.mean((score - y) ** 2)),
        threshold=float(threshold),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def best_f1_threshold(y, score) -> float:
    """Threshold that maximises F1 on (y, score); the lowest one if several tie. Used on training
    out-of-fold scores only."""
    precision, recall, thresholds = precision_recall_curve(np.asarray(y).astype(int), score)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def bootstrap_counts(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n) matrix: how often each of n rows is drawn in each resample with replacement."""
    idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int64)
    flat = (idx + n * np.arange(n_boot)[:, None]).ravel()
    return np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(np.float64)


def weighted_auc(y, score, weights) -> np.ndarray:
    """ROC AUC under row weights (one row of counts per resample); tied scores count one half."""
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, dtype=float)
    W = np.atleast_2d(np.asarray(weights, dtype=float))
    order = np.argsort(score, kind="mergesort")
    s, yy, W = score[order], y[order], W[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    pos = np.add.reduceat(W * yy, starts, axis=1)
    neg = np.add.reduceat(W * ~yy, starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    num = (pos * (below + 0.5 * neg)).sum(axis=1)
    den = pos.sum(axis=1) * neg.sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def weighted_threshold_metrics(y, score, threshold, weights) -> dict:
    """Accuracy, precision, recall and F1 at `threshold` under row weights (one row per resample)."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(score, dtype=float) >= threshold
    W = np.atleast_2d(np.asarray(weights, dtype=float))
    tp, fp = W @ (y & pred).astype(float), W @ (~y & pred).astype(float)
    fn, tn = W @ (y & ~pred).astype(float), W @ (~y & ~pred).astype(float)
    precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-300), 0.0)
    recall = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1e-300), 0.0)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-300), 0.0)
    return dict(accuracy=(tp + tn) / W.sum(axis=1), precision=precision, recall=recall, f1=f1)
