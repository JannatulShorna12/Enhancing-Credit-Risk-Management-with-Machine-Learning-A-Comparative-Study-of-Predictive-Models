"""The paper's seven classifiers, their search spaces, and TreeSHAP for the boosted trees.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Model Development (p. 25): the seven classifiers and their tuning. SHAP is named in the
    literature review (p. 23); the SHAP values here extend the paper.

The paper tunes learning rate, depth and number of estimators for the boosting models and the
regularisation strength of logistic regression with "grid search and random search" (p. 25) but
gives no values. Grid search is used here for LR, DT and SVM (small spaces) and random search for
RF, GB, XGBoost and LightGBM. LightGBM runs in deterministic column-wise mode so that repeated runs
give identical scores.
"""
from __future__ import annotations

import numpy as np
import xgboost
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SPACES = {
    "LR": ("grid", {"C": [0.01, 0.1, 1.0, 10.0]}, None),
    "DT": ("grid", {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 20, 50]}, None),
    "RF": ("random", {"n_estimators": [200, 400], "max_depth": [None, 10, 20],
                      "min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", 0.5]}, 8),
    "GB": ("random", {"n_estimators": [100, 200, 300], "learning_rate": [0.05, 0.1],
                      "max_depth": [2, 3, 4], "subsample": [0.8, 1.0]}, 8),
    "SVM": ("grid", {"C": [0.5, 2.0, 8.0], "gamma": ["scale"]}, None),
    "XGB": ("random", {"n_estimators": [200, 400, 800], "learning_rate": [0.03, 0.05, 0.1],
                       "max_depth": [3, 4, 6], "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0],
                       "min_child_weight": [1, 5]}, 12),
    "LGBM": ("random", {"n_estimators": [200, 400, 800], "learning_rate": [0.03, 0.05, 0.1],
                        "num_leaves": [15, 31, 63], "min_child_samples": [20, 50], "subsample": [0.8, 1.0],
                        "subsample_freq": [1], "colsample_bytree": [0.8, 1.0]}, 12),
}


def make_model(name: str, seed: int, params: dict | None = None, n_jobs: int = 1):
    params = dict(params or {})
    if name == "LR":
        model = LogisticRegression(max_iter=5000, random_state=seed)
    elif name == "DT":
        model = DecisionTreeClassifier(random_state=seed)
    elif name == "RF":
        model = RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
    elif name == "GB":
        model = GradientBoostingClassifier(random_state=seed)
    elif name == "SVM":
        model = SVC(kernel="rbf", cache_size=1000, random_state=seed)
    elif name == "XGB":
        model = XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=n_jobs, random_state=seed,
                              verbosity=0)
    elif name == "LGBM":
        model = LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1, deterministic=True,
                               force_col_wise=True)
    else:
        raise KeyError(name)
    return model.set_params(**params)


def candidates(name: str, seed: int, quick: bool = False) -> list[dict]:
    kind, space, n_iter = SPACES[name]
    if kind == "grid":
        cands = list(ParameterGrid(space))
    else:
        cands = list(ParameterSampler(space, n_iter=n_iter, random_state=seed))
    cands = [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in c.items()} for c in cands]
    return cands[:2] if quick else cands


def predict_score(model, X) -> np.ndarray:
    """Probability of default; the SVM margin goes through a logistic so 0.5 equals margin 0."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-model.decision_function(X)))


def tree_shap(model, X) -> tuple[np.ndarray, np.ndarray]:
    """Exact TreeSHAP contributions of XGBoost or LightGBM, in log-odds: (contributions, base value).

    contributions.sum(axis=1) + base equals the model's raw margin for every row.
    """
    if isinstance(model, LGBMClassifier):
        out = model.booster_.predict(X, pred_contrib=True)
    elif isinstance(model, XGBClassifier):
        out = model.get_booster().predict(xgboost.DMatrix(X), pred_contribs=True)
    else:
        raise TypeError(type(model).__name__)
    out = np.asarray(out, dtype=float)
    return out[:, :-1], out[:, -1]
