"""Numbers published in the paper, and the arithmetic used to compare against them.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Results, Table 1 and Chart 1 (p. 26). Accuracy, precision, recall and F1 are percentages;
    AUC-ROC is a fraction.
"""

MODELS = ["LR", "DT", "RF", "GB", "SVM", "XGB", "LGBM"]

MODEL_NAMES = {
    "LR": "Logistic Regression",
    "DT": "Decision Tree",
    "RF": "Random Forest",
    "GB": "Gradient Boosting",
    "SVM": "Support Vector Machine",
    "XGB": "XGBoost",
    "LGBM": "LightGBM",
    "STACK": "Stacking ensemble",
    "ORACLE": "Oracle (generator probability)",
    "ALWAYS_NO": "Always \"no default\"",
}

METRICS = ["accuracy", "precision", "recall", "f1", "auc"]

TABLE1 = {
    "LR": dict(accuracy=83.2, precision=78.5, recall=76.4, f1=77.4, auc=0.85),
    "DT": dict(accuracy=81.7, precision=76.2, recall=74.8, f1=75.5, auc=0.82),
    "RF": dict(accuracy=89.5, precision=84.3, recall=86.7, f1=85.5, auc=0.92),
    "GB": dict(accuracy=91.3, precision=88.5, recall=87.8, f1=88.1, auc=0.94),
    "SVM": dict(accuracy=84.9, precision=79.7, recall=78.4, f1=79.0, auc=0.86),
    "XGB": dict(accuracy=92.4, precision=89.6, recall=89.0, f1=89.3, auc=0.95),
    "LGBM": dict(accuracy=93.1, precision=90.2, recall=90.1, f1=90.1, auc=0.96),
}

# The paper's dataset: 10,000 customers (p. 23).
PAPER_ROWS = 10_000


def implied_default_share(model: str) -> float:
    """Share of defaulters in the test set implied by one row of Table 1.

    With prevalence p, recall R and precision P: TP = R p, FP = TP (1 - P) / P, FN = (1 - R) p,
    so accuracy = 1 - p (1 - R + R (1 - P) / P). Solved for p.
    """
    row = TABLE1[model]
    acc, prec, rec = row["accuracy"] / 100, row["precision"] / 100, row["recall"] / 100
    return (1 - acc) / (1 - rec + rec * (1 - prec) / prec)
