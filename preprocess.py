"""The paper's data processing, feature selection and feature engineering.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Data Processing (pp. 23-24), Feature Selection (p. 24) and Feature Engineering (pp. 24-25).

Every statistic (means, modes, percentiles, category levels, scaling ranges, test p-values, RFE
choices, bin edges) is learned in fit() from the rows passed to it. In the corrected protocol those
are the training rows only, so test rows influence nothing; in the paper-literal protocol they are
all rows (p. 24 prints SMOTE before the split and does not say which rows the later feature
selection and engineering use).

Steps, in the paper's order:
  1. missing values: mean for numerical, mode for categorical attributes
  2. outliers: flagged with the IQR rule, then capped at the 1st and 99th percentiles
  3. encoding: binary attributes to 0/1, multi-class attributes one-hot
  4. Min-Max scaling to [0, 1]
  5. feature selection: correlation test (numerical) and chi-square test (categorical) at p < 0.05,
     Loan_Purpose and Repayment_Status always kept (domain knowledge), then recursive feature
     elimination with a random forest
  6. feature engineering: DTI x utilisation interaction, squared income and credit-history terms,
     log scaling, age groups, loan-size groups, ordinal credit-history bands and a
     utilisation-to-income composite; then Min-Max scaling of the new features
The paper prints SMOTE and the 80:20 split between steps 4 and 5 (p. 24); both are in run.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold

FORCE_KEEP = ("Repayment_Status", "Loan_Purpose")
AGE_EDGES = (30.0, 50.0)            # young < 30 <= middle-aged < 50 <= senior
CHL_EDGES = (2.0, 5.0, 10.0)        # credit-history bands in years


class PaperPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, numeric, categorical, select=True, engineer=True, rfe=True, alpha=0.05,
                 force_keep=FORCE_KEEP, rfe_min=8, random_state=0, n_jobs=-1):
        self.numeric = numeric
        self.categorical = categorical
        self.select = select
        self.engineer = engineer
        self.rfe = rfe
        self.alpha = alpha
        self.force_keep = force_keep
        self.rfe_min = rfe_min
        self.random_state = random_state
        self.n_jobs = n_jobs

    # ----- steps 1-3 -------------------------------------------------------------------------
    def _clean(self, X: pd.DataFrame):
        num = X[list(self.numeric)].astype(float).fillna(self.means_)
        num = num.clip(self.low_, self.high_, axis=1)
        cat = X[list(self.categorical)].copy()
        for c in self.categorical:
            cat[c] = cat[c].astype(object).where(cat[c].notna(), self.modes_[c]).astype(str)
        return num, cat

    def _encode(self, num: pd.DataFrame, cat: pd.DataFrame) -> pd.DataFrame:
        cols = {c: num[c].to_numpy() for c in self.numeric}
        for c in self.categorical:
            levels = self.levels_[c]
            if len(levels) == 2:
                cols[c] = (cat[c] == levels[1]).to_numpy(dtype=float)
            else:
                for level in levels:
                    cols[f"{c}={level}"] = (cat[c] == level).to_numpy(dtype=float)
        return pd.DataFrame(cols, index=num.index)

    # ----- step 6 ------------------------------------------------------------------------------
    def _engineer(self, num: pd.DataFrame) -> pd.DataFrame:
        e = {}
        has = set(self.numeric).__contains__
        if has("Debt_to_Income_Ratio") and has("Credit_Utilization"):
            e["DTI_x_Utilization"] = num["Debt_to_Income_Ratio"] * num["Credit_Utilization"]
        if has("Income"):
            rel_income = num["Income"] / self.income_median_
            e["log_Income"] = np.log1p(num["Income"].clip(lower=0))
            e["log_Income_sq"] = np.log1p(rel_income.clip(lower=0) ** 2)
            if has("Credit_Utilization"):
                e["log_Utilization_to_Income"] = np.log1p(num["Credit_Utilization"].clip(lower=0)
                                                          / rel_income.clip(lower=1e-6))
        if has("Credit_History_Length"):
            chl = num["Credit_History_Length"]
            e["Credit_History_Length_sq"] = chl ** 2
            e["Credit_History_Band"] = np.digitize(chl, CHL_EDGES).astype(float)  # ordinal 0..3
        if has("Loan_Amount"):
            e["log_Loan_Amount"] = np.log1p(num["Loan_Amount"].clip(lower=0))
            size = np.digitize(num["Loan_Amount"], self.loan_edges_)
            for i, name in enumerate(("small", "medium", "large")):
                e[f"Loan_Size={name}"] = (size == i).astype(float)
        if has("Age"):
            group = np.digitize(num["Age"], AGE_EDGES)
            for i, name in enumerate(("young", "middle-aged", "senior")):
                e[f"Age_Group={name}"] = (group == i).astype(float)
        return pd.DataFrame(e, index=num.index)

    @staticmethod
    def _minmax_fit(frame: pd.DataFrame):
        lo, hi = frame.min(), frame.max()
        return lo, (hi - lo).replace(0, 1.0)

    # ----- fit / transform ---------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y).astype(int)
        num = X[list(self.numeric)].astype(float)
        self.missing_share_ = X[list(self.numeric) + list(self.categorical)].isna().mean().round(4).to_dict()
        self.means_ = num.mean()
        num = num.fillna(self.means_)
        q1, q3 = num.quantile(0.25), num.quantile(0.75)
        iqr = q3 - q1
        self.iqr_outlier_share_ = ((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).mean().round(4).to_dict()
        self.low_, self.high_ = num.quantile(0.01), num.quantile(0.99)
        self.modes_ = {c: X[c].mode(dropna=True).iloc[0] for c in self.categorical}
        self.modes_ = {c: str(v) for c, v in self.modes_.items()}
        num, cat = self._clean(X)
        self.levels_ = {c: sorted(cat[c].unique()) for c in self.categorical}

        base = self._encode(num, cat)
        self.base_lo_, self.base_rng_ = self._minmax_fit(base)
        base = (base - self.base_lo_) / self.base_rng_
        self.groups_ = {col: next((c for c in self.categorical if col == c or col.startswith(c + "=")), col)
                        for col in base.columns}

        keep = list(base.columns)
        self.filter_pvalues_, self.rfe_ranking_ = {}, {}
        if self.select:
            keep_vars = []
            for c in self.numeric:
                p = stats.pearsonr(num[c], y)[1] if num[c].std() > 0 else 1.0
                self.filter_pvalues_[c] = float(p)
                if p < self.alpha:
                    keep_vars.append(c)
            for c in self.categorical:
                table = pd.crosstab(cat[c], y)
                p = stats.chi2_contingency(table)[1] if table.shape[0] > 1 and table.shape[1] > 1 else 1.0
                self.filter_pvalues_[c] = float(p)
                if p < self.alpha or c in self.force_keep:
                    keep_vars.append(c)
            keep = [col for col in base.columns if self.groups_[col] in keep_vars]
            forced = [col for col in keep if self.groups_[col] in self.force_keep]
            if self.rfe and len(keep) > self.rfe_min:
                rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=self.n_jobs,
                                            random_state=self.random_state)
                rfe = RFECV(rf, step=1, min_features_to_select=self.rfe_min, scoring="roc_auc",
                            cv=StratifiedKFold(3, shuffle=True, random_state=self.random_state))
                rfe.fit(base[keep].to_numpy(), y)
                self.rfe_ranking_ = dict(zip(keep, map(int, rfe.ranking_)))
                chosen = [col for col, ok in zip(keep, rfe.support_) if ok]
                keep = [col for col in keep if col in chosen or col in forced]
        self.selected_ = keep

        if self.engineer:
            self.income_median_ = float(num["Income"].median()) if "Income" in num else 1.0
            if "Loan_Amount" in num:
                self.loan_edges_ = tuple(num["Loan_Amount"].quantile([1 / 3, 2 / 3]).to_numpy())
            eng = self._engineer(num)
            self.eng_lo_, self.eng_rng_ = self._minmax_fit(eng)
            self.engineered_ = list(eng.columns)
        else:
            self.engineered_ = []
        self.feature_names_ = list(self.selected_) + list(self.engineered_)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        num, cat = self._clean(X)
        base = (self._encode(num, cat) - self.base_lo_) / self.base_rng_
        parts = [base[self.selected_]]
        if self.engineer:
            parts.append((self._engineer(num) - self.eng_lo_) / self.eng_rng_)
        return pd.concat(parts, axis=1).to_numpy(dtype=float)

    def summary(self) -> dict:
        return dict(numeric=list(self.numeric), categorical=list(self.categorical),
                    missing_share=self.missing_share_, iqr_outlier_share=self.iqr_outlier_share_,
                    cap_low=self.low_.round(6).to_dict(), cap_high=self.high_.round(6).to_dict(),
                    filter_pvalues=self.filter_pvalues_, rfe_ranking=self.rfe_ranking_,
                    selected=self.selected_, engineered=self.engineered_, n_features=len(self.feature_names_))
