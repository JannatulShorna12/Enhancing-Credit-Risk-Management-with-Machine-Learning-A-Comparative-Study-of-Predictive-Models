"""Public credit datasets mapped onto the paper's attribute table.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Data Collection (p. 23): the attribute table, mapped onto public data.

The paper's curated 10,000-customer file is not released, and p. 23 names no specific source.
Each dataset below is renamed to the paper's column names where it has a matching field; a field it lacks is absent.

Paper attributes: Customer_ID, Age, Gender, Income, Credit_History_Length, Credit_Utilization,
Debt_to_Income_Ratio, Repayment_Status, Loan_Amount, Loan_Purpose, Default_Status (target).
"""
from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PAPER_NUMERIC = ["Age", "Income", "Credit_History_Length", "Credit_Utilization",
                 "Debt_to_Income_Ratio", "Loan_Amount"]
PAPER_CATEGORICAL = ["Gender", "Repayment_Status", "Loan_Purpose"]
TARGET = "Default_Status"
ID = "Customer_ID"
ORACLE = "_oracle"  # generator probability, never a model input


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    kaggle: str
    filename: str
    sha256: str
    licence: str
    title: str
    mapper: Callable[[pd.DataFrame], pd.DataFrame]
    extra_numeric: tuple = ()
    extra_categorical: tuple = ()
    notes: dict = field(default_factory=dict)


def _india(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=raw.index)
    d[ID] = raw["applicant_id"]
    d["Age"] = raw["age"].astype(float)
    d["Gender"] = raw["gender"]
    d["Income"] = raw["monthly_income_inr"] * 12.0
    d["Credit_History_Length"] = raw["bank_account_vintage_years"]
    d["Credit_Utilization"] = raw["credit_utilization_ratio_pct"] / 100.0
    d["Debt_to_Income_Ratio"] = raw["existing_emi_monthly_inr"] / raw["monthly_income_inr"]
    d["Repayment_Status"] = np.where(raw["late_payments_last_12m"] > 0, "Late", "On-time")
    d["Loan_Amount"] = raw["loan_amount_requested_inr"].astype(float)
    d["Loan_Purpose"] = raw["loan_purpose"]
    for c in ("existing_loans_count", "num_credit_inquiries_last_6m", "late_payments_last_12m",
              "loan_tenure_months", "cibil_score", "interest_rate_offered_pct"):
        d[c] = raw[c].astype(float)
    for c in ("marital_status", "city_tier", "employment_type", "collateral_provided"):
        d[c] = raw[c]
    d[TARGET] = raw["default_flag"].astype(int)
    d[ORACLE] = raw["default_risk_score"] / 100.0
    return d


def _loan2025(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=raw.index)
    d[ID] = np.arange(len(raw))
    d["Age"] = raw["age"].astype(float)
    d["Gender"] = raw["gender"]
    d["Income"] = raw["annual_income"]
    d["Credit_Utilization"] = raw["current_balance"] / raw["total_credit_limit"]
    d["Debt_to_Income_Ratio"] = raw["debt_to_income_ratio"]
    d["Repayment_Status"] = np.where(raw["delinquency_history"] > 0, "Late", "On-time")
    d["Loan_Amount"] = raw["loan_amount"]
    d["Loan_Purpose"] = raw["loan_purpose"]
    for c in ("credit_score", "interest_rate", "loan_term", "installment", "num_of_open_accounts",
              "delinquency_history", "public_records", "num_of_delinquencies"):
        d[c] = raw[c].astype(float)
    for c in ("marital_status", "education_level", "employment_status", "grade_subgrade"):
        d[c] = raw[c]
    d[TARGET] = 1 - raw["loan_paid_back"].astype(int)  # 0 = not paid back = default
    return d


def _laotse(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=raw.index)
    d[ID] = np.arange(len(raw))
    d["Age"] = raw["person_age"].astype(float)
    d["Income"] = raw["person_income"].astype(float)
    d["Credit_History_Length"] = raw["cb_person_cred_hist_length"].astype(float)
    d["Debt_to_Income_Ratio"] = raw["loan_percent_income"]
    d["Repayment_Status"] = raw["cb_person_default_on_file"].map({"Y": "Defaulted", "N": "On-time"})
    d["Loan_Amount"] = raw["loan_amnt"].astype(float)
    d["Loan_Purpose"] = raw["loan_intent"]
    d["person_emp_length"] = raw["person_emp_length"]
    d["loan_int_rate"] = raw["loan_int_rate"]
    d["person_home_ownership"] = raw["person_home_ownership"]
    d["loan_grade"] = raw["loan_grade"]
    d[TARGET] = raw["loan_status"].astype(int)
    return d


def _lendingclub(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=raw.index)
    d[ID] = np.arange(len(raw))
    d["Income"] = np.exp(raw["log.annual.inc"])
    d["Credit_History_Length"] = raw["days.with.cr.line"] / 365.25
    d["Credit_Utilization"] = raw["revol.util"] / 100.0
    d["Debt_to_Income_Ratio"] = raw["dti"] / 100.0
    d["Repayment_Status"] = np.where(raw["delinq.2yrs"] > 0, "Late", "On-time")
    d["Loan_Purpose"] = raw["purpose"]
    for c in ("credit.policy", "int.rate", "installment", "fico", "revol.bal", "inq.last.6mths",
              "delinq.2yrs", "pub.rec"):
        d[c] = raw[c].astype(float)
    d[TARGET] = raw["not.fully.paid"].astype(int)
    return d


DATASETS = {
    "india": DatasetSpec(
        key="india",
        kaggle="mansiaggarwal88/india-personal-loan-default-risk-cibil-2026",
        filename="india_personal_loan_default_risk_2026.csv",
        sha256="f98ebfeef6e60551561ea14e6df637ecea2925217cd0ccf8d9d8cd164e3ac0b7",
        licence="CC0-1.0",
        title="Personal Loan Default Risk & Credit Score (CIBIL)",
        mapper=_india,
        extra_numeric=("existing_loans_count", "num_credit_inquiries_last_6m", "late_payments_last_12m",
                       "loan_tenure_months", "cibil_score", "interest_rate_offered_pct"),
        extra_categorical=("marital_status", "city_tier", "employment_type", "collateral_provided"),
        notes=dict(
            Income="monthly_income_inr x 12",
            Credit_History_Length="bank_account_vintage_years (proxy: age of bank relationship)",
            Credit_Utilization="credit_utilization_ratio_pct / 100",
            Debt_to_Income_Ratio="existing_emi_monthly_inr / monthly_income_inr",
            Repayment_Status="late_payments_last_12m: 0 -> On-time, >=1 -> Late",
            Default_Status="default_flag",
            excluded="default_risk_score (the generator's default probability; used only as an oracle)",
        ),
    ),
    "loan2025": DatasetSpec(
        key="loan2025",
        kaggle="nabihazahid/loan-prediction-dataset-2025",
        filename="loan_dataset_20000.csv",
        sha256="8a9579d43c4fd310a1260c0e7955bf3562d6983285de79da196189271f95da77",
        licence="Apache-2.0",
        title="Loan Prediction Dataset 2025",
        mapper=_loan2025,
        extra_numeric=("credit_score", "interest_rate", "loan_term", "installment", "num_of_open_accounts",
                       "delinquency_history", "public_records", "num_of_delinquencies"),
        extra_categorical=("marital_status", "education_level", "employment_status", "grade_subgrade"),
        notes=dict(
            Credit_History_Length="not available",
            Credit_Utilization="current_balance / total_credit_limit",
            Repayment_Status="delinquency_history: 0 -> On-time, >=1 -> Late",
            Default_Status="1 - loan_paid_back",
        ),
    ),
    "laotse": DatasetSpec(
        key="laotse",
        kaggle="laotse/credit-risk-dataset",
        filename="credit_risk_dataset.csv",
        sha256="ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8",
        licence="CC0-1.0",
        title="Credit Risk Dataset",
        mapper=_laotse,
        extra_numeric=("person_emp_length", "loan_int_rate"),
        extra_categorical=("person_home_ownership", "loan_grade"),
        notes=dict(
            Gender="not available", Credit_Utilization="not available",
            Debt_to_Income_Ratio="loan_percent_income (loan amount / income)",
            Repayment_Status="cb_person_default_on_file: Y -> Defaulted, N -> On-time",
            Default_Status="loan_status",
        ),
    ),
    "lendingclub": DatasetSpec(
        key="lendingclub",
        kaggle="itssuru/loan-data",
        filename="loan_data.csv",
        sha256="91969386d42aa27a910a464b7987a9b225451282fa2934baf2c1afb9ef6480c7",
        licence="DbCL-1.0",
        title="Loan Data (LendingClub 2007-2010, real)",
        mapper=_lendingclub,
        extra_numeric=("credit.policy", "int.rate", "installment", "fico", "revol.bal", "inq.last.6mths",
                       "delinq.2yrs", "pub.rec"),
        notes=dict(
            Age="not available", Gender="not available", Loan_Amount="not available (installment only)",
            Income="exp(log.annual.inc)", Credit_History_Length="days.with.cr.line / 365.25",
            Credit_Utilization="revol.util / 100", Debt_to_Income_Ratio="dti / 100",
            Repayment_Status="delinq.2yrs: 0 -> On-time, >=1 -> Late", Default_Status="not.fully.paid",
        ),
    ),
}


def sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_file(spec: DatasetSpec, data: str | os.PathLike = "data") -> Path:
    """The dataset file inside `data` (a folder, searched recursively, or the file itself)."""
    root = Path(data)
    if root.is_file():
        return root
    direct = root / spec.filename
    if direct.is_file():
        return direct
    hits = sorted(glob.glob(os.path.join(root, "**", spec.filename), recursive=True))
    if hits:
        return Path(hits[0])
    raise FileNotFoundError(
        f"{spec.filename} not found under {root}. Download it with\n"
        f"  kaggle datasets download -d {spec.kaggle} -p data --unzip")


def available_columns(frame: pd.DataFrame, spec: DatasetSpec, extended: bool):
    numeric = [c for c in PAPER_NUMERIC if c in frame]
    categorical = [c for c in PAPER_CATEGORICAL if c in frame]
    if extended:
        numeric += [c for c in spec.extra_numeric if c not in numeric]
        categorical += [c for c in spec.extra_categorical if c not in categorical]
    return numeric, categorical


def load(key: str, data: str | os.PathLike = "data"):
    """Read one dataset and return (frame in paper schema, info dict)."""
    spec = DATASETS[key]
    path = find_file(spec, data)
    digest = sha256(path)
    if digest != spec.sha256:
        raise ValueError(f"{path}: SHA-256 {digest} differs from the pinned {spec.sha256}. "
                         "The Kaggle dataset may have a new version.")
    raw = pd.read_csv(path)
    n_raw = len(raw)
    raw = raw.drop_duplicates().reset_index(drop=True)
    frame = spec.mapper(raw)
    info = dict(key=key, kaggle=spec.kaggle, file=spec.filename, sha256=digest, rows_raw=n_raw,
                duplicates_removed=n_raw - len(raw), rows=len(frame),
                default_share=float(frame[TARGET].mean()), licence=spec.licence)
    return frame, info


def stratified_subsample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified random subset of n rows (the paper used 10,000 customers)."""
    if n >= len(frame):
        return frame
    rng = np.random.default_rng(seed)
    parts = []
    for _, group in frame.groupby(TARGET):
        k = int(round(n * len(group) / len(frame)))
        parts.append(group.iloc[rng.choice(len(group), size=k, replace=False)])
    return pd.concat(parts).sort_index()
