"""Fast unit tests on small fabricated data (no download): mapping, leakage, ties, bootstrap, report.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Not a section of the paper. Unit tests for the pipeline: Data Collection mapping (p. 23),
    Data Processing, Feature Selection and Engineering (pp. 23-25), the SMOTE and split order
    (p. 24), Model Evaluation (p. 25) and the Table 1 arithmetic (p. 26).

    python test_credit.py
"""
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import loans
import report
import run
from loans import ORACLE, PAPER_CATEGORICAL, PAPER_NUMERIC, TARGET, available_columns, load, stratified_subsample
from metrics import (best_f1_threshold, bootstrap_counts, classification_metrics, weighted_auc,
                     weighted_threshold_metrics)
from paper import TABLE1, implied_default_share
from preprocess import PaperPreprocessor

QUIET = dict(log=lambda *a, **k: None)


def fake_india(n=600, seed=0):
    """Random rows in the column layout of the India CIBIL 2026 file (values are made up)."""
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.7, 0.5, n).round(-2)
    late = rng.poisson(1.2, n)
    util = rng.uniform(0, 100, n)
    p = 1 / (1 + np.exp(-(-4 + 0.6 * late + 0.03 * util - 0.5 * np.log(income / 45000))))
    df = pd.DataFrame(dict(
        applicant_id=[f"A{i:05d}" for i in range(n)],
        age=rng.integers(21, 66, n),
        gender=rng.choice(["Male", "Female", "Other"], n, p=[0.6, 0.38, 0.02]),
        marital_status=rng.choice(["Married", "Single"], n),
        city_tier=rng.choice(["Tier 1", "Tier 2", "Tier 3"], n),
        state=rng.choice(["X", "Y"], n),
        employment_type=rng.choice(["Salaried - Private", "Business Owner"], n),
        bank_account_vintage_years=rng.uniform(0.5, 25, n).round(1),
        monthly_income_inr=income,
        existing_loans_count=rng.integers(0, 5, n),
        existing_emi_monthly_inr=(income * rng.uniform(0, 0.5, n)).round(-2),
        credit_utilization_ratio_pct=util.round(1),
        num_credit_inquiries_last_6m=rng.integers(0, 5, n).astype(float),
        late_payments_last_12m=late,
        loan_amount_requested_inr=rng.lognormal(11.8, 0.6, n).round(-3),
        loan_tenure_months=rng.choice([12, 24, 36], n),
        loan_purpose=rng.choice(["Education", "Wedding", "Home Renovation"], n),
        collateral_provided=rng.choice(["Yes", "No"], n),
        cibil_score=rng.integers(360, 866, n),
        interest_rate_offered_pct=rng.uniform(10, 26, n).round(2),
        default_risk_score=(p * 100).round(2),
        default_flag=rng.binomial(1, p),
    ))
    df.loc[rng.choice(n, 10, replace=False), "bank_account_vintage_years"] = np.nan
    df.loc[rng.choice(n, 10, replace=False), "existing_emi_monthly_inr"] = np.nan
    return df


class FakeIndia(unittest.TestCase):
    """Writes the fabricated file to a temporary data folder and pins its hash for the test."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data = Path(self._tmp.name)
        self.raw = fake_india()
        spec = loans.DATASETS["india"]
        path = self.data / spec.filename
        self.raw.to_csv(path, index=False)
        patcher = mock.patch.dict(loans.DATASETS, {"india": dataclasses.replace(spec, sha256=loans.sha256(path))})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def split(self):
        frame, _ = load("india", self.data)
        num, cat = available_columns(frame, loans.DATASETS["india"], extended=False)
        X, y = frame[num + cat], frame[TARGET].to_numpy()
        return X.iloc[:450], y[:450], X.iloc[450:].copy(), y[450:], num, cat


class Data(FakeIndia):
    def test_india_mapping(self):
        frame, info = load("india", self.data)
        for col in PAPER_NUMERIC + PAPER_CATEGORICAL + [TARGET]:
            self.assertIn(col, frame)
        raw = self.raw
        self.assertTrue(np.allclose(frame["Income"], raw["monthly_income_inr"] * 12))
        self.assertTrue(frame["Credit_Utilization"].between(0, 1).all())
        self.assertTrue(((frame["Repayment_Status"] == "Late") == (raw["late_payments_last_12m"] > 0)).all())
        self.assertTrue((frame[TARGET] == raw["default_flag"]).all())
        self.assertTrue(np.allclose(frame[ORACLE], raw["default_risk_score"] / 100))
        self.assertEqual((info["rows"], info["duplicates_removed"]), (len(raw), 0))

    def test_hash_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as d:
            fake_india(50).to_csv(Path(d) / loans.DATASETS["india"].filename, index=False)
            with mock.patch.dict(loans.DATASETS, {"india": dataclasses.replace(loans.DATASETS["india"], sha256="0")}):
                with self.assertRaises(ValueError):
                    load("india", d)

    def test_oracle_and_target_never_features(self):
        frame, _ = load("india", self.data)
        for extended in (False, True):
            num, cat = available_columns(frame, loans.DATASETS["india"], extended)
            self.assertFalse({ORACLE, TARGET, "default_risk_score"} & set(num + cat))
        num, cat = available_columns(frame, loans.DATASETS["india"], False)
        self.assertEqual(set(num + cat), set(PAPER_NUMERIC + PAPER_CATEGORICAL))

    def test_stratified_subsample(self):
        frame, _ = load("india", self.data)
        sub = stratified_subsample(frame, 300, seed=1)
        self.assertLessEqual(abs(len(sub) - 300), 1)
        self.assertLess(abs(sub[TARGET].mean() - frame[TARGET].mean()), 0.01)
        self.assertTrue(sub.index.is_unique)


class Mappings(unittest.TestCase):
    def test_loan2025_target_is_inverted(self):
        raw = pd.DataFrame(dict(age=[30, 40], gender=["Male", "Female"], annual_income=[5e4, 6e4],
                                current_balance=[1e3, 3e3], total_credit_limit=[1e4, 1e4],
                                debt_to_income_ratio=[0.1, 0.3], delinquency_history=[0, 2],
                                loan_amount=[1e4, 2e4], loan_purpose=["Home", "Car"], credit_score=[700, 600],
                                interest_rate=[10, 12], loan_term=[36, 60], installment=[300, 500],
                                num_of_open_accounts=[3, 4], public_records=[0, 1], num_of_delinquencies=[0, 2],
                                marital_status=["Single", "Married"], education_level=["PhD", "Other"],
                                employment_status=["Employed", "Unemployed"], grade_subgrade=["A1", "C3"],
                                loan_paid_back=[1, 0]))
        frame = loans.DATASETS["loan2025"].mapper(raw)
        self.assertEqual(list(frame[TARGET]), [0, 1])
        self.assertEqual(list(frame["Repayment_Status"]), ["On-time", "Late"])
        self.assertTrue(np.allclose(frame["Credit_Utilization"], [0.1, 0.3]))
        self.assertNotIn("Credit_History_Length", frame)

    def test_laotse_mapping(self):
        raw = pd.DataFrame(dict(person_age=[22, 35], person_income=[3e4, 9e4], person_home_ownership=["RENT", "OWN"],
                                person_emp_length=[1.0, np.nan], loan_intent=["EDUCATION", "MEDICAL"],
                                loan_grade=["A", "D"], loan_amnt=[5000, 12000], loan_int_rate=[8.0, 15.0],
                                loan_status=[0, 1], loan_percent_income=[0.17, 0.13],
                                cb_person_default_on_file=["N", "Y"], cb_person_cred_hist_length=[3, 9]))
        frame = loans.DATASETS["laotse"].mapper(raw)
        self.assertEqual(list(frame["Repayment_Status"]), ["On-time", "Defaulted"])
        self.assertEqual(list(frame[TARGET]), [0, 1])
        self.assertFalse({"Gender", "Credit_Utilization"} & set(frame))

    def test_lendingclub_mapping(self):
        raw = pd.DataFrame({"credit.policy": [1, 0], "purpose": ["credit_card", "educational"],
                            "int.rate": [0.11, 0.15], "installment": [300.0, 120.0],
                            "log.annual.inc": [np.log(60000), np.log(30000)], "dti": [19.5, 4.0], "fico": [737, 662],
                            "days.with.cr.line": [3652.5, 730.5], "revol.bal": [28854, 3511],
                            "revol.util": [52.1, 25.6], "inq.last.6mths": [0, 2], "delinq.2yrs": [0, 1],
                            "pub.rec": [0, 0], "not.fully.paid": [0, 1]})
        frame = loans.DATASETS["lendingclub"].mapper(raw)
        self.assertTrue(np.allclose(frame["Income"], [60000, 30000]))
        self.assertTrue(np.allclose(frame["Credit_History_Length"], [10, 2]))
        self.assertTrue(np.allclose(frame["Debt_to_Income_Ratio"], [0.195, 0.04]))
        self.assertEqual(list(frame[TARGET]), [0, 1])


class Preprocessing(FakeIndia):
    def test_statistics_come_from_training_rows_only(self):
        Xtr, ytr, Xte, _, num, cat = self.split()
        prep = PaperPreprocessor(num, cat, random_state=0).fit(Xtr, ytr)
        self.assertTrue(np.allclose(prep.means_[num], Xtr[num].astype(float).mean()))
        before = prep.transform(Xtr)
        Xte.loc[:, "Income"] = 1e12  # an absurd test value must not change anything learned
        prep.transform(Xte)
        self.assertTrue(np.allclose(before, prep.transform(Xtr)))

    def test_output_is_finite_scaled_and_capped(self):
        Xtr, ytr, Xte, _, num, cat = self.split()
        prep = PaperPreprocessor(num, cat, random_state=0).fit(Xtr, ytr)
        A = prep.transform(Xtr)
        self.assertTrue(np.isfinite(A).all() and A.min() >= -1e-9 and A.max() <= 1 + 1e-9)
        Xte.loc[:, "Loan_Amount"] = 1e15
        B = prep.transform(Xte)
        self.assertTrue(np.isfinite(B).all())
        if "Loan_Amount" in prep.selected_:
            self.assertLessEqual(B[:, prep.feature_names_.index("Loan_Amount")].max(), 1 + 1e-9)

    def test_domain_features_always_kept(self):
        Xtr, ytr, _, _, num, cat = self.split()
        noise = np.random.default_rng(0).integers(0, 2, len(ytr))  # labels unrelated to any feature
        prep = PaperPreprocessor(num, cat, random_state=0).fit(Xtr, noise)
        self.assertLessEqual({"Repayment_Status", "Loan_Purpose"}, {prep.groups_[c] for c in prep.selected_})

    def test_unseen_category_and_missing_values(self):
        Xtr, ytr, Xte, _, num, cat = self.split()
        prep = PaperPreprocessor(num, cat, select=False, random_state=0).fit(Xtr, ytr)
        Xte.loc[Xte.index[:5], "Loan_Purpose"] = "Something new"
        Xte.loc[Xte.index[5:10], "Age"] = np.nan
        Xte.loc[Xte.index[10:15], "Gender"] = np.nan
        out = prep.transform(Xte)
        self.assertTrue(np.isfinite(out).all() and out.shape[1] == len(prep.feature_names_))

    def test_engineered_features_present(self):
        Xtr, ytr, _, _, num, cat = self.split()
        prep = PaperPreprocessor(num, cat, select=False, random_state=0).fit(Xtr, ytr)
        for name in ("DTI_x_Utilization", "log_Income_sq", "Credit_History_Length_sq", "Credit_History_Band",
                     "log_Utilization_to_Income", "Loan_Size=large", "Age_Group=senior"):
            self.assertIn(name, prep.engineered_)


class Leakage(FakeIndia):
    def test_smote_only_sees_training_folds(self):
        seen = []
        real = run.SMOTE

        class Recorder(real):
            def fit_resample(self, X, y):
                seen.append(len(y))
                return super().fit_resample(X, y)

        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 4))
        y = (X[:, 0] + rng.normal(size=300) > 1.2).astype(int)
        with mock.patch.object(run, "SMOTE", Recorder):
            out = run.cv_search("LR", X, y, seed=0, folds=3, smote=True, quick=True, n_jobs=1)
        self.assertTrue(seen and max(seen) <= 200)  # 2/3 of the rows: validation folds never oversampled
        self.assertEqual(out["oof"].shape, (300,))

    def test_corrected_preprocessing_never_sees_test_rows(self):
        fitted = []
        real_fit = PaperPreprocessor.fit

        def spy(self, X, y):
            fitted.append(set(X.index))
            return real_fit(self, X, y)

        with mock.patch.object(PaperPreprocessor, "fit", spy):
            rec, pred, _ = run.run("india", "corrected", 0, data=self.data, quick=True, folds=3, n_jobs=1,
                                   models=["LR", "DT"], **QUIET)
        test_rows = set(pred["row"])
        self.assertTrue(fitted)
        for rows in fitted:
            self.assertFalse(rows & test_rows)
        self.assertEqual(rec["split"]["n_train"] + rec["split"]["n_test"], 600)
        self.assertEqual(rec["split"]["synthetic_test_rows"], 0)
        self.assertEqual(rec["split"]["test_rows_duplicating_train"], 0)

    def test_protocol_rules(self):
        for protocol in ("corrected", "improved"):
            rec, pred, _ = run.run("india", protocol, 0, data=self.data, quick=True, folds=3, n_jobs=1,
                                   models=["LR", "DT"], **QUIET)
            self.assertTrue(pred["row"].is_unique and pred["row"].between(0, 599).all())
            self.assertIn("ORACLE", pred)
            if protocol == "corrected":
                self.assertEqual(rec["config"]["smote"], "train folds only")
                self.assertTrue(all(r["test"]["threshold"] == 0.5 for r in rec["models"].values()))
            else:
                self.assertEqual(rec["config"]["smote"], "none")
                self.assertGreater(rec["preprocessing"]["n_features"], 20)  # extra fields, no selection

    def test_paper_literal_puts_synthetic_rows_in_test(self):
        rec, pred, _ = run.run("india", "paper_literal", 0, data=self.data, quick=True, folds=3, n_jobs=1,
                               models=["LR"], **QUIET)
        self.assertGreater(rec["split"]["synthetic_test_rows"], 0)
        self.assertEqual(rec["split"]["synthetic_test_rows"], int((pred["row"] < 0).sum()))
        self.assertLess(abs(rec["split"]["test_default_share"] - 0.5), 0.01)
        self.assertIsNone(rec["oracle"])

    def test_learning_curve_full_fraction_repeats_the_run(self):
        rec, _, extras = run.run("india", "corrected", 0, data=self.data, quick=True, folds=3, n_jobs=1,
                                 models=["LR", "DT"], curves=True, **QUIET)
        full = extras["curve"][extras["curve"].fraction == 1.0].set_index("model")
        for m in ("LR", "DT"):
            self.assertAlmostEqual(full.loc[m, "auc"], rec["models"][m]["test"]["auc"], places=12)
        self.assertTrue((extras["curve"].groupby("fraction").n_train.first().diff().dropna() > 0).all())


class Shap(unittest.TestCase):
    def test_contributions_add_up_to_the_margin(self):
        from models import make_model, tree_shap
        rng = np.random.default_rng(1)
        X = rng.normal(size=(400, 5))
        y = (X[:, 0] - X[:, 1] + rng.normal(size=400) > 0).astype(int)
        for name, margin in (("LGBM", lambda m: m.predict(X, raw_score=True)),
                             ("XGB", lambda m: m.predict(X, output_margin=True))):
            model = make_model(name, 0, dict(n_estimators=30)).fit(X, y)
            contrib, base = tree_shap(model, X)
            self.assertEqual(contrib.shape, X.shape)
            self.assertTrue(np.allclose(contrib.sum(axis=1) + base, margin(model), atol=1e-4), name)

    def test_importance_counts_a_dropped_feature_as_zero(self):
        def rec(seed, shap):
            return dict(config=dict(dataset="india", protocol="corrected", seed=seed, n_rows=None),
                        models=dict(LGBM=dict(shap_mean_abs=shap)))
        table = report.shap_table([rec(0, dict(a=1.0, b=0.4)), rec(1, dict(a=3.0))]).set_index("feature")
        self.assertAlmostEqual(table.loc["a", "mean"], 2.0)
        self.assertAlmostEqual(table.loc["b", "mean"], 0.2)
        self.assertEqual((table.loc["b", "min"], table.loc["b", "max"]), (0.0, 0.4))
        self.assertEqual((int(table.loc["a", "n_selected"]), int(table.loc["b", "n_selected"])), (2, 1))
        self.assertTrue((table.n_seeds == 2).all())


class Metrics(unittest.TestCase):
    def test_counts_and_threshold_tie(self):
        y = np.array([0, 0, 0, 1, 1])
        s = np.array([0.1, 0.6, 0.2, 0.7, 0.4])
        m = classification_metrics(y, s)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 2))
        self.assertAlmostEqual(m["f1"], 0.5)
        self.assertEqual(classification_metrics([0, 1], [0.5, 0.5])["tp"], 1)  # score == threshold -> default
        self.assertAlmostEqual(classification_metrics([0, 1], [0.5, 0.5])["auc"], 0.5)  # full tie -> one half

    def test_weighted_auc_matches_sklearn_with_ties_and_weights(self):
        rng = np.random.default_rng(3)
        y = rng.integers(0, 2, 300)
        s = np.round(rng.uniform(size=300), 1)  # only 11 distinct values: many ties
        self.assertAlmostEqual(weighted_auc(y, s, np.ones(300))[0], roc_auc_score(y, s), places=12)
        w = rng.integers(0, 4, 300)
        self.assertAlmostEqual(weighted_auc(y, s, w)[0], roc_auc_score(y, s, sample_weight=w), places=12)
        rep = np.repeat(np.arange(300), w)  # weights = repeated rows
        self.assertAlmostEqual(weighted_auc(y, s, w)[0], roc_auc_score(y[rep], s[rep]), places=12)

    def test_weighted_threshold_metrics_with_unit_weights(self):
        rng = np.random.default_rng(4)
        y = rng.integers(0, 2, 200)
        s = np.round(rng.uniform(size=200), 2)
        ref = classification_metrics(y, s, 0.37)
        got = weighted_threshold_metrics(y, s, 0.37, np.ones(200))
        for k in ("accuracy", "precision", "recall", "f1"):
            self.assertAlmostEqual(got[k][0], ref[k], places=12)

    def test_best_f1_threshold_groups_tied_scores(self):
        self.assertAlmostEqual(best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])), 0.8)
        self.assertAlmostEqual(best_f1_threshold(np.array([0, 1, 0, 1]), np.array([0.4, 0.4, 0.9, 0.9])), 0.4)

    def test_bootstrap_counts(self):
        a = bootstrap_counts(50, 20, np.random.default_rng(7))
        b = bootstrap_counts(50, 20, np.random.default_rng(7))
        self.assertTrue((a == b).all() and (a.sum(axis=1) == 50).all() and a.shape == (20, 50))
        self.assertGreater(len(np.unique(a, axis=0)), 1)


class Paper(unittest.TestCase):
    def test_table1(self):
        self.assertEqual(len(TABLE1), 7)
        self.assertEqual(max(TABLE1, key=lambda m: TABLE1[m]["auc"]), "LGBM")
        for m, row in TABLE1.items():
            p, r = row["precision"], row["recall"]
            self.assertLess(abs(2 * p * r / (p + r) - row["f1"]), 0.051)  # F1 is the harmonic mean
            pi = implied_default_share(m)
            acc = 1 - pi * (1 - r / 100) - pi * (r / 100) * (1 - p / 100) / (p / 100)
            self.assertAlmostEqual(acc, row["accuracy"] / 100, places=9)
            self.assertTrue(0.3 < pi < 0.4)

    def test_reweighting(self):
        def long(tp, fn, tn, fp, model="LR"):
            return pd.DataFrame([dict(dataset="india", variant="corrected", seed=0, model=model,
                                      tp=tp, fn=fn, tn=tn, fp=fp)])
        tp, fn, tn, fp = 30, 10, 50, 10
        row = report.reweighted(long(tp, fn, tn, fp), "india", "corrected", (tp + fn) / 100).iloc[0]
        self.assertAlmostEqual(row.prec_, tp / (tp + fp))
        self.assertAlmostEqual(row.acc_, (tp + tn) / 100)
        hi = report.reweighted(long(20, 20, 900, 60), "india", "corrected", 0.36).iloc[0]
        lo = report.reweighted(long(20, 20, 900, 60), "india", "corrected", 0.04).iloc[0]
        self.assertAlmostEqual(hi.recall_, 0.5)
        self.assertGreater(hi.prec_, lo.prec_)
        both = pd.concat([long(30, 10, 50, 10), long(0, 40, 60, 0, model="ALWAYS_NO")])
        self.assertEqual(set(report.reweighted(both, "india", "corrected", 0.36).model), {"LR"})


class EndToEnd(FakeIndia):
    def test_run_report_figures(self):
        import figures
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "results"
            argv = ["run.py", "--jobs", "india:corrected", "india:paper_literal", "--seeds", "0", "1", "--quick",
                    "--models", "LR", "DT", "XGB", "LGBM", "--n-jobs", "1", "--data", str(self.data),
                    "--out", str(out), "--shap-rows", "50", "--curves"]
            with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
                run.main()
            with mock.patch.object(sys, "argv", ["report.py", "--results", str(out), "--bootstrap", "50",
                                                 "--include-quick"]), mock.patch("builtins.print"):
                report.main()
            boot = pd.read_csv(out / "tables" / "bootstrap.csv")
            summary = pd.read_csv(out / "tables" / "summary.csv")
            self.assertTrue((boot.ci_low <= boot.ci_high).all())
            auc = summary[(summary.model == "LR") & (summary.variant == "corrected")].auc_mean.iloc[0]
            ci = boot[(boot.model == "LR") & (boot.variant == "corrected") & (boot.metric == "auc")].iloc[0]
            self.assertTrue(ci.ci_low - 1e-9 <= auc <= ci.ci_high + 1e-9)
            first = (out / "tables" / "bootstrap.csv").read_bytes()
            with mock.patch.object(sys, "argv", ["report.py", "--results", str(out), "--bootstrap", "50",
                                                 "--include-quick"]), mock.patch("builtins.print"):
                report.main()
            self.assertEqual(first, (out / "tables" / "bootstrap.csv").read_bytes())  # deterministic
            figs = Path(d) / "figures"
            with mock.patch.object(sys, "argv", ["figures.py", "--results", str(out), "--out", str(figs)]), \
                    mock.patch("builtins.print"):
                figures.main()
            self.assertGreaterEqual(len(list(figs.glob("*.png"))), 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
