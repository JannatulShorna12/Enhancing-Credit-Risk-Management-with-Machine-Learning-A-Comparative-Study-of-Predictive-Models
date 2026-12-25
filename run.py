"""Run the study: split, preprocess, tune, refit, stack and score, for each dataset, protocol and seed.

Paper
    Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous
    Shorna, Md Sakib Mia and Sajidul Islam Khan, "Enhancing Credit Risk Management with Machine
    Learning: A Comparative Study of Predictive Models for Credit Default Prediction", The
    American Journal of Applied Sciences, vol. 7, no. 01, pp. 21-30, 2025.
    https://doi.org/10.37547/tajas/Volume07Issue01-04
Paper sections
    Data Processing (SMOTE and the 80:20 split, p. 24), Model Development (grid and random
    search, stratified k-fold, stacking, p. 25) and Model Evaluation (p. 25). TreeSHAP values
    and learning curves extend the paper.

Protocols
    paper_literal  SMOTE on all rows, then the 80:20 split, in the order printed on p. 24. The paper
                   describes feature selection and engineering after the split (pp. 24-25) and does
                   not say which rows they use; this protocol fits them on all rows as well.
                   Synthetic defaulters land in the test set, which inflates every score. Reported
                   to show the size of that effect, never as a result.
    corrected      The paper's steps without leakage (main result). Stratified 80:20 split first;
                   every statistic fitted on the 80 %; SMOTE inside each training fold and before the
                   final refit only; decision threshold 0.5.
    improved       New work beyond the paper: the paper's attributes plus the dataset's other
                   applicant and loan fields (extra_numeric and extra_categorical in loans.py), no
                   feature selection, no SMOTE, and the threshold that maximises F1 on training
                   out-of-fold scores.

    python run.py --jobs india:corrected --seeds 0 1 2 3 4 --curves --shap-rows 2000
    python run.py --jobs india:paper_literal india:improved india:corrected:10000 lendingclub:corrected
    python run.py --jobs india:corrected --seeds 0 --quick        # smoke run, a few minutes

Writes results/runs/<tag>.json, results/predictions/<tag>.csv.gz and, when asked,
results/shap/<tag>.csv.gz and results/learning_curves/<tag>.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from loans import DATASETS, ORACLE, TARGET, available_columns, load, stratified_subsample
from metrics import best_f1_threshold, classification_metrics
from models import candidates, make_model, predict_score, tree_shap
from paper import MODELS
from preprocess import PaperPreprocessor

PROTOCOLS = ("corrected", "paper_literal", "improved")
CURVE_FRACTIONS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
GZIP = {"method": "gzip", "mtime": 0}  # byte-identical files for identical content


def cv_search(name, X, y, seed, folds=5, smote=True, quick=False, n_jobs=-1):
    """Stratified k-fold search. SMOTE, when used, is fitted on the training folds only, so every
    validation fold contains real rows only. Returns the best settings and their out-of-fold scores."""
    cands = candidates(name, seed, quick)
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y))

    def task(ci, fi):
        tr, va = splits[fi]
        Xa, ya = X[tr], y[tr]
        if smote:
            Xa, ya = SMOTE(random_state=seed).fit_resample(Xa, ya)
        start = time.time()
        model = make_model(name, seed, cands[ci]).fit(Xa, ya)
        return ci, fi, predict_score(model, X[va]), time.time() - start

    out = Parallel(n_jobs=n_jobs)(delayed(task)(ci, fi) for ci in range(len(cands)) for fi in range(folds))
    oof = np.zeros((len(cands), len(y)))
    auc = np.zeros((len(cands), folds))
    sec = np.zeros((len(cands), folds))
    for ci, fi, score, s in out:
        va = splits[fi][1]
        oof[ci, va] = score
        auc[ci, fi] = roc_auc_score(y[va], score)
        sec[ci, fi] = s
    mean = auc.mean(axis=1)
    best = int(np.argmax(mean))
    table = [dict(params=c, cv_auc_mean=float(mean[i]), cv_auc_sd=float(auc[i].std()),
                  fit_sec=float(sec[i].mean())) for i, c in enumerate(cands)]
    return dict(best_params=cands[best], cv_auc_mean=float(mean[best]), cv_auc_sd=float(auc[best].std()),
                oof=oof[best], table=table)


def environment() -> dict:
    import imblearn, joblib, lightgbm, matplotlib, scipy, sklearn, xgboost
    return dict(python=sys.version.split()[0], platform=platform.platform(), cpus=os.cpu_count(),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, imblearn=imblearn.__version__,
                xgboost=xgboost.__version__, lightgbm=lightgbm.__version__, joblib=joblib.__version__,
                matplotlib=matplotlib.__version__, pythonhashseed=os.environ.get("PYTHONHASHSEED"),
                code=os.environ.get("CREDIT_CODE_HASH", "local"))


def _row_hashes(frame: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def learning_curve(X, y, tr, te, numeric, categorical, tuned, seed, n_jobs, log):
    """Corrected protocol on stratified subsets of the training split, scored on the same test split.
    The preprocessing and SMOTE are refitted on each subset; model settings are the tuned ones.
    Subsets with fewer than 20 defaults are skipped."""
    rows = []
    for frac in CURVE_FRACTIONS:
        if frac < 1 and frac * y[tr].sum() < 20:  # too few defaults for SMOTE and a stable fit
            continue
        if frac < 1:
            sub, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=seed)
        else:
            sub = tr
        prep = PaperPreprocessor(numeric, categorical, select=True, random_state=seed,
                                 n_jobs=n_jobs).fit(X.iloc[sub], y[sub])
        Xs, Xte = prep.transform(X.iloc[sub]), prep.transform(X.iloc[te])
        Xfit, yfit = SMOTE(random_state=seed).fit_resample(Xs, y[sub])
        for name, params in tuned.items():
            model = make_model(name, seed, params, n_jobs=n_jobs).fit(Xfit, yfit)
            m = classification_metrics(y[te], predict_score(model, Xte))
            rows.append(dict(seed=seed, fraction=frac, n_train=len(sub), model=name, auc=m["auc"], f1=m["f1"],
                             recall=m["recall"], precision=m["precision"], accuracy=m["accuracy"]))
        log(f"  learning curve {frac:.2f} ({len(sub)} rows) done", flush=True)
    return pd.DataFrame(rows)


def run(dataset: str, protocol: str, seed: int, *, data="data", quick=False, n_rows=None, folds=5,
        n_jobs=-1, models=MODELS, log=print, shap_rows=0, curves=False):
    """One run. Returns (record, predictions, extras) where extras may hold 'shap' and 'curve' frames."""
    if protocol not in PROTOCOLS:
        raise KeyError(protocol)
    start = time.time()
    spec = DATASETS[dataset]
    frame, info = load(dataset, data)
    if n_rows:
        frame = stratified_subsample(frame, n_rows, seed)
    if quick:
        frame = stratified_subsample(frame, min(len(frame), 3000), seed)
        folds = min(folds, 3)
    frame = frame.reset_index(drop=True)
    numeric, categorical = available_columns(frame, spec, extended=protocol == "improved")
    X, y = frame[numeric + categorical], frame[TARGET].to_numpy(dtype=int)
    oracle = frame[ORACLE].to_numpy(dtype=float) if ORACLE in frame else None
    smote_cv = protocol == "corrected"

    if protocol in ("corrected", "improved"):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
        prep = PaperPreprocessor(numeric, categorical, select=protocol == "corrected", random_state=seed,
                                 n_jobs=n_jobs).fit(X.iloc[tr], y[tr])
        Xtr, Xte = prep.transform(X.iloc[tr]), prep.transform(X.iloc[te])
        ytr, yte = y[tr], y[te]
        test_rows = te
        hashes = _row_hashes(X)
        dup_test = int(np.isin(hashes[te], hashes[tr]).sum())
    else:  # paper_literal: fit on all rows, oversample, then split
        prep = PaperPreprocessor(numeric, categorical, select=True, random_state=seed, n_jobs=n_jobs).fit(X, y)
        Xall, yall = SMOTE(random_state=seed).fit_resample(prep.transform(X), y)
        rows = np.r_[np.arange(len(y)), -np.ones(len(yall) - len(y), dtype=int)]  # -1 = synthetic
        tr, te = train_test_split(np.arange(len(yall)), test_size=0.2, stratify=yall, random_state=seed)
        Xtr, Xte, ytr, yte = Xall[tr], Xall[te], yall[tr], yall[te]
        test_rows = rows[te]
        dup_test = None
    log(f"[{dataset}/{protocol}{f'/n{n_rows}' if n_rows else ''}/seed{seed}] train {len(ytr)} test {len(yte)} "
        f"features {Xtr.shape[1]} test default share {yte.mean():.3f}", flush=True)

    rng = np.random.default_rng(seed)
    shap_idx = np.sort(rng.choice(len(yte), size=min(shap_rows, len(yte)), replace=False)) if shap_rows else None
    results, oof, test_scores, shap_parts = {}, {}, {}, []
    for name in models:
        s = cv_search(name, Xtr, ytr, seed, folds, smote_cv, quick, n_jobs)
        t = time.time()
        Xfit, yfit = SMOTE(random_state=seed).fit_resample(Xtr, ytr) if smote_cv else (Xtr, ytr)
        model = make_model(name, seed, s["best_params"], n_jobs=n_jobs).fit(Xfit, yfit)
        fit_sec = time.time() - t
        score = predict_score(model, Xte)
        threshold = best_f1_threshold(ytr, s["oof"]) if protocol == "improved" else 0.5
        results[name] = dict(best_params=s["best_params"], cv_auc_mean=s["cv_auc_mean"],
                             cv_auc_sd=s["cv_auc_sd"], candidates=s["table"], fit_sec=fit_sec,
                             test=classification_metrics(yte, score, threshold))
        if name in ("XGB", "LGBM"):
            contrib, _ = tree_shap(model, Xte)
            results[name]["shap_mean_abs"] = dict(zip(prep.feature_names_, np.abs(contrib).mean(axis=0).round(6)))
            if shap_idx is not None:
                part = pd.DataFrame(contrib[shap_idx], columns=[f"shap:{f}" for f in prep.feature_names_])
                values = pd.DataFrame(Xte[shap_idx], columns=[f"x:{f}" for f in prep.feature_names_])
                shap_parts.append(pd.concat([pd.DataFrame(dict(model=name, row=test_rows[shap_idx])),
                                             part, values], axis=1))
        oof[name], test_scores[name] = s["oof"], score
        m = results[name]["test"]
        log(f"  {name:5s} cv AUC {s['cv_auc_mean']:.4f}  test acc {m['accuracy']:.4f} prec {m['precision']:.4f} "
            f"rec {m['recall']:.4f} F1 {m['f1']:.4f} AUC {m['auc']:.4f}  ({fit_sec:.1f}s)", flush=True)

    if len(models) > 1:  # performance-weighted logistic stack on out-of-fold scores (p. 25)
        Z = np.column_stack([oof[m] for m in models])
        Zte = np.column_stack([test_scores[m] for m in models])
        meta = LogisticRegression(max_iter=5000, class_weight="balanced" if smote_cv else None).fit(Z, ytr)
        score = meta.predict_proba(Zte)[:, 1]
        threshold = 0.5
        if protocol == "improved":
            meta_oof = cross_val_predict(meta, Z, ytr, method="predict_proba",
                                         cv=StratifiedKFold(folds, shuffle=True, random_state=seed))[:, 1]
            threshold = best_f1_threshold(ytr, meta_oof)
        results["STACK"] = dict(weights=dict(zip(models, map(float, meta.coef_[0]))),
                                intercept=float(meta.intercept_[0]),
                                test=classification_metrics(yte, score, threshold))
        test_scores["STACK"] = score
        m = results["STACK"]["test"]
        log(f"  STACK test acc {m['accuracy']:.4f} F1 {m['f1']:.4f} AUC {m['auc']:.4f}", flush=True)

    baseline = classification_metrics(yte, np.zeros(len(yte)))  # always "no default"
    oracle_res = None
    if oracle is not None and protocol != "paper_literal":
        o_tr, o_te = oracle[tr], oracle[te]
        oracle_res = dict(
            threshold_half=classification_metrics(yte, o_te, 0.5),
            threshold_from_train=classification_metrics(yte, o_te, best_f1_threshold(ytr, o_tr)),
        )
        test_scores["ORACLE"] = o_te
        log(f"  ORACLE (generator probability) test AUC {oracle_res['threshold_half']['auc']:.4f} "
            f"F1 {oracle_res['threshold_from_train']['f1']:.4f}", flush=True)

    extras = {}
    if shap_parts:
        extras["shap"] = pd.concat(shap_parts, ignore_index=True)
    if curves and protocol == "corrected":
        tuned = {name: results[name]["best_params"] for name in models}
        extras["curve"] = learning_curve(X, y, tr, te, numeric, categorical, tuned, seed, n_jobs, log)

    predictions = pd.DataFrame({"row": test_rows, "y": yte, **test_scores})
    record = dict(
        config=dict(dataset=dataset, protocol=protocol, seed=seed, n_rows=n_rows, quick=quick, folds=folds,
                    models=list(models), smote="train folds only" if smote_cv else
                    ("before split" if protocol == "paper_literal" else "none")),
        data=info,
        split=dict(n_train=int(len(ytr)), n_test=int(len(yte)), train_default_share=float(ytr.mean()),
                   test_default_share=float(yte.mean()), synthetic_test_rows=int((test_rows < 0).sum()),
                   test_rows_duplicating_train=dup_test,
                   test_rows_sha256=hashlib.sha256(np.sort(test_rows).astype(np.int64).tobytes()).hexdigest()),
        preprocessing=prep.summary(),
        models=results, baseline_majority=baseline, oracle=oracle_res,
        environment=environment(), runtime_sec=time.time() - start,
    )
    return record, predictions, extras


def run_tag(dataset, protocol, seed, n_rows=None, quick=False):
    return f"{dataset}_{protocol}{f'_n{n_rows}' if n_rows else ''}_seed{seed}{'_quick' if quick else ''}"


def to_json(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def parse_job(text):
    parts = text.split(":")
    if len(parts) not in (2, 3) or parts[0] not in DATASETS or parts[1] not in PROTOCOLS:
        raise argparse.ArgumentTypeError(f"bad job {text!r}: use dataset:protocol[:n_rows]")
    return parts[0], parts[1], int(parts[2]) if len(parts) == 3 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", nargs="+", type=parse_job, default=[("india", "corrected", None)],
                    help="dataset:protocol[:n_rows], e.g. india:corrected india:corrected:10000")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true", help="3,000 rows, 3 folds, 2 settings per model")
    ap.add_argument("--data", default="data", help="folder holding the dataset CSV files")
    ap.add_argument("--out", default="results")
    ap.add_argument("--log-name", default="run")
    ap.add_argument("--shap-rows", type=int, default=0,
                    help="save TreeSHAP values of this many test rows (first seed, full-size corrected "
                         "and improved runs)")
    ap.add_argument("--curves", action="store_true", help="learning curves for full-size corrected runs")
    args = ap.parse_args()

    out = Path(args.out)
    for sub in ("runs", "predictions", "logs", "shap", "learning_curves"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    log_file = open(out / "logs" / f"{args.log_name}.log", "a")

    def log(*parts, flush=True):
        line = " ".join(str(p) for p in parts)
        print(line, flush=flush)
        log_file.write(line + "\n")
        log_file.flush()

    start = time.time()
    for dataset, protocol, n_rows in args.jobs:
        for seed in args.seeds:
            tag = run_tag(dataset, protocol, seed, n_rows, args.quick)
            full = n_rows is None
            shap_rows = args.shap_rows if (full and seed == args.seeds[0] and protocol != "paper_literal") else 0
            record, predictions, extras = run(
                dataset, protocol, seed, data=args.data, quick=args.quick, n_rows=n_rows, folds=args.folds,
                n_jobs=args.n_jobs, models=args.models, log=log, shap_rows=shap_rows,
                curves=args.curves and full)
            record["tag"] = tag
            (out / "runs" / f"{tag}.json").write_text(json.dumps(record, indent=1, default=to_json))
            predictions.to_csv(out / "predictions" / f"{tag}.csv.gz", index=False, float_format="%.6f",
                               compression=GZIP)
            if "shap" in extras:
                extras["shap"].to_csv(out / "shap" / f"{tag}.csv.gz", index=False, float_format="%.6f",
                                      compression=GZIP)
            if "curve" in extras:
                extras["curve"].to_csv(out / "learning_curves" / f"{tag}.csv", index=False, float_format="%.6f")
            log(f"done {tag} in {record['runtime_sec']:.0f}s (total {time.time() - start:.0f}s)")
    log("all runs finished")
    log_file.close()


if __name__ == "__main__":
    main()
