# Enhancing Credit Risk Management with Machine Learning: A Comparative Study of Predictive Models for Credit Default Prediction

[![TAJAS 2025](https://img.shields.io/badge/TAJAS-2025-1f6feb)](https://doi.org/10.37547/tajas/Volume07Issue01-04)
[![DOI](https://img.shields.io/badge/DOI-10.37547%2Ftajas%2FVolume07Issue01--04-blue)](https://doi.org/10.37547/tajas/Volume07Issue01-04)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JannatulShorna12/Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models/blob/main/notebooks/reproduce_paper.ipynb)
[![Tests](https://github.com/JannatulShorna12/Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models/actions/workflows/tests.yml/badge.svg)](https://github.com/JannatulShorna12/Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models/actions/workflows/tests.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Quoc Giang Nguyen (IEEE Professional Community), Linh Hoang Nguyen (FPT Americas), Md Monir Hosen
(St. Francis College), Mohammad Rasel (International American University), Jannatul Ferdous Shorna
(Florida Atlantic University), Md Sakib Mia (Trine University) and Sajidul Islam Khan (Trine
University)

> **If you use this code or these results, please cite the paper:**
>
> Q. G. Nguyen, L. H. Nguyen, M. M. Hosen, M. Rasel, J. F. Shorna, M. S. Mia and S. I. Khan,
> "Enhancing Credit Risk Management with Machine Learning: A Comparative Study of Predictive Models
> for Credit Default Prediction," *The American Journal of Applied Sciences*, vol. 7, no. 01,
> pp. 21–30, 2025, doi: [10.37547/tajas/Volume07Issue01-04](https://doi.org/10.37547/tajas/Volume07Issue01-04).
> BibTeX is in [Citation](#citation); related papers by the authors are in
> [Related work by the authors](#related-work-by-the-authors).

Code, results and figures for our paper above: logistic regression, decision tree, random forest, gradient boosting, support vector machine,
XGBoost and LightGBM for predicting credit default. The paper's curated dataset was not released, so
this repository applies the described pipeline to public data: a synthetic Kaggle dataset of
25,000 Indian personal-loan applicants that has all of the paper's predictor attributes (two
through proxies), and,
as a real-world check, 9,578 LendingClub loans from 2007–2010. It recreates Table 1 and
Chart 1, runs the models under the paper's printed order of steps and under a corrected, leak-free
protocol, and adds an improved model as new work. It is an independent reproduction maintained by
Jannatul Ferdous Shorna, one of the paper's authors; the paper's original code and data are not part
of it.

**[Paper](https://doi.org/10.37547/tajas/Volume07Issue01-04)** | **[Results](#results)** |
**[Run in Colab](https://colab.research.google.com/github/JannatulShorna12/Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models/blob/main/notebooks/reproduce_paper.ipynb)** |
**[Method](#method-and-settings)** | **[Figures](#figure-gallery)** | **[Data](#data)** | **[Citation](#citation)**

![Table 1 against each protocol](figures/06_protocols_india.png)

## Highlights

- **The paper's methods on public data.** All seven models of Table 1 plus the stacking ensemble,
  5 seeds and 1,000-sample bootstrap intervals, run on Kaggle in a pinned environment.
  Every result in this README comes from a file in [results/](results); the settings are in the
  code.
- **The printed order of steps inflates the scores.** Run in the order printed on p. 24 (SMOTE on
  all rows, then the split), LightGBM reaches 96.6 % accuracy and AUC-ROC
  0.991 on India CIBIL 2026, above Table 1. 46.8 % of those test rows are
  synthetic SMOTE rows. These numbers show what that order does to the scores; they are not results.
- **Leak-free, the models score well below Table 1.** With the split first, AUC-ROC is 0.760–0.807
  and F1 21.4–25.7 % (Table 1: 0.82–0.96 and 75.5–90.1 %). The generator's own default
  probability, which no model sees, reaches AUC-ROC 0.884 and F1 44.4 %: below the
  published AUC-ROC of the four ensemble models (0.92–0.96) and far below every published F1.
- **Boosting does not lead on AUC-ROC.** Logistic regression and the stacking ensemble share the
  highest AUC-ROC; XGBoost and LightGBM score lower, and the paired bootstrap intervals of the
  differences exclude zero. XGBoost and LightGBM do have the highest accuracy and precision, because
  they flag the fewest applicants. On the simulated Credit Risk Dataset, XGBoost, LightGBM and the
  stacking ensemble lead on AUC-ROC as well.
- **Improved model (new work).** More columns of the file, no SMOTE and a threshold chosen on
  training data raise AUC-ROC to 0.860 and F1 to 39.9 % (logistic regression).
  That is still below the oracle. F1 stays far below Table 1, while the AUC-ROC of logistic
  regression and the decision tree (0.827) is level with or just above their published
  values (0.85, 0.82).
- **Real-world check.** On real LendingClub loans from 2007–2010, AUC-ROC is 0.557–0.610
  with the corrected protocol and 0.561–0.676 with the improved model, whose added
  columns include the lender's own interest rate and credit-policy flag.

## Quick start

```
git clone https://github.com/JannatulShorna12/Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models.git
cd Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models
pip install -r requirements.txt
python figures.py --results results --out figures
```

Or open the [Colab notebook](https://colab.research.google.com/github/JannatulShorna12/Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models/blob/main/notebooks/reproduce_paper.ipynb),
which needs no installation.

## Abstract

This study investigates the application of machine learning algorithms for predictive analytics in
credit risk management, aiming to enhance the accuracy of predicting credit defaults. The research
compares multiple machine learning models, including logistic regression, decision trees, random
forests, gradient boosting, XGBoost, and LightGBM, using a real-world credit risk dataset. The study
focuses on evaluating the models' performance based on metrics such as accuracy, precision, recall,
and F1-score. The results show that ensemble models, particularly XGBoost and LightGBM, outperform
traditional algorithms in terms of predictive accuracy and computational efficiency, demonstrating
their ability to effectively handle complex datasets. The comparative analysis highlights the
strengths and weaknesses of each model, providing insights into the trade-offs between
interpretability and predictive power. XGBoost and LightGBM are found to be highly effective for
credit risk prediction, though challenges such as model interpretability and overfitting remain. The
findings suggest that machine learning offers a promising approach for improving credit risk
management, with implications for the financial industry to make more informed, data-driven lending
decisions. The study underscores the importance of addressing interpretability concerns and data
quality issues in real-world applications, paving the way for future advancements in machine
learning for credit risk prediction.

**Keywords:** machine learning, credit risk management, predictive analytics, XGBoost, LightGBM,
decision trees, logistic regression, model evaluation, accuracy, predictive power, data
preprocessing, feature selection, overfitting, interpretability.

The abstract's findings come from the paper's own data. The results below test the same methods on
public data.

## Paper

| | |
|---|---|
| Title | Enhancing Credit Risk Management with Machine Learning: A Comparative Study of Predictive Models for Credit Default Prediction |
| Authors | Quoc Giang Nguyen, Linh Hoang Nguyen, Md Monir Hosen, Mohammad Rasel, Jannatul Ferdous Shorna, Md Sakib Mia, Sajidul Islam Khan |
| Journal | The American Journal of Applied Sciences (TAJAS), The USA Journals, ISSN 2689-0992 |
| Volume, issue, pages | 7(01), 21–30 |
| Published | 30 January 2025 (submitted 25 October 2024, accepted 25 December 2024), original research, open access (CC BY 4.0) |
| DOI | [10.37547/tajas/Volume07Issue01-04](https://doi.org/10.37547/tajas/Volume07Issue01-04) |
| Journal site | [theamericanjournals.com/index.php/tajas](https://www.theamericanjournals.com/index.php/tajas) |

| Author | Affiliation |
|---|---|
| Quoc Giang Nguyen | IEEE Professional Community, IEEE, USA |
| Linh Hoang Nguyen | FPT Americas, USA |
| Md Monir Hosen | MS in Business Analytics, St. Francis College, USA |
| Mohammad Rasel | Masters in Business Analytics, International American University, Los Angeles, California, USA |
| Jannatul Ferdous Shorna | College of Engineering and Computer Science, Florida Atlantic University, Boca Raton, Florida |
| Md Sakib Mia | MSc in Business Analytics, Trine University, USA |
| Sajidul Islam Khan | MSc in Business Analytics, Trine University, USA |

The docstring at the top of every source file carries this citation and names the paper sections
that file implements. Page numbers below are the journal's (pp. 21–30).

## Method and settings

Section names and page numbers refer to the paper. Where the paper gives no value, the setting
below is this repository's choice.

### Data (Data Collection, p. 23)

**Data availability.** The original study used 10,000 customer records "carefully curated from
multiple reliable sources", whose primary data "was obtained from publicly available financial
repositories and anonymized datasets shared by financial institutions" (Nguyen et al., 2025, p. 23).
The paper does not name those sources, and the curated file was not released with it. To make the
analysis reproducible, this repository applies the same preprocessing, models and evaluation
protocol to a publicly available benchmark: the Kaggle dataset *Personal Loan Default Risk & Credit
Score (CIBIL)* ([mansiaggarwal88, 2026](#data)), called India CIBIL 2026 below. It is the only public
file found with all nine of the paper's predictor attributes, two of them through proxies. It contains
25,000 personal-loan applicants with a 6.1 % default rate. Unlike the paper's data,
it is synthetic: its author generated it with a seeded script, because individual-level Indian
credit data is not publicly released. As a real-world check, the same code runs on 9,578 LendingClub loans
issued in 2007–2010 ([itssuru, 2021](#data)), and on two further public files. Because the data
differ, the results reported here are not a direct replication of the published figures. They test
whether the published methodology and its conclusions hold on independent data.

| Paper attribute (p. 23) | India CIBIL 2026 column | Code |
|---|---|---|
| Age, Gender, Loan_Amount, Loan_Purpose | same fields | [loans.py](loans.py) |
| Income (annual) | `monthly_income_inr` × 12 | [loans.py](loans.py) |
| Credit_History_Length | `bank_account_vintage_years` (proxy: age of the bank relationship) | [loans.py](loans.py) |
| Credit_Utilization | `credit_utilization_ratio_pct` / 100 | [loans.py](loans.py) |
| Debt_to_Income_Ratio | `existing_emi_monthly_inr` / `monthly_income_inr` | [loans.py](loans.py) |
| Repayment_Status | `late_payments_last_12m`: 0 → on-time, ≥ 1 → late (proxy) | [loans.py](loans.py) |
| Default_Status (target) | `default_flag` | [loans.py](loans.py) |

The file also holds `default_risk_score`, the generator's own default probability. No model ever sees
it. It is scored separately as an *oracle*. Its values lie close to the observed default rates
([calibration.csv](results/tables/calibration.csv), rows `ORACLE`), so it serves as a practical
ceiling for models trained on this file; the file's description does not say how the labels were
drawn. The oracle's accuracy, precision, recall and F1 use the threshold that maximises F1 on the
training rows; the models of the corrected protocol use 0.5.

### Preprocessing (Data Processing, Feature Selection and Feature Engineering, pp. 23–25)

| Step | Paper | This repository | Code |
|---|---|---|---|
| Missing values | mean for numerical, mode for categorical attributes | the same | [preprocess.py](preprocess.py) |
| Outliers | IQR method with box plots; values beyond the 1st and 99th percentiles capped | IQR share recorded; capping at the 1st/99th percentiles | [preprocess.py](preprocess.py) |
| Encoding | binary attributes 0/1, multi-class attributes one-hot | the same; Gender has a third level in the data, so it is one-hot | [preprocess.py](preprocess.py) |
| Scaling | Min-Max to [0, 1] | the same | [preprocess.py](preprocess.py) |
| Class imbalance | SMOTE on the minority class | the same; *where* it is fitted depends on the protocol (below) | [run.py](run.py) |
| Feature selection | correlation with the target and heatmaps, chi-square tests for categorical attributes, Loan_Purpose and Repayment_Status kept on domain grounds, recursive feature elimination | Pearson and chi-square tests at p < 0.05, the two attributes always kept, then RFECV with a 100-tree random forest (3-fold, AUC, at least 8 columns) | [preprocess.py](preprocess.py) |
| Feature engineering | DTI × utilisation interaction, polynomial income and credit-history terms, log scaling, age groups, loan-size groups, ordinal credit-history encoding, utilisation-to-income ratio | the same; age < 30 / 30–49 / ≥ 50, loan-size groups at training tertiles, credit-history bands < 2, 2–5, 5–10, ≥ 10 years | [preprocess.py](preprocess.py) |

Every statistic (means, modes, percentiles, category levels, scaling ranges, test p-values, RFE
choices, bin edges) is learned from the rows the protocol allows: the training rows in the corrected
protocol, all rows in the paper-literal one.

### Models (Model Development, p. 25)

| Model | Paper | This repository (search space) | Code |
|---|---|---|---|
| Logistic regression | regularisation tuned | grid C ∈ {0.01, 0.1, 1, 10} | [models.py](models.py) |
| Decision tree | – | grid depth ∈ {3, 5, 8, 12, none} × min leaf ∈ {1, 20, 50} | [models.py](models.py) |
| Random forest | – | 8 random draws: trees, depth, min leaf, features per split | [models.py](models.py) |
| Gradient boosting | learning rate, depth, estimators tuned | 8 random draws: trees, learning rate, depth, subsample | [models.py](models.py) |
| Support vector machine | – | RBF kernel, grid C ∈ {0.5, 2, 8}; its margin mapped through a logistic so that 0.5 is the decision boundary | [models.py](models.py) |
| XGBoost | learning rate, depth, estimators tuned | 12 random draws: trees, learning rate, depth, subsample, column sample, min child weight | [models.py](models.py) |
| LightGBM | learning rate, depth, estimators tuned | 12 random draws: trees, learning rate, leaves, min child samples, subsample, column sample | [models.py](models.py) |
| Stacking | "Each model's predictions were weighted according to its performance, and a meta-model was trained to aggregate these outputs" | logistic-regression meta-model on the seven models' out-of-fold scores | [run.py](run.py) |

### Training and evaluation (Data Processing, p. 24; Model Development and Model Evaluation, p. 25)

| Item | Paper | This repository |
|---|---|---|
| Split | 80:20, "consistent preprocessing steps" for both parts | stratified 80:20; a new split for each of 5 seeds (0, 1, 2, 3, 4) |
| Tuning | grid search and random search, stratified k-fold | stratified 5-fold, best mean fold AUC; SMOTE inside the training folds only |
| Metrics | accuracy, precision, recall, F1, AUC-ROC; confusion matrix; ROC and precision–recall curves | the same, plus PR AUC, balanced accuracy, Brier score and 1,000-sample bootstrap intervals |
| Decision threshold | not stated | 0.5; the improved model picks its threshold on training out-of-fold scores |
| Positive class | default | default |

The paper prints its steps in this order on pp. 23–24: missing values, outliers, encoding, scaling,
SMOTE, and "Finally, the preprocessed dataset was split into training and testing subsets", after
which the dataset is "ready for feature selection, engineering, and model development" (p. 24). Read
literally, SMOTE runs on all rows before the split, so synthetic defaulters, interpolated between
real ones, land on both sides of it. The paper does not say which rows the feature selection and
engineering use. This repository runs that order and a leak-free one:

| Protocol | Order | SMOTE | Threshold | Role |
|---|---|---|---|---|
| Paper-literal | preprocessing and SMOTE on all rows, then the 80:20 split; feature selection and engineering also fitted on all rows | before the split; synthetic rows end up in the test set | 0.5 | shows what the printed order does; never a result |
| **Corrected** | split first; every statistic, selection and SMOTE fitted on training rows | training folds and final refit only | 0.5 | **main result** |
| Corrected, 10,000 rows | as corrected, on a stratified 10,000-row subset (the paper's size) | as corrected | 0.5 | size check |
| Improved (new work) | split first; the paper's attributes plus the file's other applicant and loan fields, no selection | none | F1-optimal on training out-of-fold scores | not in the paper |

Test rows never influence any choice. No dataset here has dates, so no time-ordered split is possible.

## Results

All numbers are means over 5 seeds; intervals are 95 % percentile intervals from
1,000 bootstrap resamples of each seed's test rows. India CIBIL 2026 test sets hold
5,000 applicants (307 defaults) per seed.

### Key findings

1. **Here, SMOTE before the split lifts most scores above Table 1.** The paper describes SMOTE and
   then says "Finally, the preprocessed dataset was split into training and testing subsets"
   (p. 24); it does not say which rows SMOTE was applied to. Run in that order, the test set is
   50.0 % defaults and 46.8 % of its rows are synthetic, made by
   interpolating between real defaulters on both sides of the split; synthetic rows are
   93.6 % of the test defaults ([splits.csv](results/tables/splits.csv)). Against
   the corrected protocol, the seven models gain +3.2 to +14.2 points of accuracy,
   +51.5 to +75.1 points of F1 and +0.022 to +0.208 in AUC-ROC
   ([protocol_gap.csv](results/tables/protocol_gap.csv)). Logistic regression stays below Table 1 on
   four of the five metrics. The protocol also raises the test default rate from 6.1 % to
   50.0 %, and the runs do not separate the two effects. The paper-literal run comes
   close to the order of Table 1: the Spearman correlation between the seven models' AUC-ROC and
   Table 1 is 0.89, with LightGBM first, against 0.32 for the corrected protocol
   ([rank_agreement.csv](results/tables/rank_agreement.csv)). The paper's curated data were not
   released, so this repository cannot tell which order produced Table 1.
2. **Leak-free scores are well below Table 1.** The corrected protocol gives AUC-ROC 0.760–0.807,
   F1 21.4–25.7 % and precision 13.8–22.7 %. The file itself limits the scores: even the
   generator's own probability reaches only AUC-ROC 0.884
   (`ORACLE` rows in [summary.csv](results/tables/summary.csv)). Defaults are also rarer:
   6.1 % of applicants, against the 35.0–37.7 % that Table 1's own numbers
   imply, which holds precision down ([below](#the-papers-default-share)). The size of the data is
   not the reason ([below](#the-papers-dataset-size)).
3. **Accuracy says little at this default rate.** Predicting "no default" for everyone scores
   93.9 %, above every model. LightGBM has the highest accuracy of the models
   (89.5 %) because it flags the fewest applicants: its recall is
   25.6 % (figure 14). AUC-ROC, F1 and the precision–recall curves carry the
   comparison.
4. **On AUC-ROC no model is clearly best, and the simplest is at the top.** Highest mean AUC-ROC,
   and tied within the paired intervals: Logistic regression, Stacking ensemble. Lower, with intervals that exclude zero:
   Decision tree, Random forest, Gradient boosting, Support vector machine, XGBoost, LightGBM ([auc_differences.csv](results/tables/auc_differences.csv)). The differences
   between models are small next to the gap to Table 1. The abstract credits XGBoost and LightGBM
   with higher predictive accuracy. On accuracy they do rank first and second among the models
   (89.5 and 82.5 %), but below always "no default". On AUC-ROC
   both are below logistic regression, and LightGBM has the lowest F1 of the seven models
   (21.4 %). The abstract's point about computational efficiency was not tested.
5. **The other files tell the same story, except the simulated one.** Under the corrected
   protocol, AUC-ROC is 0.807–0.877 on the Credit Risk Dataset (simulated),
   0.631–0.659 on Loan Prediction 2025 (synthetic) and 0.557–0.610 on LendingClub
   (real). F1 stays below Table 1 on every file. On AUC-ROC, only the decision tree on the Credit
   Risk Dataset comes level with its published value (0.822 against 0.82). Logistic
   regression has the highest mean AUC-ROC on Loan Prediction 2025 and LendingClub, as on India
   CIBIL 2026; on the Credit Risk Dataset the stacking ensemble, XGBoost and LightGBM lead.

### Published vs re-run (Table 1, p. 26)

Cells: accuracy · precision · recall · F1 (all %) · AUC-ROC. The columns use different test sets, so
the comparison is descriptive. Full tables: [summary.csv](results/tables/summary.csv),
[all_metrics.csv](results/tables/all_metrics.csv).

| Model | Published (Table 1, p. 26) | Paper-literal | Corrected (main) | Improved (new work) |
|---|---|---|---|---|
| Logistic regression | 83.2 · 78.5 · 76.4 · 77.4 · 0.85 | 75.8 · 74.3 · 78.9 · 76.5 · 0.829 | 72.5 · 15.0 · 74.5 · 25.0 · 0.807 | 91.5 · 35.3 · 46.2 · 39.9 · 0.860 |
| Decision tree | 81.7 · 76.2 · 74.8 · 75.5 · 0.82 | 85.5 · 86.4 · 84.3 · 85.3 · 0.935 | 71.8 · 13.9 · 69.4 · 23.2 · 0.760 | 89.4 · 28.6 · 46.2 · 34.8 · 0.827 |
| Random forest | 89.5 · 84.3 · 86.7 · 85.5 · 0.92 | 92.4 · 90.8 · 94.3 · 92.5 · 0.980 | 78.2 · 15.6 · 57.9 · 24.6 · 0.779 | 91.4 · 34.9 · 45.7 · 39.5 · 0.853 |
| Gradient boosting | 91.3 · 88.5 · 87.8 · 88.1 · 0.94 | 93.6 · 95.6 · 91.5 · 93.5 · 0.981 | 79.5 · 16.6 · 58.0 · 25.7 · 0.786 | 91.9 · 36.6 · 43.0 · 39.3 · 0.859 |
| Support vector machine | 84.9 · 79.7 · 78.4 · 79.0 · 0.86 | 84.3 · 79.7 · 92.0 · 85.4 · 0.919 | 72.1 · 13.8 · 67.9 · 23.0 · 0.772 | 90.8 · 30.4 · 38.3 · 33.8 · 0.766 |
| XGBoost | 92.4 · 89.6 · 89.0 · 89.3 · 0.95 | 96.0 · 98.6 · 93.4 · 95.9 · 0.988 | 82.5 · 18.3 · 49.3 · 25.6 · 0.784 | 91.4 · 34.6 · 44.0 · 38.7 · 0.859 |
| LightGBM | 93.1 · 90.2 · 90.1 · 90.1 · 0.96 | 96.6 · 98.8 · 94.3 · 96.5 · 0.991 | 89.5 · 22.7 · 25.6 · 21.4 · 0.783 | 91.6 · 35.1 · 42.9 · 38.5 · 0.854 |
| Stacking ensemble | – | 96.9 · 98.2 · 95.6 · 96.9 · 0.994 | 71.5 · 14.7 · 75.9 · 24.7 · 0.806 | 92.0 · 37.3 · 42.2 · 39.4 · 0.859 |
| Always "no default" | – | 50.0 · 0.0 · 0.0 · 0.0 · 0.500 | 93.9 · 0.0 · 0.0 · 0.0 · 0.500 | 93.9 · 0.0 · 0.0 · 0.0 · 0.500 |
| Oracle (generator probability) | – | – | 92.4 · 40.3 · 49.5 · 44.4 · 0.884 | 92.4 · 40.3 · 49.5 · 44.4 · 0.884 |

![Score inflation from SMOTE before the split](figures/07_protocol_gap_india.png)

### Corrected protocol with intervals

Mean ± sd over seeds and the 95 % bootstrap interval. Source:
[summary.csv](results/tables/summary.csv), [bootstrap.csv](results/tables/bootstrap.csv).

| Model | AUC-ROC | AUC 95 % interval | F1 (%) | F1 95 % interval | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|
| Logistic regression | 0.807 ± 0.004 | [0.796, 0.818] | 25.0 ± 0.5 | [23.8, 26.2] | 15.0 ± 0.3 | 74.5 ± 1.8 |
| Decision tree | 0.760 ± 0.006 | [0.749, 0.771] | 23.2 ± 0.4 | [22.0, 24.3] | 13.9 ± 0.4 | 69.4 ± 6.0 |
| Random forest | 0.779 ± 0.004 | [0.768, 0.790] | 24.6 ± 0.6 | [23.2, 26.0] | 15.6 ± 0.3 | 57.9 ± 2.7 |
| Gradient boosting | 0.786 ± 0.004 | [0.775, 0.797] | 25.7 ± 0.7 | [24.2, 27.1] | 16.6 ± 0.5 | 58.0 ± 7.1 |
| Support vector machine | 0.772 ± 0.005 | [0.760, 0.783] | 23.0 ± 0.5 | [21.8, 24.2] | 13.8 ± 0.3 | 67.9 ± 2.2 |
| XGBoost | 0.784 ± 0.009 | [0.773, 0.795] | 25.6 ± 0.5 | [24.1, 27.3] | 18.3 ± 3.2 | 49.3 ± 13.1 |
| LightGBM | 0.783 ± 0.003 | [0.772, 0.795] | 21.4 ± 6.7 | [19.6, 23.2] | 22.7 ± 4.1 | 25.6 ± 13.1 |
| Stacking ensemble | 0.806 ± 0.004 | [0.796, 0.817] | 24.7 ± 0.5 | [23.5, 25.8] | 14.7 ± 0.3 | 75.9 ± 1.4 |
| Oracle (generator probability) | 0.884 ± 0.002 | [0.876, 0.893] | 44.4 ± 1.2 | [42.2, 46.6] | 40.3 ± 1.2 | 49.5 ± 1.4 |

Paired bootstrap differences in AUC-ROC against the model with the highest mean AUC
([auc_differences.csv](results/tables/auc_differences.csv)). A model is distinguishable from it only
where the interval excludes zero.

| Model | AUC minus Logistic regression | 95 % interval | Excludes 0 |
|---|---|---|---|
| Logistic regression | +0.000 | [+0.000, +0.000] | no |
| Decision tree | -0.047 | [-0.054, -0.040] | yes |
| Random forest | -0.028 | [-0.033, -0.022] | yes |
| Gradient boosting | -0.021 | [-0.026, -0.016] | yes |
| Support vector machine | -0.035 | [-0.042, -0.030] | yes |
| XGBoost | -0.023 | [-0.028, -0.018] | yes |
| LightGBM | -0.023 | [-0.029, -0.018] | yes |
| Stacking ensemble | -0.001 | [-0.002, +0.000] | no |

![AUC-ROC with bootstrap intervals](figures/08_auc_intervals_india.png)

### Results chart (Chart 1, p. 26)

The paper's chart redrawn from the published values, and the same layout for each protocol:

| Published | Corrected | Paper-literal |
|---|---|---|
| ![Published](figures/01_chart1_published.png) | ![Corrected](figures/02_chart1_india_corrected.png) | ![Paper-literal](figures/03_chart1_india_paper_literal.png) |

### Improved model (new work)

Not part of the paper. It keeps the corrected protocol's splits and seeds and changes three things
([run.py](run.py), [loans.py](loans.py)). First, it adds the columns of the file that the paper's
attribute list lacks; for India CIBIL 2026 these are `cibil_score`, `late_payments_last_12m` as a
count, `num_credit_inquiries_last_6m`, `existing_loans_count`, `loan_tenure_months`,
`interest_rate_offered_pct`, marital status, city tier, employment type and collateral. Second, it
skips feature selection and SMOTE. Third, it sets the decision threshold to the F1-optimal value
on the training out-of-fold scores. `default_risk_score` stays excluded. Some added columns are
set by the lender: the offered interest rate here, and interest rate, grade or credit-policy fields
in the other files. A model that uses them partly reuses the lender's own risk assessment; on
LendingClub, `int.rate` is the most important feature of XGBoost and LightGBM
([shap_importance.csv](results/tables/shap_importance.csv)).

The best AUC-ROC rises from 0.807 to 0.860, and every model gains except the
support vector machine (0.772 corrected, 0.766 improved). F1 rises from
21.4–25.7 % to 33.8–39.9 %; part of that gain comes from the threshold, since the corrected
protocol uses 0.5. Without SMOTE, most models' predicted probabilities lie close to the observed
default rates (figure 17). Highest mean AUC-ROC, and tied within the paired intervals:
Logistic regression, Gradient boosting, XGBoost, Stacking ensemble. Lower: Decision tree, Random forest, Support vector machine, LightGBM. The most important feature of XGBoost and LightGBM is
`cibil_score` (figure 20), which is not one of the paper's attributes. The runs do not separate the
effect of the added columns from that of dropping SMOTE and feature selection.

The improved model stays below the oracle (AUC-ROC 0.884, F1 44.4 %). Its F1,
precision and recall stay far below Table 1. Its AUC-ROC is level with or just above the published
value for logistic regression (0.860 against 0.85) and the decision tree
(0.827 against 0.82), and below it for the other five models. Its accuracy
(89.4–91.9 %) is above several published values, but at this default rate predicting
"no default" for everyone scores 93.9 %.

| Model | AUC-ROC | AUC 95 % interval | F1 (%) | F1 95 % interval | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|
| Logistic regression | 0.860 ± 0.005 | [0.851, 0.870] | 39.9 ± 1.9 | [38.0, 42.0] | 35.3 ± 2.0 | 46.2 ± 3.2 |
| Decision tree | 0.827 ± 0.013 | [0.817, 0.838] | 34.8 ± 2.6 | [32.8, 36.7] | 28.6 ± 3.1 | 46.2 ± 9.5 |
| Random forest | 0.853 ± 0.008 | [0.843, 0.863] | 39.5 ± 1.3 | [37.4, 41.3] | 34.9 ± 0.9 | 45.7 ± 4.1 |
| Gradient boosting | 0.859 ± 0.005 | [0.850, 0.869] | 39.3 ± 1.3 | [37.2, 41.4] | 36.6 ± 1.8 | 43.0 ± 4.9 |
| Support vector machine | 0.766 ± 0.020 | [0.752, 0.779] | 33.8 ± 3.3 | [31.7, 35.6] | 30.4 ± 3.8 | 38.3 ± 4.2 |
| XGBoost | 0.859 ± 0.008 | [0.849, 0.869] | 38.7 ± 2.0 | [36.6, 40.6] | 34.6 ± 2.9 | 44.0 ± 2.5 |
| LightGBM | 0.854 ± 0.008 | [0.844, 0.865] | 38.5 ± 2.1 | [36.4, 40.7] | 35.1 ± 2.2 | 42.9 ± 3.2 |
| Stacking ensemble | 0.859 ± 0.006 | [0.850, 0.869] | 39.4 ± 1.7 | [37.3, 41.5] | 37.3 ± 2.5 | 42.2 ± 3.6 |
| Oracle (generator probability) | 0.884 ± 0.002 | [0.876, 0.893] | 44.4 ± 1.2 | [42.4, 46.4] | 40.3 ± 1.2 | 49.5 ± 1.4 |

| Model | AUC minus Logistic regression | 95 % interval | Excludes 0 |
|---|---|---|---|
| Logistic regression | +0.000 | [+0.000, +0.000] | no |
| Decision tree | -0.033 | [-0.039, -0.028] | yes |
| Random forest | -0.008 | [-0.012, -0.004] | yes |
| Gradient boosting | -0.001 | [-0.004, +0.001] | no |
| Support vector machine | -0.094 | [-0.105, -0.084] | yes |
| XGBoost | -0.002 | [-0.004, +0.001] | no |
| LightGBM | -0.006 | [-0.010, -0.003] | yes |
| Stacking ensemble | -0.001 | [-0.003, +0.001] | no |

### Other datasets

The corrected protocol and the improved model on all four public files
([summary.csv](results/tables/summary.csv), [datasets.csv](results/tables/datasets.csv)):

| Dataset | Rows | Defaults | AUC-ROC, corrected | F1 (%), corrected | Accuracy (%), corrected | Best AUC-ROC, improved |
|---|---|---|---|---|---|---|
| India CIBIL 2026 (main, synthetic) | 25,000 | 6.1 % | 0.760–0.807 | 21.4–25.7 | 71.8–89.5 | 0.860 (Logistic regression) |
| Loan Prediction 2025 (synthetic) | 20,000 | 20.0 % | 0.631–0.659 | 36.9–38.9 | 56.4–63.8 | 0.892 (Stacking ensemble) |
| Credit Risk Dataset (simulated) | 32,416 | 21.9 % | 0.807–0.877 | 55.7–63.0 | 75.2–85.8 | 0.953 (Stacking ensemble) |
| LendingClub 2007–2010 (real) | 9,578 | 16.0 % | 0.557–0.610 | 26.1–31.0 | 44.8–68.5 | 0.676 (Stacking ensemble) |

![Corrected protocol on every dataset](figures/10_datasets.png)

### The paper's default share

Precision depends on how common defaults are in the test set. Table 1's accuracy, precision and
recall imply that 35.0–37.7 % of the paper's test rows were defaults (mean
36.4 %, [paper_table1.csv](results/tables/paper_table1.csv)), against 6.1 %
here. The table keeps each corrected run's measured recall and specificity and recomputes accuracy,
precision and F1 for a test set with 36.4 % defaults
([reweighted_to_paper_share.csv](results/tables/reweighted_to_paper_share.csv)). This is arithmetic
on the measured confusion matrices, not a new measurement. Precision rises to 58.5–71.6 % and F1
to 35.7–66.9 % for the seven models: closer to Table 1, but still below it. The default rate
explains part of the precision gap, not all of it.

| Model | Accuracy | Precision | Recall | F1 | Published (acc · prec · rec · F1 · AUC) |
|---|---|---|---|---|---|
| Logistic regression | 73.2 | 60.7 | 74.5 | 66.9 | 83.2 · 78.5 · 76.4 · 77.4 · 0.85 |
| Decision tree | 71.0 | 58.6 | 69.4 | 63.4 | 81.7 · 76.2 · 74.8 · 75.5 · 0.82 |
| Random forest | 71.7 | 61.8 | 57.9 | 59.8 | 89.5 · 84.3 · 86.7 · 85.5 · 0.92 |
| Gradient boosting | 72.5 | 63.5 | 58.0 | 60.4 | 91.3 · 88.5 · 87.8 · 88.1 · 0.94 |
| Support vector machine | 70.7 | 58.5 | 67.9 | 62.8 | 84.9 · 79.7 · 78.4 · 79.0 · 0.86 |
| XGBoost | 71.8 | 65.8 | 49.3 | 55.0 | 92.4 · 89.6 · 89.0 · 89.3 · 0.95 |
| LightGBM | 68.9 | 71.6 | 25.6 | 35.7 | 93.1 · 90.2 · 90.1 · 90.1 · 0.96 |
| Stacking ensemble | 72.9 | 60.2 | 75.9 | 67.1 | – |

### The paper's dataset size

The paper used 10,000 records (p. 23). A stratified 10,000-row subset of India CIBIL 2026 (8,000
training and 2,000 test rows per seed) gives AUC-ROC 0.745–0.789 and F1 22.8–24.8 %, against
0.760–0.807 and 21.4–25.7 % on all 25,000 rows, so the size of the data does not explain
the gap to Table 1. The learning curves agree (figure 22): the mean AUC-ROC of the seven models
goes from 0.735 with 1,000 training rows to 0.781 with
20,000.

| Model | Published | Corrected, 10,000 rows | Corrected, 25,000 rows |
|---|---|---|---|
| Logistic regression | 83.2 · 78.5 · 76.4 · 77.4 · 0.85 | 72.8 · 14.6 · 70.2 · 24.1 · 0.789 | 72.5 · 15.0 · 74.5 · 25.0 · 0.807 |
| Decision tree | 81.7 · 76.2 · 74.8 · 75.5 · 0.82 | 73.9 · 14.3 · 65.2 · 23.5 · 0.752 | 71.8 · 13.9 · 69.4 · 23.2 · 0.760 |
| Random forest | 89.5 · 84.3 · 86.7 · 85.5 · 0.92 | 80.2 · 15.0 · 47.6 · 22.8 · 0.763 | 78.2 · 15.6 · 57.9 · 24.6 · 0.779 |
| Gradient boosting | 91.3 · 88.5 · 87.8 · 88.1 · 0.94 | 81.3 · 16.6 · 49.8 · 24.7 · 0.773 | 79.5 · 16.6 · 58.0 · 25.7 · 0.786 |
| Support vector machine | 84.9 · 79.7 · 78.4 · 79.0 · 0.86 | 75.0 · 14.1 · 60.2 · 22.8 · 0.745 | 72.1 · 13.8 · 67.9 · 23.0 · 0.772 |
| XGBoost | 92.4 · 89.6 · 89.0 · 89.3 · 0.95 | 84.2 · 17.7 · 42.6 · 24.8 · 0.770 | 82.5 · 18.3 · 49.3 · 25.6 · 0.784 |
| LightGBM | 93.1 · 90.2 · 90.1 · 90.1 · 0.96 | 88.6 · 20.3 · 28.9 · 23.4 · 0.766 | 89.5 · 22.7 · 25.6 · 21.4 · 0.783 |
| Stacking ensemble | – | 71.1 · 14.0 · 72.2 · 23.5 · 0.790 | 71.5 · 14.7 · 75.9 · 24.7 · 0.806 |

## Figure gallery

All figures are drawn by [figures.py](figures.py) from the files in [results/](results). Curves,
confusion matrices and SHAP values of single rows use seed 0.

| Figure | What it shows |
|---|---|
| [01](figures/01_chart1_published.png) | Chart 1 of the paper, redrawn from Table 1 |
| [02](figures/02_chart1_india_corrected.png), [03](figures/03_chart1_india_paper_literal.png), [04](figures/04_chart1_india_improved.png), [05](figures/05_chart1_india_corrected_n10000.png) | Table 1 against the corrected, paper-literal, improved and 10,000-row runs |
| [06 Protocols](figures/06_protocols_india.png) | AUC-ROC and F1 of every protocol next to Table 1 |
| [07 Protocol gap](figures/07_protocol_gap_india.png) | Paper-literal minus corrected, per model |
| [08 AUC intervals](figures/08_auc_intervals_india.png) | AUC-ROC with 95 % bootstrap intervals |
| [09 Seed stability](figures/09_seed_stability_india.png) | AUC-ROC of every seed |
| [10 Datasets](figures/10_datasets.png) | Corrected protocol on the four datasets |
| [11](figures/11_roc_pr_india_corrected.png), [12](figures/12_roc_pr_india_paper_literal.png), [13](figures/13_roc_pr_india_improved.png) | ROC and precision–recall curves |
| [14](figures/14_confusion_india_corrected.png), [15](figures/15_confusion_india_paper_literal.png) | Confusion matrices at threshold 0.5 |
| [16 Threshold sweep](figures/16_threshold_sweep_india_corrected.png) | F1, precision and recall against the threshold (descriptive) |
| [17 Calibration](figures/17_calibration_india.png) | Predicted against observed default rate |
| [18 Score distributions](figures/18_score_distributions_india_corrected.png) | Scores of defaulters and non-defaulters |
| [19](figures/19_shap_importance_india_corrected.png), [20](figures/20_shap_importance_india_improved.png) | TreeSHAP importance of LightGBM and XGBoost |
| [21 SHAP values](figures/21_shap_beeswarm_india_corrected.png) | TreeSHAP value of every feature for 2,000 test rows |
| [22 Learning curves](figures/22_learning_curve_india.png) | Test AUC-ROC and F1 against the number of training rows |
| [23 Correlation](figures/23_eda_india_correlation.png), [24 Box plots](figures/24_eda_india_boxplots.png) | The exploratory analysis of p. 23 on India CIBIL 2026 |

<p align="center"><img src="figures/21_shap_beeswarm_india_corrected.png" width="80%" alt="TreeSHAP values"></p>

<details>
<summary>Curves, confusion matrices, thresholds and calibration (figures 11–18)</summary>

![ROC and PR, corrected](figures/11_roc_pr_india_corrected.png)
![ROC and PR, paper-literal](figures/12_roc_pr_india_paper_literal.png)
![ROC and PR, improved](figures/13_roc_pr_india_improved.png)
![Confusion matrices, corrected](figures/14_confusion_india_corrected.png)
![Confusion matrices, paper-literal](figures/15_confusion_india_paper_literal.png)
![Threshold sweep](figures/16_threshold_sweep_india_corrected.png)
![Calibration](figures/17_calibration_india.png)
![Score distributions](figures/18_score_distributions_india_corrected.png)

</details>

<details>
<summary>Seeds, explanations, learning curves and data (figures 04, 05, 09, 19–24)</summary>

![Chart 1, improved](figures/04_chart1_india_improved.png)
![Chart 1, 10,000 rows](figures/05_chart1_india_corrected_n10000.png)
![Seed stability](figures/09_seed_stability_india.png)
![SHAP importance, corrected](figures/19_shap_importance_india_corrected.png)
![SHAP importance, improved](figures/20_shap_importance_india_improved.png)
![Learning curves](figures/22_learning_curve_india.png)
![Correlation](figures/23_eda_india_correlation.png)
![Box plots](figures/24_eda_india_boxplots.png)

</details>

## Reproduce the tables and figures

```
python report.py --results results --bootstrap 1000
python figures.py --results results --out figures
```

These read the stored run outputs in `results/`, so they need no dataset and no model training. The
same check runs on GitHub after every push ([.github/workflows/tests.yml](.github/workflows/tests.yml)):
it runs the unit tests, rebuilds every table and compares it with the stored one, and redraws every
figure. The [Colab notebook](notebooks/reproduce_paper.ipynb) does the same in the browser.

| Paper | Output |
|---|---|
| Table 1 (p. 26), published values | [paper_table1.csv](results/tables/paper_table1.csv), `TABLE1` in [paper.py](paper.py) |
| Table 1 re-run, corrected protocol | `variant = corrected` in [summary.csv](results/tables/summary.csv), [bootstrap.csv](results/tables/bootstrap.csv) |
| Table 1 re-run, paper-literal order | `variant = paper_literal` in the same files, [protocol_gap.csv](results/tables/protocol_gap.csv) |
| Chart 1 (p. 26) | [figures 01–05](figures/01_chart1_published.png) |
| Data Collection and EDA (p. 23) | [datasets.csv](results/tables/datasets.csv), `eda_india_*.csv`, [figures 23–24](figures/23_eda_india_correlation.png) |
| Data Processing, Feature Selection, Feature Engineering (pp. 23–25) | [preprocess.py](preprocess.py), [preprocessing.csv](results/tables/preprocessing.csv) |
| Model Development (p. 25): tuning and stacking | [models.py](models.py), [run.py](run.py), [selected_models.csv](results/tables/selected_models.csv) |
| Model Evaluation (p. 25): confusion matrix, ROC and PR curves | [all_metrics.csv](results/tables/all_metrics.csv), [figures 11–15](figures/11_roc_pr_india_corrected.png) |
| Interpretability (SHAP is named in the literature review, p. 23) | [shap_importance.csv](results/tables/shap_importance.csv), `results/shap/`, [figures 19–21](figures/19_shap_importance_india_corrected.png) |
| Improved model (not in the paper) | `variant = improved` in [summary.csv](results/tables/summary.csv) |

## Provenance

- All results come from 6 private Kaggle CPU sessions with the four datasets attached:
  5 run sessions and one report session that collected their outputs, computed the
  tables and drew the figures. Code hash `160a2fe551e4` (SHA-256 over the pipeline scripts, the test
  file and requirements.txt, first 12 hex digits), Python 3.13.18, package versions in
  [results/environment.txt](results/environment.txt), 14.2 hours of kernel time in all
  ([run_info.json](results/run_info.json)).
- Each session installed [requirements.txt](requirements.txt) in a fresh Python 3.13 virtual
  environment, set `PYTHONHASHSEED=0`, ran the unit tests, then its jobs. Their console logs are in
  [results/kaggle_logs/](results/kaggle_logs) and their configuration and timings in
  [results/kernels/](results/kernels).
- Seeds fix the split, SMOTE, the random searches and every model's randomness; LightGBM runs in
  deterministic mode. The unit tests check that repeating a run gives byte-identical outputs.
- Row-level test predictions of every run are in `results/predictions/` (compressed CSV, one column
  per model, `row` = the row's position in the loaded data, that is after exact duplicates are
  dropped and, for the 10,000-row runs, within the subsample; −1 for a synthetic SMOTE row).

| Kernel | run.py arguments | Minutes |
|---|---|---|
| `credit-default-report` | (report) | 3 |
| `credit-default-run-india-extra` | --jobs india:improved india:corrected:10000 --shap-rows 2000 | 115 |
| `credit-default-run-india-literal` | --jobs india:paper_literal | 169 |
| `credit-default-run-india-paper` | --jobs india:corrected --curves --shap-rows 2000 | 179 |
| `credit-default-run-laotse` | --jobs laotse:corrected laotse:improved | 179 |
| `credit-default-run-others` | --jobs loan2025:corrected loan2025:improved lendingclub:corrected lendingclub:improved | 205 |

## Tests

[test_credit.py](test_credit.py) holds 27 unit tests on small synthetic data, run with
`python test_credit.py`. They check the data mappings and the SHA-256 guard, every preprocessing
step, leakage (SMOTE sees training folds only; the corrected preprocessing never sees a test row;
the paper-literal protocol does put synthetic rows in its test set), metric edge cases (ties at the
threshold, tied scores in AUC and in the F1-optimal threshold), the bootstrap, SHAP additivity, and
an end-to-end run, report and figure build that must be byte-identical when repeated. They passed in
every Kaggle session ([results/kaggle_logs/](results/kaggle_logs)).

## Limitations

- **Different data.** The paper's curated data were not released. India CIBIL 2026 is synthetic and
  covers two of the paper's attributes through proxies (`Credit_History_Length`,
  `Repayment_Status`). The results test the published method on other data; they do not show what
  the paper's models scored on its own data.
- **One small real dataset.** The real-world check rests on 9,578 LendingClub loans from 2007–2010,
  whose target is whether the loan was not fully paid.
- **Settings the paper does not give.** The search spaces of the decision tree, random forest and
  support vector machine, the decision threshold, the feature-selection settings and the stacking
  weights are this repository's choices ([Method](#method-and-settings)). The paper also does not
  say which rows its feature selection and engineering use; the paper-literal protocol fits them on
  all rows. Other choices could move individual numbers.
- **Recursive feature elimination changed nothing.** In all 30 runs that use it, it removed no
  column from the final feature set: the only columns it ranked out were one-hot `Loan_Purpose`
  columns, which the domain rule keeps. The final features come from the correlation and
  chi-square filter (`rfe_ranking` and `selected` in [results/runs/](results/runs)).
- **No time order.** None of the files has dates, so every split is random. A lender would test on
  later loans.
- **What the intervals cover.** The bootstrap intervals cover resampling of each seed's test rows.
  The paired AUC-ROC differences use the model with the highest mean AUC-ROC as reference, chosen
  after the runs, and are not corrected for multiple comparisons. Each run draws its own bootstrap
  resamples, so the oracle's interval differs slightly between the corrected and improved tables.
- **Computational efficiency not compared.** Fit times are stored (`fit_sec` in
  [selected_models.csv](results/tables/selected_models.csv)) but depend on the search spaces chosen
  here, so they are not compared.
- **SHAP values.** TreeSHAP values are computed on the encoded and scaled features that each seed
  selected. A feature that a seed's selection dropped counts as 0 in that seed (`Age` in 2 of 5
  seeds). They describe the models, not the causes of default.
- **Duplicate rows.** Exact duplicate rows are dropped on loading (165 in the Credit Risk Dataset,
  [datasets.csv](results/tables/datasets.csv)). With only the paper's attributes, up to 127
  of that file's 6,484 test rows still match a training row on every feature
  ([splits.csv](results/tables/splits.csv)).

## Repository layout

```
loans.py                  the four datasets: SHA-256 check, mapping to the paper's attributes, the oracle column
preprocess.py             missing values, outlier capping, encoding, Min-Max, feature selection and engineering
models.py                 the seven classifiers, their search spaces, TreeSHAP
metrics.py                metrics, F1-optimal threshold, weighted AUC for the bootstrap
paper.py                  Table 1 of the paper and its implied default share
run.py                    split, preprocessing, tuning, refit, stacking and scoring per dataset, protocol and seed
report.py                 summary tables, bootstrap intervals, paired AUC differences, curves and calibration
eda.py                    correlation matrix and box-plot statistics (p. 23)
figures.py                draws every figure in figures/ from results/
test_credit.py            unit tests (leakage, tie handling, metrics, end to end)
notebooks/reproduce_paper.ipynb
                          Colab notebook: rebuilds the tables and figures and shows them
results/
  runs/                   one JSON per run: configuration, split, selected settings, test metrics
  predictions/            row-level test scores of every run (.csv.gz)
  shap/                   TreeSHAP values of sampled test rows (.csv.gz)
  learning_curves/        learning-curve scores per seed
  tables/                 every table behind this README and the figures
  kernels/, kaggle_logs/, logs/
                          per-session configuration and timings, console logs, run logs
  run_info.json, environment.txt
figures/                  figures 01 to 24
data/                     place the dataset files here (not included, see Data)
.github/workflows/tests.yml
                          unit tests, table and figure rebuild on every push
```

## Installation

Python 3.13.

```
git clone https://github.com/JannatulShorna12/Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models.git
cd Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

[requirements.txt](requirements.txt) pins the full environment of the Kaggle runs;
[requirements.in](requirements.in) lists the direct dependencies.

## Run the experiments

The stored `results/` come from the Kaggle sessions listed under [Provenance](#provenance), which ran
the commands below. They also run locally on CPU with the four dataset files in `data/`
([Data](#data)); the full set takes about 14.2 hours on four cores.

```bash
export PYTHONHASHSEED=0
python test_credit.py
python run.py --jobs india:corrected --curves --shap-rows 2000
python run.py --jobs india:paper_literal
python run.py --jobs india:improved india:corrected:10000 --shap-rows 2000
python run.py --jobs laotse:corrected laotse:improved
python run.py --jobs loan2025:corrected loan2025:improved lendingclub:corrected lendingclub:improved
python eda.py
python report.py --bootstrap 1000
python figures.py
```

Each job is `dataset:protocol[:rows]`; seeds default to 0, 1, 2, 3, 4. Every script reads `data/` by
default; pass `--data path/to/folder` to use another location. The loader checks each file's SHA-256
and stops on a mismatch. `python run.py --jobs india:corrected --seeds 0 --quick` is a smoke run of a
few minutes on 3,000 rows.

## Data

The datasets are not redistributed here. Download each file from its Kaggle page into `data/`; the
Kaggle sessions read the same files as attached datasets.

| Key | Dataset (Kaggle) | File | Rows | Defaults | Nature | Licence |
|---|---|---|---|---|---|---|
| `india` | [Personal Loan Default Risk & Credit Score (CIBIL)](https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026) (India CIBIL 2026) | `india_personal_loan_default_risk_2026.csv` | 25,000 | 6.1 % | synthetic | CC0-1.0 |
| `loan2025` | [Loan Prediction Dataset 2025](https://www.kaggle.com/datasets/nabihazahid/loan-prediction-dataset-2025) (Loan Prediction 2025) | `loan_dataset_20000.csv` | 20,000 | 20.0 % | synthetic | Apache-2.0 |
| `laotse` | [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) | `credit_risk_dataset.csv` | 32,416 | 21.9 % | simulated | CC0-1.0 |
| `lendingclub` | [Loan Data](https://www.kaggle.com/datasets/itssuru/loan-data) (LendingClub 2007–2010) | `loan_data.csv` | 9,578 | 16.0 % | real | DbCL-1.0 |

SHA-256 of each file: [datasets.csv](results/tables/datasets.csv) and `DATASETS` in [loans.py](loans.py),
which also documents how each dataset's columns map to the paper's attributes.

- **India CIBIL 2026** (main): *Personal Loan Default Risk & Credit Score (CIBIL)*, mansiaggarwal88,
  Kaggle, 2026. Its description says it "was engineered from the ground up in a fully transparent,
  reproducible pipeline" and is "not as a substitute for a real lender's underwriting data"; its Kaggle
  tags include "synthetic".
- **LendingClub 2007–2010** (real): *Loan Data*, itssuru, Kaggle, 2021: "publicly available data
  from LendingClub.com" for loans issued 2007–2010; the target is whether the loan was not fully paid.
- **Loan Prediction 2025**: *Loan Prediction Dataset 2025*, nabihazahid, Kaggle, 2025, described as a
  "Synthetic dataset for loan prediction".
- **Credit Risk Dataset**: *Credit Risk Dataset*, laotse, Kaggle, 2020, whose columns are
  "simulating credit bureau data".

## Citation

Q. G. Nguyen, L. H. Nguyen, M. M. Hosen, M. Rasel, J. F. Shorna, M. S. Mia and S. I. Khan, "Enhancing
Credit Risk Management with Machine Learning: A Comparative Study of Predictive Models for Credit
Default Prediction," *The American Journal of Applied Sciences*, vol. 7, no. 01, pp. 21–30, 2025,
doi: [10.37547/tajas/Volume07Issue01-04](https://doi.org/10.37547/tajas/Volume07Issue01-04).

```bibtex
@article{nguyen2025enhancing,
  title   = {Enhancing Credit Risk Management with Machine Learning: A Comparative Study of
             Predictive Models for Credit Default Prediction},
  author  = {Nguyen, Quoc Giang and Nguyen, Linh Hoang and Hosen, Md Monir and Rasel, Mohammad and
             Shorna, Jannatul Ferdous and Mia, Md Sakib and Khan, Sajidul Islam},
  journal = {The American Journal of Applied Sciences},
  volume  = {7},
  number  = {01},
  pages   = {21--30},
  year    = {2025},
  issn    = {2689-0992},
  doi     = {10.37547/tajas/Volume07Issue01-04}
}
```

To cite this repository as well:

```bibtex
@software{shorna2026credit,
  title  = {Enhancing Credit Risk Management with Machine Learning: A Comparative Study of
            Predictive Models for Credit Default Prediction},
  author = {Shorna, Jannatul Ferdous},
  year   = {2026},
  url    = {https://github.com/JannatulShorna12/Enhancing-Credit-Risk-Management-with-Machine-Learning-A-Comparative-Study-of-Predictive-Models}
}
```

GitHub's "Cite this repository" button gives the paper citation from [CITATION.cff](CITATION.cff).

## Related work by the authors

Other studies by the authors on machine learning for fraud and security data, and on feature
selection. Published:

- M. Islam, S. Rahman, S. A. Niha, M. A. S. Abid, J. F. Shorna, M. T. Hasan and M. S. Jaman,
  "A Data-Driven Leveraging Random Forest Framework for Credit Card Fraud Detection," in *2026 IEEE
  18th International Conference on Computational Intelligence and Communication Networks (CICN)*,
  Manila, Philippines, pp. 1856–1861, 2026,
  doi: [10.1109/CICN70047.2026.11594295](https://doi.org/10.1109/CICN70047.2026.11594295).
- M. Al-Imran, E. H. Ayon, M. R. Islam, F. Mahmud, S. Akter, M. K. Alam, M. T. Hasan, S. Afrin,
  J. F. Shorna and M. M. Aziz, "Transforming Banking Security: The Role of Deep Learning in Fraud
  Detection Systems," *The American Journal of Engineering and Technology*, vol. 6, no. 11, pp. 20–32,
  2024, doi: [10.37547/tajet/Volume06Issue11-04](https://doi.org/10.37547/tajet/Volume06Issue11-04).
  Reproduction: [code, results and figures](https://github.com/JannatulShorna12/Transforming-Banking-Security-The-Role-of-Deep-Learning-in-Fraud-Detection-Systems).
- T. Ahmed, J. F. Shorna, M. M. R. Akash, M. K. Alam and M. T. Hasan, "DARE-FS: A Selector-Agnostic
  Operator for Detecting and Repairing Class-Specific Feature-Selection Harm," in *2026 IEEE 38th
  International Conference on Tools with Artificial Intelligence (ICTAI)*, Boca Raton, FL, USA,
  pp. 164–171, 2026, doi: [10.1109/ICTAI70596.2026.00031](https://doi.org/10.1109/ICTAI70596.2026.00031).
- F. Mahmud, Badruddowza, M. S. U. Sarker, A. Al Mamun, M. K. Alam, M. T. Hasan,
  M. Z. M. E. Choudhury and J. F. Shorna, "Advancements in Airline Security: Evaluating Machine
  Learning Models for Threat Detection," *The American Journal of Engineering and Technology*,
  vol. 6, no. 10, pp. 86–99, 2024, doi: [10.37547/tajet/Volume06Issue10-10](https://doi.org/10.37547/tajet/Volume06Issue10-10).
  Reproduction: [code, results and figures](https://github.com/JannatulShorna12/Advancements-in-Airline-Security-Evaluating-Machine-Learning-Models-for-Threat-Detection).
- A. Al Mamun, A. Nath, S. K. Dey, P. C. Nath, M. M. Rahman, J. F. Shorna and N. Anjum, "Real-Time
  Malware Detection in Cloud Infrastructures Using Convolutional Neural Networks: A Deep Learning
  Framework for Enhanced Cybersecurity," *The American Journal of Engineering and Technology*, vol. 7,
  no. 3, pp. 252–261, 2025, doi: [10.37547/tajet/Volume07Issue03-23](https://doi.org/10.37547/tajet/Volume07Issue03-23).
- K. Thakur, M. A. Sayed, S. A. Tisha, M. K. Alam, M. T. Hasan, J. F. Shorna, S. Afrin, M. Z. H. George
  and E. H. Ayon, "Multimodal Deepfake Detection Using Transformer-Based Large Language Models: A Path
  Toward Secure Media and Clinical Integrity," *The American Journal of Engineering and Technology*,
  vol. 7, no. 5, pp. 169–177, 2025, doi: [10.37547/tajet/Volume07Issue05-16](https://doi.org/10.37547/tajet/Volume07Issue05-16).

To appear:

- K. Salman, D. K. Sarker, M. R. K. Khan, N. A. S. Siddique, J. F. Shorna and M. M. Rahman,
  "Real-Time Malware Detection Through Fast Statistical Screening and LLM-Based Reasoning," in *2026
  IEEE International Women in Engineering (WIE) Conference on Electrical and Computer Engineering
  (WIECON-ECE)*, Dhaka, Bangladesh, Oct. 2026.
- F. N. Rahman, K. Salman, M. R. K. Khan, M. Chakraborty, J. F. Shorna and M. M. Rahman, "A
  Content-Ingestion Gate for Prompt Injection Detection in LLM Agents," in *2026 IEEE International
  Women in Engineering (WIE) Conference on Electrical and Computer Engineering (WIECON-ECE)*, Dhaka,
  Bangladesh, Oct. 2026.

## Contact

Jannatul Ferdous Shorna, jshorna2022@fau.edu

## License

Code: MIT, see [LICENSE](LICENSE). The paper (CC BY 4.0) and the datasets keep their own licenses.
