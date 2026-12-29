# Intelligent Credit Card Fraud Detection

An end-to-end, reproducible machine-learning system that classifies credit-card
transactions as **legitimate** or **fraudulent**, with a cost-sensitive decision
threshold, explainability and an interactive Streamlit application.

This repository implements every stage requested in the Arabic graduation-project
guide: EDA, leakage-free preprocessing, four imbalance strategies, five model
families, hyper-parameter optimisation, stratified cross-validation, hold-out
testing, time-based testing, cost-based threshold analysis, error analysis, SHAP
explanations, model serialisation and a working demo.

> **Dataset is not committed.** Download `creditcard.csv` from
> [Kaggle: mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
> and place it in the repository root. The pipeline never modifies that file.

---

## 1. Results at a glance

<!-- RESULTS_START -->
### Selected model (validation-based selection, unbiased test evaluation)

**XGBoost + class weights** was selected on validation PR-AUC (**0.8796**), then
refit on train + validation. The decision threshold was chosen on validation for
`10 × FN + 1 × FP` and is **0.20**.

| Metric (held-out test, threshold = 0.20) | Value |
| --- | --- |
| Accuracy (reported, not used alone) | 0.9994 |
| Precision (fraud) | **0.8523** |
| Recall (fraud) | **0.7895** |
| F1 (fraud) | **0.8197** |
| PR-AUC | **0.8206** |
| ROC-AUC | 0.9771 |
| MCC | 0.8200 |
| Balanced accuracy | 0.8946 |
| Confusion matrix | TN=56,638 · FP=13 · FN=20 · TP=75 |
| Total cost (10×FN + 1×FP) | **213** |

At the default 0.5 threshold the same model gives Precision 0.9036,
Recall 0.7895, F1 0.8427 (cost 208). The cost-based threshold catches the same
20 missed frauds but with more false alarms; the difference is small and is
discussed in the report. The validation-selected threshold is kept for
deployment to avoid tuning on the test set.

### Model comparison (hold-out test, each model at its validation-optimal threshold)

| Model | Strategy | Precision | Recall | F1 | PR-AUC | ROC-AUC | FP | FN | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | class weights | 0.8427 | 0.7895 | 0.8152 | **0.8264** | 0.9694 | 14 | 20 | 214 |
| LightGBM | class weights | 0.8902 | 0.7684 | 0.8249 | 0.8235 | 0.9676 | 9 | 22 | 229 |
| Random Forest | SMOTE | 0.8409 | 0.7789 | 0.8087 | 0.8203 | 0.9751 | 14 | 21 | 224 |
| Random Forest | class weights | 0.8152 | 0.7895 | 0.8021 | 0.8075 | 0.9599 | 17 | 20 | 217 |
| MLP | SMOTE | 0.7732 | 0.7895 | 0.7812 | 0.8006 | 0.9459 | 22 | 20 | 222 |
| Random Forest | undersampling | 0.8519 | 0.7263 | 0.7841 | 0.7443 | 0.9609 | 12 | 26 | 272 |
| Logistic Regression | none (baseline) | 0.7075 | 0.7895 | 0.7463 | 0.6974 | 0.9575 | 31 | 20 | 231 |
| Logistic Regression | SMOTE | 0.8043 | 0.7789 | 0.7914 | 0.6941 | 0.9626 | 18 | 21 | 228 |
| Logistic Regression | class weights | 0.6048 | 0.7895 | 0.6849 | 0.6887 | 0.9695 | 49 | 20 | 249 |
| Logistic Regression | undersampling | 0.3214 | 0.7579 | 0.4514 | 0.4150 | 0.9658 | 152 | 23 | 382 |

**Why accuracy is misleading:** the always-legitimate dummy reaches
**0.9983 accuracy** with recall **0.000** (zero frauds caught).

### Cross-validation (stratified 5-fold on the training set)

| Model | PR-AUC (mean ± std) | F1 (mean ± std) | Recall (mean ± std) |
| --- | --- | --- | --- |
| XGBoost + class weights | **0.8459 ± 0.0713** | 0.8499 ± 0.0433 | 0.8165 ± 0.0634 |
| LightGBM + class weights | 0.8434 ± 0.0705 | 0.8547 ± 0.0452 | 0.8165 ± 0.0614 |
| Random Forest + SMOTE | 0.8351 ± 0.0634 | 0.8101 ± 0.0478 | 0.8376 ± 0.0641 |
| Random Forest + class weights | 0.8231 ± 0.0661 | 0.8178 ± 0.0449 | 0.7813 ± 0.0646 |
| MLP + SMOTE | 0.8032 ± 0.0534 | 0.7384 ± 0.0404 | 0.7955 ± 0.0442 |
| Logistic Regression (baseline) | 0.7427 ± 0.0572 | 0.6906 ± 0.0302 | 0.5737 ± 0.0530 |

Paired t-tests across folds show that Random Forest + class weights beats
undersampling on PR-AUC (difference +0.076, p=0.022), while RF + SMOTE beats
undersampling (+0.088, p=0.025). Differences among Logistic Regression
strategies are not statistically significant at 5% (n=5 folds, exploratory).

### Time-based (future) test vs random split

| Split | Threshold | Precision | Recall | F1 | PR-AUC | FP | FN | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random stratified | 0.20 | 0.8427 | 0.7895 | 0.8152 | 0.8264 | 14 | 20 | 214 |
| Time-based (newest 25%) | 0.76 | 0.9577 | 0.7312 | 0.8293 | 0.8079 | 3 | 25 | 253 |

Precision rises but recall and PR-AUC fall on the future test set: fraud
patterns drift and older training data does not cover everything the model sees
later. The higher cost (253 vs 214) is the realistic price of predicting the
future.

### Data-leakage demonstration

| Pipeline | Test fraud rate | Accuracy | Precision | Recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **Correct:** split first, SMOTE inside training folds | 0.167% | 0.9994 | 0.8523 | 0.7895 | 0.8197 | 0.8206 |
| **Wrong:** SMOTE before splitting | 16.67% | 0.9996 | 0.9992 | 0.9984 | 0.9988 | 0.9999 |

The wrong pipeline looks almost perfect only because synthetic fraud copies leak
into both train and test and the test set is no longer realistic. This is the
exact trap the guide warns about; `artifacts/figures/22_leakage_demo.png`
visualises it.

### Threshold/cost sensitivity

The validation-optimal threshold is **0.20** for 5:1, 10:1, 20:1 and 50:1
missed-fraud/false-alarm ratios, because the model's scores are strongly
separated. When false alarms become comparatively expensive (1:1 to 1:20), the
optimal threshold moves to **0.99**, trading recall 0.79 → 0.72 for only 1 false
alarm. This lets a bank choose an operating point that matches its cost policy.

### Error analysis and explainability

- 20 false negatives (missed fraud) and 13 false positives.
- Missed fraud amount: **3,788.80**; average missed amount **189.44** vs
  average caught amount **146.37**.
- False-alarm amount: **26,951.56**.
- Top SHAP features: **V14, V4, V12, V10, V3, V11, V8, Amount**.
- Top permutation-importance features: **V4, V8, V7, Amount, V20**.
- Caught and missed fraud waterfall plots are saved under `artifacts/figures/`.

`V1–V28` are anonymised PCA components. These names describe model behaviour,
never a commercial cause.
<!-- RESULTS_END -->

The always-legitimate dummy classifier reaches **99.83% accuracy but catches
zero frauds** (recall = 0). Accuracy alone is therefore never used for model
selection. The project reports Precision, Recall, F1, PR-AUC, ROC-AUC, MCC,
confusion matrices and the monetary cost of errors.

---

## 2. Dataset

| Property | Value |
| --- | --- |
| Source | Kaggle `mlg-ulb/creditcardfraud` (Worldline / ULB ML Group) |
| Transactions | 284,807 |
| Fraud cases | 492 (0.172%) |
| Period | Two days in September 2013 (European cardholders) |
| Columns | `Time`, `V1–V28` (anonymised PCA), `Amount`, `Class` |
| Missing values | None |
| Duplicate rows | 1,081 removed **before** splitting |

`V1–V28` are anonymised PCA components. They are never interpreted with a
commercial meaning anywhere in this project. Explanations describe model
behaviour only.

---

## 3. Project structure

```text
CreditCardFraudDetection/
├── creditcard.csv                  # raw dataset (not committed; preserved)
├── run_pipeline.py                 # one-command training/evaluation entry point
├── app.py                          # Streamlit application (FraudShield dashboard)
├── .streamlit/config.toml          # locked dark FinTech theme for Streamlit
├── ui/
│   ├── theme.py                    # design tokens + global CSS
│   ├── components.py               # reusable HTML components (cards, KPIs, tables)
│   ├── charts.py                   # ECharts option builders
│   ├── data.py                     # cached artifact loading + batch demo data
│   └── views/                      # overview, detection, batch, performance, information
├── requirements.txt                # pinned dependencies
├── src/
│   ├── config.py                   # paths, seed, split sizes, costs
│   ├── data.py                     # loading, validation, cleaning, splits
│   ├── preprocessing.py            # feature engineering + leakage-free scaling
│   ├── imbalance.py                # class-weight / undersampling / SMOTE registry
│   ├── models.py                   # model zoo, pipelines, hyper-parameter search
│   ├── evaluation.py               # metrics, threshold/cost analysis, figures
│   ├── explainability.py           # feature importance, permutation, SHAP
│   ├── leakage_demo.py             # SMOTE-before-split educational experiment
│   ├── train.py                    # full orchestration pipeline
│   └── predict.py                  # FraudPredictor inference API
├── scripts/
│   └── live_demo_check.py          # proves app inference matches offline results
├── tests/                          # 56 automated tests (pytest)
├── artifacts/
│   ├── models/fraud_model.joblib   # deployment bundle
│   ├── figures/                    # EDA, ROC, PR, confusion matrices, SHAP...
│   ├── reports/                    # metrics CSV/JSON + generated report
│   └── samples/                    # labelled demo/test samples
└── README.md
```

---

## 4. Installation

Python **3.12+** is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# macOS only: XGBoost needs the OpenMP runtime
brew install libomp

# put creditcard.csv in the repository root (download from Kaggle)
```

Then train the complete project:

```bash
python run_pipeline.py
```

Optional flags:

```bash
python run_pipeline.py --quick     # fast smoke run (3 CV folds, 2 search samples)
python run_pipeline.py --candidates lr_baseline,xgb_class_weight
python run_pipeline.py --no-time-experiment --no-explainability
```

A full run with all ten candidates takes roughly **30–35 minutes** on an
8-core laptop (the Random Forest searches dominate). Use `--quick` for a fast
smoke run or `--candidates` to train a subset.

---

## 5. Pipeline stages

| Stage | Implementation |
| --- | --- |
| 1. Load + validate | `src/data.py`: schema, numeric/finite checks, label checks, negative Amount/Time rejected |
| 2. EDA | Class distribution, Amount by class, time patterns, hourly fraud rate, correlation heatmap; Mann–Whitney U test on Amount |
| 3. Accuracy trap | `DummyClassifier` fitted on train, evaluated on test: high accuracy, zero recall |
| 4. Cleaning | Exact duplicate removal (1,081 rows), then stratified split |
| 5. Split | 60% train / 20% validation / 20% test, stratified, fixed seed `42` |
| 6. Feature engineering | `hour_sin`, `hour_cos`, `amount_log` added inside the pipeline |
| 7. Scaling | `StandardScaler` on `Time`, `Amount`, `amount_log`; fitted **inside each training fold** |
| 8. Imbalance handling | None, class weights, random undersampling (5:1), SMOTE (minority → 20%) — training folds only |
| 9. Models | Logistic Regression, Random Forest, XGBoost, LightGBM, MLP |
| 10. Tuning | `RandomizedSearchCV`, scoring = average precision (PR-AUC), stratified CV |
| 11. Model selection | Validation PR-AUC → F1 → cost; test set untouched |
| 12. Threshold | Fine grid on validation; minimise `10 × FN + 1 × FP` |
| 13. Final fitting | Best pipeline refit on train + validation; threshold stays validation-derived |
| 14. Evaluation | Hold-out test: confusion matrix, Precision, Recall, F1, PR-AUC, ROC-AUC, MCC, balanced accuracy, cost |
| 15. Time-based test | Chronological 75/25 split with a time-ordered validation tail; compared to random split |
| 16. Cost scenarios | Optimal threshold under 5:1, 10:1, 20:1 and 50:1 cost ratios |
| 17. Error analysis | FN/FP counts, amounts, per-row predictions, score distributions |
| 18. Explainability | Native feature importance, permutation importance, SHAP summary/bar/waterfall |
| 19. Leakage demo | SMOTE-before-split experiment showing inflated metrics vs correct pipeline |
| 20. Deployment | Joblib bundle + Streamlit app + inference API + consistency tests |

---

## 6. Leakage prevention (explicit)

1. The test set is created **before** any scaling, feature engineering or
   resampling.
2. All preprocessing and sampling steps live inside an `imblearn` pipeline.
   During cross-validation they are fitted on training folds only.
3. Hyper-parameter search uses training data only.
4. The threshold is selected on the validation split, not on test.
5. The final model is refit on train + validation (never test) and evaluated
   once on the held-out test set.
6. `src/leakage_demo.py` deliberately applies SMOTE before splitting and shows
   the inflated result side-by-side, as requested by the guide.
7. `scripts/live_demo_check.py` and `tests/test_consistency.py` verify that live
   predictions exactly match the offline test predictions.

---

## 7. Models and imbalance strategies

| Algorithm | Imbalance strategies evaluated |
| --- | --- |
| Logistic Regression (baseline) | none, class weights, undersampling, SMOTE |
| Random Forest | class weights, undersampling, SMOTE |
| XGBoost | class weights (`scale_pos_weight`) |
| LightGBM | class weights |
| Neural Network (MLP) | SMOTE |

Undersampling keeps 5 legitimate transactions per fraud (minority share 20%) and
SMOTE raises the minority share to 20% inside each training fold.

---

## 8. Evaluation protocol

- **Primary metrics:** PR-AUC (average precision), fraud-class Precision,
  Recall, F1, MCC, and total business cost.
- **Threshold:** selected on validation for `COST_FN=10`, `COST_FP=1`; the
  cost ratio is an explicit assumption, and sensitivity across 5:1–50:1 is
  reported.
- **Cross-validation:** stratified 5-fold on training data, mean ± standard
  deviation; paired t-tests compare imbalance strategies across folds.
- **Time-based test:** train on older transactions, test on the newest 25% to
  simulate predicting the future.
- **Accuracy is reported but never used alone.**

---

## 9. Application

```bash
streamlit run app.py
```

The app loads `artifacts/models/fraud_model.joblib` and presents a dark,
five-page dashboard (sidebar navigation, persistent threshold control in the top
bar, responsive layout for desktop and mobile).  The UI is display-only over the
existing trained artifacts — no ML logic lives in the presentation layer.

- **Overview:** portfolio KPIs (total transactions, fraudulent transactions,
  detection rate, model recall), fraud vs legitimate donut, 48-hour activity
  chart, model leaderboard, score distribution and recent flagged transactions.
- **Fraud Detection:** Time, Amount and V1–V28 input (or one-click legitimate /
  fraud presets), fraud probability, decision, risk band, confidence, threshold
  and local SHAP drivers.
- **Batch Analysis:** drag-and-drop CSV upload or a bundled 250-row demo batch;
  validation errors, KPI summary, score histogram with threshold marker,
  conditional-formatting results table, labelled live
  Precision/Recall/F1/PR-AUC/MCC/confusion matrix, and CSV download.
- **Model Performance:** Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC and
  MCC; confusion matrix and error economics; comparison of all ten candidates;
  threshold, cost-scenario and time-based robustness tabs; original report
  figures gallery.
- **Model Information:** model zoo, class-imbalance strategies, leakage
  prevention and the 16.67% vs 0.167% demonstration, hyperparameter search,
  10:1 cost-based threshold selection, limitations, model card JSON, library
  versions and deliverable figures.

> The bundled demo batch is deterministically enriched at runtime from saved
> predictions so that it contains real frauds, missed frauds and false alarms;
> `artifacts/samples/test_sample.csv` itself is untouched.

Input validation rejects missing columns, non-numeric or non-finite values,
negative amounts/times and invalid labels, with user-friendly error messages.

---

## 10. Testing

```bash
pytest -q
```

The suite covers data validation, duplicate removal, stratified splitting,
feature-engineering and scaler leakage, metric correctness, threshold/cost
selection, model registry, the leakage demonstration, inference validation,
bundle loading, app boot, offline-vs-live prediction consistency, and the
Streamlit dashboard (all five pages, navigation, threshold slider, single
transaction presets + SHAP, batch demo/output/download, single-class upload
handling, performance tables and figures, methodology expanders).

Additional live check:

```bash
python scripts/live_demo_check.py --n 200
```

---

## 11. Reproducibility

- Fixed seed `42` for splitting, sampling, models, search and CV.
- Pinned dependency versions in `requirements.txt`.
- Deterministic artifact paths derived from the project root.
- `artifacts/reports/split_summary.csv` audits split sizes and fraud rates.
- `artifacts/reports/scaler_statistics.csv` audits training-only scaling.
- `artifacts/reports/best_hyperparameters.csv` records every selected model.
- `artifacts/reports/results.json` records all metrics, library versions and
  configuration.

---

## 12. Guide requirements checklist

| Requirement | Status |
| --- | --- |
| Describe data, duplicates, missing values, class/Amount/Time distributions | ✅ EDA figures + JSON |
| Prove accuracy is misleading | ✅ Dummy baseline + figure/report |
| Remove duplicates and split with stratify + fixed seed | ✅ 1,081 rows removed; seed 42 |
| Scale Time/Amount with fit on train only | ✅ inside pipeline, audited |
| Apply imbalance handling to train only | ✅ imbalanced-learn pipeline |
| Logistic Regression baseline | ✅ |
| At least three additional models | ✅ RF, XGBoost, LightGBM, MLP |
| At least three imbalance strategies | ✅ none, class weights, undersampling, SMOTE |
| Hyper-parameter tuning with stratified CV | ✅ RandomizedSearchCV |
| Hold-out test, confusion matrix, Precision/Recall/F1/PR-AUC | ✅ |
| Stratified 5-fold CV mean ± std | ✅ |
| Time-based test and explanation of difference | ✅ |
| Threshold analysis using error costs | ✅ 10:1 plus four scenarios |
| Error analysis of FN/FP | ✅ per-row CSV + figures |
| Feature importance and SHAP | ✅ native + permutation + SHAP |
| Save model and predict new transactions | ✅ joblib bundle + `FraudPredictor` |
| Working demo application | ✅ Streamlit app |
| Live demo matches offline test | ✅ automated consistency test + script |
| Reproducible code, README, requirements | ✅ |
| Do not interpret V1–V28 commercially | ✅ documented everywhere |
| Contribution | ✅ systematic imbalance comparison + paired CV tests + cost-scenario analysis + SHAP error deep dive |

---

## 13. Limitations

- Only two days of 2013 transactions; fraud patterns drift over time.
- After de-duplication only 473 fraud rows remain, so test estimates have wide
  uncertainty (roughly 95 frauds in the test set).
- `V1–V28` are anonymised; explanations describe model behaviour, not causes.
- The 10:1 cost ratio is a stated assumption, not a bank's actual ledger.
- This is a university demonstrator, not a production fraud engine. Production
  use would require monitoring, drift detection, model governance, human review
  and regulatory compliance.

---

## 14. References

- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015).
  *Calibrating Probability with Undersampling for Unbalanced Classification.*
  IEEE SSCI.
- Kaggle: `mlg-ulb/creditcardfraud`.
- scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP and Streamlit
  documentation.
