# Final Project Report

**Project:** Intelligent Credit Card Fraud Detection System
**Status:** Complete — implemented, trained, evaluated, deployed and tested
**Date:** 2026-12-08
**Dataset:** Kaggle `mlg-ulb/creditcardfraud` (real 284,807-row file, preserved untouched)
**Environment:** macOS arm64, Python 3.12.2, `.venv` virtual environment
**Random seed:** 42 throughout

---

## 1. What was implemented

A complete, modular machine-learning system covering every stage of the Arabic
project guide:

1. **Data loading and validation** — schema checks, numeric/finite checks,
   label checks, negative Amount/Time rejection.
2. **EDA** — class distribution, Amount by class, time patterns, hourly fraud
   rate, correlation heatmap, descriptive statistics, Mann–Whitney U test.
3. **Accuracy trap** — always-legitimate dummy classifier fitted on train and
   evaluated on the held-out test set.
4. **Cleaning and splitting** — 1,081 duplicate rows removed, then a stratified
   60/20/20 train/validation/test split (seed 42).
5. **Feature engineering** — `hour_sin`, `hour_cos`, `amount_log` added inside
   the model pipeline.
6. **Leakage-free preprocessing** — `StandardScaler` on Time, Amount and
   `amount_log`, fitted on training folds only; all V columns passed through.
7. **Class-imbalance handling** — none, class weights, random undersampling
   (5:1) and SMOTE, all applied to training folds only via imbalanced-learn
   pipelines.
8. **Five model families** — Logistic Regression, Random Forest, XGBoost,
   LightGBM and an MLP, across ten algorithm/strategy combinations.
9. **Hyper-parameter optimisation** — `RandomizedSearchCV` with stratified
   cross-validation, scoring = average precision (PR-AUC).
10. **Evaluation** — confusion matrices, Precision, Recall, F1, PR-AUC, ROC-AUC,
    MCC, balanced accuracy, specificity and business cost.
11. **Stratified 5-fold cross-validation** — mean ± standard deviation and
    paired t-tests between imbalance strategies.
12. **Cost-based threshold selection** — validation-only selection for
    `10 × FN + 1 × FP`, plus 5:1–50:1 and 1:1–1:20 sensitivity scenarios.
13. **Time-based generalisation** — chronological 75/25 split with a time-ordered
    validation tail, compared with the random split.
14. **Error analysis** — FN/FP counts, amounts, per-row scores and figures.
15. **Explainability** — native feature importance, permutation importance,
    SHAP summary/bar plots and local waterfall examples for caught/missed fraud.
16. **Leakage demonstration** — SMOTE-before-split experiment showing inflated
    metrics, as explicitly requested by the guide.
17. **Serialisation and inference** — joblib model bundle + validated
    `FraudPredictor` API.
18. **Application** — professional Streamlit app with single-transaction
    scoring, batch CSV scoring, live metrics, dashboards, SHAP drivers and
    documentation.
19. **Quality** — modular code, docstrings, error handling, pinned requirements,
    README, automated tests and reproducible artifacts.

---

## 2. Files created and modified

### Created

| Path | Purpose |
| --- | --- |
| `src/__init__.py` | Package/version |
| `src/config.py` | Paths, seed, splits, costs, feature lists |
| `src/data.py` | Loading, validation, cleaning, stratified/time splits |
| `src/preprocessing.py` | Feature engineering + training-only scaling |
| `src/imbalance.py` | Imbalance-strategy registry |
| `src/models.py` | Model zoo, pipelines, randomized search, CV |
| `src/evaluation.py` | Metrics, threshold/cost analysis, all evaluation figures |
| `src/explainability.py` | Feature importance, permutation, SHAP helpers |
| `src/leakage_demo.py` | SMOTE-before-split educational experiment |
| `src/train.py` | Full orchestration pipeline and report generation |
| `src/predict.py` | `FraudPredictor` inference API and bundle loading |
| `run_pipeline.py` | CLI entry point (`--quick`, candidate selection, etc.) |
| `app.py` | Complete Streamlit application (replaced the 63-line starter) |
| `scripts/live_demo_check.py` | Live-vs-offline prediction consistency check |
| `tests/conftest.py` | Pytest fixtures |
| `tests/test_data.py` | Data validation/cleaning/splitting tests |
| `tests/test_preprocessing.py` | Feature-engineering/leakage tests |
| `tests/test_evaluation.py` | Metric/threshold/cost tests |
| `tests/test_models.py` | Model registry/pipeline tests |
| `tests/test_leakage_demo.py` | Leakage-demo test |
| `tests/test_predict.py` | Inference API/validation tests |
| `tests/test_consistency.py` | Offline-vs-live consistency and metric audit |
| `tests/test_app.py` | Streamlit AppTest smoke tests |
| `requirements.txt` | Pinned dependencies |
| `README.md` | Full project documentation and actual results |
| `.gitignore` | Excludes dataset and local caches |
| `FINAL_REPORT.md` | This report |

### Modified

| Path | Change |
| --- | --- |
| `app.py` | Replaced the starter demo with the complete application |
| `fraud_detection_project.py` | Replaced the teaching script containing TODOs with a backward-compatible CLI wrapper around the full pipeline |

### Unchanged

| Path | Evidence |
| --- | --- |
| `creditcard.csv` | Original 150,828,752-byte file; mtime still `Sep 20 2019`; never written by the pipeline |
| `Fraud_Detection_Complete_Guide_AR.docx` | Original guide preserved |

### Generated artifacts

| Path | Contents |
| --- | --- |
| `artifacts/models/fraud_model.joblib` | Selected pipeline + threshold + features + metadata |
| `artifacts/figures/01–22_*.png` | EDA, model comparison, ROC, PR, confusion matrices, threshold/cost, calibration, error analysis, importance, SHAP, leakage demo |
| `artifacts/reports/*.csv/json/md` | Metrics, CV, thresholds, cost scenarios, errors, predictions, report |
| `artifacts/samples/` | Labelled samples for the app/live demo |
| `artifacts/logs/pipeline.log` | Full execution log |

---

## 3. Models trained and actual metrics

### Dataset split after duplicate removal

| Split | Rows | Fraud | Legitimate | Fraud rate |
| --- | --- | --- | --- | --- |
| Train | 170,235 | 284 | 169,951 | 0.1668% |
| Validation | 56,745 | 94 | 56,651 | 0.1657% |
| Test | 56,746 | 95 | 56,651 | 0.1674% |

Raw data: 284,807 rows, 492 fraud (0.1727%), 1,081 duplicates removed.
Dummy classifier on test: **accuracy 0.9983, recall 0.000, TP 0, FN 95**.

### Selected model — XGBoost + class weights

Selected by **validation PR-AUC 0.8796** (before the test set was touched),
refit on train + validation (226,980 rows). Deployment threshold **0.20**.

| Test metric (threshold 0.20) | Value |
| --- | --- |
| Accuracy | 0.9994 |
| Precision | **0.8523** |
| Recall | **0.7895** |
| F1 | **0.8197** |
| PR-AUC | **0.8206** |
| ROC-AUC | 0.9771 |
| MCC | 0.8200 |
| Balanced accuracy | 0.8946 |
| TN / FP / FN / TP | 56,638 / 13 / 20 / 75 |
| Cost (10×FN + 1×FP) | **213** |

At threshold 0.5 the same model gives Precision 0.9036, Recall 0.7895,
F1 0.8427, cost 208. The test difference is small; the validation-selected
threshold is retained to avoid test-set tuning and this gap is reported honestly.

### All ten candidates on the hold-out test set

Each model was trained on the training split only and thresholded at its
validation-optimal operating point.

| Model | Strategy | Precision | Recall | F1 | PR-AUC | ROC-AUC | FP | FN | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | class weights | 0.8427 | 0.7895 | 0.8152 | **0.8264** | 0.9694 | 14 | 20 | 214 |
| LightGBM | class weights | 0.8902 | 0.7684 | 0.8249 | 0.8235 | 0.9676 | 9 | 22 | 229 |
| Random Forest | SMOTE | 0.8409 | 0.7789 | 0.8087 | 0.8203 | 0.9751 | 14 | 21 | 224 |
| Random Forest | class weights | 0.8152 | 0.7895 | 0.8021 | 0.8075 | 0.9599 | 17 | 20 | 217 |
| MLP | SMOTE | 0.7732 | 0.7895 | 0.7812 | 0.8006 | 0.9459 | 22 | 20 | 222 |
| Random Forest | undersampling | 0.8519 | 0.7263 | 0.7841 | 0.7443 | 0.9609 | 12 | 26 | 272 |
| Logistic Regression | baseline | 0.7075 | 0.7895 | 0.7463 | 0.6974 | 0.9575 | 31 | 20 | 231 |
| Logistic Regression | SMOTE | 0.8043 | 0.7789 | 0.7914 | 0.6941 | 0.9626 | 18 | 21 | 228 |
| Logistic Regression | class weights | 0.6048 | 0.7895 | 0.6849 | 0.6887 | 0.9695 | 49 | 20 | 249 |
| Logistic Regression | undersampling | 0.3214 | 0.7579 | 0.4514 | 0.4150 | 0.9658 | 152 | 23 | 382 |

### Stratified 5-fold cross-validation (training set)

| Model | PR-AUC mean ± std | F1 mean ± std | Recall mean ± std |
| --- | --- | --- | --- |
| XGBoost + class weights | **0.8459 ± 0.0713** | 0.8499 ± 0.0433 | 0.8165 ± 0.0634 |
| LightGBM + class weights | 0.8434 ± 0.0705 | 0.8547 ± 0.0452 | 0.8165 ± 0.0614 |
| Random Forest + SMOTE | 0.8351 ± 0.0634 | 0.8101 ± 0.0478 | 0.8376 ± 0.0641 |
| Random Forest + class weights | 0.8231 ± 0.0661 | 0.8178 ± 0.0449 | 0.7813 ± 0.0646 |
| MLP + SMOTE | 0.8032 ± 0.0534 | 0.7384 ± 0.0404 | 0.7955 ± 0.0442 |
| Random Forest + undersampling | 0.7471 ± 0.0779 | 0.3838 ± 0.0480 | 0.8657 ± 0.0769 |
| Logistic Regression baseline | 0.7427 ± 0.0572 | 0.6906 ± 0.0302 | 0.5737 ± 0.0530 |
| Logistic Regression + class weights | 0.7392 ± 0.0549 | 0.1034 ± 0.0052 | 0.9185 ± 0.0738 |
| Logistic Regression + SMOTE | 0.7377 ± 0.0611 | 0.3219 ± 0.0252 | 0.8692 ± 0.0708 |
| Logistic Regression + undersampling | 0.6461 ± 0.1120 | 0.2367 ± 0.0436 | 0.8868 ± 0.0706 |

Selected paired t-tests: RF class weights > RF undersampling (+0.076 PR-AUC,
p = 0.022); RF SMOTE > RF undersampling (+0.088, p = 0.025); LR strategy
differences are not significant at 5% (exploratory, only 5 folds).

### Time-based generalisation

| Split | Threshold | Precision | Recall | F1 | PR-AUC | FP | FN | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random stratified | 0.20 | 0.8427 | 0.7895 | 0.8152 | 0.8264 | 14 | 20 | 214 |
| Time-based (future 25%) | 0.76 | 0.9577 | 0.7312 | 0.8293 | 0.8079 | 3 | 25 | 253 |

Future-data performance is lower (PR-AUC 0.808 vs 0.826, recall 0.731 vs 0.790,
cost 253 vs 214): precision improves because the model is more conservative, but
more frauds are missed as fraud patterns drift.

### Threshold/cost sensitivity

- Threshold **0.20** for missed-fraud/false-alarm cost ratios 5:1, 10:1, 20:1,
  50:1.
- Threshold **0.99** for ratios 1:1 to 1:20, where false alarms become
  comparatively expensive: test recall 0.716 with only 1 FP (cost 28 at 1:1).
- This demonstrates the trade-off a bank can tune to its own cost policy.

### Leakage demonstration (SMOTE before split)

| Pipeline | Test fraud rate | Accuracy | Precision | Recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Correct: split first, SMOTE on training folds | 0.167% | 0.9994 | 0.8523 | 0.7895 | 0.8197 | 0.8206 |
| Wrong: SMOTE before splitting | 16.67% | 0.9996 | 0.9992 | 0.9984 | 0.9988 | 0.9999 |

The near-perfect numbers are entirely explained by leakage: synthetic fraud
copies appear in both train and test and the test set is no longer realistic.

### Error analysis and explainability

- 20 false negatives, 13 false positives.
- Missed fraud value: 3,788.80; average missed 189.44 vs caught 146.37.
- False-alarm value: 26,951.56.
- Top SHAP drivers: V14, V4, V12, V10, V3, V11, V8, Amount.
- Top permutation (ROC-AUC drop): V4, V8, V7, Amount, V20.
- SHAP waterfall examples generated for a caught and a missed fraud.
- V1–V28 are anonymised PCA components; no commercial meaning is claimed.

---

## 4. Execution evidence

### Full pipeline

Executed with the real dataset:

```text
.venv/bin/python run_pipeline.py
```

Observed result:

```text
Pipeline finished in 30.8 minutes.
Artifacts: .../artifacts
```

All ten candidates were searched and cross-validated. The model bundle was
reloaded and probed; maximum probability difference between in-memory and
serialized predictions was `0.00e+00`.

### Application

```text
streamlit run app.py --server.headless true --server.port 8599
health=ok
HTTP 200
```

The Streamlit health endpoint returned `ok` and the app page returned HTTP 200.
The official Streamlit `AppTest` also booted the app without exceptions.

### Live demo vs offline test

```text
python scripts/live_demo_check.py --n 200
```

- 200 held-out transactions (100 fraud, 100 legitimate), scored through the
  exact app inference path.
- Max probability difference vs offline: `1.0e-6` (6-decimal CSV rounding).
- All decisions match offline: `true`.
- Result: `PASSED: live app inference matches the offline test pipeline`.

### Automated tests

```text
python -m pytest -q
48 passed in 4.67s
```

Coverage includes: schema validation, negative/invalid values, duplicate
removal, stratified and time splits, feature engineering, scaler leakage,
metrics/confusion matrices, threshold/cost selection, model registry, sampler
pipelines, leakage demonstration, bundle loading, inference validation, app
boot, offline-vs-live consistency and metric audit.

---

## 5. Exact commands to run the project

```bash
cd /Users/Lzsc/CreditCardFraudDetection

# 1) environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# macOS only: XGBoost requires the OpenMP runtime
brew install libomp

# 2) dataset: download creditcard.csv from Kaggle and place it in this folder

# 3) full training/evaluation (about 30–35 minutes)
python run_pipeline.py
# or the guide-compatible name:
python fraud_detection_project.py
# fast smoke run:
python run_pipeline.py --quick

# 4) launch the application
streamlit run app.py

# 5) tests and live consistency check
pytest -q
python scripts/live_demo_check.py --n 200
```

Key artifacts:

- `artifacts/reports/pipeline_report.md` — generated result report
- `artifacts/reports/results.json` — all metrics/configuration
- `artifacts/reports/test_metrics.csv` — model comparison
- `artifacts/figures/` — all figures
- `artifacts/models/fraud_model.joblib` — deployment bundle
- `README.md` — full documentation

---

## 6. Remaining limitations

1. **Data coverage** — only two days of 2013 European transactions; fraud
   patterns drift and the time-based test shows a measurable degradation.
2. **Small fraud sample** — only 473 fraud rows remain after duplicate removal,
   leaving 95 frauds in the test set; confidence intervals around test metrics
   are wide.
3. **Anonymised features** — V1–V28 cannot be interpreted commercially. SHAP
   explains model behaviour, not real customer causes.
4. **Cost assumption** — 10:1 is an explicit scenario, not a bank's true ledger.
   Several cost ratios are reported so the choice is transparent.
5. **Threshold transfer** — the validation-selected threshold (0.20) is slightly
   worse on the refit model's test scores than 0.50 (cost 213 vs 208), a small
   and honestly reported effect of threshold selection noise.
6. **Permutation importance** — correlated PCA features can mask one another;
   SHAP and native importance are reported alongside it.
7. **Demonstrator, not production** — no streaming ingestion, monitoring, drift
   detection, model governance, audit trail or regulatory controls.
8. **No notebook deliverable** — the guide allows notebooks *and/or* Python
   scripts; this project uses the modular script form, which is reproducible
   and tested.

---

## 7. Requirement audit

| Guide requirement | Implemented | Evidence |
| --- | --- | --- |
| Data description, duplicates, missing values, class/Amount/Time EDA | ✅ | `01–05_*.png`, `dataset_overview.json` |
| Prove accuracy is misleading | ✅ | Dummy metrics + `14_accuracy_trap.png` |
| Remove duplicates, stratify split, fixed seed | ✅ | 1,081 removed; `split_summary.csv`; seed 42 |
| Scale Time/Amount on train only | ✅ | Pipeline transformer; `scaler_statistics.csv` |
| Resampling on train only | ✅ | imbalanced-learn pipelines; leakage test |
| Logistic Regression baseline | ✅ | `lr_baseline` |
| ≥3 additional algorithms | ✅ | RF, XGBoost, LightGBM, MLP |
| ≥3 imbalance strategies compared fairly | ✅ | none, class weights, undersampling, SMOTE |
| Hyper-parameter search with stratified CV | ✅ | `best_hyperparameters.csv`, `cross_validation_results.csv` |
| Confusion matrix / Precision / Recall / F1 / PR-AUC | ✅ | `test_metrics.csv`, figures 08–09 |
| Stratified 5-fold mean ± std | ✅ | `cross_validation_results.csv`, paired tests |
| Time-based test and explanation | ✅ | `time_based_comparison.csv`, figure 15 |
| Cost-based threshold selection | ✅ | `threshold_analysis.csv`, figures 12–13 |
| Error analysis | ✅ | `test_predictions_with_errors.csv`, figure 16 |
| Feature importance + SHAP | ✅ | figures 17–21, CSV artifacts |
| Model serialization | ✅ | `fraud_model.joblib` + serialization check |
| Fraud prediction on new transactions | ✅ | `FraudPredictor` + app + live check |
| Professional working application | ✅ | Streamlit HTTP 200, AppTest passes |
| Live demo matches offline results | ✅ | `scripts/live_demo_check.py`, `test_consistency.py` |
| Reproducible, documented, tested | ✅ | seeds, pinned versions, README, 48 tests |
| Dataset not overwritten/uploaded | ✅ | original file untouched |
| No commercial interpretation of V1–V28 | ✅ | documented in code, report, README, app |
| Contribution | ✅ | systematic strategy comparison + paired tests + cost scenarios + SHAP error deep dive |
