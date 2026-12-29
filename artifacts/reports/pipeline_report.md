# Credit Card Fraud Detection - Pipeline Results

_Generated automatically by `run_pipeline.py` on 2026-12-08T03:38:11.113479+00:00._

## 1. Dataset

| Property | Value |
| --- | --- |
| Source | Kaggle mlg-ulb/creditcardfraud (real data) |
| Rows (raw) | 284,807 |
| Fraud rows (raw) | 492 (0.1727%) |
| Legitimate rows (raw) | 284,315 |
| Imbalance ratio | 1 : 577.88 |
| Duplicate rows removed | 1,081 |
| Missing values | 0 |
| Time span | 2.0 days |
| Mean / median amount | 88.35 / 22.0 |
| Fraud mean amount | 122.21 |
| Legitimate mean amount | 88.29 |

## 2. Why accuracy is misleading

The always-legitimate dummy classifier reaches **0.9983 accuracy**
but catches **0 frauds** (recall=0.000, TP=0,
FN=95). This is why every model is evaluated with
Precision / Recall / F1 / PR-AUC / MCC and business cost.

## 3. Selected model

**XGBoost + class weights** (class_weight strategy), refit on
`train+validation` after model/threshold selection.

| Metric (held-out test, threshold=0.20) | Value |
| --- | --- |
| Precision (fraud) | 0.8523 |
| Recall (fraud) | 0.7895 |
| F1 (fraud) | 0.8197 |
| PR-AUC | 0.8206 |
| ROC-AUC | 0.9771 |
| MCC | 0.8200 |
| Balanced accuracy | 0.8946 |
| Confusion matrix | TN=56638, FP=13, FN=20, TP=75 |
| Total cost (10×FN + 1×FP) | 213 |

At the default 0.5 threshold the same model gives
P=0.904,
R=0.789,
F1=0.843; the cost-based
threshold is used for deployment.

## 4. Model comparison on the hold-out test set

| model | strategy | precision | recall | f1 | pr_auc | roc_auc | FP | FN | total_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost + class weights | class_weight | 0.8427 | 0.7895 | 0.8152 | 0.8264 | 0.9694 | 14 | 20 | 214.0000 |
| LightGBM + class weights | class_weight | 0.8902 | 0.7684 | 0.8249 | 0.8235 | 0.9676 | 9 | 22 | 229.0000 |
| Random Forest + SMOTE | smote | 0.8409 | 0.7789 | 0.8087 | 0.8203 | 0.9751 | 14 | 21 | 224.0000 |
| Random Forest + class weights | class_weight | 0.8152 | 0.7895 | 0.8021 | 0.8075 | 0.9599 | 17 | 20 | 217.0000 |
| Neural Network (MLP) + SMOTE | smote | 0.7732 | 0.7895 | 0.7812 | 0.8006 | 0.9459 | 22 | 20 | 222.0000 |
| Random Forest + undersampling | undersample | 0.8519 | 0.7263 | 0.7841 | 0.7443 | 0.9609 | 12 | 26 | 272.0000 |
| Logistic Regression (baseline) | none | 0.7075 | 0.7895 | 0.7463 | 0.6974 | 0.9575 | 31 | 20 | 231.0000 |
| Logistic Regression + SMOTE | smote | 0.8043 | 0.7789 | 0.7914 | 0.6941 | 0.9626 | 18 | 21 | 228.0000 |
| Logistic Regression + class weights | class_weight | 0.6048 | 0.7895 | 0.6849 | 0.6887 | 0.9695 | 49 | 20 | 249.0000 |
| Logistic Regression + undersampling | undersample | 0.3214 | 0.7579 | 0.4514 | 0.4150 | 0.9658 | 152 | 23 | 382.0000 |

Selection used validation PR-AUC (then F1 and cost) **before** the test set was
touched, so these test numbers are an unbiased final estimate.

## 5. Stratified 5-fold cross-validation (training set)

| model | average_precision_mean | average_precision_std | f1_mean | f1_std | recall_mean | recall_std |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost + class weights | 0.8459 | 0.0713 | 0.8499 | 0.0433 | 0.8165 | 0.0634 |
| LightGBM + class weights | 0.8434 | 0.0705 | 0.8547 | 0.0452 | 0.8165 | 0.0614 |
| Random Forest + SMOTE | 0.8351 | 0.0634 | 0.8101 | 0.0478 | 0.8376 | 0.0641 |
| Random Forest + class weights | 0.8231 | 0.0661 | 0.8178 | 0.0449 | 0.7813 | 0.0646 |
| Neural Network (MLP) + SMOTE | 0.8032 | 0.0534 | 0.7384 | 0.0404 | 0.7955 | 0.0442 |
| Random Forest + undersampling | 0.7471 | 0.0779 | 0.3838 | 0.0480 | 0.8657 | 0.0769 |
| Logistic Regression (baseline) | 0.7427 | 0.0572 | 0.6906 | 0.0302 | 0.5737 | 0.0530 |
| Logistic Regression + class weights | 0.7392 | 0.0549 | 0.1034 | 0.0052 | 0.9185 | 0.0738 |
| Logistic Regression + SMOTE | 0.7377 | 0.0611 | 0.3219 | 0.0252 | 0.8692 | 0.0708 |
| Logistic Regression + undersampling | 0.6461 | 0.1120 | 0.2367 | 0.0436 | 0.8868 | 0.0706 |

Full per-fold results are in `cross_validation_results.csv` and
`strategy_paired_tests.csv`.

## 6. Cost-based threshold selection

Validation-optimal threshold: **0.20** for
FN:FP = 10:1. Cost scenario sensitivity (test set):

| cost_FN | cost_FP | validation_optimal_threshold | test_precision | test_recall | test_f1 | test_FP | test_FN | test_total_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5.0000 | 1.0000 | 0.2000 | 0.8523 | 0.7895 | 0.8197 | 13.0000 | 20.0000 | 113.0000 |
| 10.0000 | 1.0000 | 0.2000 | 0.8523 | 0.7895 | 0.8197 | 13.0000 | 20.0000 | 213.0000 |
| 20.0000 | 1.0000 | 0.2000 | 0.8523 | 0.7895 | 0.8197 | 13.0000 | 20.0000 | 413.0000 |
| 50.0000 | 1.0000 | 0.2000 | 0.8523 | 0.7895 | 0.8197 | 13.0000 | 20.0000 | 1013.0000 |
| 1.0000 | 1.0000 | 0.9900 | 0.9855 | 0.7158 | 0.8293 | 1.0000 | 27.0000 | 28.0000 |
| 1.0000 | 5.0000 | 0.9900 | 0.9855 | 0.7158 | 0.8293 | 1.0000 | 27.0000 | 32.0000 |
| 1.0000 | 10.0000 | 0.9900 | 0.9855 | 0.7158 | 0.8293 | 1.0000 | 27.0000 | 37.0000 |
| 1.0000 | 20.0000 | 0.9900 | 0.9855 | 0.7158 | 0.8293 | 1.0000 | 27.0000 | 47.0000 |

## 7. Time-based generalisation

| split | threshold | precision | recall | f1 | pr_auc | roc_auc | FP | FN | total_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random stratified | 0.2000 | 0.8427 | 0.7895 | 0.8152 | 0.8264 | 0.9694 | 14 | 20 | 214.0000 |
| time-based (future test) | 0.7600 | 0.9577 | 0.7312 | 0.8293 | 0.8079 | 0.9732 | 3 | 25 | 253.0000 |

## 7b. Data-leakage demonstration (SMOTE before split)

| approach | test_fraud_rate_% | accuracy | precision | recall | f1 | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CORRECT (split then SMOTE) | 0.1674 | 0.9994 | 0.8523 | 0.7895 | 0.8197 | 0.8206 | 0.9771 |
| WRONG (SMOTE before split) | 16.6664 | 0.9996 | 0.9992 | 0.9984 | 0.9988 | 0.9999 | 1.0000 |

The wrong pipeline applies SMOTE to the full dataset before splitting, so
synthetic copies of fraud appear in both train and test and the test set becomes
~20% fraud instead of ~0.17%. Its metrics look excellent but are meaningless.
The correct pipeline resamples only training folds.

## 8. Error analysis (deployed model, test set)

- False negatives (missed fraud): **20**
- False positives (false alarms): **13**
- Missed fraud amount: **3,788.80**
- Average missed-fraud amount: **189.44**
- Average caught-fraud amount: **146.37**
- False-alarm amount: **26,951.56**

Per-row errors are in `test_predictions_with_errors.csv`.

## 9. Explainability

- Permutation importance model: XGBoost + class weights
- Feature-importance model: XGBoost + class weights
- SHAP model: XGBoost + class weights
- SHAP available: True

Figures: `18_feature_importance.png`, `19_shap_summary.png`,
`20_shap_bar.png`, `21_shap_waterfall_*.png`, `17_permutation_importance.png`.

V1-V28 are anonymised PCA components; no commercial interpretation is implied.

## 10. Reproducibility

- Seed: 42
- Split: stratified, test=20%, validation=20%
- Scaling: StandardScaler on Time/Amount fitted inside each training fold only
- Resampling: sampler inside the imbalanced-learn pipeline (training folds only)
- Hyper-parameter search: RandomizedSearchCV, scoring=PR-AUC,
  3-fold stratified CV
- Library versions: `{'python': '3.12.2', 'numpy': '2.5.5', 'pandas': '3.1.2', 'scikit-learn': '1.9.1', 'imblearn': '0.14.2', 'xgboost': '3.4.1', 'lightgbm': '4.7.0', 'shap': '0.54.1', 'streamlit': '1.68.0', 'joblib': '1.6.0'}`

## 11. Limitations

- Only two days of 2013 European cardholder transactions; fraud patterns drift.
- Only 492 frauds in the original data; test estimates have wide uncertainty.
- V1-V28 are anonymised, so explanations describe model behaviour, not business causes.
- Cost values (10:1) are an explicit assumption, not a bank's true ledger.
- Demonstrator only; production use requires monitoring, drift detection and
  regulatory controls.

## 12. Commands

```bash
source .venv/bin/activate
python run_pipeline.py          # retrain and regenerate every artifact
streamlit run app.py            # launch the interactive demo
pytest -q                       # run automated tests
```
