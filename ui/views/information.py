"""Model information, methodology and limitations page."""
from __future__ import annotations

from typing import Any

import streamlit as st

from ui import charts, components as c, data


def _figure_label(name: str) -> str:
    stem = name.removesuffix(".png").replace("_", " ")
    return stem[:1].upper() + stem[1:]


def _pipeline_section() -> None:
    c.render(
        c.section_head(
            "Methodology",
            "How a raw Kaggle dataset becomes a cost-aware fraud decision — end to end, with no test-set leakage.",
            "schema",
        )
    )
    c.render(
        c.pipeline_steps(
            [
                (
                    "Clean & split",
                    "Keep <b>creditcard.csv</b> untouched. Remove exact duplicates, then make a stratified "
                    "60 / 20 / 20 train / validation / test split with seed 42.",
                ),
                (
                    "Preprocess",
                    "Fit a StandardScaler for Time and Amount <b>inside each training fold only</b>. "
                    "V1–V28 are already PCA components and need no scaling.",
                ),
                (
                    "Handle imbalance",
                    "Compare four strategies — none, class weights, random undersampling and SMOTE — "
                    "always fitted on training data only, never before splitting.",
                ),
                (
                    "Train & tune",
                    "Tune Logistic Regression, Random Forest, XGBoost, LightGBM and an MLP with "
                    "RandomizedSearchCV (3-fold, PR-AUC), then score with 5-fold stratified CV.",
                ),
                (
                    "Select & threshold",
                    "Pick the best candidate by validation PR-AUC. Choose the decision threshold that "
                    "minimises 10 × false negatives + 1 × false positive on validation.",
                ),
                (
                    "Refit & evaluate",
                    "Refit the winner on train + validation, touch the test set once, then stress-test "
                    "with a future window, error analysis and SHAP explanations.",
                ),
            ]
        )
    )


def _dataset_section(payload: dict[str, Any]) -> None:
    best = payload.get("best_model", {})
    raw = payload.get("dataset", {}).get("overview_raw", {})
    config = payload.get("config", {})
    clean_rows = int(best.get("dataset_rows_clean", 283_726))
    fraud_rows = int(best.get("train_fraud_rows", 0) + best.get("validation_fraud_rows", 0) + best.get("test_fraud_rows", 0))
    c.render(
        c.kv_grid(
            [
                ("Source", "Kaggle · mlg-ulb/creditcardfraud"),
                ("Raw transactions", f"{int(best.get('dataset_rows_raw', raw.get('rows', 0))):,}"),
                ("Clean transactions", f"{clean_rows:,}"),
                ("Duplicates removed", f"{int(best.get('removed_duplicates', 0)):,}"),
                ("Fraud rows (clean)", f"{fraud_rows:,} · {fraud_rows / clean_rows * 100:.3f}%"),
                ("Missing values", f"{int(raw.get('missing_values', 0)):,}"),
                (
                    "Train / validation / test",
                    f"{int(best.get('train_rows', 0)):,} / {int(best.get('validation_rows', 0)):,} / {int(best.get('test_rows', 0)):,}",
                ),
                ("Features", "30 · Time, V1–V28 (PCA), Amount"),
                ("Observation window", f"{raw.get('time_span_days', 2)} days · September 2013"),
                ("Random seed", str(config.get("seed", best.get("seed", 42)))),
            ]
        )
    )
    c.render(
        c.callout(
            "The dataset contains European cardholder transactions from two days in September 2013. "
            "It is a public benchmark, not a live bank feed — see the limitations section before drawing "
            "production conclusions.",
            "database",
        )
    )


def _algorithms_section() -> None:
    c.render(
        c.section_head(
            "Model zoo",
            "Five algorithm families and four imbalance strategies were tuned and compared under identical leakage-free conditions.",
            "hub",
        )
    )
    c.render(
        c.card_grid(
            [
                {
                    "kicker": "Baseline · linear",
                    "icon": "show_chart",
                    "tone_name": "slate",
                    "title": "Logistic Regression",
                    "body": (
                        "Fast, interpretable linear baseline. Trained with no handling, class weights, "
                        "random undersampling and SMOTE to isolate the effect of imbalance treatment."
                    ),
                },
                {
                    "kicker": "Bagged trees",
                    "icon": "park",
                    "tone_name": "green",
                    "title": "Random Forest",
                    "body": (
                        "Non-linear ensemble of decision trees. Strong PR-AUC with class weights (0.864) "
                        "and SMOTE (0.874) on validation, but costs more to train and explain."
                    ),
                },
                {
                    "kicker": "Selected model",
                    "icon": "workspace_premium",
                    "tone_name": "cyan",
                    "title": "XGBoost + class weights",
                    "body": (
                        "Gradient-boosted trees with scale_pos_weight. Best validation PR-AUC "
                        "(0.8796) with strong recall and manageable cost — deployed for scoring and SHAP."
                    ),
                },
                {
                    "kicker": "Boosting",
                    "icon": "bolt",
                    "tone_name": "violet",
                    "title": "LightGBM",
                    "body": (
                        "Leaf-wise gradient boosting. A close runner-up (validation PR-AUC 0.8774) and the "
                        "lowest validation cost (125), but did not win on the primary PR-AUC criterion."
                    ),
                },
                {
                    "kicker": "Neural network",
                    "icon": "psychology",
                    "tone_name": "amber",
                    "title": "MLP + SMOTE",
                    "body": (
                        "A compact multi-layer perceptron trained on SMOTE-balanced batches. Competitive "
                        "test PR-AUC (0.801) but less interpretable for per-transaction explanations."
                    ),
                },
            ]
        )
    )
    c.render(
        c.card_grid(
            [
                {
                    "kicker": "Strategy 1",
                    "icon": "block",
                    "tone_name": "slate",
                    "title": "No imbalance handling",
                    "body": (
                        "Train on the natural 0.17% fraud prevalence. Works as a baseline but models tend to "
                        "favour the majority class unless the threshold is tuned aggressively."
                    ),
                },
                {
                    "kicker": "Strategy 2 · selected",
                    "icon": "balance",
                    "tone_name": "cyan",
                    "title": "Class weights",
                    "body": (
                        "Weight fraud errors more heavily during training (scale_pos_weight). No synthetic rows are "
                        "created, so probability calibration and validation remain straightforward."
                    ),
                },
                {
                    "kicker": "Strategy 3",
                    "icon": "content_cut",
                    "tone_name": "amber",
                    "title": "Random undersampling",
                    "body": (
                        "Downsample the legitimate majority inside each training fold. Balances classes but "
                        "discards information — the weakest strategy on PR-AUC in these experiments."
                    ),
                },
                {
                    "kicker": "Strategy 4",
                    "icon": "science",
                    "tone_name": "violet",
                    "title": "SMOTE",
                    "body": (
                        "Interpolates synthetic fraud examples between nearest fraud neighbours, inside training "
                        "folds only. Powerful with Random Forest and MLP, but a leakage trap if applied before splitting."
                    ),
                },
            ]
        )
    )


def _leakage_section(payload: dict[str, Any]) -> None:
    leak = payload.get("leakage_demo", {})
    wrong = leak.get("wrong_smote_before_split", {})
    correct = leak.get("correct_pipeline", {})
    c.render(
        c.section_head(
            "Leakage prevention",
            "Why preprocessing, resampling and threshold tuning must happen inside the correct data partition.",
            "lock",
        )
    )
    left, right = st.columns([1, 1.2], gap="small")
    with left:
        with st.container(key="panel_info_preprocessing"):
            c.render(
                c.panel_head(
                    "Leakage-free preprocessing",
                    "Guardrails used at every stage of the pipeline",
                    "verified_user",
                )
            )
            c.render(
                c.card_grid(
                    [
                        {
                            "icon": "content_copy",
                            "tone_name": "blue",
                            "title": "Duplicates first",
                            "body": "1,081 exact duplicate rows are removed before any split so the same transaction cannot appear in train and test.",
                        },
                        {
                            "icon": "call_split",
                            "tone_name": "cyan",
                            "title": "Split before fit",
                            "body": "Stratified 60/20/20 split happens before scaling, resampling or tuning. Every later step sees only its own partition.",
                        },
                        {
                            "icon": "tune",
                            "tone_name": "violet",
                            "title": "Pipelines everywhere",
                            "body": "Scaler, sampler and classifier live in one imblearn pipeline fitted inside each training fold — never on validation or test.",
                        },
                        {
                            "icon": "lock",
                            "tone_name": "green",
                            "title": "Test set touched once",
                            "body": "Model selection and threshold choice use validation data only. The held-out test set is opened once at the end.",
                        },
                    ]
                )
            )
    with right:
        with st.container(key="panel_info_leakage"):
            c.render(
                c.panel_head(
                    "Leakage demonstration",
                    "Same SMOTE pipeline, two data-splitting orders — the wrong one looks almost perfect.",
                    "warning",
                    c.badge("SMOTE before split = leakage", "rose"),
                )
            )
            wrong_rate = float(wrong.get("test_fraud_rate_%", 16.67))
            correct_rate = float(correct.get("test_fraud_rate_%", 0.167))
            c.render(
                c.compare_cards(
                    [
                        {
                            "tone": "bad",
                            "icon": "error",
                            "kicker": "Wrong · SMOTE before split",
                            "title": "Synthetic fraud leaks into the test set",
                            "big": f"{wrong_rate:.2f}%",
                            "unit": "test fraud rate",
                            "bullets": [
                                f"PR-AUC <b>{float(wrong.get('pr_auc', 0.9999)):.4f}</b> — too good to be true",
                                f"Recall <b>{float(wrong.get('recall', 0.9984)):.4f}</b> on a polluted test set",
                                f"Test fraud rate inflated ~<b>{wrong_rate / max(correct_rate, 0.001):.0f}×</b>",
                            ],
                        },
                        {
                            "tone": "good",
                            "icon": "verified_user",
                            "kicker": "Correct · split first",
                            "title": "Honest estimate on untouched fraud",
                            "big": f"{correct_rate:.3f}%",
                            "unit": "test fraud rate",
                            "bullets": [
                                f"PR-AUC <b>{float(correct.get('pr_auc', 0.8206)):.4f}</b> on real test fraud",
                                f"Recall <b>{float(correct.get('recall', 0.7895)):.4f}</b> at the cost-aware threshold",
                                "Validation and test rows are never resampled or seen during training",
                            ],
                        },
                    ]
                )
            )
            st.caption(
                "Applying SMOTE before splitting creates synthetic fraud rows that are near-copies of test fraud. "
                "The model then appears to detect fraud almost perfectly while failing on genuinely unseen cases."
            )


def _tuning_section(payload: dict[str, Any]) -> None:
    best = payload.get("best_model", {})
    params = best.get("best_params", {}) or {}
    config = payload.get("config", {})
    c.render(
        c.section_head(
            "Training strategy",
            "How the selected model's hyperparameters and decision threshold were chosen without touching the test set.",
            "tune",
        )
    )
    left, right = st.columns([1.05, 1], gap="small")
    with left:
        with st.container(key="panel_info_hyperparams"):
            c.render(
                c.panel_head(
                    "Hyperparameter optimization",
                    "RandomizedSearchCV on the training split only",
                    "model_training",
                    c.badge("XGBoost + class weights", "cyan"),
                )
            )
            c.render(
                c.callout(
                    f"<b>{int(config.get('search_folds', 3))}-fold stratified search</b> scored PR-AUC, recall and F1 "
                    f"over seeded random configurations (up to <b>{int(config.get('search_iter', 5))}</b> per candidate). "
                    f"The selected configuration was then re-scored with <b>{int(config.get('cv_folds', 5))}-fold "
                    "stratified cross-validation</b> before fitting on the full training split. Search and CV both "
                    "use training data only.",
                    "model_training",
                )
            )
            clean_params = []
            display_names = {
                "learning_rate": "Learning rate",
                "max_depth": "Max depth",
                "n_estimators": "Trees",
                "subsample": "Row subsample",
                "colsample_bytree": "Column subsample",
                "min_child_weight": "Min child weight",
                "reg_lambda": "L2 regularisation",
            }
            for key, value in params.items():
                name = key.replace("classifier__", "")
                clean_params.append((display_names.get(name, name.replace("_", " ").title()), str(value)))
            if clean_params:
                c.render(c.kv_grid(clean_params, columns=4))
            st.caption(
                "A larger search budget would explore more configurations; the cap keeps the whole demo reproducible "
                "on CPU while still comparing every algorithm under the same protocol."
            )
    with right:
        with st.container(key="panel_info_threshold"):
            c.render(
                c.panel_head(
                    "Threshold selection · 10:1 cost",
                    "The decision cut-off is a business choice, not a default 0.50",
                    "balance",
                    c.badge("10 × FN + 1 × FP", "amber"),
                )
            )
            threshold_df = data.read_artifact("threshold_analysis.csv")
            if threshold_df is not None and not threshold_df.empty:
                st.echarts_chart(
                    charts.threshold_cost_chart(threshold_df, float(best.get("threshold", 0.20))),
                    height=250,
                    alt=(
                        "Validation cost curve for the 10:1 cost assumption across thresholds 0.01 to 0.99, "
                        "with the selected 0.20 threshold marked at the minimum."
                    ),
                )
            metrics = payload.get("final_test_metrics", {})
            c.render(
                c.kv_grid(
                    [
                        ("Missed fraud (FN)", "10 cost units"),
                        ("False alarm (FP)", "1 cost unit"),
                        ("Selected threshold", f"{float(best.get('threshold', 0.20)):.2f} · on validation"),
                        ("Validation cost @ 0.20", "130 units · minimum"),
                        (
                            "Test cost @ 0.20",
                            f"{float(metrics.get('total_cost', 213)):.0f} units · "
                            f"10×{int(metrics.get('FN', 20))} + 1×{int(metrics.get('FP', 13))}",
                        ),
                    ],
                    columns=3,
                )
            )
            st.caption(
                "Total cost = 10 × missed fraud + 1 × false alarm. The validation curve bottoms out at 0.18–0.20, "
                "so 0.20 is deployed. On the test set a 0.50 cut-off happens to cost 208 vs 213 — small-sample "
                "selection noise on 95 fraud cases, not a signal to re-tune on test data."
            )


def _limitations_section() -> None:
    c.render(
        c.section_head(
            "Responsible use",
            "Known limits of the model and dataset. These are part of the product, not fine print.",
            "warning",
        )
    )
    c.render(
        c.card_grid(
            [
                {
                    "icon": "calendar_month",
                    "tone_name": "amber",
                    "title": "Two days in 2013",
                    "body": "The dataset covers two days of European cardholder activity from September 2013. Fraud tactics, spending behaviour and customer demographics have drifted since.",
                },
                {
                    "icon": "group",
                    "tone_name": "rose",
                    "title": "Small fraud sample",
                    "body": "Only 473 fraud rows survive duplicate removal and just 95 sit in the test set. One fraud case moves recall by about 1.05 percentage points, so estimates carry wide uncertainty.",
                },
                {
                    "icon": "visibility_off",
                    "tone_name": "violet",
                    "title": "Anonymised features",
                    "body": "V1–V28 are PCA components with no commercial meaning. SHAP explanations describe model behaviour, not real customer attributes, and cannot be turned directly into business rules.",
                },
                {
                    "icon": "balance",
                    "tone_name": "blue",
                    "title": "10:1 cost is an assumption",
                    "body": "Cost is 10 × FN + 1 × FP by design. At a 1:1 ratio the optimal threshold jumps to 0.99 and recall drops to about 0.72. Real cost ratios differ by bank and product.",
                },
                {
                    "icon": "ssid_chart",
                    "tone_name": "amber",
                    "title": "Threshold selection noise",
                    "body": "The 0.20 threshold minimises validation cost, yet test cost at 0.50 is 208 vs 213. That gap is within small-sample noise and illustrates why test data must not drive tuning.",
                },
                {
                    "icon": "rocket_launch",
                    "tone_name": "rose",
                    "title": "Demonstrator, not production",
                    "body": "There is no streaming integration, drift monitor, alerting pipeline, case-management workflow or governance process. A real deployment needs human review, monitoring and periodic revalidation.",
                },
            ],
            "fs-card-grid--three",
        )
    )


def _documentation_section(payload: dict[str, Any], meta: dict[str, Any]) -> None:
    c.render(
        c.section_head(
            "Governance & documentation",
            "Model card metadata, library versions, deliverables and the original report figures.",
            "description",
        )
    )
    with st.expander("Model card / metadata JSON"):
        st.json(meta)
    with st.expander("Library versions"):
        st.json(meta.get("library_versions", {}))
    with st.expander("Project deliverables"):
        st.markdown(
            """
- `src/` — modular pipeline code (data, preprocessing, imbalance, models, evaluation, explainability)
- `run_pipeline.py` — one-command training, tuning, evaluation and artifact generation
- `app.py` + `ui/` — this interactive FraudShield dashboard
- `tests/` — automated tests for data, preprocessing, models, evaluation, consistency and the app
- `artifacts/reports/` — metrics, predictions, JSON reports and model metadata
- `artifacts/figures/` — original Matplotlib figures from the offline pipeline
- `artifacts/models/fraud_model.joblib` — deployment bundle (pipeline + cost-aware threshold)
- `artifacts/samples/` — sample transactions used by the single and batch demos
- `README.md` and `FINAL_REPORT.md` — full project documentation
            """
        )

    figures = data.list_figures()
    if figures:
        with st.expander("EDA & methodology figures (original reports)"):
            names = [path.name for path in figures]
            default_index = names.index("01_class_distribution.png") if "01_class_distribution.png" in names else 0
            choice = st.selectbox(
                "Choose a report figure",
                names,
                index=default_index,
                format_func=_figure_label,
                key="info_figure_select",
                help="Original Matplotlib figures generated by the offline pipeline.",
            )
            caption = data.figure_caption(choice)
            st.image(str(data.figures_dir() / choice), caption=caption, width="stretch", alt=caption)

    st.caption(
        f"Model metadata: {meta.get('model_label', 'n/a')} · seed {meta.get('seed', 'n/a')} · "
        f"trained at {meta.get('trained_at_utc', 'n/a')} · {meta.get('notes', 'Demonstration only.')}"
    )


def render(predictor, threshold: float, meta: dict[str, Any], metrics: dict[str, Any]) -> None:
    payload = data.results()
    c.render(
        c.page_head(
            "Methodology & governance",
            "Model information",
            "A transparent walkthrough of the fraud detection engine: algorithms compared, imbalance strategies, "
            "leakage prevention, hyperparameter tuning, the 10:1 cost-aware threshold and honest limitations.",
            "schema",
        )
    )
    _pipeline_section()
    _dataset_section(payload)
    _algorithms_section()
    _leakage_section(payload)
    _tuning_section(payload)
    _limitations_section()
    _documentation_section(payload, meta)
