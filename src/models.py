# -*- coding: utf-8 -*-
"""Model zoo, pipeline construction and hyper-parameter search.

Candidate models combine an algorithm with an imbalance strategy.  The
imbalance sampler (when used) is part of the pipeline, so cross-validation
re-fits it on each training fold only.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier

from .config import Config
from .imbalance import get_strategy
from .preprocessing import build_preprocessor

LOGGER = logging.getLogger(__name__)

try:  # optional but part of the required model set
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover - dependency is in requirements
    XGBClassifier = None  # type: ignore
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover
    LGBMClassifier = None  # type: ignore
    HAS_LIGHTGBM = False


@dataclass(frozen=True)
class ModelCandidate:
    """A model algorithm paired with an imbalance strategy."""

    key: str
    label: str
    algorithm: str
    strategy: str
    param_distributions: Dict[str, List[Any]]
    n_iter: int = 5


# Hyper-parameter search spaces.  Keys are without the ``classifier__`` prefix.
_COMMON_LR = {
    "C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
    "solver": ["lbfgs", "liblinear"],
}
_COMMON_RF = {
    "n_estimators": [200, 300, 500],
    "max_depth": [None, 10, 20, 30],
    "min_samples_leaf": [1, 2, 5, 10],
    "max_features": ["sqrt", "log2", 0.5],
}
_COMMON_XGB = {
    "n_estimators": [200, 350, 500],
    "max_depth": [3, 4, 5, 7],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
    "reg_lambda": [1.0, 5.0],
}
_COMMON_LGB = {
    "n_estimators": [200, 350, 500],
    "num_leaves": [15, 31, 63],
    "max_depth": [-1, 8, 16],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_child_samples": [10, 20, 50],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.7, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0],
}
_COMMON_MLP = {
    "hidden_layer_sizes": [(32,), (64, 32), (128, 64), (64, 64, 32)],
    "alpha": [1e-4, 1e-3, 1e-2],
    "learning_rate_init": [1e-3, 3e-3],
}


CANDIDATES: Dict[str, ModelCandidate] = {
    c.key: c
    for c in [
        ModelCandidate("lr_baseline", "Logistic Regression (baseline)", "logistic", "none",
                       _COMMON_LR, n_iter=6),
        ModelCandidate("lr_class_weight", "Logistic Regression + class weights", "logistic",
                       "class_weight", _COMMON_LR, n_iter=6),
        ModelCandidate("lr_undersample", "Logistic Regression + undersampling", "logistic",
                       "undersample", _COMMON_LR, n_iter=6),
        ModelCandidate("lr_smote", "Logistic Regression + SMOTE", "logistic", "smote",
                       _COMMON_LR, n_iter=6),
        ModelCandidate("rf_class_weight", "Random Forest + class weights", "random_forest",
                       "class_weight", _COMMON_RF, n_iter=5),
        ModelCandidate("rf_undersample", "Random Forest + undersampling", "random_forest",
                       "undersample", _COMMON_RF, n_iter=5),
        ModelCandidate("rf_smote", "Random Forest + SMOTE", "random_forest", "smote",
                       _COMMON_RF, n_iter=5),
        ModelCandidate("xgb_class_weight", "XGBoost + class weights", "xgboost",
                       "class_weight", _COMMON_XGB, n_iter=7),
        ModelCandidate("lgb_class_weight", "LightGBM + class weights", "lightgbm",
                       "class_weight", _COMMON_LGB, n_iter=7),
        ModelCandidate("mlp_smote", "Neural Network (MLP) + SMOTE", "mlp", "smote",
                       _COMMON_MLP, n_iter=5),
    ]
}


def available_candidates() -> Dict[str, ModelCandidate]:
    """Return candidates whose optional dependencies are installed."""
    out = dict(CANDIDATES)
    if not HAS_XGBOOST:
        out.pop("xgb_class_weight", None)
    if not HAS_LIGHTGBM:
        out.pop("lgb_class_weight", None)
    return out


def _positive_weight(y: pd.Series) -> float:
    """Ratio of negative to positive examples (XGBoost class weighting)."""
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return float(neg / max(pos, 1))


def build_estimator(
    candidate: ModelCandidate, seed: int, y_train: Optional[pd.Series] = None
):
    """Create a fresh, unfitted classifier for a candidate."""
    strategy = get_strategy(candidate.strategy)
    balanced = strategy.uses_class_weight and candidate.algorithm in {
        "logistic", "random_forest", "lightgbm"
    }

    if candidate.algorithm == "logistic":
        return LogisticRegression(
            max_iter=2_000,
            class_weight="balanced" if strategy.uses_class_weight else None,
            random_state=seed,
        )
    if candidate.algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample" if strategy.uses_class_weight else None,
            n_jobs=-1,
            random_state=seed,
        )
    if candidate.algorithm == "xgboost":
        spw = 1.0
        if strategy.uses_class_weight and y_train is not None:
            spw = _positive_weight(y_train)
        return XGBClassifier(
            eval_metric="aucpr",
            tree_method="hist",
            scale_pos_weight=spw,
            n_jobs=-1,
            random_state=seed,
            verbosity=0,
        )
    if candidate.algorithm == "lightgbm":
        return LGBMClassifier(
            class_weight="balanced" if balanced else None,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
    if candidate.algorithm == "mlp":
        return MLPClassifier(
            early_stopping=True,
            validation_fraction=0.1,
            max_iter=200,
            random_state=seed,
        )
    raise ValueError(f"Unknown algorithm {candidate.algorithm!r}")


def build_pipeline(
    candidate: ModelCandidate, seed: int, y_train: Optional[pd.Series] = None
) -> ImbPipeline:
    """Build the full preprocessing + sampling + classifier pipeline."""
    strategy = get_strategy(candidate.strategy)
    steps = [("preprocessor", build_preprocessor())]
    if strategy.sampler_factory is not None:
        steps.append(("sampler", strategy.sampler_factory(seed)))
    steps.append(("classifier", build_estimator(candidate, seed, y_train)))
    return ImbPipeline(steps=steps)


def search_hyperparameters(
    candidate: ModelCandidate,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: Config,
) -> tuple[RandomizedSearchCV, Dict[str, Any]]:
    """Run a stratified randomized search on the training data only.

    Returns the search object and the best parameter dictionary.  ``refit`` is
    disabled so the chosen pipeline is fitted exactly once, after the search.
    """
    pipeline = build_pipeline(candidate, config.seed, y_train)
    param_distributions = {
        f"classifier__{key}": values for key, values in candidate.param_distributions.items()
    }
    cv = StratifiedKFold(
        n_splits=config.search_folds, shuffle=True, random_state=config.seed
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=min(candidate.n_iter, config.search_iter),
        scoring={
            "pr_auc": "average_precision",
            "recall": "recall",
            "f1": "f1",
        },
        refit=False,  # the final fit is done once, after CV, in cross_validate_candidate
        cv=cv,
        n_jobs=1,
        random_state=config.seed,
        verbose=0,
        error_score="raise",
    )
    LOGGER.info("Searching %s (%d candidates x %d folds) ...", candidate.label,
                search.n_iter, config.search_folds)
    search.fit(X_train, y_train)
    mean_scores = search.cv_results_["mean_test_pr_auc"]
    best_index = int(np.nanargmax(mean_scores))
    best_params = dict(search.cv_results_["params"][best_index])
    LOGGER.info(
        "%s best CV PR-AUC=%.4f | params=%s",
        candidate.label,
        float(mean_scores[best_index]),
        best_params,
    )
    return search, best_params


def cross_validate_candidate(
    candidate: ModelCandidate,
    params: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: Config,
) -> Dict[str, Any]:
    """Return the tuned pipeline (fit on ``X_train``) and its CV fold scores.

    The returned pipeline is fitted on the full training set with the best
    hyper-parameters.  ``fold_scores`` keeps per-fold metrics for paired
    statistical comparisons between imbalance strategies.
    """
    from sklearn.model_selection import cross_validate

    pipeline = build_pipeline(candidate, config.seed, y_train)
    pipeline.set_params(**params)
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed)
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=["precision", "recall", "f1", "average_precision", "roc_auc"],
        n_jobs=1,
        return_estimator=False,
        error_score="raise",
    )
    pipeline.fit(X_train, y_train)
    return {"pipeline": pipeline, "cv_scores": scores}
