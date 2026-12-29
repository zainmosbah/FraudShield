# -*- coding: utf-8 -*-
"""Central configuration for the credit-card fraud detection project.

All paths are derived from the project root so the pipeline is reproducible
regardless of the current working directory.  Nothing in this module writes to
the original ``creditcard.csv`` file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Raw transaction columns.  V1..V28 are anonymised PCA components: they must
# never be interpreted with a commercial/business meaning.
V_FEATURES: List[str] = [f"V{i}" for i in range(1, 29)]
FEATURES: List[str] = ["Time", *V_FEATURES, "Amount"]
TARGET = "Class"
EXPECTED_COLUMNS: List[str] = [*FEATURES, TARGET]


@dataclass(frozen=True)
class Config:
    """Project-wide settings.

    Parameters
    ----------
    seed:
        Master random seed used for splitting, models, resampling and CV.
    test_size / val_size:
        Fractions of the *full* cleaned dataset kept for the final hold-out
        test set and for validation (threshold selection / model choice).
        The remaining rows form the training set (~60%).
    cv_folds:
        Number of stratified folds used for the final reported cross-validation.
    search_folds:
        Number of stratified folds used inside hyper-parameter search (3 keeps
        the runtime reasonable on 280k rows; the final CV still uses 5).
    search_iter:
        Number of sampled hyper-parameter combinations per candidate.
    cost_fn / cost_fp:
        Business cost of a missed fraud and of a false alarm.  Chosen so that
        missing a fraud is 10x more expensive than a false alert.
    """

    seed: int = 42
    data_file: Path = PROJECT_ROOT / "creditcard.csv"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    test_size: float = 0.20
    val_size: float = 0.20
    cv_folds: int = 5
    search_folds: int = 3
    search_iter: int = 5
    cost_fn: float = 10.0
    cost_fp: float = 1.0
    threshold_min: float = 0.01
    threshold_max: float = 0.99
    threshold_step: float = 0.01
    n_jobs: int = -1
    # A final model is only retrained on train+validation for deployment when
    # this is True.  Threshold selection stays validation-based, so the test
    # set is never touched during training or model selection.
    retrain_on_train_val: bool = True

    # Derived paths ---------------------------------------------------------
    @property
    def figures_dir(self) -> Path:
        return self.artifacts_dir / "figures"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def logs_dir(self) -> Path:
        return self.artifacts_dir / "logs"

    @property
    def samples_dir(self) -> Path:
        return self.artifacts_dir / "samples"

    @property
    def model_path(self) -> Path:
        return self.models_dir / "fraud_model.joblib"

    def make_dirs(self) -> None:
        """Create every artifact directory (idempotent)."""
        for path in (
            self.artifacts_dir,
            self.figures_dir,
            self.reports_dir,
            self.models_dir,
            self.logs_dir,
            self.samples_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG = Config()
