# -*- coding: utf-8 -*-
"""Class-imbalance strategies applied **inside** the training pipeline.

Every sampler is placed between the preprocessor and the classifier in an
``imblearn`` pipeline.  During cross-validation it therefore only ever sees the
training folds, and the validation/test distributions stay untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


@dataclass(frozen=True)
class ImbalanceStrategy:
    """Description of one imbalance-handling approach."""

    key: str
    label: str
    description: str
    sampler_factory: Optional[Callable[[int], object]] = None
    uses_class_weight: bool = False


STRATEGIES = {
    "none": ImbalanceStrategy(
        key="none",
        label="No handling",
        description="Plain training on the imbalanced data (reference baseline).",
    ),
    "class_weight": ImbalanceStrategy(
        key="class_weight",
        label="Class weights",
        description="Cost-sensitive learning: fraud samples receive a higher weight.",
        uses_class_weight=True,
    ),
    "undersample": ImbalanceStrategy(
        key="undersample",
        label="Random undersampling",
        description="Keep 5 legitimate transactions per fraud in the training folds.",
        sampler_factory=lambda seed: RandomUnderSampler(
            sampling_strategy=0.2, random_state=seed
        ),
    ),
    "smote": ImbalanceStrategy(
        key="smote",
        label="SMOTE",
        description="Synthetic minority over-sampling (minority -> 20% of training).",
        sampler_factory=lambda seed: SMOTE(
            sampling_strategy=0.2, k_neighbors=5, random_state=seed
        ),
    ),
}


def get_strategy(key: str) -> ImbalanceStrategy:
    if key not in STRATEGIES:
        raise KeyError(f"Unknown imbalance strategy {key!r}. Choose from {list(STRATEGIES)}")
    return STRATEGIES[key]
