"""Validated configuration and canonical class list for Phase 4 baseline models."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

# Full Core class list required by the Wi-FiSense specification.
ALL_ACTIVITY_CLASSES: tuple[str, ...] = (
    "walking",
    "sitting",
    "standing",
    "lying_down",
    "other_normal",
    "fall_like",
    "unknown",
)

TRAINABLE_ACTIVITY_CLASSES: tuple[str, ...] = tuple(
    c for c in ALL_ACTIVITY_CLASSES if c != "unknown"
)


class ModelTrainingConfig(BaseModel):
    """Configuration for baseline RF & SVM training, calibration, and rejection."""

    random_seed: int = 42
    cv_folds: int = Field(default=3, ge=2, le=10)
    rf_n_estimators: list[int] = Field(default_factory=lambda: [50, 100])
    rf_max_depth: list[Optional[int]] = Field(default_factory=lambda: [None, 8])
    rf_min_samples_leaf: list[int] = Field(default_factory=lambda: [1, 3])
    svm_c_values: list[float] = Field(default_factory=lambda: [0.5, 1.0, 5.0])
    svm_gamma_values: list[str] = Field(default_factory=lambda: ["scale", "auto"])
    rejection_thresholds: list[float] = Field(
        default_factory=lambda: [0.40, 0.50, 0.60, 0.70, 0.80]
    )
    min_accepted_fraction: float = Field(default=0.50, gt=0.0, le=1.0)
    novelty_method: Literal["isolation_forest", "none"] = "isolation_forest"
    novelty_contamination: float = Field(default=0.05, gt=0.0, lt=0.5)
    class_weight: Optional[Literal["balanced"]] = None
    selection_criterion: Literal["macro_f1", "balanced_accuracy", "accuracy"] = "macro_f1"
    artifacts_dir: str = "trained_models"
    evaluation_dir: str = "evaluation/models"

    @classmethod
    def from_yaml(cls, path: str | Path = "config/default_config.yaml") -> "ModelTrainingConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "models" not in raw:
            raise ValueError(f"Missing 'models' section in {path}.")
        return cls.model_validate(raw["models"])
