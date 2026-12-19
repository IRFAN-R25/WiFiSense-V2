"""Validated configuration models for Phase 3 feature extraction, splitting, and selection."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class FeatureConfig(BaseModel):
    """Configuration for deterministic CSI window feature extraction."""

    spectral_bands_hz: list[tuple[float, float]] = Field(
        default_factory=lambda: [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0)]
    )
    movement_activity_threshold_std: float = Field(default=1.5, gt=0.0)
    peak_prominence_sigma: float = Field(default=1.0, gt=0.0)
    pca_n_components: int = Field(default=3, ge=1, le=10)
    phase_features_enabled: bool = False
    phase_features_status: str = "PENDING"
    handle_insufficient_quality: Literal["mark", "skip"] = "mark"
    epsilon: float = Field(default=1e-8, gt=0.0)

    @model_validator(mode="after")
    def _validate_features(self) -> "FeatureConfig":
        if self.phase_features_enabled:
            raise ValueError(
                "phase_features_enabled cannot be True until ESP32-S3 phase is verified (status: PENDING)."
            )
        if not self.spectral_bands_hz:
            raise ValueError("spectral_bands_hz must contain at least one [low, high] band.")
        for lo, hi in self.spectral_bands_hz:
            if lo < 0.0 or hi <= lo:
                raise ValueError(f"Invalid spectral band [{lo}, {hi}]: must satisfy 0 <= lo < hi.")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path = "config/default_config.yaml") -> "FeatureConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "features" not in raw:
            raise ValueError(f"Missing 'features' section in {path}.")
        return cls.model_validate(raw["features"])


class SplittingConfig(BaseModel):
    """Configuration for leakage-free dataset splitting before windowing."""

    mode: Literal[
        "session",
        "leave_one_participant_out",
        "leave_one_environment_out",
        "participant_grouped",
        "environment_grouped",
    ] = "session"
    train_ratio: float = Field(default=0.60, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.20, ge=0.0, lt=1.0)
    test_ratio: float = Field(default=0.20, gt=0.0, lt=1.0)
    seed: int = 42
    warn_on_missing_group_id: bool = True
    allow_mixed_hardware: bool = False

    @model_validator(mode="after")
    def _validate_ratios(self) -> "SplittingConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}.")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path = "config/default_config.yaml") -> "SplittingConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "splitting" not in raw:
            raise ValueError(f"Missing 'splitting' section in {path}.")
        return cls.model_validate(raw["splitting"])


class FeatureSelectionConfig(BaseModel):
    """Configuration for train-only feature scaling and selection."""

    variance_threshold: float = Field(default=1e-4, ge=0.0)
    correlation_threshold: float = Field(default=0.95, gt=0.0, le=1.0)
    importance_method: Literal["random_forest", "mutual_info", "none"] = "random_forest"
    top_k_features: Optional[int] = Field(default=None, ge=1)
    min_importance: float = Field(default=0.0, ge=0.0)
    seed: int = 42

    @classmethod
    def from_yaml(
        cls, path: str | Path = "config/default_config.yaml"
    ) -> "FeatureSelectionConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "feature_selection" not in raw:
            raise ValueError(f"Missing 'feature_selection' section in {path}.")
        return cls.model_validate(raw["feature_selection"])
