"""Validated configuration models for Phase 5 verification, decisions, and alerts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

REQUIRED_ALERT_TEXT = "Suspected fall: human check required"


class Stage1Config(BaseModel):
    """Configurable thresholds for Stage 1 single-window candidate detection."""

    rule_mode: Literal["auto", "classifier_assisted", "signal_only"] = "auto"
    min_fall_like_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    min_signal_quality: float = Field(default=0.60, ge=0.0, le=1.0)
    min_peak_change_rate: float = Field(default=55.0, gt=0.0)
    max_post_to_pre_ratio: float = Field(default=0.75, gt=0.0)
    min_peak_to_post_energy_ratio: float = Field(default=6.0, gt=0.0)


class Stage2Config(BaseModel):
    """Configurable thresholds for Stage 2 multi-window consistency verification."""

    follow_window_count: int = Field(default=5, ge=1, le=20)
    min_consistent_windows: int = Field(default=2, ge=1, le=20)
    max_post_event_activity: float = Field(default=0.25, gt=0.0)
    min_post_reduction_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    max_poor_quality_fraction_during_event: float = Field(default=0.34, ge=0.0, le=1.0)
    cooldown_seconds: float = Field(default=15.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_counts(self) -> "Stage2Config":
        if self.min_consistent_windows > self.follow_window_count:
            raise ValueError(
                "min_consistent_windows must be <= follow_window_count."
            )
        return self


class DecisionConfig(BaseModel):
    """Confidence category boundaries and signal-quality gate."""

    low_max: float = Field(default=0.55, gt=0.0, lt=1.0)
    moderate_max: float = Field(default=0.80, gt=0.0, lt=1.0)
    min_signal_quality: float = Field(default=0.60, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "DecisionConfig":
        if self.low_max >= self.moderate_max:
            raise ValueError("low_max must be strictly < moderate_max.")
        return self


class VerificationConfig(BaseModel):
    """Combined Stage 1, Stage 2, and Decision configuration."""

    stage1: Stage1Config = Field(default_factory=Stage1Config)
    stage2: Stage2Config = Field(default_factory=Stage2Config)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)

    @classmethod
    def from_yaml(
        cls, path: str | Path = "config/default_config.yaml"
    ) -> "VerificationConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "verification" not in raw:
            raise ValueError(f"Missing 'verification' section in {path}.")
        return cls.model_validate(raw["verification"])


class AlertConfig(BaseModel):
    """Alert generation, suppression, and notification configuration."""

    alert_text: str = REQUIRED_ALERT_TEXT
    duplicate_suppression_seconds: float = Field(default=30.0, ge=0.0)
    prolonged_inactivity_seconds: float = Field(default=10.0, gt=0.0)
    min_sustained_movement_windows: int = Field(default=3, ge=1, le=20)
    external_notifications_enabled: bool = False

    @model_validator(mode="after")
    def _enforce_safe_wording(self) -> "AlertConfig":
        if self.alert_text.strip() != REQUIRED_ALERT_TEXT:
            raise ValueError(
                f"alert_text must be strictly '{REQUIRED_ALERT_TEXT}' to prevent medical/injury inference."
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path = "config/default_config.yaml") -> "AlertConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "alerts" not in raw:
            raise ValueError(f"Missing 'alerts' section in {path}.")
        return cls.model_validate(raw["alerts"])
