"""Validated preprocessing configuration loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class PreprocessingConfig(BaseModel):
    """Configuration for CSI signal preprocessing, normalisation, and windowing."""

    # Invalid & missing sample handling
    drop_non_finite: bool = True
    drop_negative_amplitudes: bool = True
    drop_first_word_invalid: bool = False
    short_gap_max_ms: float = Field(default=50.0, ge=0.0)
    interpolation_method: Literal["linear", "nearest", "none"] = "linear"

    # Uniform time alignment
    resample_enabled: bool = True
    target_rate_hz: float = Field(default=100.0, gt=1.0, le=2000.0)

    # Optional subcarrier selection
    subcarrier_selection_enabled: bool = False
    drop_subcarrier_indices: list[int] = Field(default_factory=list)
    keep_subcarrier_range: Optional[tuple[int, int]] = None

    # Outlier removal
    outlier_method: Literal["hampel", "none"] = "hampel"
    hampel_window_size: int = Field(default=7, ge=3)
    hampel_n_sigmas: float = Field(default=3.0, gt=0.0)

    # Noise filtering
    filter_method: Literal["butterworth_lowpass", "moving_median", "none"] = (
        "butterworth_lowpass"
    )
    lowpass_cutoff_hz: float = Field(default=18.0, gt=0.0)
    lowpass_order: int = Field(default=2, ge=1, le=6)
    median_kernel_size: int = Field(default=3, ge=3)

    # Normalisation
    normalization_mode: Literal["session_baseline", "train_fit", "none"] = (
        "session_baseline"
    )
    baseline_seconds: float = Field(default=1.0, gt=0.0)
    epsilon: float = Field(default=1e-6, gt=0.0)

    # Phase sanitisation (remains disabled and PENDING until real hardware phase is verified)
    phase_sanitization_enabled: bool = False
    phase_sanitization_status: str = "PENDING"

    # Sliding window segmentation & quality scoring
    window_seconds: float = Field(default=2.0, gt=0.1)
    stride_seconds: float = Field(default=0.5, gt=0.05)
    min_valid_sample_ratio: float = Field(default=0.80, ge=0.0, le=1.0)
    max_outlier_fraction: float = Field(default=0.20, ge=0.0, le=1.0)
    max_gap_fraction: float = Field(default=0.15, ge=0.0, le=1.0)
    min_quality_score: float = Field(default=0.60, ge=0.0, le=1.0)

    # Movement preservation thresholds
    movement_preservation_min_energy_ratio: float = Field(default=0.50, gt=0.0, le=2.0)
    movement_preservation_min_variance_ratio: float = Field(default=0.35, gt=0.0, le=2.0)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "PreprocessingConfig":
        if self.hampel_window_size % 2 == 0:
            raise ValueError("hampel_window_size must be an odd integer >= 3.")
        if self.median_kernel_size % 2 == 0:
            raise ValueError("median_kernel_size must be an odd integer >= 3.")
        if self.stride_seconds > self.window_seconds:
            raise ValueError("stride_seconds must be <= window_seconds.")
        if self.filter_method == "butterworth_lowpass":
            nyquist = 0.5 * self.target_rate_hz
            if self.lowpass_cutoff_hz >= nyquist:
                raise ValueError(
                    f"lowpass_cutoff_hz ({self.lowpass_cutoff_hz}) must be < Nyquist ({nyquist})."
                )
        if self.keep_subcarrier_range is not None:
            start, end = self.keep_subcarrier_range
            if start < 0 or end <= start:
                raise ValueError(
                    f"keep_subcarrier_range must satisfy 0 <= start < end, got {self.keep_subcarrier_range}."
                )
        if self.phase_sanitization_enabled:
            raise ValueError(
                "phase_sanitization_enabled cannot be enabled until real hardware phase is verified (status: PENDING)."
            )
        return self

    @classmethod
    def from_yaml(cls, config_path: str | Path = "config/default_config.yaml") -> "PreprocessingConfig":
        """Load preprocessing section from a YAML config file."""
        path = Path(config_path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "preprocessing" not in raw or not isinstance(raw["preprocessing"], dict):
            raise ValueError(f"Missing 'preprocessing' section in {path}.")
        return cls.model_validate(raw["preprocessing"])
