"""Stage 1 single-window candidate detection for Wi-FiSense."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from backend.verification.config import Stage1Config


class Stage1Input(BaseModel):
    """Inputs supplied to Stage 1 for one sliding window."""

    window_id: str
    timestamp_utc: datetime
    predicted_class: str
    calibrated_confidence: float
    available_classes: list[str] = Field(default_factory=list)
    quality_score: float
    insufficient_quality: bool
    peak_change_rate: float
    post_to_pre_activity_ratio: float
    peak_to_post_energy_ratio: float = 1.0
    mean_abs_diff: float = 0.0


class Stage1Result(BaseModel):
    """Stage 1 per-window candidate outcome with reason code and active rule provenance."""

    window_id: str
    timestamp_utc: datetime
    status: Literal["NONE", "CANDIDATE", "UNCERTAIN"]
    reason_code: str
    signal_status: str
    active_rule: Literal["classifier_assisted", "signal_only"]
    classifier_rule_status: str = "UNTESTED ON REAL FALLS"
    evidence: dict[str, Any] = Field(default_factory=dict)


class Stage1CandidateDetector:
    """Evaluates each window independently to flag a suspected fall candidate or uncertainty."""

    def __init__(self, config: Stage1Config) -> None:
        self.config = config

    def resolve_active_rule(
        self, available_classes: Sequence[str]
    ) -> Literal["classifier_assisted", "signal_only"]:
        """Determine whether classifier-assisted or signal-only candidate logic is active."""
        if self.config.rule_mode == "signal_only":
            return "signal_only"
        has_fall_class = "fall_like" in available_classes
        if self.config.rule_mode == "classifier_assisted":
            if not has_fall_class:
                raise ValueError(
                    "rule_mode='classifier_assisted' requires 'fall_like' in trained classes."
                )
            return "classifier_assisted"
        return "classifier_assisted" if has_fall_class else "signal_only"

    def evaluate(self, item: Stage1Input) -> Stage1Result:
        """Evaluate a single window; poor signal quality never becomes a candidate."""
        active_rule = self.resolve_active_rule(item.available_classes)

        # Gate 1: Poor or incomplete signal NEVER triggers a candidate.
        if item.insufficient_quality or item.quality_score < self.config.min_signal_quality:
            return Stage1Result(
                window_id=item.window_id,
                timestamp_utc=item.timestamp_utc,
                status="UNCERTAIN",
                reason_code="insufficient_signal_quality",
                signal_status="insufficient signal quality",
                active_rule=active_rule,
                evidence={
                    "quality_score": item.quality_score,
                    "min_signal_quality": self.config.min_signal_quality,
                    "insufficient_quality_flag": item.insufficient_quality,
                },
            )

        # Signal-based transient check (shared physical sanity check)
        sharp_peak = item.peak_change_rate >= self.config.min_peak_change_rate
        reduced_post = item.post_to_pre_activity_ratio <= self.config.max_post_to_pre_ratio
        energy_spike = item.peak_to_post_energy_ratio >= self.config.min_peak_to_post_energy_ratio
        signal_candidate = sharp_peak and (reduced_post or energy_spike)

        if active_rule == "classifier_assisted":
            if item.predicted_class == "fall_like":
                if item.calibrated_confidence >= self.config.min_fall_like_confidence:
                    return Stage1Result(
                        window_id=item.window_id,
                        timestamp_utc=item.timestamp_utc,
                        status="CANDIDATE",
                        reason_code="classifier_fall_like_candidate",
                        signal_status="ok",
                        active_rule=active_rule,
                        evidence={
                            "predicted_class": item.predicted_class,
                            "calibrated_confidence": item.calibrated_confidence,
                            "min_fall_like_confidence": self.config.min_fall_like_confidence,
                            "signal_transient_support": signal_candidate,
                        },
                    )
                return Stage1Result(
                    window_id=item.window_id,
                    timestamp_utc=item.timestamp_utc,
                    status="UNCERTAIN",
                    reason_code="low_confidence_fall_like",
                    signal_status="ok",
                    active_rule=active_rule,
                    evidence={
                        "predicted_class": item.predicted_class,
                        "calibrated_confidence": item.calibrated_confidence,
                        "min_fall_like_confidence": self.config.min_fall_like_confidence,
                    },
                )

            if item.predicted_class == "unknown":
                return Stage1Result(
                    window_id=item.window_id,
                    timestamp_utc=item.timestamp_utc,
                    status="UNCERTAIN",
                    reason_code="unknown_class_uncertain",
                    signal_status="ok",
                    active_rule=active_rule,
                    evidence={
                        "predicted_class": item.predicted_class,
                        "calibrated_confidence": item.calibrated_confidence,
                    },
                )

            return Stage1Result(
                window_id=item.window_id,
                timestamp_utc=item.timestamp_utc,
                status="NONE",
                reason_code="normal_activity_none",
                signal_status="ok",
                active_rule=active_rule,
                evidence={"predicted_class": item.predicted_class},
            )

        # Signal-only candidate rule (when classifier has no fall_like class)
        if signal_candidate:
            return Stage1Result(
                window_id=item.window_id,
                timestamp_utc=item.timestamp_utc,
                status="CANDIDATE",
                reason_code="signal_only_transient_candidate",
                signal_status="ok",
                active_rule=active_rule,
                evidence={
                    "peak_change_rate": item.peak_change_rate,
                    "min_peak_change_rate": self.config.min_peak_change_rate,
                    "post_to_pre_activity_ratio": item.post_to_pre_activity_ratio,
                    "max_post_to_pre_ratio": self.config.max_post_to_pre_ratio,
                    "peak_to_post_energy_ratio": item.peak_to_post_energy_ratio,
                },
            )

        if item.predicted_class == "unknown":
            return Stage1Result(
                window_id=item.window_id,
                timestamp_utc=item.timestamp_utc,
                status="UNCERTAIN",
                reason_code="unknown_class_uncertain",
                signal_status="ok",
                active_rule=active_rule,
                evidence={
                    "predicted_class": item.predicted_class,
                    "calibrated_confidence": item.calibrated_confidence,
                },
            )

        return Stage1Result(
            window_id=item.window_id,
            timestamp_utc=item.timestamp_utc,
            status="NONE",
            reason_code="no_transient_candidate",
            signal_status="ok",
            active_rule=active_rule,
            evidence={
                "peak_change_rate": item.peak_change_rate,
                "post_to_pre_activity_ratio": item.post_to_pre_activity_ratio,
            },
        )
