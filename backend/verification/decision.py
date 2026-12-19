"""Confidence band calibration and uncertainty-aware final decision engine."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional, Sequence

import numpy as np
from pydantic import BaseModel

from backend.verification.config import REQUIRED_ALERT_TEXT, DecisionConfig
from backend.verification.stage1 import Stage1Input, Stage1Result
from backend.verification.stage2 import Stage2Result

CONFIDENCE_DISCLAIMER = (
    "Model confidence is a calibrated classifier score and is NOT the probability that a fall occurred."
)


class ConfidenceCategory(str, Enum):
    """Four required decision-engine confidence categories."""

    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    INSUFFICIENT_SIGNAL_QUALITY = "insufficient signal quality"


class DecisionOutput(BaseModel):
    """Structured per-window decision record for alerts, DB, and dashboard."""

    window_id: str
    timestamp_utc: datetime
    predicted_activity: str
    confidence_score: float
    confidence_category: ConfidenceCategory
    confidence_disclaimer: str = CONFIDENCE_DISCLAIMER
    signal_quality: float
    stage1_status: Literal["NONE", "CANDIDATE", "UNCERTAIN"]
    verification_status: Literal[
        "NOT_TRIGGERED", "TRACKING", "REJECTED", "UNCERTAIN", "VERIFIED_SUSPECTED"
    ]
    final_decision: Literal[
        "normal", "uncertain", "suspected_fall_requiring_human_check"
    ]
    decision_message: str


def calibrate_confidence_bands(
    val_confidences: Sequence[float],
    val_correct: Sequence[bool],
    min_low_max: float = 0.50,
    max_moderate_max: float = 0.90,
) -> DecisionConfig:
    """Calibrate low/moderate/high confidence boundaries on validation data ONLY.

    Sets `moderate_max` near the lowest confidence achieving >=85% empirical accuracy
    on validation samples, and `low_max` at the median of incorrect validation confidences
    (clamped cleanly within valid bounds).
    """
    confs = np.asarray(val_confidences, dtype=float)
    corr = np.asarray(val_correct, dtype=bool)
    if len(confs) == 0 or len(confs) != len(corr):
        raise ValueError("Validation confidences and correctness arrays must be non-empty and aligned.")

    wrong_confs = confs[~corr]
    if len(wrong_confs) > 0:
        low_max = float(np.clip(np.median(wrong_confs), min_low_max, 0.70))
    else:
        low_max = float(min_low_max)

    # Find lowest threshold where validation accuracy among accepted samples >= 0.85
    moderate_max = max(low_max + 0.15, 0.80)
    for thr in np.linspace(min(low_max + 0.15, max_moderate_max), max_moderate_max, 15):
        mask = confs >= thr
        if np.any(mask) and float(np.mean(corr[mask])) >= 0.85:
            moderate_max = float(thr)
            break

    moderate_max = min(max(moderate_max, low_max + 0.15), 0.95)
    return DecisionConfig(
        low_max=round(low_max, 4),
        moderate_max=round(moderate_max, 4),
    )


class DecisionEngine:
    """Combines classifier outputs, signal quality, Stage 1, and Stage 2 into safe decisions."""

    def __init__(self, config: DecisionConfig) -> None:
        self.config = config

    def categorize_confidence(
        self,
        confidence_score: float,
        signal_quality: float,
        insufficient_quality: bool,
    ) -> ConfidenceCategory:
        """Map score and signal quality into one of the four required categories."""
        if insufficient_quality or signal_quality < self.config.min_signal_quality:
            return ConfidenceCategory.INSUFFICIENT_SIGNAL_QUALITY
        if confidence_score < self.config.low_max:
            return ConfidenceCategory.LOW
        if confidence_score < self.config.moderate_max:
            return ConfidenceCategory.MODERATE
        return ConfidenceCategory.HIGH

    def decide(
        self,
        s1_input: Stage1Input,
        s1_result: Stage1Result,
        stage2_result: Optional[Stage2Result] = None,
        is_tracking: bool = False,
    ) -> DecisionOutput:
        """Produce a final uncertainty-aware decision without ever implying medical diagnosis."""
        cat = self.categorize_confidence(
            confidence_score=s1_input.calibrated_confidence,
            signal_quality=s1_input.quality_score,
            insufficient_quality=s1_input.insufficient_quality,
        )

        # Poor or incomplete signal ALWAYS produces an uncertain decision.
        if cat == ConfidenceCategory.INSUFFICIENT_SIGNAL_QUALITY:
            ver_status: Literal[
                "NOT_TRIGGERED", "TRACKING", "REJECTED", "UNCERTAIN", "VERIFIED_SUSPECTED"
            ] = (
                stage2_result.status
                if stage2_result is not None
                else ("UNCERTAIN" if s1_result.status == "UNCERTAIN" else "NOT_TRIGGERED")
            )
            return DecisionOutput(
                window_id=s1_input.window_id,
                timestamp_utc=s1_input.timestamp_utc,
                predicted_activity="uncertain",
                confidence_score=round(s1_input.calibrated_confidence, 4),
                confidence_category=cat,
                signal_quality=round(s1_input.quality_score, 4),
                stage1_status=s1_result.status,
                verification_status=ver_status,
                final_decision="uncertain",
                decision_message="Uncertain: insufficient signal quality",
            )

        if stage2_result is not None:
            if stage2_result.status == "VERIFIED_SUSPECTED":
                return DecisionOutput(
                    window_id=s1_input.window_id,
                    timestamp_utc=s1_input.timestamp_utc,
                    predicted_activity="suspected_fall",
                    confidence_score=round(s1_input.calibrated_confidence, 4),
                    confidence_category=cat,
                    signal_quality=round(s1_input.quality_score, 4),
                    stage1_status=s1_result.status,
                    verification_status="VERIFIED_SUSPECTED",
                    final_decision="suspected_fall_requiring_human_check",
                    decision_message=REQUIRED_ALERT_TEXT,
                )
            if stage2_result.status == "UNCERTAIN":
                return DecisionOutput(
                    window_id=s1_input.window_id,
                    timestamp_utc=s1_input.timestamp_utc,
                    predicted_activity=s1_input.predicted_class,
                    confidence_score=round(s1_input.calibrated_confidence, 4),
                    confidence_category=cat,
                    signal_quality=round(s1_input.quality_score, 4),
                    stage1_status=s1_result.status,
                    verification_status="UNCERTAIN",
                    final_decision="uncertain",
                    decision_message="Uncertain: event verification inconclusive or disconnected",
                )

        if is_tracking:
            return DecisionOutput(
                window_id=s1_input.window_id,
                timestamp_utc=s1_input.timestamp_utc,
                predicted_activity=s1_input.predicted_class,
                confidence_score=round(s1_input.calibrated_confidence, 4),
                confidence_category=cat,
                signal_quality=round(s1_input.quality_score, 4),
                stage1_status=s1_result.status,
                verification_status="TRACKING",
                final_decision="uncertain",
                decision_message="Tracking candidate across following windows",
            )

        if s1_input.predicted_class == "unknown" or cat == ConfidenceCategory.LOW:
            return DecisionOutput(
                window_id=s1_input.window_id,
                timestamp_utc=s1_input.timestamp_utc,
                predicted_activity=s1_input.predicted_class,
                confidence_score=round(s1_input.calibrated_confidence, 4),
                confidence_category=cat,
                signal_quality=round(s1_input.quality_score, 4),
                stage1_status=s1_result.status,
                verification_status=stage2_result.status if stage2_result else "NOT_TRIGGERED",
                final_decision="uncertain",
                decision_message="Uncertain: low classifier confidence or unknown class",
            )

        return DecisionOutput(
            window_id=s1_input.window_id,
            timestamp_utc=s1_input.timestamp_utc,
            predicted_activity=s1_input.predicted_class,
            confidence_score=round(s1_input.calibrated_confidence, 4),
            confidence_category=cat,
            signal_quality=round(s1_input.quality_score, 4),
            stage1_status=s1_result.status,
            verification_status=stage2_result.status if stage2_result else "NOT_TRIGGERED",
            final_decision="normal",
            decision_message=f"Normal activity ({s1_input.predicted_class})",
        )
