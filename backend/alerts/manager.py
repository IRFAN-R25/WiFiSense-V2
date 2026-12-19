"""Backend alert manager with duplicate suppression, acknowledgement, and review states."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field, field_validator

from backend.hardware.models import DataSourceType
from backend.verification.config import REQUIRED_ALERT_TEXT, AlertConfig
from backend.verification.decision import ConfidenceCategory


class ReviewStatus(str, Enum):
    """Human-in-the-loop review states for suspected-fall alerts."""

    NOT_REVIEWED = "not_reviewed"
    CONFIRMED = "confirmed"
    FALSE_ALARM = "false_alarm"
    UNCERTAIN = "uncertain"


class ExternalNotificationStatus(str, Enum):
    """Delivery status for optional external notifications (off / PENDING by default)."""

    DISABLED_PENDING = "PENDING"
    DELIVERED = "DELIVERED"
    FAILED = "FAILED"


class AlertRecord(BaseModel):
    """Structured alert generated only after verification confirms suspected fall."""

    alert_id: str
    created_at_utc: datetime
    alert_text: str = REQUIRED_ALERT_TEXT
    predicted_activity: str
    confidence_score: float
    confidence_category: ConfidenceCategory
    signal_quality: float
    verification_evidence: dict[str, Any] = Field(default_factory=dict)
    source_type: DataSourceType
    model_version: str
    acknowledged: bool = False
    acknowledged_at_utc: Optional[datetime] = None
    acknowledged_by: Optional[str] = None
    review_status: ReviewStatus = ReviewStatus.NOT_REVIEWED
    reviewed_at_utc: Optional[datetime] = None
    review_notes: Optional[str] = None
    external_notification_status: ExternalNotificationStatus = (
        ExternalNotificationStatus.DISABLED_PENDING
    )

    @field_validator("alert_text")
    @classmethod
    def _enforce_safe_alert_text(cls, value: str) -> str:
        if value.strip() != REQUIRED_ALERT_TEXT:
            raise ValueError(
                f"Alert text must always be '{REQUIRED_ALERT_TEXT}' (no medical/injury claims)."
            )
        return REQUIRED_ALERT_TEXT


class AlertRaiseOutcome(BaseModel):
    """Outcome of attempting to raise an alert (created vs suppressed duplicate)."""

    raised: bool
    suppressed_as_duplicate: bool
    alert: Optional[AlertRecord] = None
    reason: Optional[str] = None


class AlertManager:
    """Manages alert creation, duplicate suppression, acknowledgement, and reviews."""

    def __init__(
        self,
        config: AlertConfig,
        notifier_hook: Optional[Callable[[AlertRecord], bool]] = None,
    ) -> None:
        self.config = config
        self._notifier_hook = notifier_hook
        self._alerts: dict[str, AlertRecord] = {}
        self._order: list[str] = []
        self._last_alert_time_utc: Optional[datetime] = None
        self.suppressed_count: int = 0

    @property
    def alerts(self) -> list[AlertRecord]:
        return [self._alerts[aid] for aid in self._order]

    def reset(self) -> None:
        self._alerts.clear()
        self._order.clear()
        self._last_alert_time_utc = None
        self.suppressed_count = 0

    def raise_alert(
        self,
        event_timestamp_utc: datetime,
        predicted_activity: str,
        confidence_score: float,
        confidence_category: ConfidenceCategory,
        signal_quality: float,
        verification_evidence: dict[str, Any],
        source_type: DataSourceType,
        model_version: str,
    ) -> AlertRaiseOutcome:
        """Raise an alert if outside the configured duplicate-suppression window."""
        ts = (
            event_timestamp_utc.replace(tzinfo=timezone.utc)
            if event_timestamp_utc.tzinfo is None
            else event_timestamp_utc.astimezone(timezone.utc)
        )

        if self._last_alert_time_utc is not None:
            delta_s = (ts - self._last_alert_time_utc).total_seconds()
            if delta_s < self.config.duplicate_suppression_seconds:
                self.suppressed_count += 1
                return AlertRaiseOutcome(
                    raised=False,
                    suppressed_as_duplicate=True,
                    reason=(
                        f"Suppressed duplicate within {self.config.duplicate_suppression_seconds:.1f}s "
                        f"window ({delta_s:.2f}s since last alert)."
                    ),
                )

        alert = AlertRecord(
            alert_id=f"alt_{uuid.uuid4().hex[:12]}",
            created_at_utc=ts,
            alert_text=self.config.alert_text,
            predicted_activity=predicted_activity,
            confidence_score=round(confidence_score, 4),
            confidence_category=confidence_category,
            signal_quality=round(signal_quality, 4),
            verification_evidence=verification_evidence,
            source_type=source_type,
            model_version=model_version,
            external_notification_status=ExternalNotificationStatus.DISABLED_PENDING,
        )

        if self.config.external_notifications_enabled and self._notifier_hook is not None:
            try:
                confirmed = bool(self._notifier_hook(alert))
                alert.external_notification_status = (
                    ExternalNotificationStatus.DELIVERED
                    if confirmed
                    else ExternalNotificationStatus.FAILED
                )
            except Exception:  # noqa: BLE001
                alert.external_notification_status = ExternalNotificationStatus.FAILED

        self._alerts[alert.alert_id] = alert
        self._order.append(alert.alert_id)
        self._last_alert_time_utc = ts
        return AlertRaiseOutcome(
            raised=True,
            suppressed_as_duplicate=False,
            alert=alert,
        )

    def acknowledge_alert(
        self, alert_id: str, actor: str = "operator", at_utc: Optional[datetime] = None
    ) -> AlertRecord:
        if alert_id not in self._alerts:
            raise KeyError(f"Unknown alert_id: {alert_id}")
        rec = self._alerts[alert_id]
        rec.acknowledged = True
        rec.acknowledged_by = actor
        rec.acknowledged_at_utc = at_utc or datetime.now(timezone.utc)
        return rec

    def review_alert(
        self,
        alert_id: str,
        status: ReviewStatus,
        notes: Optional[str] = None,
        at_utc: Optional[datetime] = None,
    ) -> AlertRecord:
        if alert_id not in self._alerts:
            raise KeyError(f"Unknown alert_id: {alert_id}")
        rec = self._alerts[alert_id]
        rec.review_status = status
        rec.reviewed_at_utc = at_utc or datetime.now(timezone.utc)
        if notes is not None:
            rec.review_notes = notes
        return rec
