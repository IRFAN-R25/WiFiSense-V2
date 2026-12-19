"""Core data models for Wi-FiSense hardware adapters and acquisition."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class DataSourceType(str, Enum):
    """Strict provenance label required on all datasets, frames, and UI views."""

    REAL = "REAL"
    PUBLIC_DATASET = "PUBLIC DATASET"
    SIMULATED = "SIMULATED"


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to UTC-aware ISO format."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class CSIFrame(BaseModel):
    """Single parsed CSI packet/frame from hardware, public dataset, or simulator."""

    timestamp_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp of frame capture or replay.",
    )
    seq_id: Optional[int] = Field(
        default=None,
        description="Monotonic sequence identifier for packet-loss tracking.",
    )
    device_id: str = Field(..., min_length=1, description="Receiver identifier.")
    tx_device_id: Optional[str] = Field(
        default=None,
        description="Transmitter identifier or MAC address.",
    )
    source_type: DataSourceType = Field(
        ...,
        description="Provenance label: REAL, PUBLIC DATASET, or SIMULATED.",
    )
    source_name: str = Field(
        ...,
        min_length=1,
        description="Origin name (e.g., esp32_s3_serial, falldefi, sim_fall_like).",
    )
    amplitudes: list[float] = Field(
        ...,
        description="Primary per-subcarrier CSI amplitude values.",
    )
    phases: Optional[list[float]] = Field(
        default=None,
        description="Optional per-subcarrier phase in radians; unverified on ESP32-S3.",
    )
    raw_iq: Optional[list[int]] = Field(
        default=None,
        description="Optional raw interleaved [Imag, Real] signed bytes.",
    )
    rssi: Optional[int] = Field(default=None, description="RSSI in dBm if available.")
    noise_floor: Optional[int] = Field(
        default=None, description="RF noise floor in dBm if available."
    )
    channel: Optional[int] = Field(
        default=None, description="2.4 GHz Wi-Fi channel number."
    )
    bandwidth_mhz: Optional[int] = Field(
        default=None, description="Channel bandwidth in MHz (20 or 40)."
    )
    first_word_invalid: bool = Field(
        default=False,
        description="ESP32 hardware flag indicating invalid first word in buffer.",
    )
    local_timestamp_us: Optional[int] = Field(
        default=None,
        description="Device-local microsecond/millisecond timestamp if provided.",
    )
    activity_label: Optional[str] = Field(
        default=None,
        description="Optional ground-truth activity label for offline/labelled sessions.",
    )
    quality_flags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp_utc")
    @classmethod
    def _normalize_timestamp(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class SessionMetadata(BaseModel):
    """Structured metadata describing an acquisition or replay session."""

    session_id: str = Field(..., min_length=1)
    source_type: DataSourceType
    source_name: str = Field(..., min_length=1)
    device_id: str = Field(..., min_length=1)
    tx_device_id: Optional[str] = None
    participant_id: Optional[str] = Field(
        default=None,
        description="Pseudonymous participant ID (never real name or PII).",
    )
    environment_id: Optional[str] = None
    receiver_placement: Optional[str] = None
    activity_label: Optional[str] = None
    channel: Optional[int] = None
    expected_rate_hz: Optional[float] = None
    started_at_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    ended_at_utc: Optional[datetime] = None
    disconnected: bool = False
    disconnect_reason: Optional[str] = None
    hardware_verified: bool = False
    notes: Optional[str] = None

    @field_validator("started_at_utc")
    @classmethod
    def _normalize_start(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @field_validator("ended_at_utc")
    @classmethod
    def _normalize_end(cls, value: Optional[datetime]) -> Optional[datetime]:
        return ensure_utc(value) if value is not None else None


class HardwareCapabilities(BaseModel):
    """Measured or PENDING capability report for connected CSI hardware."""

    checked_at_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    available_ports: list[str] = Field(default_factory=list)
    port: Optional[str] = None
    board: str = "ESP32-S3-DevKitC-1"
    connected: bool = False
    csi_available: str = "PENDING"
    packet_rate_hz: Optional[float] = None
    packet_rate_status: str = "PENDING"
    subcarrier_count: Optional[int] = None
    subcarrier_status: str = "PENDING"
    phase_available: str = "PENDING"
    aoa_supported: bool = False
    baud_rate: Optional[int] = None
    sample_count: int = 0
    first_word_invalid_count: int = 0
    notes: list[str] = Field(default_factory=list)
