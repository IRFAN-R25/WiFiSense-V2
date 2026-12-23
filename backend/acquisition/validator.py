"""Validation checks for CSI acquisition streams and recordings."""

from __future__ import annotations

import math
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from backend.hardware.models import CSIFrame, DataSourceType


class ValidationIssue(BaseModel):
    """Single validation warning or error observed at a frame index."""

    frame_index: int
    seq_id: Optional[int] = None
    severity: str  # "warning" | "error"
    code: str
    message: str


class ValidationReport(BaseModel):
    """Aggregate validation summary for an acquisition or playback recording."""

    source_type: DataSourceType
    source_name: str
    total_frames: int
    valid_frames: int
    invalid_frames: int
    invalid_ratio: float
    estimated_packet_loss_count: int
    packet_loss_ratio: float
    gap_count: int
    max_gap_ms: float
    observed_rate_hz: Optional[float]
    subcarrier_count: Optional[int]
    disconnected: bool = False
    passed: bool
    issues: list[ValidationIssue] = Field(default_factory=list)


class CSIStreamValidator:
    """Validates timestamps, sequence continuity, gaps, and sample integrity."""

    def __init__(
        self,
        max_gap_ms: float = 50.0,
        max_invalid_ratio: float = 0.20,
        max_packet_loss_ratio: float = 0.20,
        min_valid_frames: int = 10,
    ) -> None:
        self.max_gap_ms = max_gap_ms
        self.max_invalid_ratio = max_invalid_ratio
        self.max_packet_loss_ratio = max_packet_loss_ratio
        self.min_valid_frames = min_valid_frames

    def validate_frame(
        self,
        frame: CSIFrame,
        frame_index: int,
        expected_subcarriers: Optional[int] = None,
    ) -> list[ValidationIssue]:
        """Validate a single CSIFrame for sample integrity."""
        issues: list[ValidationIssue] = []
        amps = frame.amplitudes

        if not amps:
            issues.append(
                ValidationIssue(
                    frame_index=frame_index,
                    seq_id=frame.seq_id,
                    severity="error",
                    code="empty_amplitudes",
                    message="Frame contains zero subcarrier amplitudes.",
                )
            )
            return issues

        if expected_subcarriers is not None and len(amps) != expected_subcarriers:
            issues.append(
                ValidationIssue(
                    frame_index=frame_index,
                    seq_id=frame.seq_id,
                    severity="error",
                    code="subcarrier_count_mismatch",
                    message=(
                        f"Expected {expected_subcarriers} subcarriers, got {len(amps)}."
                    ),
                )
            )

        if any(not math.isfinite(val) or val < 0.0 for val in amps):
            issues.append(
                ValidationIssue(
                    frame_index=frame_index,
                    seq_id=frame.seq_id,
                    severity="error",
                    code="invalid_amplitude_value",
                    message="Frame contains NaN, Inf, or negative amplitude.",
                )
            )

        if frame.first_word_invalid:
            issues.append(
                ValidationIssue(
                    frame_index=frame_index,
                    seq_id=frame.seq_id,
                    severity="warning",
                    code="first_word_invalid",
                    message="ESP32 hardware reported first_word_invalid=True.",
                )
            )

        if "length_mismatch" in frame.quality_flags:
            issues.append(
                ValidationIssue(
                    frame_index=frame_index,
                    seq_id=frame.seq_id,
                    severity="error",
                    code="length_mismatch",
                    message="Declared CSI payload length does not match raw buffer.",
                )
            )

        return issues

    def validate_recording(
        self,
        frames: Sequence[CSIFrame],
        disconnected: bool = False,
    ) -> ValidationReport:
        """Run full sequence and integrity validation over a captured recording."""
        if not frames:
            return ValidationReport(
                source_type=DataSourceType.SIMULATED,
                source_name="empty",
                total_frames=0,
                valid_frames=0,
                invalid_frames=0,
                invalid_ratio=1.0,
                estimated_packet_loss_count=0,
                packet_loss_ratio=0.0,
                gap_count=0,
                max_gap_ms=0.0,
                observed_rate_hz=None,
                subcarrier_count=None,
                disconnected=disconnected,
                passed=False,
                issues=[
                    ValidationIssue(
                        frame_index=0,
                        severity="error",
                        code="empty_recording",
                        message="Recording contains no frames.",
                    )
                ],
            )

        first = frames[0]
        source_types = {f.source_type for f in frames}
        issues: list[ValidationIssue] = []
        if len(source_types) > 1:
            issues.append(
                ValidationIssue(
                    frame_index=0,
                    severity="error",
                    code="mixed_source_types",
                    message=f"Recording mixes source types: {[s.value for s in source_types]}",
                )
            )

        expected_subcarriers: Optional[int] = None
        valid_frames = 0
        invalid_frames = 0
        packet_loss_count = 0
        gap_count = 0
        max_gap_ms = 0.0
        prev_ts = None
        prev_seq: Optional[int] = None

        for idx, frame in enumerate(frames):
            if expected_subcarriers is None and frame.amplitudes:
                expected_subcarriers = len(frame.amplitudes)

            frame_issues = self.validate_frame(frame, idx, expected_subcarriers)
            has_error = any(i.severity == "error" for i in frame_issues)
            issues.extend(frame_issues)

            if has_error:
                invalid_frames += 1
            else:
                valid_frames += 1

            if prev_ts is not None:
                dt_ms = (frame.timestamp_utc - prev_ts).total_seconds() * 1000.0
                if dt_ms < 0.0:
                    issues.append(
                        ValidationIssue(
                            frame_index=idx,
                            seq_id=frame.seq_id,
                            severity="error",
                            code="non_monotonic_timestamp",
                            message=f"Timestamp moved backwards by {dt_ms:.2f} ms.",
                        )
                    )
                elif dt_ms > self.max_gap_ms:
                    gap_count += 1
                    max_gap_ms = max(max_gap_ms, dt_ms)
                    issues.append(
                        ValidationIssue(
                            frame_index=idx,
                            seq_id=frame.seq_id,
                            severity="warning",
                            code="timestamp_gap",
                            message=f"Inter-frame gap {dt_ms:.2f} ms exceeds {self.max_gap_ms:.2f} ms.",
                        )
                    )
                else:
                    max_gap_ms = max(max_gap_ms, dt_ms)

            if prev_seq is not None and frame.seq_id is not None:
                seq_diff = frame.seq_id - prev_seq
                if seq_diff > 1:
                    lost = seq_diff - 1
                    packet_loss_count += lost
                    issues.append(
                        ValidationIssue(
                            frame_index=idx,
                            seq_id=frame.seq_id,
                            severity="warning",
                            code="packet_loss",
                            message=f"Detected {lost} dropped packet(s) between seq {prev_seq} and {frame.seq_id}.",
                        )
                    )
                elif seq_diff <= 0:
                    issues.append(
                        ValidationIssue(
                            frame_index=idx,
                            seq_id=frame.seq_id,
                            severity="warning",
                            code="non_increasing_seq",
                            message=f"Sequence ID did not increase ({prev_seq} -> {frame.seq_id}).",
                        )
                    )

            prev_ts = frame.timestamp_utc
            if frame.seq_id is not None:
                prev_seq = frame.seq_id

        total_frames = len(frames)
        expected_total = total_frames + packet_loss_count
        invalid_ratio = invalid_frames / total_frames
        loss_ratio = (packet_loss_count / expected_total) if expected_total > 0 else 0.0

        duration_s = (frames[-1].timestamp_utc - frames[0].timestamp_utc).total_seconds()
        observed_rate_hz = (
            round((total_frames - 1) / duration_s, 2)
            if total_frames > 1 and duration_s > 0
            else None
        )

        has_fatal_issue = any(
            i.code
            in {
                "mixed_source_types",
                "non_monotonic_timestamp",
                "length_mismatch",
                "empty_recording",
                "subcarrier_count_mismatch",
            }
            for i in issues
        )
        passed = (
            len(source_types) == 1
            and valid_frames >= self.min_valid_frames
            and invalid_ratio <= self.max_invalid_ratio
            and loss_ratio <= self.max_packet_loss_ratio
            and not has_fatal_issue
        )

        return ValidationReport(
            source_type=first.source_type,
            source_name=first.source_name,
            total_frames=total_frames,
            valid_frames=valid_frames,
            invalid_frames=invalid_frames,
            invalid_ratio=round(invalid_ratio, 4),
            estimated_packet_loss_count=packet_loss_count,
            packet_loss_ratio=round(loss_ratio, 4),
            gap_count=gap_count,
            max_gap_ms=round(max_gap_ms, 2),
            observed_rate_hz=observed_rate_hz,
            subcarrier_count=expected_subcarriers,
            disconnected=disconnected,
            passed=passed,
            issues=issues,
        )
