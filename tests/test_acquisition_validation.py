"""Unit tests for CSI acquisition, validation, storage, and replay."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.acquisition.recorder import AcquisitionSessionRunner
from backend.acquisition.validator import CSIStreamValidator
from backend.hardware.models import CSIFrame, DataSourceType
from backend.hardware.simulator import SimulatedCSIAdapter


def _make_frame(seq: int, dt_ms: int, amps: list[float], source_type=DataSourceType.SIMULATED) -> CSIFrame:
    base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    return CSIFrame(
        timestamp_utc=base + timedelta(milliseconds=dt_ms),
        seq_id=seq,
        device_id="sim_rx_01",
        source_type=source_type,
        source_name="test_source",
        amplitudes=amps,
    )


def test_validator_detects_loss_gaps_and_invalid_samples() -> None:
    validator = CSIStreamValidator(
        max_gap_ms=30.0,
        max_invalid_ratio=0.1,
        max_packet_loss_ratio=0.1,
        min_valid_frames=5,
    )
    frames = [
        _make_frame(0, 0, [1.0, 2.0, 3.0]),
        _make_frame(1, 10, [1.1, 2.1, 3.1]),
        _make_frame(4, 90, [1.2, 2.2, 3.2]),  # lost seq 2,3 + 80ms gap
        _make_frame(5, 100, [float("nan"), 2.3, 3.3]),  # invalid NaN
        _make_frame(6, 110, [1.3, 2.3]),  # subcarrier count mismatch
    ]
    report = validator.validate_recording(frames)
    assert report.passed is False
    assert report.estimated_packet_loss_count == 2
    assert report.gap_count == 1
    assert report.invalid_frames == 2
    assert report.valid_frames == 3
    codes = {i.code for i in report.issues}
    assert {"packet_loss", "timestamp_gap", "invalid_amplitude_value", "subcarrier_count_mismatch"} <= codes


def test_validator_rejects_mixed_sources_and_backward_timestamps() -> None:
    validator = CSIStreamValidator(min_valid_frames=2)
    frames = [
        _make_frame(0, 100, [1.0, 2.0], source_type=DataSourceType.SIMULATED),
        _make_frame(1, 50, [1.0, 2.0], source_type=DataSourceType.PUBLIC_DATASET),
    ]
    report = validator.validate_recording(frames)
    assert report.passed is False
    codes = {i.code for i in report.issues}
    assert "mixed_source_types" in codes
    assert "non_monotonic_timestamp" in codes


def test_record_validate_and_replay_roundtrip_jsonl_and_csv(tmp_path: Path) -> None:
    runner = AcquisitionSessionRunner(storage_dir=tmp_path)

    for fmt in ("jsonl", "csv"):
        sim = SimulatedCSIAdapter(num_frames=30, num_subcarriers=20, activity_label="fall_like")
        res = runner.record(
            adapter=sim,
            session_id=f"test_roundtrip_{fmt}",
            participant_id="P_TEST_01",
            environment_id="room_test",
            activity_label="fall_like",
            export_format=fmt,
        )
        assert res.report.passed is True
        assert res.metadata.source_type == DataSourceType.SIMULATED
        assert res.metadata.hardware_verified is False
        assert res.data_path.exists()
        assert res.meta_path.exists()

        meta_json = json.loads(res.meta_path.read_text(encoding="utf-8"))
        assert meta_json["metadata"]["source_type"] == "SIMULATED"
        assert meta_json["validation"]["passed"] is True

        replayed_frames, replay_report = runner.replay(res.data_path)
        assert len(replayed_frames) == 30
        assert replay_report.passed is True
        assert replay_report.source_type == DataSourceType.SIMULATED
        assert replay_report.subcarrier_count == 20


def test_record_handles_midstream_disconnection_and_drops_invalid(tmp_path: Path) -> None:
    runner = AcquisitionSessionRunner(storage_dir=tmp_path)
    sim = SimulatedCSIAdapter(
        num_frames=30,
        num_subcarriers=12,
        nan_indices={2},
        disconnect_at_index=15,
    )
    res = runner.record(
        adapter=sim,
        session_id="disconnect_case",
        drop_invalid=True,
    )
    assert res.metadata.disconnected is True
    assert res.metadata.disconnect_reason is not None
    assert res.report.disconnected is True
    assert res.report.invalid_frames == 1
    assert len(res.frames) == 14  # 15 frames collected before disconnect, 1 NaN dropped
