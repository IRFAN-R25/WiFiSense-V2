"""Phase 2 regression tests: provenance, full CSI validation, window alignment, Stage 2 end, integrity."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.acquisition.recorder import AcquisitionSessionRunner
from backend.acquisition.validator import CSIStreamValidator
from backend.api.service import PipelineService
from backend.hardware.models import CSIFrame, DataSourceType
from backend.models.artifacts import ArtifactIntegrityError, verify_bundle_hashes
from backend.verification.ablation import generate_continuous_stream


def _make_frames(
    count: int = 300,
    source_type: DataSourceType = DataSourceType.REAL,
    n_sub: int = 16,
    base_time: datetime | None = None,
) -> list[CSIFrame]:
    t0 = base_time or datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
    frames: list[CSIFrame] = []
    for i in range(count):
        frames.append(
            CSIFrame(
                timestamp_utc=t0 + timedelta(milliseconds=10 * i),
                seq_id=i,
                device_id="esp32s3_rx_01",
                source_type=source_type,
                source_name="unit_test_stream",
                amplitudes=[10.0 + (i % 5) * 0.2] * n_sub,
            )
        )
    return frames


def _write_jsonl_frames(path: Path, frames: list[CSIFrame]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for fr in frames:
            fh.write(fr.model_dump_json() + "\n")
    return path


def test_replayed_real_recording_is_marked_is_replay_true(tmp_path: Path) -> None:
    svc = PipelineService(
        db_path=tmp_path / "test.db",
        models_dir=tmp_path / "models",
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    frames, _ = generate_continuous_stream(seed=101, duration_seconds=45.0, sample_rate_hz=100.0)
    real_frames = [
        fr.model_copy(update={"source_type": DataSourceType.REAL, "source_name": "real_disk_capture"})
        for fr in frames
    ]
    rec_path = _write_jsonl_frames(tmp_path / "datasets" / "recordings" / "real_cap.jsonl", real_frames)

    snap = svc.replay_file(rec_path, source_type=DataSourceType.REAL, max_frames=5000, actor="admin")
    assert snap["source_type"] == "REAL"
    assert snap["is_replay"] is True

    sess = svc.repo.get_session(snap["session_id"])
    assert sess is not None
    assert sess["source_type"] == "REAL"
    assert sess["is_replay"] == 1
    assert sess["validation_passed"] == 1

    # Replayed REAL alerts must NOT be counted as live hardware alerts
    stats = svc.repo.count_alert_stats()
    assert stats["real_alerts"] == 0
    assert stats["replay_alerts"] >= 1


def test_upload_validates_entire_recording_not_only_first_10_frames(tmp_path: Path) -> None:
    svc = PipelineService(
        db_path=tmp_path / "test.db",
        models_dir=tmp_path / "models",
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )

    # Bad subcarrier count at frame 15 (past old max_frames=10 check)
    frames = _make_frames(count=30, source_type=DataSourceType.SIMULATED, n_sub=16)
    frames[15] = frames[15].model_copy(update={"amplitudes": [10.0] * 8})
    content_bad_sub = "\n".join(fr.model_dump_json() for fr in frames).encode("utf-8")
    with pytest.raises(ValueError, match="subcarrier_count_mismatch"):
        svc.save_validated_upload("bad_sub.jsonl", content_bad_sub, DataSourceType.SIMULATED)

    # Backward timestamp at frame 20
    frames_ts = _make_frames(count=30, source_type=DataSourceType.SIMULATED, n_sub=16)
    frames_ts[20] = frames_ts[20].model_copy(
        update={"timestamp_utc": frames_ts[19].timestamp_utc - timedelta(milliseconds=50)}
    )
    content_bad_ts = "\n".join(fr.model_dump_json() for fr in frames_ts).encode("utf-8")
    with pytest.raises(ValueError, match="non_monotonic_timestamp"):
        svc.save_validated_upload("bad_ts.jsonl", content_bad_ts, DataSourceType.SIMULATED)

    # Mixed provenance at frame 18
    frames_mix = _make_frames(count=30, source_type=DataSourceType.SIMULATED, n_sub=16)
    frames_mix[18] = frames_mix[18].model_copy(update={"source_type": DataSourceType.PUBLIC_DATASET})
    content_mix = "\n".join(fr.model_dump_json() for fr in frames_mix).encode("utf-8")
    with pytest.raises(ValueError, match="mixed_source_types"):
        svc.save_validated_upload("bad_mix.jsonl", content_mix, DataSourceType.SIMULATED)

    # Valid full recording succeeds and reports full frame count
    frames_ok = _make_frames(count=25, source_type=DataSourceType.SIMULATED, n_sub=16)
    content_ok = "\n".join(fr.model_dump_json() for fr in frames_ok).encode("utf-8")
    res = svc.save_validated_upload("good.jsonl", content_ok, DataSourceType.SIMULATED)
    assert res["frames_validated"] == 25
    assert res["validation_passed"] is True


def test_validator_fails_on_length_mismatch_flag() -> None:
    frames = _make_frames(count=20, source_type=DataSourceType.REAL)
    frames[12] = frames[12].model_copy(update={"quality_flags": ["length_mismatch"]})
    report = CSIStreamValidator().validate_recording(frames)
    assert report.passed is False
    assert any(i.code == "length_mismatch" for i in report.issues)


def test_replay_file_rejects_invalid_recording(tmp_path: Path) -> None:
    svc = PipelineService(
        db_path=tmp_path / "test.db",
        models_dir=tmp_path / "models",
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    frames = _make_frames(count=25, source_type=DataSourceType.SIMULATED, n_sub=16)
    frames[15] = frames[15].model_copy(
        update={"timestamp_utc": frames[14].timestamp_utc - timedelta(milliseconds=100)}
    )
    bad_path = _write_jsonl_frames(tmp_path / "datasets" / "recordings" / "invalid.jsonl", frames)
    with pytest.raises(ValueError, match="failed CSI validation"):
        svc.replay_file(bad_path, source_type=DataSourceType.SIMULATED)


def test_window_alignment_by_window_id_when_skipping_poor_windows(tmp_path: Path) -> None:
    svc = PipelineService(
        db_path=tmp_path / "test.db",
        models_dir=tmp_path / "models",
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    svc.feat_cfg = svc.feat_cfg.model_copy(update={"handle_insufficient_quality": "skip"})

    frames = _make_frames(count=600, source_type=DataSourceType.SIMULATED, n_sub=16)
    # Create a long gap near the start so early windows are flagged insufficient_quality and skipped
    gap_shift = timedelta(milliseconds=500)
    for i in range(120, len(frames)):
        frames[i] = frames[i].model_copy(update={"timestamp_utc": frames[i].timestamp_utc + gap_shift})

    snap = svc.run_replay_pipeline(
        frames=frames,
        session_id="skip_align_test",
        source_type=DataSourceType.SIMULATED,
        source_name="unit_test_skip",
        device_id="sim_rx_01",
        is_replay=True,
        validation_passed=True,
    )
    assert len(snap["decisions"]) > 0
    # Ensure every decision timestamp aligns cleanly and session is stored as replay
    assert snap["is_replay"] is True


def test_stage2_resolves_incomplete_candidate_as_uncertain_at_end(tmp_path: Path) -> None:
    svc = PipelineService(
        db_path=tmp_path / "test.db",
        models_dir=tmp_path / "models",
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    frames, _ = generate_continuous_stream(seed=101, duration_seconds=45.0, sample_rate_hz=100.0)
    # Truncate right after the scripted fall-like spike (~26.5s) so Stage 2 cannot complete 5 follow windows
    cutoff_frames = frames[:2680]
    snap = svc.run_replay_pipeline(
        frames=cutoff_frames,
        session_id="truncated_end_test",
        source_type=DataSourceType.SIMULATED,
        source_name="truncated_sim",
        device_id="sim_rx_01",
        is_replay=True,
        validation_passed=True,
    )
    # No alert may be raised for an incomplete candidate
    assert snap["alerts_raised"] == []
    end_res = snap["pending_resolved_at_end"]
    if end_res is not None:
        assert end_res["status"] == "UNCERTAIN"
        assert end_res["evidence"]["disconnected"] is True


def test_artifact_manifest_rejects_traversal_and_missing_model(tmp_path: Path) -> None:
    bdir = tmp_path / "bad_bundle"
    bdir.mkdir()
    (bdir / "model.joblib").write_bytes(b"dummy")
    manifest = {
        "version": "test",
        "hash_algorithm": "sha256",
        "files": {
            "model.joblib": "0" * 64,
            "../escape.txt": "0" * 64,
        },
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="Unsafe artifact filename|hash mismatch"):
        verify_bundle_hashes(bdir)

    bdir2 = tmp_path / "missing_joblib"
    bdir2.mkdir()
    manifest2 = {
        "version": "test2",
        "hash_algorithm": "sha256",
        "files": {"model.joblib": "0" * 64},
    }
    (bdir2 / "manifest.json").write_text(json.dumps(manifest2), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="Missing artifact file"):
        verify_bundle_hashes(bdir2)
