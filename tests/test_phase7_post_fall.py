"""Phase 7 tests: full recording analysis, activity timeline, and post-fall tracking."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.api.service import PipelineService
from backend.hardware.models import CSIFrame, DataSourceType
from backend.verification.ablation import generate_continuous_stream
from backend.verification.activity_timeline import build_activity_timeline


def _make_window_records(specs: list[tuple[str, float, float, bool]]) -> tuple[datetime, list[dict]]:
    t0 = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
    records = []
    for i, (pred_cls, mad, qual, insuff) in enumerate(specs):
        records.append(
            {
                "window_id": f"w{i:04d}",
                "timestamp_utc": t0 + timedelta(seconds=i * 0.5),
                "predicted_class": pred_cls,
                "confidence_score": 0.72 if pred_cls != "unknown" else 0.0,
                "mean_abs_diff": mad,
                "quality_score": qual,
                "insufficient_quality": insuff,
            }
        )
    return t0, records


def test_signal_only_mode_never_invents_activity_labels() -> None:
    t0, recs = _make_window_records(
        [
            ("walking", 0.45, 0.95, False),
            ("sitting", 0.10, 0.95, False),
            ("standing", 0.08, 0.40, True),
        ]
    )
    entries, pf = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids=set(),
        verified_fall_timestamps=[],
        inactivity_threshold=0.25,
    )
    assert [e.state for e in entries] == ["movement", "inactivity", "unknown"]
    for e in entries:
        assert e.state not in {"walking", "sitting", "standing"}
    assert pf.has_suspected_fall is False
    assert pf.status == "none"


def test_classifier_assisted_displays_supported_labels_only_when_compatible() -> None:
    t0, recs = _make_window_records(
        [
            ("walking", 0.55, 0.95, False),
            ("sitting", 0.20, 0.95, False),
            ("standing", 0.10, 0.95, False),
            ("unknown", 0.40, 0.95, False),
        ]
    )
    entries, pf = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="classifier_assisted",
        compatible_classifier=True,
        verified_fall_window_ids=set(),
        verified_fall_timestamps=[],
        inactivity_threshold=0.25,
    )
    assert [e.state for e in entries] == ["walking", "sitting", "standing", "movement"]
    assert pf.has_suspected_fall is False


def test_fall_then_inactivity_then_resumed_movement_preserves_alert() -> None:
    t0, recs = _make_window_records(
        [
            ("unknown", 0.50, 0.95, False),  # pre-fall movement
            ("unknown", 0.80, 0.95, False),  # w0001 verified suspected fall
            ("unknown", 0.10, 0.95, False),  # post-fall inactivity
            ("unknown", 0.12, 0.95, False),  # post-fall inactivity
            ("unknown", 0.45, 0.95, False),  # resumed movement
            ("unknown", 0.60, 0.95, False),  # resumed movement
        ]
    )
    entries, pf = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids={"w0001"},
        verified_fall_timestamps=[recs[1]["timestamp_utc"]],
        inactivity_threshold=0.25,
        stride_seconds=0.5,
        min_sustained_movement_windows=2,
    )
    states = [e.state for e in entries]
    assert states == [
        "movement",
        "suspected_fall",
        "post_fall_inactivity",
        "post_fall_inactivity",
        "resumed_movement",
        "resumed_movement",
    ]
    assert pf.has_suspected_fall is True
    assert pf.status == "movement_resumed_after_event"
    assert pf.inactivity_duration_s == 1.0
    assert pf.resumed_elapsed_s == 2.0
    assert pf.alert_preserved is True
    assert "does not clear existing alerts" in pf.note
    assert "recovery" in pf.note.lower()


def test_fall_followed_only_by_inactivity() -> None:
    t0, recs = _make_window_records(
        [
            ("unknown", 0.80, 0.95, False),
            ("unknown", 0.10, 0.95, False),
            ("unknown", 0.12, 0.95, False),
        ]
    )
    _, pf = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids={"w0000"},
        verified_fall_timestamps=[recs[0]["timestamp_utc"]],
        inactivity_threshold=0.25,
        stride_seconds=0.5,
    )
    assert pf.status == "inactivity_after_event"
    assert pf.resumed_at_utc is None
    assert pf.inactivity_duration_s == 1.0


def test_full_recording_replay_does_not_silently_truncate_past_3600_frames(tmp_path: Path) -> None:
    svc = PipelineService(
        db_path=tmp_path / "full.db",
        models_dir=tmp_path / "models",
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    frames, _ = generate_continuous_stream(seed=101, duration_seconds=45.0, sample_rate_hz=100.0)
    assert len(frames) == 4500

    rec_path = tmp_path / "datasets" / "recordings" / "full_4500.jsonl"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    with rec_path.open("w", encoding="utf-8") as fh:
        for fr in frames:
            fh.write(fr.model_dump_json() + "\n")

    snap = svc.replay_file(rec_path, source_type=DataSourceType.SIMULATED)
    assert snap["frames_total"] == 4500
    assert snap["truncated"] is False
    assert len(snap["activity_timeline"]) == len(snap["decisions"])
    assert snap["post_fall_status"] is not None
    assert snap["post_fall_status"]["has_suspected_fall"] is True
    assert snap["post_fall_status"]["alert_preserved"] is True


def test_incomplete_and_invalid_recordings_do_not_report_false_post_fall_state(tmp_path: Path) -> None:
    svc = PipelineService(
        db_path=tmp_path / "inc.db",
        models_dir=tmp_path / "models",
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    frames, _ = generate_continuous_stream(seed=101, duration_seconds=45.0, sample_rate_hz=100.0)
    snap = svc.run_replay_pipeline(
        frames=frames[:2680],
        session_id="inc_post_fall",
        source_type=DataSourceType.SIMULATED,
        source_name="incomplete_sim",
        device_id="sim_rx_01",
        is_replay=True,
        validation_passed=True,
    )
    assert snap["alerts_raised"] == []
    assert snap["post_fall_status"]["has_suspected_fall"] is False
    assert snap["post_fall_status"]["status"] == "insufficient_post_fall_data"
    assert snap["post_fall_status"]["alert_priority"] == "uncertain"

    bad_frames = [
        CSIFrame(
            timestamp_utc=datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc) - timedelta(milliseconds=i * 10),
            seq_id=i,
            device_id="sim_rx_01",
            source_type=DataSourceType.SIMULATED,
            source_name="bad_ts",
            amplitudes=[10.0] * 16,
        )
        for i in range(25)
    ]
    bad_path = tmp_path / "datasets" / "recordings" / "bad.jsonl"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_text("\n".join(f.model_dump_json() for f in bad_frames), encoding="utf-8")
    with pytest.raises(ValueError, match="failed CSI validation"):
        svc.replay_file(bad_path, source_type=DataSourceType.SIMULATED)


def test_independent_uniform_walking_and_inactivity_fixtures() -> None:
    # Uniform walking (mean_abs_diff ~ 0.130-0.138) must be classified as movement
    t0, walk_recs = _make_window_records(
        [("unknown", 0.130 + (i % 4) * 0.002, 0.95, False) for i in range(12)]
    )
    walk_entries, walk_pf = build_activity_timeline(
        window_records=walk_recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids=set(),
        verified_fall_timestamps=[],
        inactivity_threshold=0.25,
    )
    assert all(e.state == "movement" for e in walk_entries)
    assert walk_pf.status == "none"

    # Uniform stillness (mean_abs_diff ~ 0.078-0.085) must be classified as inactivity
    t1, still_recs = _make_window_records(
        [("unknown", 0.078 + (i % 4) * 0.002, 0.95, False) for i in range(12)]
    )
    still_entries, still_pf = build_activity_timeline(
        window_records=still_recs,
        t0_utc=t1,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids=set(),
        verified_fall_timestamps=[],
        inactivity_threshold=0.25,
    )
    assert all(e.state == "inactivity" for e in still_entries)
    assert still_pf.status == "none"


def test_fall_then_walking_continuous_stream_detects_resumed_movement(tmp_path: Path) -> None:
    svc = PipelineService(
        db_path=tmp_path / "ftw.db",
        models_dir=tmp_path / "models",
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    frames, _ = generate_continuous_stream(seed=101, duration_seconds=45.0, sample_rate_hz=100.0)
    snap = svc.run_replay_pipeline(
        frames=frames,
        session_id="ftw_regression",
        source_type=DataSourceType.SIMULATED,
        source_name="continuous_ablation_sim",
        device_id="sim_rx_01",
        is_replay=True,
        validation_passed=True,
    )
    tl = snap["activity_timeline"]
    pf = snap["post_fall_status"]
    pre_states = [e["state"] for e in tl if not e["is_post_fall"] and not e["is_suspected_fall"]]
    assert "movement" in pre_states
    assert "inactivity" in pre_states
    assert pf["has_suspected_fall"] is True
    assert pf["status"] == "movement_resumed_after_event"
    assert pf["resumed_elapsed_s"] is not None
    assert pf["inactivity_duration_s"] > 0.0
    assert pf["alert_preserved"] is True
    assert len(snap["alerts_raised"]) == 1
