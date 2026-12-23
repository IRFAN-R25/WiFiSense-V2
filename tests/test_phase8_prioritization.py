"""Phase 8 tests: intelligent post-fall alert prioritization and brief-spike filtering."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from backend.verification.activity_timeline import build_activity_timeline


def _recs(specs: list[tuple[float, bool]]) -> tuple[datetime, list[dict]]:
    t0 = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
    return t0, [
        {
            "window_id": f"w{i:04d}",
            "timestamp_utc": t0 + timedelta(seconds=i * 0.5),
            "predicted_class": "unknown",
            "confidence_score": 0.0,
            "mean_abs_diff": mad,
            "quality_score": 0.40 if insuff else 0.95,
            "insufficient_quality": insuff,
        }
        for i, (mad, insuff) in enumerate(specs)
    ]


def test_normal_activity_returns_none_priority() -> None:
    t0, recs = _recs([(0.13, False)] * 10)
    _, pf = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids=set(),
        verified_fall_timestamps=[],
        inactivity_threshold=0.25,
    )
    assert pf.has_suspected_fall is False
    assert pf.alert_priority == "none"
    assert "Normal monitoring" in pf.recommended_action


def test_brief_trailing_spike_is_not_misclassified_as_resumed_movement() -> None:
    # Fall at w0001 -> 2 brief trailing spike windows -> 10 inactivity windows (5.0s)
    specs = (
        [(0.14, False)]  # pre-fall movement
        + [(0.23, False)]  # w0001 suspected fall
        + [(0.18, False), (0.17, False)]  # 2 trailing-edge spike windows (< 3)
        + [(0.08, False)] * 10  # 5.0s inactivity
    )
    t0, recs = _recs(specs)
    entries, pf = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids={"w0001"},
        verified_fall_timestamps=[recs[1]["timestamp_utc"]],
        inactivity_threshold=0.25,
        stride_seconds=0.5,
        prolonged_inactivity_seconds=10.0,
        min_sustained_movement_windows=3,
    )
    assert entries[2].state == "post_fall_transient"
    assert entries[3].state == "post_fall_transient"
    assert pf.post_fall_transient_windows == 2
    assert pf.post_fall_movement_windows == 0
    assert pf.resumed_at_utc is None
    assert pf.status == "inactivity_after_event"
    assert pf.alert_priority == "standard"


def test_fall_with_sustained_resumed_movement_preserves_standard_alert() -> None:
    # Fall -> 6 inactivity windows (3.0s) -> 4 sustained walking windows (2.0s)
    specs = (
        [(0.14, False)]
        + [(0.23, False)]
        + [(0.08, False)] * 6
        + [(0.14, False)] * 4
    )
    t0, recs = _recs(specs)
    entries, pf = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids={"w0001"},
        verified_fall_timestamps=[recs[1]["timestamp_utc"]],
        inactivity_threshold=0.25,
        stride_seconds=0.5,
        prolonged_inactivity_seconds=10.0,
        min_sustained_movement_windows=3,
    )
    assert pf.status == "movement_resumed_after_event"
    assert pf.alert_priority == "standard"
    assert pf.escalated_due_to_prolonged_inactivity is False
    assert pf.alert_preserved is True
    assert pf.resumed_elapsed_s == 4.0
    assert [e.state for e in entries[-4:]] == ["resumed_movement"] * 4
    assert "does not indicate medical recovery" in pf.recommended_action.lower()


def test_fall_with_prolonged_inactivity_escalates_to_high_priority() -> None:
    # Fall -> 22 inactivity windows = 11.0s >= 10.0s research demo threshold
    specs = [(0.14, False)] + [(0.23, False)] + [(0.08, False)] * 22
    t0, recs = _recs(specs)
    _, pf = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids={"w0001"},
        verified_fall_timestamps=[recs[1]["timestamp_utc"]],
        inactivity_threshold=0.25,
        stride_seconds=0.5,
        prolonged_inactivity_seconds=10.0,
        min_sustained_movement_windows=3,
    )
    assert pf.alert_priority == "high_priority"
    assert pf.escalated_due_to_prolonged_inactivity is True
    assert pf.max_contiguous_inactivity_s == 11.0
    assert pf.alert_preserved is True
    assert "HIGH PRIORITY" in pf.recommended_action
    assert "not medically validated" in pf.recommended_action.lower()


def test_incomplete_candidate_and_poor_post_fall_signal_return_uncertain() -> None:
    t0, recs = _recs([(0.14, False)] * 6)
    _, pf_inc = build_activity_timeline(
        window_records=recs,
        t0_utc=t0,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids=set(),
        verified_fall_timestamps=[],
        inactivity_threshold=0.25,
        has_incomplete_candidate=True,
    )
    assert pf_inc.alert_priority == "uncertain"
    assert pf_inc.status == "insufficient_post_fall_data"

    # Verified fall followed mostly by poor-quality windows -> UNCERTAIN
    t1, bad_post = _recs([(0.23, False), (0.08, True), (0.08, True), (0.08, True)])
    _, pf_bad = build_activity_timeline(
        window_records=bad_post,
        t0_utc=t1,
        active_stage1_rule="signal_only",
        compatible_classifier=False,
        verified_fall_window_ids={"w0000"},
        verified_fall_timestamps=[bad_post[0]["timestamp_utc"]],
        inactivity_threshold=0.25,
    )
    assert pf_bad.alert_priority == "uncertain"
    assert pf_bad.status == "insufficient_post_fall_data"
