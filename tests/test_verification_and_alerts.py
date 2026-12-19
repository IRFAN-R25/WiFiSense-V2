"""Unit tests for Phase 5 Stage 1, Stage 2, Decision engine, AlertManager, and ablation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from backend.alerts.manager import (
    AlertManager,
    ExternalNotificationStatus,
    ReviewStatus,
)
from backend.features.config import FeatureConfig
from backend.hardware.models import DataSourceType
from backend.preprocessing.config import PreprocessingConfig
from backend.verification.ablation import (
    generate_continuous_stream,
    run_stream_verification,
    select_thresholds_on_selection_streams,
)
from backend.verification.config import (
    REQUIRED_ALERT_TEXT,
    AlertConfig,
    DecisionConfig,
    Stage1Config,
    Stage2Config,
    VerificationConfig,
)
from backend.verification.decision import (
    CONFIDENCE_DISCLAIMER,
    ConfidenceCategory,
    DecisionEngine,
    calibrate_confidence_bands,
)
from backend.verification.stage1 import Stage1CandidateDetector, Stage1Input
from backend.verification.stage2 import Stage2Verifier


def _s1_in(
    idx: int,
    pred: str = "walking",
    conf: float = 0.85,
    avail: list[str] | None = None,
    q: float = 0.95,
    insuff: bool = False,
    peak_rate: float = 3.0,
    post_pre: float = 1.0,
    peak_post_e: float = 1.0,
    mean_diff: float = 1.5,
) -> Stage1Input:
    t0 = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=idx * 0.5)
    return Stage1Input(
        window_id=f"w_{idx:03d}",
        timestamp_utc=t0,
        predicted_class=pred,
        calibrated_confidence=conf,
        available_classes=avail if avail is not None else [],
        quality_score=q,
        insufficient_quality=insuff,
        peak_change_rate=peak_rate,
        post_to_pre_activity_ratio=post_pre,
        peak_to_post_energy_ratio=peak_post_e,
        mean_abs_diff=mean_diff,
    )


def test_stage1_reason_codes_and_insufficient_quality_never_candidate() -> None:
    det = Stage1CandidateDetector(Stage1Config(min_peak_change_rate=20.0))

    # Poor quality even with high fall_like confidence NEVER becomes a candidate
    poor = _s1_in(
        0,
        pred="fall_like",
        conf=0.99,
        avail=["walking", "fall_like"],
        q=0.25,
        insuff=True,
        peak_rate=50.0,
        post_pre=0.1,
    )
    res_poor = det.evaluate(poor)
    assert res_poor.status == "UNCERTAIN"
    assert res_poor.reason_code == "insufficient_signal_quality"
    assert res_poor.signal_status == "insufficient signal quality"
    assert res_poor.classifier_rule_status == "UNTESTED ON REAL FALLS"

    # Classifier-assisted candidate
    cand_cls = det.evaluate(
        _s1_in(1, pred="fall_like", conf=0.80, avail=["walking", "fall_like"])
    )
    assert cand_cls.status == "CANDIDATE"
    assert cand_cls.reason_code == "classifier_fall_like_candidate"
    assert cand_cls.active_rule == "classifier_assisted"

    # Low-confidence fall_like -> UNCERTAIN
    low_cls = det.evaluate(
        _s1_in(2, pred="fall_like", conf=0.40, avail=["walking", "fall_like"])
    )
    assert low_cls.status == "UNCERTAIN"
    assert low_cls.reason_code == "low_confidence_fall_like"

    # Signal-only fallback when fall_like is absent
    cand_sig = det.evaluate(
        _s1_in(
            3,
            pred="walking",
            conf=0.85,
            avail=["empty", "standing", "walking"],
            peak_rate=25.0,
            post_pre=0.25,
            peak_post_e=12.0,
        )
    )
    assert cand_sig.status == "CANDIDATE"
    assert cand_sig.reason_code == "signal_only_transient_candidate"
    assert cand_sig.active_rule == "signal_only"

    # Normal window
    norm = det.evaluate(_s1_in(4, pred="walking", avail=["walking", "fall_like"]))
    assert norm.status == "NONE"
    assert norm.reason_code == "normal_activity_none"


def test_stage2_rejects_single_noisy_window_handles_disconnect_and_cooldown() -> None:
    s1 = Stage1CandidateDetector(Stage1Config(min_peak_change_rate=20.0))
    s2 = Stage2Verifier(
        Stage2Config(
            follow_window_count=3,
            min_consistent_windows=2,
            max_post_event_activity=0.6,
            min_post_reduction_ratio=0.4,
            cooldown_seconds=10.0,
        )
    )

    # Single noisy spike followed by vigorous normal walking -> MUST BE REJECTED
    w_noise = _s1_in(0, peak_rate=30.0, post_pre=0.2, mean_diff=2.0)
    assert s2.step(w_noise, s1.evaluate(w_noise)) is None
    for i in (1, 2):
        w_walk = _s1_in(i, mean_diff=2.1)
        assert s2.step(w_walk, s1.evaluate(w_walk)) is None
    res_noise = s2.step(_s1_in(3, mean_diff=2.2), s1.evaluate(_s1_in(3, mean_diff=2.2)))
    assert res_noise is not None
    assert res_noise.status == "REJECTED"

    # Mid-event disconnection -> UNCERTAIN, no alert
    w_cand = _s1_in(10, peak_rate=30.0, post_pre=0.2, mean_diff=2.0)
    s2.step(w_cand, s1.evaluate(w_cand))
    s2.step(_s1_in(11, mean_diff=0.2), s1.evaluate(_s1_in(11, mean_diff=0.2)))
    disc_res = s2.handle_disconnect()
    assert disc_res is not None
    assert disc_res.status == "UNCERTAIN"

    # Valid event -> VERIFIED_SUSPECTED
    w_ev1 = _s1_in(20, peak_rate=30.0, post_pre=0.2, mean_diff=2.0)
    s2.step(w_ev1, s1.evaluate(w_ev1))
    for i in (21, 22):
        s2.step(_s1_in(i, mean_diff=0.2), s1.evaluate(_s1_in(i, mean_diff=0.2)))
    res_ok = s2.step(_s1_in(23, mean_diff=0.2), s1.evaluate(_s1_in(23, mean_diff=0.2)))
    assert res_ok is not None
    assert res_ok.status == "VERIFIED_SUSPECTED"

    # Second event 4 seconds later (< cooldown 10s) -> REJECTED by cooldown
    w_ev2 = _s1_in(28, peak_rate=30.0, post_pre=0.2, mean_diff=2.0)
    s2.step(w_ev2, s1.evaluate(w_ev2))
    for i in (29, 30):
        s2.step(_s1_in(i, mean_diff=0.2), s1.evaluate(_s1_in(i, mean_diff=0.2)))
    res_cool = s2.step(_s1_in(31, mean_diff=0.2), s1.evaluate(_s1_in(31, mean_diff=0.2)))
    assert res_cool is not None
    assert res_cool.status == "REJECTED"
    assert res_cool.evidence["cooldown"]["passed"] is False


def test_decision_engine_produces_all_four_confidence_categories_and_calibration() -> None:
    cal_cfg = calibrate_confidence_bands(
        val_confidences=[0.42, 0.51, 0.62, 0.72, 0.88, 0.94],
        val_correct=[False, False, False, True, True, True],
    )
    assert cal_cfg.low_max < cal_cfg.moderate_max
    engine = DecisionEngine(cal_cfg)
    s1 = Stage1CandidateDetector(Stage1Config())

    mid_moderate = 0.5 * (cal_cfg.low_max + cal_cfg.moderate_max)
    cases = [
        (_s1_in(0, conf=0.35, q=0.95, insuff=False), ConfidenceCategory.LOW, "uncertain"),
        (_s1_in(1, conf=mid_moderate, q=0.95, insuff=False), ConfidenceCategory.MODERATE, "normal"),
        (_s1_in(2, conf=0.96, q=0.95, insuff=False), ConfidenceCategory.HIGH, "normal"),
        (_s1_in(3, conf=0.99, q=0.20, insuff=True), ConfidenceCategory.INSUFFICIENT_SIGNAL_QUALITY, "uncertain"),
    ]
    seen_cats = set()
    for inp, expected_cat, expected_dec in cases:
        out = engine.decide(inp, s1.evaluate(inp))
        assert out.confidence_category == expected_cat
        assert out.final_decision == expected_dec
        assert out.confidence_disclaimer == CONFIDENCE_DISCLAIMER
        seen_cats.add(out.confidence_category)

    assert len(seen_cats) == 4


def test_alert_manager_wording_suppression_reviews_and_external_pending() -> None:
    with pytest.raises(ValidationError):
        AlertConfig(alert_text="Patient fell and may be injured")

    mgr = AlertManager(AlertConfig(duplicate_suppression_seconds=30.0))
    t0 = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)

    r1 = mgr.raise_alert(
        event_timestamp_utc=t0,
        predicted_activity="suspected_fall",
        confidence_score=0.88,
        confidence_category=ConfidenceCategory.HIGH,
        signal_quality=0.95,
        verification_evidence={"consistent": True},
        source_type=DataSourceType.SIMULATED,
        model_version="v_test",
    )
    assert r1.raised is True and r1.alert is not None
    assert r1.alert.alert_text == REQUIRED_ALERT_TEXT
    assert r1.alert.review_status == ReviewStatus.NOT_REVIEWED
    assert r1.alert.external_notification_status == ExternalNotificationStatus.DISABLED_PENDING

    # Duplicate 10s later -> suppressed
    r2 = mgr.raise_alert(
        event_timestamp_utc=t0 + timedelta(seconds=10),
        predicted_activity="suspected_fall",
        confidence_score=0.90,
        confidence_category=ConfidenceCategory.HIGH,
        signal_quality=0.95,
        verification_evidence={},
        source_type=DataSourceType.SIMULATED,
        model_version="v_test",
    )
    assert r2.raised is False and r2.suppressed_as_duplicate is True
    assert mgr.suppressed_count == 1

    # Acknowledge & review transitions
    ack = mgr.acknowledge_alert(r1.alert.alert_id, actor="caregiver_1")
    assert ack.acknowledged is True
    rev1 = mgr.review_alert(r1.alert.alert_id, ReviewStatus.FALSE_ALARM, notes="Dropped book")
    assert rev1.review_status == ReviewStatus.FALSE_ALARM
    rev2 = mgr.review_alert(r1.alert.alert_id, ReviewStatus.CONFIRMED)
    assert rev2.review_status == ReviewStatus.CONFIRMED


def test_ablation_selection_separation_and_reproducibility() -> None:
    pre_cfg = PreprocessingConfig.from_yaml("config/default_config.yaml")
    feat_cfg = FeatureConfig.from_yaml("config/default_config.yaml")
    ver_cfg = VerificationConfig.from_yaml("config/default_config.yaml")
    alert_cfg = AlertConfig.from_yaml("config/default_config.yaml")

    selection_seeds = [11]
    reporting_seeds = [101]
    assert set(selection_seeds).isdisjoint(set(reporting_seeds))

    tuned_1, sweep_1 = select_thresholds_on_selection_streams(
        selection_seeds, pre_cfg, feat_cfg, ver_cfg, alert_cfg
    )
    tuned_2, sweep_2 = select_thresholds_on_selection_streams(
        selection_seeds, pre_cfg, feat_cfg, ver_cfg, alert_cfg
    )
    assert tuned_1 == tuned_2
    assert sweep_1 == sweep_2

    frames, events = generate_continuous_stream(seed=reporting_seeds[0])
    m1, d1 = run_stream_verification(
        frames, events, pre_cfg, feat_cfg, tuned_1, alert_cfg, use_stage2=True, session_id="rep1"
    )
    m2, d2 = run_stream_verification(
        frames, events, pre_cfg, feat_cfg, tuned_1, alert_cfg, use_stage2=True, session_id="rep1"
    )
    assert m1 == m2
    assert d1 == d2
    assert m1.source_type == DataSourceType.SIMULATED.value
