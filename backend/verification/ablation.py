"""Continuous stream generator and Stage 1 vs Stage 1+2 ablation evaluation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from backend.alerts.manager import AlertManager
from backend.features.config import FeatureConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.hardware.models import CSIFrame, DataSourceType
from backend.models.baseline import TrainedBaselineModel
from backend.preprocessing.config import PreprocessingConfig
from backend.preprocessing.pipeline import CSIPreprocessor
from backend.verification.config import AlertConfig, VerificationConfig
from backend.verification.decision import DecisionEngine
from backend.verification.stage1 import Stage1CandidateDetector, Stage1Input
from backend.verification.stage2 import Stage2Verifier

ABLATION_PENDING_STATEMENT = (
    "Software behaviour verification on SIMULATED/replayed data. Real false-alarm reduction: PENDING."
)

SIMULATED_CIRCULARITY_NOTE = (
    "Simulated fall-like streams are generated using the same physical assumptions (sharp "
    "amplitude transient followed by reduced movement) used to design the Stage 1 and Stage 2 "
    "detector. Therefore, simulated recall or false-alarm reduction is expected by construction "
    "and cannot be generalised as evidence of real-world performance."
)


@dataclass
class FallEventInterval:
    """Ground-truth scripted fall-like event interval inside a SIMULATED stream."""

    event_id: str
    start_s: float
    end_s: float


class AblationConfigMetrics(BaseModel):
    """Event-level metrics for one verification configuration."""

    config_name: str
    source_type: str
    total_hours: float
    total_events: int
    detected_events: int
    event_recall: Optional[float]
    false_alarms: int
    false_alarms_per_hour: float
    mean_detection_delay_s: Optional[float]
    suppressed_duplicates: int
    active_stage1_rule: str


class SensitivityPoint(BaseModel):
    """Single point in the Stage 1 / Stage 2 threshold sensitivity sweep."""

    min_peak_change_rate: float
    max_post_event_activity: float
    event_recall: Optional[float]
    false_alarms_per_hour: float
    suppressed_duplicates: int


class AblationReport(BaseModel):
    """Complete Phase 5 with-and-without Stage 2 ablation report."""

    pending_statement: str = ABLATION_PENDING_STATEMENT
    circularity_disclaimer: str = SIMULATED_CIRCULARITY_NOTE
    selection_seeds: list[int]
    reporting_seeds: list[int]
    selected_thresholds: dict[str, float]
    simulated_results: list[AblationConfigMetrics]
    public_dataset_replay_results: list[AblationConfigMetrics]
    sensitivity_sweep: list[SensitivityPoint]


def generate_continuous_stream(
    seed: int,
    duration_seconds: float = 180.0,
    sample_rate_hz: float = 100.0,
    num_subcarriers: int = 20,
) -> tuple[list[CSIFrame], list[FallEventInterval]]:
    """Generate a deterministic SIMULATED continuous CSI stream with confusing events.

    Includes normal walking/standing, sitting_down_fast, bending, object_dropped,
    other_person_moving, a single-window noise burst, a packet-loss dropout, and
    scripted fall_like events. Strictly tagged SIMULATED.
    """
    rng = random.Random(seed)
    n_frames = int(round(duration_seconds * sample_rate_hz))
    t0 = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)

    # Fixed schedule layout across the stream (jittered slightly by seed)
    fall_times = [25.0 + rng.uniform(-2.0, 2.0), 115.0 + rng.uniform(-2.0, 2.0)]
    sit_fast_t = 48.0 + rng.uniform(-1.5, 1.5)
    bend_t = 68.0 + rng.uniform(-1.5, 1.5)
    drop_obj_t = 88.0 + rng.uniform(-1.5, 1.5)
    other_person_t = (138.0, 152.0)
    noise_burst_t = 160.0
    loss_interval = (98.0, 98.45)  # 450 ms packet loss -> triggers insufficient_quality

    fall_intervals = [
        FallEventInterval(event_id=f"sim_fall_{seed}_{idx}", start_s=ft, end_s=ft + 1.5)
        for idx, ft in enumerate(fall_times)
    ]

    frames: list[CSIFrame] = []
    k_vec = np.arange(num_subcarriers, dtype=float)
    base_profile = 18.0 + 3.0 * np.sin(2.0 * np.pi * k_vec / num_subcarriers)
    spatial_weights = np.cos(0.15 * k_vec) + 1.2

    for i in range(n_frames):
        t = i / sample_rate_hz
        if loss_interval[0] <= t <= loss_interval[1]:
            continue

        # Default normal background activity (walking / standing)
        label = "walking" if (int(t // 15) % 2 == 0) else "standing"
        amp_mod = 1.1 if label == "walking" else 0.15
        dyn = amp_mod * math.sin(2.0 * np.pi * 1.8 * t)

        # Confusing event 1: sitting down fast (moderate transient then brief recovery wiggle)
        if sit_fast_t <= t <= sit_fast_t + 3.5:
            label = "sitting"
            dt_e = t - sit_fast_t
            if dt_e < 0.8:
                dyn += 5.5 * math.exp(-((dt_e - 0.35) ** 2) / 0.03)
            else:
                dyn += 1.8 * math.sin(2.0 * np.pi * 2.2 * dt_e)

        # Confusing event 2: bending down & standing back up (double peak, no stillness)
        if bend_t <= t <= bend_t + 3.0:
            label = "other_normal"
            dt_e = t - bend_t
            dyn += 4.5 * math.sin(math.pi * dt_e / 1.5)

        # Confusing event 3: object dropped while walking continues immediately after
        if drop_obj_t <= t <= drop_obj_t + 2.5:
            label = "other_normal"
            dt_e = t - drop_obj_t
            dyn += 8.5 * math.exp(-((dt_e - 0.20) ** 2) / 0.005) + 1.6 * math.sin(
                2.0 * np.pi * 2.5 * dt_e
            )

        # Confusing event 4: another person moving continuously
        if other_person_t[0] <= t <= other_person_t[1]:
            label = "other_normal"
            dyn += 2.6 * math.sin(2.0 * np.pi * 2.4 * t)

        # Scripted fall-like event: sharp transient (~0.6s) followed by ~4.0s quiet settled state
        for ft in fall_times:
            if ft <= t <= ft + 5.5:
                label = "fall_like"
                dt_e = t - ft
                if dt_e <= 0.7:
                    dyn = 13.0 * math.exp(-((dt_e - 0.35) ** 2) / 0.015)
                else:
                    dyn = 0.06 * math.sin(2.0 * np.pi * 0.6 * dt_e)

        # Isolated single-window noise burst (very brief 0.25s high-frequency spike)
        if noise_burst_t <= t <= noise_burst_t + 0.25:
            dyn += 14.0 * math.sin(2.0 * np.pi * 12.0 * t)

        noise = np.array([rng.gauss(0.0, 0.22) for _ in range(num_subcarriers)])
        amps = np.maximum(0.2, base_profile + dyn * spatial_weights + noise)

        frames.append(
            CSIFrame(
                timestamp_utc=t0 + timedelta(seconds=t),
                seq_id=i,
                device_id="sim_rx_01",
                tx_device_id="sim_tx_01",
                source_type=DataSourceType.SIMULATED,
                source_name="continuous_ablation_sim",
                amplitudes=[round(float(x), 4) for x in amps],
                channel=6,
                bandwidth_mhz=20,
                activity_label=label,
            )
        )

    return frames, fall_intervals


def run_stream_verification(
    frames: Sequence[CSIFrame],
    fall_events: Sequence[FallEventInterval],
    pre_cfg: PreprocessingConfig,
    feat_cfg: FeatureConfig,
    ver_cfg: VerificationConfig,
    alert_cfg: AlertConfig,
    use_stage2: bool,
    session_id: str,
    model: Optional[TrainedBaselineModel] = None,
    model_version: str = "signal_only_v1",
) -> tuple[AblationConfigMetrics, list[Any]]:
    """Run preprocessing -> features -> Stage 1 (+ optional Stage 2) -> AlertManager on a stream."""
    preproc = CSIPreprocessor(pre_cfg)
    extractor = CSIFeatureExtractor(feat_cfg)
    sess = preproc.process(frames, session_id=session_id)
    feat_df, _ = extractor.extract_table(sess.windows)

    if feat_df.empty:
        raise ValueError(f"No windows extracted from stream {session_id}.")

    # Optional model predictions (if compatible model provided; otherwise signal-only mode)
    pred_classes = ["unknown"] * len(feat_df)
    pred_confs = [0.0] * len(feat_df)
    avail_classes: list[str] = []
    if model is not None:
        avail_classes = model.classes
        preds, _, _, _ = model.predict_dataframe(feat_df)
        pred_classes = [p.predicted_label for p in preds]
        pred_confs = [p.max_confidence for p in preds]

    s1 = Stage1CandidateDetector(ver_cfg.stage1)
    s2 = Stage2Verifier(ver_cfg.stage2)
    dec_engine = DecisionEngine(ver_cfg.decision)
    alert_mgr = AlertManager(alert_cfg)

    decisions = []
    active_rule = s1.resolve_active_rule(avail_classes)
    stream_start = sess.windows[0].start_time_utc
    stream_end = sess.windows[-1].end_time_utc
    total_hours = max((stream_end - stream_start).total_seconds() / 3600.0, 1e-6)

    for idx, row in feat_df.iterrows():
        win = sess.windows[idx]
        s1_in = Stage1Input(
            window_id=win.window_id,
            timestamp_utc=win.end_time_utc,
            predicted_class=pred_classes[idx],
            calibrated_confidence=pred_confs[idx],
            available_classes=avail_classes,
            quality_score=float(row["quality_score"]),
            insufficient_quality=bool(row["insufficient_quality"]),
            peak_change_rate=(
                float(row["peak_change_rate"])
                if np.isfinite(row["peak_change_rate"])
                else 0.0
            ),
            post_to_pre_activity_ratio=(
                float(row["post_to_pre_activity_ratio"])
                if np.isfinite(row["post_to_pre_activity_ratio"])
                else 1.0
            ),
            peak_to_post_energy_ratio=(
                float(row["peak_to_post_energy_ratio"])
                if np.isfinite(row["peak_to_post_energy_ratio"])
                else 1.0
            ),
            mean_abs_diff=(
                float(row["mean_abs_diff"])
                if np.isfinite(row["mean_abs_diff"])
                else 0.0
            ),
        )
        s1_res = s1.evaluate(s1_in)

        if use_stage2:
            s2_res = s2.step(s1_in, s1_res)
            dec = dec_engine.decide(
                s1_in, s1_res, stage2_result=s2_res, is_tracking=s2.is_tracking
            )
            decisions.append(dec)
            if s2_res is not None and s2_res.status == "VERIFIED_SUSPECTED":
                alert_mgr.raise_alert(
                    event_timestamp_utc=s2_res.resolved_at_utc,
                    predicted_activity=dec.predicted_activity,
                    confidence_score=dec.confidence_score,
                    confidence_category=dec.confidence_category,
                    signal_quality=dec.signal_quality,
                    verification_evidence={
                        "stage1_rule": s1_res.active_rule,
                        "stage2": s2_res.evidence,
                    },
                    source_type=win.source_type,
                    model_version=model_version,
                )
        else:
            # Stage 1 only ablation baseline
            dec = dec_engine.decide(s1_in, s1_res, stage2_result=None, is_tracking=False)
            decisions.append(dec)
            if s1_res.status == "CANDIDATE":
                alert_mgr.raise_alert(
                    event_timestamp_utc=s1_in.timestamp_utc,
                    predicted_activity="suspected_fall",
                    confidence_score=dec.confidence_score,
                    confidence_category=dec.confidence_category,
                    signal_quality=dec.signal_quality,
                    verification_evidence={"stage1_only": s1_res.evidence},
                    source_type=win.source_type,
                    model_version=model_version,
                )

    # Match raised alerts against ground-truth fall intervals
    matched_events: set[str] = set()
    delays: list[float] = []
    false_alarms = 0

    for alt in alert_mgr.alerts:
        rel_t = (alt.created_at_utc - frames[0].timestamp_utc).total_seconds()
        matched = False
        for ev in fall_events:
            if (ev.start_s - 0.5) <= rel_t <= (ev.end_s + 4.5):
                matched = True
                if ev.event_id not in matched_events:
                    matched_events.add(ev.event_id)
                    delays.append(max(0.0, rel_t - ev.start_s))
                break
        if not matched:
            false_alarms += 1

    total_events = len(fall_events)
    recall = (len(matched_events) / total_events) if total_events > 0 else None
    mean_delay = (sum(delays) / len(delays)) if delays else None

    metrics = AblationConfigMetrics(
        config_name="Stage 1 + Stage 2" if use_stage2 else "Stage 1 only",
        source_type=frames[0].source_type.value,
        total_hours=round(total_hours, 4),
        total_events=total_events,
        detected_events=len(matched_events),
        event_recall=round(recall, 4) if recall is not None else None,
        false_alarms=false_alarms,
        false_alarms_per_hour=round(false_alarms / total_hours, 2),
        mean_detection_delay_s=round(mean_delay, 3) if mean_delay is not None else None,
        suppressed_duplicates=alert_mgr.suppressed_count,
        active_stage1_rule=active_rule,
    )
    return metrics, decisions


def select_thresholds_on_selection_streams(
    selection_seeds: Sequence[int],
    pre_cfg: PreprocessingConfig,
    feat_cfg: FeatureConfig,
    base_ver_cfg: VerificationConfig,
    alert_cfg: AlertConfig,
) -> tuple[VerificationConfig, list[SensitivityPoint]]:
    """Tune Stage 1 & Stage 2 thresholds ONLY on dedicated selection streams."""
    selection_streams = [generate_continuous_stream(seed=s) for s in selection_seeds]
    peak_candidates = [35.0, 55.0, 75.0]
    post_act_candidates = [0.25, 0.40, 0.60]

    sweep: list[SensitivityPoint] = []
    best_cfg = base_ver_cfg
    best_obj = -1e9

    for p_rate in peak_candidates:
        for max_post in post_act_candidates:
            cand_cfg = base_ver_cfg.model_copy(
                update={
                    "stage1": base_ver_cfg.stage1.model_copy(
                        update={"min_peak_change_rate": p_rate}
                    ),
                    "stage2": base_ver_cfg.stage2.model_copy(
                        update={"max_post_event_activity": max_post}
                    ),
                }
            )
            tot_ev = 0
            det_ev = 0
            tot_fa = 0
            tot_hr = 0.0
            tot_sup = 0
            for idx, (frames, events) in enumerate(selection_streams):
                m, _ = run_stream_verification(
                    frames=frames,
                    fall_events=events,
                    pre_cfg=pre_cfg,
                    feat_cfg=feat_cfg,
                    ver_cfg=cand_cfg,
                    alert_cfg=alert_cfg,
                    use_stage2=True,
                    session_id=f"sel_{idx}",
                )
                tot_ev += m.total_events
                det_ev += m.detected_events
                tot_fa += m.false_alarms
                tot_hr += m.total_hours
                tot_sup += m.suppressed_duplicates

            recall = det_ev / tot_ev if tot_ev > 0 else 0.0
            fa_hr = tot_fa / max(tot_hr, 1e-6)
            sweep.append(
                SensitivityPoint(
                    min_peak_change_rate=p_rate,
                    max_post_event_activity=max_post,
                    event_recall=round(recall, 4),
                    false_alarms_per_hour=round(fa_hr, 2),
                    suppressed_duplicates=tot_sup,
                )
            )
            obj = recall - 0.005 * fa_hr
            if obj > best_obj:
                best_obj = obj
                best_cfg = cand_cfg

    return best_cfg, sweep
