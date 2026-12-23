"""Post-fall activity timeline builder for WiFiSense V2.

Distinguishes:
- Classifier-supported labels (`walking`, `sitting`, `standing`, `other_normal`, `empty`,
  `lying_down`, `fall_like`) ONLY when a compatible classifier produces them with
  sufficient confidence.
- Signal-only coarse states (`movement`, `inactivity`, `unknown`) without inventing
  activity labels when running in `signal_only` mode or when classifier rejects a window.
- Post-fall tracking states (`suspected_fall`, `post_fall_inactivity`, `resumed_movement`)
  which are strictly informational and NEVER clear alerts or imply medical recovery.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

PostFallStatusKind = Literal[
    "none",
    "inactivity_after_event",
    "movement_resumed_after_event",
    "insufficient_post_fall_data",
]

ActivityState = Literal[
    "movement",
    "inactivity",
    "unknown",
    "suspected_fall",
    "post_fall_inactivity",
    "resumed_movement",
    "walking",
    "sitting",
    "standing",
    "lying_down",
    "other_normal",
    "empty",
    "fall_like",
]

SUPPORTED_CLASSIFIER_LABELS = {
    "walking",
    "sitting",
    "standing",
    "lying_down",
    "other_normal",
    "empty",
    "fall_like",
}

POST_FALL_DISCLAIMER = (
    "Post-fall movement status is informational only. It does not clear existing alerts "
    "or indicate medical condition or recovery."
)


class ActivityTimelineEntry(BaseModel):
    """Single timestamped window entry in the activity timeline."""

    window_id: str
    timestamp_utc: datetime
    elapsed_s: float
    state: ActivityState
    display_label: str
    source_mode: Literal["classifier_assisted", "signal_only"]
    mean_abs_diff: float
    quality_score: float
    confidence_score: float = 0.0
    is_suspected_fall: bool = False
    is_post_fall: bool = False


class PostFallStatus(BaseModel):
    """Separate post-fall movement summary (never clears alerts or claims recovery)."""

    has_suspected_fall: bool = False
    status: PostFallStatusKind = "none"
    suspected_fall_at_utc: Optional[datetime] = None
    suspected_fall_elapsed_s: Optional[float] = None
    resumed_at_utc: Optional[datetime] = None
    resumed_elapsed_s: Optional[float] = None
    inactivity_duration_s: float = 0.0
    post_fall_windows: int = 0
    post_fall_movement_windows: int = 0
    post_fall_inactivity_windows: int = 0
    alert_preserved: bool = False
    note: str = POST_FALL_DISCLAIMER


def _resolve_movement_threshold(
    window_records: Sequence[dict[str, Any]],
    fallback_threshold: float,
    adaptive: bool,
    uniform_activity_floor: float = 0.11,
) -> float:
    """Compute a data-driven movement vs. inactivity threshold without hardcoded timestamps.

    When a recording contains both quiet and active segments (`p80 >= 1.35 * p20`), place
    the threshold just above the quiet baseline (`min(fallback_threshold, p20 * 1.35)`).
    When a recording is relatively uniform, distinguish sustained walking from stillness
    using `min(fallback_threshold, uniform_activity_floor)`.
    """
    if not adaptive:
        return fallback_threshold
    valid_mads = sorted(
        float(r.get("mean_abs_diff", 0.0))
        for r in window_records
        if not bool(r.get("insufficient_quality", False))
    )
    if len(valid_mads) < 4:
        return fallback_threshold
    p20 = valid_mads[int(0.20 * (len(valid_mads) - 1))]
    p80 = valid_mads[int(0.80 * (len(valid_mads) - 1))]
    if p20 > 1e-6 and (p80 / p20) >= 1.35:
        return min(fallback_threshold, max(p20 * 1.35, p20 + 0.015))
    return min(fallback_threshold, uniform_activity_floor)


def build_activity_timeline(
    *,
    window_records: Sequence[dict[str, Any]],
    t0_utc: datetime,
    active_stage1_rule: Literal["classifier_assisted", "signal_only"],
    compatible_classifier: bool,
    verified_fall_window_ids: set[str],
    verified_fall_timestamps: Sequence[datetime],
    inactivity_threshold: float,
    stride_seconds: float = 0.5,
    adaptive_movement: bool = True,
) -> tuple[list[ActivityTimelineEntry], PostFallStatus]:
    """Build a deterministic, honest timestamped activity timeline and post-fall summary.

    Args:
        window_records: Sequence of dicts containing:
            window_id, timestamp_utc, predicted_class, confidence_score,
            mean_abs_diff, quality_score, insufficient_quality
        t0_utc: Recording start timestamp for relative `elapsed_s`.
        active_stage1_rule: 'classifier_assisted' or 'signal_only'.
        compatible_classifier: True only when a compatible trained model passed checks.
        verified_fall_window_ids: Window IDs where Stage 2 verified a suspected fall.
        verified_fall_timestamps: Resolved timestamps for verified Stage 2 suspected falls.
        inactivity_threshold: Existing Stage 2 `max_post_event_activity` threshold.
        stride_seconds: Window stride duration (used for inactivity duration estimate).
    """
    if not window_records:
        return [], PostFallStatus()

    entries: list[ActivityTimelineEntry] = []
    movement_thr = _resolve_movement_threshold(
        window_records=window_records,
        fallback_threshold=inactivity_threshold,
        adaptive=adaptive_movement,
    )
    fall_seen = False
    fall_ts: Optional[datetime] = None
    fall_elapsed: Optional[float] = None
    resumed_ts: Optional[datetime] = None
    resumed_elapsed: Optional[float] = None
    post_windows = 0
    post_inact_windows = 0
    post_move_windows = 0
    fall_ref_ts = min(verified_fall_timestamps) if verified_fall_timestamps else None

    for rec in window_records:
        wid = str(rec["window_id"])
        ts: datetime = rec["timestamp_utc"]
        elapsed = round(max(0.0, (ts - t0_utc).total_seconds()), 3)
        mad = float(rec.get("mean_abs_diff", 0.0))
        qual = float(rec.get("quality_score", 0.0))
        insuff = bool(rec.get("insufficient_quality", False))
        pred_cls = str(rec.get("predicted_class", "unknown"))
        conf = float(rec.get("confidence_score", 0.0))

        is_fall_win = wid in verified_fall_window_ids or (
            fall_ref_ts is not None and not fall_seen and ts >= fall_ref_ts
        )

        # Determine coarse motion level strictly from resolved movement threshold
        is_low_motion = mad <= movement_thr

        if is_fall_win and not fall_seen:
            fall_seen = True
            fall_ts = ts
            fall_elapsed = elapsed
            entries.append(
                ActivityTimelineEntry(
                    window_id=wid,
                    timestamp_utc=ts,
                    elapsed_s=elapsed,
                    state="suspected_fall",
                    display_label="Suspected fall: human check required",
                    source_mode=active_stage1_rule,
                    mean_abs_diff=round(mad, 4),
                    quality_score=round(qual, 4),
                    confidence_score=round(conf, 4),
                    is_suspected_fall=True,
                    is_post_fall=False,
                )
            )
            continue

        if fall_seen:
            post_windows += 1
            if insuff:
                entries.append(
                    ActivityTimelineEntry(
                        window_id=wid,
                        timestamp_utc=ts,
                        elapsed_s=elapsed,
                        state="unknown",
                        display_label="Unknown (insufficient signal quality)",
                        source_mode=active_stage1_rule,
                        mean_abs_diff=round(mad, 4),
                        quality_score=round(qual, 4),
                        confidence_score=round(conf, 4),
                        is_suspected_fall=False,
                        is_post_fall=True,
                    )
                )
            elif is_low_motion:
                post_inact_windows += 1
                entries.append(
                    ActivityTimelineEntry(
                        window_id=wid,
                        timestamp_utc=ts,
                        elapsed_s=elapsed,
                        state="post_fall_inactivity",
                        display_label="Post-fall inactivity",
                        source_mode=active_stage1_rule,
                        mean_abs_diff=round(mad, 4),
                        quality_score=round(qual, 4),
                        confidence_score=round(conf, 4),
                        is_suspected_fall=False,
                        is_post_fall=True,
                    )
                )
            else:
                post_move_windows += 1
                if resumed_ts is None:
                    resumed_ts = ts
                    resumed_elapsed = elapsed
                # Show classifier label in display text only if compatible & non-unknown
                if compatible_classifier and pred_cls in SUPPORTED_CLASSIFIER_LABELS:
                    label = f"Resumed movement ({pred_cls})"
                else:
                    label = "Resumed movement"
                entries.append(
                    ActivityTimelineEntry(
                        window_id=wid,
                        timestamp_utc=ts,
                        elapsed_s=elapsed,
                        state="resumed_movement",
                        display_label=label,
                        source_mode=active_stage1_rule,
                        mean_abs_diff=round(mad, 4),
                        quality_score=round(qual, 4),
                        confidence_score=round(conf, 4),
                        is_suspected_fall=False,
                        is_post_fall=True,
                    )
                )
            continue

        # Pre-fall / normal recording windows
        if insuff:
            state: ActivityState = "unknown"
            display = "Unknown (insufficient signal quality)"
        elif compatible_classifier and pred_cls in SUPPORTED_CLASSIFIER_LABELS:
            state = pred_cls  # type: ignore[assignment]
            display = pred_cls
        elif is_low_motion:
            state = "inactivity"
            display = "Inactivity"
        else:
            state = "movement"
            display = "Movement"

        entries.append(
            ActivityTimelineEntry(
                window_id=wid,
                timestamp_utc=ts,
                elapsed_s=elapsed,
                state=state,
                display_label=display,
                source_mode=active_stage1_rule,
                mean_abs_diff=round(mad, 4),
                quality_score=round(qual, 4),
                confidence_score=round(conf, 4),
                is_suspected_fall=False,
                is_post_fall=False,
            )
        )

    if not fall_seen:
        return entries, PostFallStatus(has_suspected_fall=False, status="none")

    if post_windows == 0:
        pf_status: PostFallStatusKind = "insufficient_post_fall_data"
    elif post_move_windows > 0:
        pf_status = "movement_resumed_after_event"
    else:
        pf_status = "inactivity_after_event"

    return entries, PostFallStatus(
        has_suspected_fall=True,
        status=pf_status,
        suspected_fall_at_utc=fall_ts,
        suspected_fall_elapsed_s=fall_elapsed,
        resumed_at_utc=resumed_ts,
        resumed_elapsed_s=resumed_elapsed,
        inactivity_duration_s=round(post_inact_windows * stride_seconds, 2),
        post_fall_windows=post_windows,
        post_fall_movement_windows=post_move_windows,
        post_fall_inactivity_windows=post_inact_windows,
        alert_preserved=True,
        note=POST_FALL_DISCLAIMER,
    )
