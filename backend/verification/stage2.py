"""Stage 2 multi-window temporal consistency verification for Wi-FiSense."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.verification.config import Stage2Config
from backend.verification.stage1 import Stage1Input, Stage1Result


class Stage2Result(BaseModel):
    """Final outcome of Stage 2 temporal verification for a tracked candidate."""

    candidate_window_id: str
    candidate_timestamp_utc: datetime
    resolved_at_utc: datetime
    status: Literal["REJECTED", "UNCERTAIN", "VERIFIED_SUSPECTED"]
    detection_delay_seconds: float
    evidence: dict[str, Any] = Field(default_factory=dict)


@dataclass
class _PendingCandidate:
    """In-flight candidate awaiting `follow_window_count` subsequent windows."""

    stage1_input: Stage1Input
    stage1_result: Stage1Result
    follow_inputs: list[Stage1Input] = field(default_factory=list)
    follow_results: list[Stage1Result] = field(default_factory=list)


class Stage2Verifier:
    """Stateful multi-window verifier preventing single-window false alarms."""

    def __init__(self, config: Stage2Config) -> None:
        self.config = config
        self._pending: Optional[_PendingCandidate] = None
        self._last_verified_at_utc: Optional[datetime] = None

    @property
    def is_tracking(self) -> bool:
        return self._pending is not None

    def reset(self) -> None:
        self._pending = None
        self._last_verified_at_utc = None

    def _evaluate_pending(
        self, pending: _PendingCandidate, disconnected: bool = False
    ) -> Stage2Result:
        cand_in = pending.stage1_input
        follows = pending.follow_inputs
        f_res = pending.follow_results

        resolved_at = follows[-1].timestamp_utc if follows else cand_in.timestamp_utc
        delay_s = max(0.0, (resolved_at - cand_in.timestamp_utc).total_seconds())

        if disconnected or len(follows) < self.config.follow_window_count:
            return Stage2Result(
                candidate_window_id=cand_in.window_id,
                candidate_timestamp_utc=cand_in.timestamp_utc,
                resolved_at_utc=resolved_at,
                status="UNCERTAIN",
                detection_delay_seconds=round(delay_s, 3),
                evidence={
                    "reason": "stream_disconnected_or_incomplete_horizon",
                    "disconnected": disconnected,
                    "observed_follow_windows": len(follows),
                    "required_follow_windows": self.config.follow_window_count,
                },
            )

        # Criterion 1: Poor-quality loss fraction during event horizon (candidate + followers)
        all_res = [pending.stage1_result] + f_res
        poor_count = sum(1 for r in all_res if r.signal_status != "ok")
        poor_fraction = poor_count / len(all_res)
        quality_loss_ok = poor_fraction <= self.config.max_poor_quality_fraction_during_event

        # Criterion 2 & 3: Post-event activity reduction and consistent following windows
        cand_activity = max(cand_in.mean_abs_diff, 1e-6)
        consistent_count = 0
        valid_follow_activities: list[float] = []

        for fi, fr in zip(follows, f_res):
            if fr.signal_status != "ok":
                continue
            valid_follow_activities.append(fi.mean_abs_diff)
            reduction_ratio = (cand_activity - fi.mean_abs_diff) / cand_activity
            # Consistent if post-event activity stays low OR classifier stays fall_like/lying_down
            activity_low = (
                fi.mean_abs_diff <= self.config.max_post_event_activity
                and reduction_ratio >= self.config.min_post_reduction_ratio
            )
            class_consistent = fi.predicted_class in {"fall_like", "lying_down"}
            if activity_low or class_consistent:
                consistent_count += 1

        consistent_ok = consistent_count >= self.config.min_consistent_windows
        mean_follow_act = (
            sum(valid_follow_activities) / len(valid_follow_activities)
            if valid_follow_activities
            else float("inf")
        )
        overall_reduction = (
            (cand_activity - mean_follow_act) / cand_activity
            if valid_follow_activities
            else 0.0
        )
        post_reduction_ok = (
            len(valid_follow_activities) > 0
            and overall_reduction >= self.config.min_post_reduction_ratio
            and mean_follow_act <= self.config.max_post_event_activity
        )

        # Criterion 4: Cooldown since last verified suspected event
        if self._last_verified_at_utc is None:
            cooldown_ok = True
            elapsed_since_last = None
        else:
            elapsed_since_last = (
                cand_in.timestamp_utc - self._last_verified_at_utc
            ).total_seconds()
            cooldown_ok = elapsed_since_last >= self.config.cooldown_seconds

        if not quality_loss_ok:
            status: Literal["REJECTED", "UNCERTAIN", "VERIFIED_SUSPECTED"] = "UNCERTAIN"
        elif consistent_ok and post_reduction_ok and cooldown_ok:
            status = "VERIFIED_SUSPECTED"
            self._last_verified_at_utc = cand_in.timestamp_utc
        else:
            status = "REJECTED"

        return Stage2Result(
            candidate_window_id=cand_in.window_id,
            candidate_timestamp_utc=cand_in.timestamp_utc,
            resolved_at_utc=resolved_at,
            status=status,
            detection_delay_seconds=round(delay_s, 3),
            evidence={
                "consistent_windows": {
                    "observed": consistent_count,
                    "required": self.config.min_consistent_windows,
                    "passed": consistent_ok,
                },
                "post_event_reduction": {
                    "candidate_mean_abs_diff": round(cand_activity, 4),
                    "mean_follow_abs_diff": (
                        round(mean_follow_act, 4) if valid_follow_activities else None
                    ),
                    "reduction_ratio": round(overall_reduction, 4),
                    "min_required_ratio": self.config.min_post_reduction_ratio,
                    "max_post_event_activity": self.config.max_post_event_activity,
                    "passed": post_reduction_ok,
                },
                "data_quality_loss": {
                    "poor_fraction": round(poor_fraction, 4),
                    "max_allowed": self.config.max_poor_quality_fraction_during_event,
                    "passed": quality_loss_ok,
                },
                "cooldown": {
                    "elapsed_seconds": (
                        round(elapsed_since_last, 3)
                        if elapsed_since_last is not None
                        else None
                    ),
                    "required_seconds": self.config.cooldown_seconds,
                    "passed": cooldown_ok,
                },
            },
        )

    def step(
        self, s1_input: Stage1Input, s1_result: Stage1Result
    ) -> Optional[Stage2Result]:
        """Advance verification by one window; returns Stage2Result when resolved."""
        if self._pending is not None:
            self._pending.follow_inputs.append(s1_input)
            self._pending.follow_results.append(s1_result)
            if len(self._pending.follow_inputs) >= self.config.follow_window_count:
                resolved = self._evaluate_pending(self._pending, disconnected=False)
                self._pending = None
                return resolved
            return None

        if s1_result.status == "CANDIDATE":
            self._pending = _PendingCandidate(
                stage1_input=s1_input, stage1_result=s1_result
            )
        return None

    def handle_disconnect(self) -> Optional[Stage2Result]:
        """Resolve any in-flight candidate as UNCERTAIN when stream disconnects."""
        if self._pending is None:
            return None
        resolved = self._evaluate_pending(self._pending, disconnected=True)
        self._pending = None
        return resolved
