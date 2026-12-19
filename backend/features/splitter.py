"""Leakage-free dataset splitting performed BEFORE overlapping window creation."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, Field

from backend.features.config import FeatureConfig, SplittingConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.hardware.models import CSIFrame, DataSourceType
from backend.preprocessing.config import PreprocessingConfig
from backend.preprocessing.pipeline import CSIPreprocessor, CSIWindow

logger = logging.getLogger(__name__)


class LeakageError(AssertionError):
    """Raised when session, participant, or temporal window overlap crosses splits."""


@dataclass
class SessionRecord:
    """Raw CSI session unit passed to the splitter BEFORE preprocessing/windowing."""

    session_id: str
    frames: Sequence[CSIFrame]
    participant_id: Optional[str] = None
    environment_id: Optional[str] = None
    hardware_profile: Optional[str] = None

    @property
    def source_type(self) -> DataSourceType:
        return self.frames[0].source_type

    @property
    def subcarrier_count(self) -> int:
        return len(self.frames[0].amplitudes) if self.frames else 0

    @property
    def resolved_hardware(self) -> str:
        if self.hardware_profile:
            return self.hardware_profile
        return f"{self.frames[0].source_name}:{self.subcarrier_count}sc"


class SplitManifest(BaseModel):
    """Serializable split definition saved as JSON for strict reproducibility."""

    requested_mode: str
    effective_mode: str
    fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    seed: int
    holdout_group: Optional[str] = None
    source_types: list[str] = Field(default_factory=list)
    hardware_profiles: list[str] = Field(default_factory=list)
    mixed_hardware_detected: bool = False
    train_session_ids: list[str] = Field(default_factory=list)
    val_session_ids: list[str] = Field(default_factory=list)
    test_session_ids: list[str] = Field(default_factory=list)
    train_participants: list[str] = Field(default_factory=list)
    val_participants: list[str] = Field(default_factory=list)
    test_participants: list[str] = Field(default_factory=list)
    train_environments: list[str] = Field(default_factory=list)
    val_environments: list[str] = Field(default_factory=list)
    test_environments: list[str] = Field(default_factory=list)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out


@dataclass
class SessionSplits:
    """Session-level train/val/test partition created prior to windowing."""

    train: list[SessionRecord]
    val: list[SessionRecord]
    test: list[SessionRecord]
    manifest: SplitManifest


def _allocate_counts(n_items: int, train_r: float, val_r: float) -> tuple[int, int, int]:
    """Compute integer train/val/test counts ensuring train and test get >= 1 when n >= 2."""
    if n_items < 2:
        raise ValueError(f"Need at least 2 sessions/groups to split, got {n_items}.")
    if n_items == 2:
        return 1, 0, 1
    n_test = max(1, int(round(n_items * (1.0 - train_r - val_r))))
    n_val = max(1, int(round(n_items * val_r))) if val_r > 0 else 0
    while (n_items - n_test - n_val) < 1:
        if n_val > 0:
            n_val -= 1
        else:
            n_test -= 1
    n_train = n_items - n_val - n_test
    return n_train, n_val, n_test


def _check_hardware_homogeneity(
    sessions: Sequence[SessionRecord], allow_mixed: bool
) -> tuple[list[str], bool, list[str]]:
    profiles = sorted({s.resolved_hardware for s in sessions})
    sub_counts = sorted({s.subcarrier_count for s in sessions})
    warnings: list[str] = []
    mixed = len(sub_counts) > 1 or len(profiles) > 1
    if mixed:
        msg = (
            f"Mixed CSI hardware/subcarrier counts detected across sessions: "
            f"profiles={profiles}, subcarrier_counts={sub_counts}. "
            f"Never mix 30-subcarrier Intel 5300 and 64-subcarrier ESP32 in one model without flagging."
        )
        if not allow_mixed:
            raise ValueError(msg)
        logger.warning(msg)
        warnings.append(msg)
    return profiles, mixed, warnings


def split_sessions(
    sessions: Sequence[SessionRecord],
    config: SplittingConfig,
    holdout_group: Optional[str] = None,
) -> SessionSplits:
    """Split recording sessions BEFORE any overlapping windows are generated."""
    if len(sessions) < 2:
        raise ValueError(f"Need at least 2 sessions to split, got {len(sessions)}.")

    session_ids = [s.session_id for s in sessions]
    if len(set(session_ids)) != len(session_ids):
        raise ValueError("Duplicate session_id values provided to split_sessions.")

    profiles, mixed_hw, warnings = _check_hardware_homogeneity(
        sessions, config.allow_mixed_hardware
    )

    rng = random.Random(config.seed)
    requested_mode = config.mode
    effective_mode = requested_mode
    fallback_used = False

    def _fallback(reason: str) -> None:
        nonlocal effective_mode, fallback_used
        fallback_used = True
        effective_mode = "session"
        if config.warn_on_missing_group_id:
            logger.warning("%s Falling back to session-level split.", reason)
        warnings.append(f"{reason} Fell back to session-level split.")

    train_s: list[SessionRecord] = []
    val_s: list[SessionRecord] = []
    test_s: list[SessionRecord] = []

    if requested_mode in {"leave_one_participant_out", "participant_grouped"}:
        missing = [s.session_id for s in sessions if not s.participant_id]
        unique_p = sorted({s.participant_id for s in sessions if s.participant_id})
        if missing or len(unique_p) < 2:
            _fallback(
                f"Cannot run {requested_mode}: missing participant_id on {missing} "
                f"or <2 unique participants ({len(unique_p)})."
            )
        else:
            by_p: dict[str, list[SessionRecord]] = {p: [] for p in unique_p}
            for s in sessions:
                by_p[s.participant_id].append(s)  # type: ignore[index]
            if requested_mode == "leave_one_participant_out":
                test_p = holdout_group if holdout_group in by_p else unique_p[-1]
                rem_p = [p for p in unique_p if p != test_p]
                rng.shuffle(rem_p)
                if len(rem_p) >= 2 and config.val_ratio > 0:
                    val_p = rem_p[-1]
                    train_ps = rem_p[:-1]
                    val_s = list(by_p[val_p])
                    for p in train_ps:
                        train_s.extend(by_p[p])
                else:
                    for p in rem_p:
                        train_s.extend(by_p[p])
                test_s = list(by_p[test_p])
                holdout_group = test_p
            else:
                rng.shuffle(unique_p)
                n_tr, n_va, _ = _allocate_counts(
                    len(unique_p), config.train_ratio, config.val_ratio
                )
                for p in unique_p[:n_tr]:
                    train_s.extend(by_p[p])
                for p in unique_p[n_tr : n_tr + n_va]:
                    val_s.extend(by_p[p])
                for p in unique_p[n_tr + n_va :]:
                    test_s.extend(by_p[p])

    elif requested_mode in {"leave_one_environment_out", "environment_grouped"}:
        missing = [s.session_id for s in sessions if not s.environment_id]
        unique_e = sorted({s.environment_id for s in sessions if s.environment_id})
        if missing or len(unique_e) < 2:
            _fallback(
                f"Cannot run {requested_mode}: missing environment_id on {missing} "
                f"or <2 unique environments ({len(unique_e)})."
            )
        else:
            by_e: dict[str, list[SessionRecord]] = {e: [] for e in unique_e}
            for s in sessions:
                by_e[s.environment_id].append(s)  # type: ignore[index]
            if requested_mode == "leave_one_environment_out":
                test_e = holdout_group if holdout_group in by_e else unique_e[-1]
                rem_e = [e for e in unique_e if e != test_e]
                rng.shuffle(rem_e)
                if len(rem_e) >= 2 and config.val_ratio > 0:
                    val_e = rem_e[-1]
                    for e in rem_e[:-1]:
                        train_s.extend(by_e[e])
                    val_s = list(by_e[val_e])
                else:
                    for e in rem_e:
                        train_s.extend(by_e[e])
                test_s = list(by_e[test_e])
                holdout_group = test_e
            else:
                rng.shuffle(unique_e)
                n_tr, n_va, _ = _allocate_counts(
                    len(unique_e), config.train_ratio, config.val_ratio
                )
                for e in unique_e[:n_tr]:
                    train_s.extend(by_e[e])
                for e in unique_e[n_tr : n_tr + n_va]:
                    val_s.extend(by_e[e])
                for e in unique_e[n_tr + n_va :]:
                    test_s.extend(by_e[e])

    if effective_mode == "session":
        ordered = list(sessions)
        rng.shuffle(ordered)
        n_tr, n_va, _ = _allocate_counts(
            len(ordered), config.train_ratio, config.val_ratio
        )
        train_s = ordered[:n_tr]
        val_s = ordered[n_tr : n_tr + n_va]
        test_s = ordered[n_tr + n_va :]

    manifest = SplitManifest(
        requested_mode=requested_mode,
        effective_mode=effective_mode,
        fallback_used=fallback_used,
        warnings=warnings,
        seed=config.seed,
        holdout_group=holdout_group,
        source_types=sorted({s.source_type.value for s in sessions}),
        hardware_profiles=profiles,
        mixed_hardware_detected=mixed_hw,
        train_session_ids=[s.session_id for s in train_s],
        val_session_ids=[s.session_id for s in val_s],
        test_session_ids=[s.session_id for s in test_s],
        train_participants=sorted({s.participant_id for s in train_s if s.participant_id}),
        val_participants=sorted({s.participant_id for s in val_s if s.participant_id}),
        test_participants=sorted({s.participant_id for s in test_s if s.participant_id}),
        train_environments=sorted({s.environment_id for s in train_s if s.environment_id}),
        val_environments=sorted({s.environment_id for s in val_s if s.environment_id}),
        test_environments=sorted({s.environment_id for s in test_s if s.environment_id}),
    )
    return SessionSplits(train=train_s, val=val_s, test=test_s, manifest=manifest)


def verify_no_window_leakage(
    train_windows: Sequence[CSIWindow],
    val_windows: Sequence[CSIWindow],
    test_windows: Sequence[CSIWindow],
    check_participant_disjoint: bool = False,
    check_environment_disjoint: bool = False,
) -> None:
    """Strictly assert zero session, group, or temporal window overlap across splits."""
    splits = {"train": train_windows, "val": val_windows, "test": test_windows}
    split_names = list(splits.keys())

    # 1. Session IDs must be strictly disjoint across all split pairs.
    sess_sets = {name: {w.session_id for w in wins} for name, wins in splits.items()}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            overlap = sess_sets[a] & sess_sets[b]
            if overlap:
                raise LeakageError(
                    f"Session leakage detected between {a} and {b}: {sorted(overlap)}"
                )

    # 2. Optional participant & environment disjointness checks.
    if check_participant_disjoint:
        p_sets = {
            name: {w.participant_id for w in wins if w.participant_id is not None}
            for name, wins in splits.items()
        }
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                a, b = split_names[i], split_names[j]
                overlap = p_sets[a] & p_sets[b]
                if overlap:
                    raise LeakageError(
                        f"Participant leakage detected between {a} and {b}: {sorted(overlap)}"
                    )

    if check_environment_disjoint:
        e_sets = {
            name: {w.environment_id for w in wins if w.environment_id is not None}
            for name, wins in splits.items()
        }
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                a, b = split_names[i], split_names[j]
                overlap = e_sets[a] & e_sets[b]
                if overlap:
                    raise LeakageError(
                        f"Environment leakage detected between {a} and {b}: {sorted(overlap)}"
                    )

    # 3. Temporal window ranges from different splits sharing source/device/session timeline
    #    must never overlap.
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            for wa in splits[a]:
                for wb in splits[b]:
                    same_stream = (
                        wa.session_id == wb.session_id
                        or (
                            wa.source_name == wb.source_name
                            and wa.participant_id is not None
                            and wa.participant_id == wb.participant_id
                            and wa.environment_id == wb.environment_id
                        )
                    )
                    if not same_stream:
                        continue
                    if wa.start_time_utc <= wb.end_time_utc and wb.start_time_utc <= wa.end_time_utc:
                        raise LeakageError(
                            f"Temporal window overlap between {a} ({wa.window_id}: "
                            f"{wa.start_time_utc.isoformat()}..{wa.end_time_utc.isoformat()}) "
                            f"and {b} ({wb.window_id}: "
                            f"{wb.start_time_utc.isoformat()}..{wb.end_time_utc.isoformat()})."
                        )


def preprocess_and_window_splits(
    splits: SessionSplits,
    preproc_config: PreprocessingConfig,
) -> dict[str, list[CSIWindow]]:
    """Preprocess & window train/val/test sessions separately (train-only norm fit)."""
    proc = CSIPreprocessor(preproc_config)
    train_stats = None
    if preproc_config.normalization_mode == "train_fit":
        train_stats = proc.fit_normalization(
            [s.frames for s in splits.train],
            session_ids=[s.session_id for s in splits.train],
        )

    window_splits: dict[str, list[CSIWindow]] = {"train": [], "val": [], "test": []}
    for split_name, sess_list in (
        ("train", splits.train),
        ("val", splits.val),
        ("test", splits.test),
    ):
        for sess in sess_list:
            res = proc.process(
                sess.frames,
                session_id=sess.session_id,
                participant_id=sess.participant_id,
                environment_id=sess.environment_id,
                train_stats=train_stats,
            )
            window_splits[split_name].extend(res.windows)

    verify_no_window_leakage(
        window_splits["train"],
        window_splits["val"],
        window_splits["test"],
        check_participant_disjoint=(
            "participant" in splits.manifest.effective_mode
        ),
        check_environment_disjoint=(
            "environment" in splits.manifest.effective_mode
        ),
    )
    return window_splits
