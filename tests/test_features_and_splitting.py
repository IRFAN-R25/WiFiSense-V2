"""Unit tests for Phase 3 feature extraction, splitting, selection, and leakage checks."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from backend.features.config import FeatureConfig, FeatureSelectionConfig, SplittingConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.features.selector import FeaturePipeline
from backend.features.splitter import (
    LeakageError,
    SessionRecord,
    preprocess_and_window_splits,
    split_sessions,
    verify_no_window_leakage,
)
from backend.hardware.models import CSIFrame, DataSourceType
from backend.hardware.simulator import SimulatedCSIAdapter
from backend.preprocessing.config import PreprocessingConfig
from backend.preprocessing.pipeline import CSIWindow


def _make_window(
    values: np.ndarray,
    session_id: str = "s1",
    participant_id: str | None = "P1",
    environment_id: str | None = "R1",
    window_id: str = "w0",
    start_s: float = 0.0,
    rate_hz: float = 100.0,
    activity_label: str = "walking",
    insufficient_quality: bool = False,
    valid_mask: list[bool] | None = None,
) -> CSIWindow:
    t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=start_s)
    t1 = t0 + timedelta(seconds=(values.shape[0] - 1) / rate_hz)
    return CSIWindow(
        window_id=window_id,
        session_id=session_id,
        participant_id=participant_id,
        environment_id=environment_id,
        source_type=DataSourceType.SIMULATED,
        source_name="unit_test",
        start_time_utc=t0,
        end_time_utc=t1,
        start_index=0,
        end_index=values.shape[0],
        sample_rate_hz=rate_hz,
        kept_subcarriers=list(range(values.shape[1])),
        values=values.tolist(),
        valid_mask=valid_mask if valid_mask is not None else [True] * values.shape[0],
        activity_label=activity_label,
        label_purity=1.0,
        valid_sample_ratio=1.0,
        gap_fraction=0.0,
        outlier_fraction=0.0,
        quality_score=1.0 if not insufficient_quality else 0.2,
        insufficient_quality=insufficient_quality,
    )


def test_feature_configs_load_and_validate() -> None:
    fcfg = FeatureConfig.from_yaml("config/default_config.yaml")
    scfg = SplittingConfig.from_yaml("config/default_config.yaml")
    sel_cfg = FeatureSelectionConfig.from_yaml("config/default_config.yaml")
    assert fcfg.phase_features_enabled is False
    assert fcfg.phase_features_status == "PENDING"
    assert scfg.allow_mixed_hardware is False
    assert sel_cfg.importance_method == "random_forest"

    with pytest.raises(ValidationError):
        FeatureConfig(phase_features_enabled=True)

    with pytest.raises(ValidationError):
        SplittingConfig(train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)


def test_feature_values_on_known_synthetic_signals_and_determinism() -> None:
    cfg = FeatureConfig.from_yaml("config/default_config.yaml")
    ext = CSIFeatureExtractor(cfg)

    # 1. Constant signal -> zero variance, zero crossings, zero spectral entropy
    const_win = _make_window(np.full((200, 8), 12.5))
    f_const = ext.extract_window(const_win)
    assert f_const is not None
    assert f_const["amp_mean"] == pytest.approx(12.5)
    assert f_const["amp_std"] == 0.0
    assert f_const["amp_range"] == 0.0
    assert f_const["mean_abs_diff"] == 0.0
    assert f_const["peak_count"] == 0.0
    assert f_const["spectral_entropy"] == 0.0

    # 2. Pure 4 Hz sine wave -> dominant_freq_hz ~ 4.0 Hz & 2-5 Hz band dominates
    t = np.arange(200) / 100.0
    sine_1d = 10.0 + 3.0 * np.sin(2.0 * np.pi * 4.0 * t)
    sine_mat = np.tile(sine_1d[:, None], (1, 6))
    sine_win = _make_window(sine_mat)
    f_sine_1 = ext.extract_window(sine_win)
    f_sine_2 = ext.extract_window(sine_win)
    assert f_sine_1 == f_sine_2  # determinism
    assert 3.5 <= f_sine_1["dominant_freq_hz"] <= 4.5
    assert f_sine_1["spec_energy_2_5hz"] > f_sine_1["spec_energy_5_10hz"]
    assert f_sine_1["mean_pairwise_subcarrier_corr"] == pytest.approx(1.0, abs=1e-5)

    # 3. Sharp fall-like transient followed by quiet settled state -> post_to_pre_activity_ratio < 0.1
    fall_env = np.full(200, 10.0)
    fall_env[10:60] += 4.0 * np.sin(np.linspace(0, 8 * np.pi, 50))  # active walking before fall
    fall_env[60:] = 28.0  # sharp transition peak at index 59->60, then quiet resting state
    fall_mat = np.tile(fall_env[:, None], (1, 6))
    f_fall = ext.extract_window(_make_window(fall_mat, activity_label="fall_like"))
    assert f_fall["peak_change_rate"] > 100.0
    assert f_fall["post_to_pre_activity_ratio"] < 0.1


def test_insufficient_quality_handling_skip_vs_mark_and_speed() -> None:
    w_good = _make_window(np.random.default_rng(1).normal(10, 1, (200, 12)), window_id="good")
    w_bad = _make_window(
        np.random.default_rng(2).normal(10, 1, (200, 12)),
        window_id="bad",
        insufficient_quality=True,
    )
    w_too_short = _make_window(
        np.ones((200, 12)),
        window_id="too_short",
        insufficient_quality=True,
        valid_mask=[True] + [False] * 199,
    )

    ext_skip = CSIFeatureExtractor(FeatureConfig(handle_insufficient_quality="skip"))
    df_skip, rep_skip = ext_skip.extract_table([w_good, w_bad])
    assert len(df_skip) == 1
    assert rep_skip.skipped_insufficient_quality == 1

    ext_mark = CSIFeatureExtractor(FeatureConfig(handle_insufficient_quality="mark"))
    df_mark, rep_mark = ext_mark.extract_table([w_good, w_bad, w_too_short])
    assert len(df_mark) == 3
    assert rep_mark.marked_insufficient_quality == 2
    assert bool(df_mark.loc[df_mark["window_id"] == "bad", "insufficient_quality"].iloc[0]) is True
    # < 2 valid samples must NOT be silently imputed
    assert math.isnan(df_mark.loc[df_mark["window_id"] == "too_short", "amp_mean"].iloc[0])
    assert rep_mark.ms_per_window < 50.0


def _build_sim_sessions(
    n_participants: int = 3,
    n_envs: int = 2,
    missing_participant: bool = False,
    subcarriers: int = 20,
) -> list[SessionRecord]:
    sessions: list[SessionRecord] = []
    for p in range(n_participants):
        for e in range(n_envs):
            for act in ("walking", "fall_like"):
                sim = SimulatedCSIAdapter(
                    num_frames=300,
                    num_subcarriers=subcarriers,
                    activity_label=act,
                    seed=100 * p + 10 * e + (1 if act == "fall_like" else 2),
                )
                with sim:
                    frames = list(sim.iter_frames())
                sessions.append(
                    SessionRecord(
                        session_id=f"s_p{p}_e{e}_{act}",
                        frames=frames,
                        participant_id=None if missing_participant else f"P{p}",
                        environment_id=f"E{e}",
                    )
                )
    return sessions


def test_leakage_free_lopo_and_loeo_splits_and_manifest(tmp_path: Path) -> None:
    sessions = _build_sim_sessions(n_participants=3, n_envs=2)
    pre_cfg = PreprocessingConfig.from_yaml("config/default_config.yaml")

    # Participant-separated LOPO
    lopo_splits = split_sessions(
        sessions, SplittingConfig(mode="leave_one_participant_out", seed=42), holdout_group="P2"
    )
    win_lopo = preprocess_and_window_splits(lopo_splits, pre_cfg)
    verify_no_window_leakage(
        win_lopo["train"],
        win_lopo["val"],
        win_lopo["test"],
        check_participant_disjoint=True,
    )
    assert set(lopo_splits.manifest.test_participants) == {"P2"}
    assert "P2" not in lopo_splits.manifest.train_participants

    manifest_file = lopo_splits.manifest.save_json(tmp_path / "split.json")
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["effective_mode"] == "leave_one_participant_out"

    # Environment-separated LOEO
    loeo_splits = split_sessions(
        sessions, SplittingConfig(mode="leave_one_environment_out", seed=42, val_ratio=0.0, train_ratio=0.8, test_ratio=0.2),
        holdout_group="E1",
    )
    win_loeo = preprocess_and_window_splits(loeo_splits, pre_cfg)
    verify_no_window_leakage(
        win_loeo["train"],
        win_loeo["val"],
        win_loeo["test"],
        check_environment_disjoint=True,
    )


def test_deliberate_leaky_splits_must_fail() -> None:
    w_tr = _make_window(np.ones((200, 4)), session_id="shared_sess", participant_id="P0", window_id="w_tr", start_s=0.0)
    w_te_same_sess = _make_window(np.ones((200, 4)), session_id="shared_sess", participant_id="P0", window_id="w_te", start_s=0.5)

    # 1. Shared session ID must fail
    with pytest.raises(LeakageError, match="Session leakage"):
        verify_no_window_leakage([w_tr], [], [w_te_same_sess])

    # 2. Shared participant in participant-disjoint mode must fail
    w_te_same_p = _make_window(np.ones((200, 4)), session_id="other_sess", participant_id="P0", window_id="w_te2", start_s=10.0)
    with pytest.raises(LeakageError, match="Participant leakage"):
        verify_no_window_leakage([w_tr], [], [w_te_same_p], check_participant_disjoint=True)

    # 3. Overlapping window timestamps across splits (same participant+env+source timeline) must fail
    w_te_overlap = _make_window(
        np.ones((200, 4)),
        session_id="other_sess_2",
        participant_id="P0",
        environment_id="R1",
        window_id="w_te3",
        start_s=0.5,
    )
    with pytest.raises(LeakageError, match="Temporal window overlap"):
        verify_no_window_leakage([w_tr], [], [w_te_overlap], check_participant_disjoint=False)


def test_missing_group_id_fallback_warning_and_mixed_hardware_guard(caplog: pytest.LogCaptureFixture) -> None:
    sessions = _build_sim_sessions(n_participants=2, n_envs=2, missing_participant=True)
    with caplog.at_level(logging.WARNING):
        splits = split_sessions(sessions, SplittingConfig(mode="leave_one_participant_out"))
    assert splits.manifest.fallback_used is True
    assert splits.manifest.effective_mode == "session"
    assert any("Falling back to session-level split" in rec.message for rec in caplog.records)

    # Mixed hardware (30 vs 64 subcarriers) must fail when allow_mixed_hardware=False
    s30 = _build_sim_sessions(n_participants=1, n_envs=1, subcarriers=30)[0]
    s64 = SessionRecord(
        session_id="esp_64",
        frames=[
            CSIFrame(
                timestamp_utc=datetime(2026, 1, 1, 0, 0, i * 0.01, tzinfo=timezone.utc)
                if False
                else datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc) + timedelta(milliseconds=i * 10),
                seq_id=i,
                device_id="esp32",
                source_type=DataSourceType.PUBLIC_DATASET,
                source_name="hf_esp32",
                amplitudes=[10.0] * 64,
            )
            for i in range(50)
        ],
    )
    with pytest.raises(ValueError, match="Mixed CSI hardware"):
        split_sessions([s30, s64], SplittingConfig(allow_mixed_hardware=False))


def test_train_only_feature_selection_and_scaling() -> None:
    sessions = _build_sim_sessions(n_participants=3, n_envs=1, subcarriers=16)
    pre_cfg = PreprocessingConfig.from_yaml("config/default_config.yaml")
    feat_cfg = FeatureConfig.from_yaml("config/default_config.yaml")
    sel_cfg = FeatureSelectionConfig(
        variance_threshold=1e-4,
        correlation_threshold=0.95,
        importance_method="random_forest",
        top_k_features=8,
        seed=42,
    )

    splits = split_sessions(sessions, SplittingConfig(mode="leave_one_participant_out"))
    win_splits = preprocess_and_window_splits(splits, pre_cfg)
    ext = CSIFeatureExtractor(feat_cfg)
    df_train, _ = ext.extract_table(win_splits["train"])
    df_test, _ = ext.extract_table(win_splits["test"])

    pipe = FeaturePipeline(sel_cfg)
    with pytest.raises(RuntimeError):
        pipe.transform(df_test)

    rep = pipe.fit(df_train, ext.feature_names)
    assert len(rep.kept_features) <= 8
    assert set(rep.fitted_on_session_ids) == set(splits.manifest.train_session_ids)

    X_train = pipe.transform(df_train)
    X_test = pipe.transform(df_test)
    assert X_train.shape == (len(df_train), len(rep.kept_features))
    assert X_test.shape == (len(df_test), len(rep.kept_features))
    # Train features must have ~0 mean under train-fitted StandardScaler
    assert np.allclose(np.mean(X_train, axis=0), 0.0, atol=1e-6)
