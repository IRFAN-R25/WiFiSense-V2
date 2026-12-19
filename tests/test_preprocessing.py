"""Unit tests for Phase 2 preprocessing, windowing, quality, and visualizations."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from backend.hardware.models import CSIFrame, DataSourceType
from backend.hardware.simulator import SimulatedCSIAdapter
from backend.preprocessing.config import PreprocessingConfig
from backend.preprocessing.pipeline import (
    CSIPreprocessor,
    evaluate_movement_preservation,
)
from backend.preprocessing.visualization import save_preprocessing_plot


def _frame(
    idx: int,
    dt_ms: float,
    amps: list[float],
    label: str = "walking",
    first_word_invalid: bool = False,
    source_type: DataSourceType = DataSourceType.SIMULATED,
) -> CSIFrame:
    t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    return CSIFrame(
        timestamp_utc=t0 + timedelta(milliseconds=dt_ms),
        seq_id=idx,
        device_id="sim_rx_01",
        source_type=source_type,
        source_name="unit_test_csi",
        amplitudes=amps,
        activity_label=label,
        first_word_invalid=first_word_invalid,
    )


def test_config_loads_yaml_and_rejects_invalid_settings() -> None:
    cfg = PreprocessingConfig.from_yaml("config/default_config.yaml")
    assert cfg.phase_sanitization_enabled is False
    assert cfg.phase_sanitization_status == "PENDING"
    assert cfg.target_rate_hz == 100.0

    with pytest.raises(ValidationError):
        PreprocessingConfig(hampel_window_size=6)  # even window invalid

    with pytest.raises(ValidationError):
        PreprocessingConfig(target_rate_hz=100.0, lowpass_cutoff_hz=55.0)  # >= Nyquist

    with pytest.raises(ValidationError):
        PreprocessingConfig(window_seconds=1.0, stride_seconds=1.5)  # stride > window

    with pytest.raises(ValidationError):
        PreprocessingConfig(phase_sanitization_enabled=True)  # PENDING hardware verify


def test_invalid_samples_dropped_and_short_vs_long_gaps() -> None:
    cfg = PreprocessingConfig(
        target_rate_hz=100.0,
        short_gap_max_ms=35.0,
        outlier_method="none",
        filter_method="none",
        normalization_mode="none",
        drop_first_word_invalid=True,
        window_seconds=0.5,
        stride_seconds=0.25,
    )
    proc = CSIPreprocessor(cfg)

    frames = []
    for i in range(100):
        t_ms = i * 10.0
        if i == 5:
            # NaN frame -> dropped (with i=6 creates 30ms short gap, <= 35ms -> interpolated)
            frames.append(_frame(i, t_ms, [float("nan"), 10.0, 10.0]))
            continue
        if i == 6:
            # Negative amplitude -> dropped
            frames.append(_frame(i, t_ms, [10.0, -1.0, 10.0]))
            continue
        if i == 75:
            # first_word_invalid=True -> dropped (20ms short gap, <= 35ms -> interpolated)
            frames.append(_frame(i, t_ms, [10.0, 10.0, 10.0], first_word_invalid=True))
            continue
        if 40 <= i <= 59:
            # 210 ms gap (> 35ms) -> MUST be marked invalid, NOT interpolated
            continue
        frames.append(_frame(i, t_ms, [10.0 + 0.1 * i, 20.0, 30.0]))

    res = proc.process(
        frames,
        session_id="gap_test",
        participant_id="P001",
        environment_id="room_a",
    )
    assert res.dropped_input_frames == 3
    assert res.short_gaps_interpolated >= 1
    assert res.long_gaps_marked == 1

    # Short gap region around indices 5..7 should be interpolated & valid.
    assert bool(res.valid_mask[6]) is True
    assert bool(res.gap_mask[6]) is False
    assert np.all(np.isfinite(res.processed[6]))

    # Long gap interior (indices 41..58) must remain invalid and NaN.
    assert np.all(res.gap_mask[42:58])
    assert not np.any(res.valid_mask[42:58])
    assert np.all(np.isnan(res.processed[42:58]))

    # Window intersecting the long gap must be flagged insufficient_quality.
    gap_windows = [w for w in res.windows if w.gap_fraction > 0.15]
    assert len(gap_windows) >= 1
    assert all(w.insufficient_quality for w in gap_windows)


def test_hampel_outlier_removal_and_quality_flag() -> None:
    cfg = PreprocessingConfig(
        target_rate_hz=100.0,
        outlier_method="hampel",
        hampel_window_size=7,
        hampel_n_sigmas=3.0,
        filter_method="none",
        normalization_mode="none",
        window_seconds=1.0,
        stride_seconds=0.5,
        max_outlier_fraction=0.10,
    )
    proc = CSIPreprocessor(cfg)

    frames = []
    for i in range(150):
        val = 15.0 + 0.2 * math.sin(0.1 * i)
        if i in {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}:
            val = 250.0  # Extreme isolated spikes in window 0 (only when sparse)
        frames.append(_frame(i, i * 10.0, [val, 12.0, 14.0]))

    # Replace consecutive burst with sparse spikes across window 0 so Hampel catches every one
    sparse_frames = []
    spike_indices = set(range(10, 85, 7))  # 11 spikes inside first 100 samples
    for i in range(150):
        val = 15.0 + 0.2 * math.sin(0.1 * i)
        if i in spike_indices:
            val = 250.0
        sparse_frames.append(_frame(i, i * 10.0, [val, 12.0, 14.0]))

    res = proc.process(sparse_frames, session_id="outlier_test")
    assert res.outlier_mask[10, 0] == True  # noqa: E712
    assert res.filtered_pre_norm[10, 0] < 20.0
    assert res.windows[0].outlier_fraction > 0.0


def test_normalization_fitted_on_train_only_never_test() -> None:
    cfg = PreprocessingConfig(
        target_rate_hz=100.0,
        outlier_method="none",
        filter_method="none",
        normalization_mode="train_fit",
        window_seconds=1.0,
        stride_seconds=0.5,
    )
    proc = CSIPreprocessor(cfg)

    train_frames = [_frame(i, i * 10.0, [10.0 + (i % 2), 20.0]) for i in range(120)]
    test_frames = [_frame(i, i * 10.0, [1000.0, 2000.0]) for i in range(120)]

    # Calling process without train_stats in train_fit mode must fail loudly.
    with pytest.raises(ValueError, match="train_fit"):
        proc.process(test_frames, session_id="test_sess")

    stats = proc.fit_normalization([train_frames], session_ids=["train_sess_1"])
    assert stats.fitted_on_session_ids == ["train_sess_1"]
    assert math.isclose(stats.mean[0], 10.5, abs_tol=0.1)
    assert math.isclose(stats.mean[1], 20.0, abs_tol=0.1)

    # Test data (~1000) normalized by train stats (~10.5) must stay far above 0, proving no test leakage.
    test_res = proc.process(test_frames, session_id="test_sess", train_stats=stats)
    assert float(np.mean(test_res.processed[:, 0])) > 100.0


def test_window_counts_overlap_provenance_and_determinism() -> None:
    cfg = PreprocessingConfig(
        target_rate_hz=100.0,
        window_seconds=2.0,
        stride_seconds=0.5,
        subcarrier_selection_enabled=True,
        drop_subcarrier_indices=[0, 1],
    )
    proc = CSIPreprocessor(cfg)

    # 4.01 seconds -> indices 0..400 (401 samples) -> windows at 0, 50, 100, 150, 200 -> 5 windows.
    sim = SimulatedCSIAdapter(num_frames=401, num_subcarriers=12, activity_label="walking", seed=7)
    with sim:
        frames = list(sim.iter_frames())

    res1 = proc.process(
        frames,
        session_id="sess_det_01",
        participant_id="P003",
        environment_id="room_b",
    )
    res2 = proc.process(
        frames,
        session_id="sess_det_01",
        participant_id="P003",
        environment_id="room_b",
    )

    assert len(res1.kept_subcarrier_indices) == 10
    assert len(res1.windows) == 5
    assert res1.windows[0].start_index == 0 and res1.windows[0].end_index == 200
    assert res1.windows[1].start_index == 50 and res1.windows[1].end_index == 250  # 75% overlap
    assert res1.windows[0].session_id == "sess_det_01"
    assert res1.windows[0].participant_id == "P003"
    assert res1.windows[0].environment_id == "room_b"
    assert res1.windows[0].source_type == DataSourceType.SIMULATED
    assert res1.windows[0].phase_sanitization_status == "PENDING"
    assert res1.windows[0].insufficient_quality is False

    # Determinism check
    assert np.array_equal(res1.processed, res2.processed)
    assert res1.windows == res2.windows


def test_movement_preservation_and_plotly_html_export(tmp_path: Path) -> None:
    cfg = PreprocessingConfig.from_yaml("config/default_config.yaml")
    proc = CSIPreprocessor(cfg)

    sim = SimulatedCSIAdapter(num_frames=350, num_subcarriers=20, activity_label="fall_like", seed=11)
    with sim:
        frames = list(sim.iter_frames())

    res = proc.process(frames, session_id="fall_preserv_01")
    mv = evaluate_movement_preservation(
        res.raw_aligned,
        res.filtered_pre_norm,
        cfg,
        segment_label="fall_like",
    )
    assert mv.passed is True
    assert mv.energy_ratio >= cfg.movement_preservation_min_energy_ratio
    assert mv.variance_ratio >= cfg.movement_preservation_min_variance_ratio
    assert mv.mean_subcarrier_correlation > 0.8

    html_out = save_preprocessing_plot(res, tmp_path / "diag.html", title_prefix="Test")
    assert html_out.exists()
    assert html_out.stat().st_size > 1000
