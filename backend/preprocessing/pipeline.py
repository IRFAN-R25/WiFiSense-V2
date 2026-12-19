"""Configurable CSI signal preprocessing, normalisation, and windowing pipeline."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy import signal as scipy_signal

from backend.hardware.models import CSIFrame, DataSourceType, SessionMetadata
from backend.preprocessing.config import PreprocessingConfig


class NormalizationStats(BaseModel):
    """Per-subcarrier mean and std fitted on training data or session baseline only."""

    mode: str
    mean: list[float]
    std: list[float]
    fitted_on_session_ids: list[str] = Field(default_factory=list)


class CSIWindow(BaseModel):
    """Single preprocessed sliding window carrying full provenance for leakage-free splits."""

    window_id: str
    session_id: str
    participant_id: Optional[str] = None
    environment_id: Optional[str] = None
    source_type: DataSourceType
    source_name: str
    start_time_utc: datetime
    end_time_utc: datetime
    start_index: int
    end_index: int
    sample_rate_hz: float
    kept_subcarriers: list[int]
    values: list[list[float]]
    valid_mask: list[bool]
    activity_label: Optional[str] = None
    label_purity: float = 0.0
    valid_sample_ratio: float
    gap_fraction: float
    outlier_fraction: float
    quality_score: float
    insufficient_quality: bool
    phase_sanitization_status: str = "PENDING"


class MovementPreservationReport(BaseModel):
    """Quantitative check confirming preprocessing preserves movement dynamics."""

    segment_label: str
    sample_count: int
    raw_band_energy: float
    processed_band_energy: float
    energy_ratio: float
    raw_variance: float
    processed_variance: float
    variance_ratio: float
    raw_peak_to_peak: float
    processed_peak_to_peak: float
    peak_to_peak_ratio: float
    mean_subcarrier_correlation: float
    passed: bool


@dataclass
class PreprocessedSession:
    """Intermediate and windowed outputs for a single preprocessed CSI session."""

    session_id: str
    participant_id: Optional[str]
    environment_id: Optional[str]
    source_type: DataSourceType
    source_name: str
    config: PreprocessingConfig
    timestamps_utc: list[datetime]
    kept_subcarrier_indices: list[int]
    raw_aligned: np.ndarray          # Shape [T, C], NaN on invalid/long-gap steps
    filtered_pre_norm: np.ndarray    # Shape [T, C], after outlier removal + filtering, before norm
    processed: np.ndarray            # Shape [T, C], after normalization
    valid_mask: np.ndarray           # Shape [T], bool
    gap_mask: np.ndarray             # Shape [T], bool (True on long invalid gaps)
    outlier_mask: np.ndarray         # Shape [T, C], bool
    labels: list[Optional[str]]      # Shape [T]
    dropped_input_frames: int
    short_gaps_interpolated: int
    long_gaps_marked: int
    normalization_stats: Optional[NormalizationStats]
    windows: list[CSIWindow] = field(default_factory=list)
    phase_sanitization_status: str = "PENDING"


def _majority_subcarrier_count(frames: Sequence[CSIFrame]) -> int:
    counts = Counter(len(f.amplitudes) for f in frames if f.amplitudes)
    if not counts:
        raise ValueError("No non-empty amplitude vectors found in input frames.")
    return counts.most_common(1)[0][0]


def _select_subcarriers(
    matrix: np.ndarray,
    config: PreprocessingConfig,
) -> tuple[np.ndarray, list[int]]:
    n_sub = matrix.shape[1]
    indices = list(range(n_sub))
    if not config.subcarrier_selection_enabled:
        return matrix, indices

    if config.keep_subcarrier_range is not None:
        start, end = config.keep_subcarrier_range
        if end > n_sub:
            raise ValueError(
                f"keep_subcarrier_range end ({end}) exceeds subcarrier count ({n_sub})."
            )
        indices = [i for i in indices if start <= i < end]

    drop_set = set(config.drop_subcarrier_indices)
    indices = [i for i in indices if i not in drop_set]
    if not indices:
        raise ValueError("Subcarrier selection left zero subcarriers.")
    return matrix[:, indices], indices


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs for contiguous True runs in a 1D boolean mask."""
    runs: list[tuple[int, int]] = []
    start: Optional[int] = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _hampel_filter_segment(
    arr: np.ndarray,
    window_size: int,
    n_sigmas: float,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply per-subcarrier Hampel outlier replacement on a contiguous valid array [T, C]."""
    out = arr.copy()
    outliers = np.zeros(arr.shape, dtype=bool)
    n_steps, n_cols = arr.shape
    half = window_size // 2

    if n_steps < 3:
        return out, outliers

    # Vectorized interior via sliding_window_view (matches exact slice medians at ~50x speedup)
    if n_steps >= window_size:
        win_view = np.lib.stride_tricks.sliding_window_view(arr, window_size, axis=0)
        # win_view shape: [n_steps - window_size + 1, n_cols, window_size]
        med = np.median(win_view, axis=-1)
        mad = np.median(np.abs(win_view - med[..., None]), axis=-1)
        sigma = 1.4826 * mad
        center = arr[half : n_steps - half]
        mask = (sigma > epsilon) & (np.abs(center - med) > n_sigmas * sigma)
        out[half : n_steps - half] = np.where(mask, med, center)
        outliers[half : n_steps - half] = mask

    # Boundary rows where window is truncated on one side
    edge_indices = (
        list(range(0, min(half, n_steps)))
        + list(range(max(half, n_steps - half), n_steps))
        if n_steps >= window_size
        else list(range(n_steps))
    )
    for i in sorted(set(edge_indices)):
        lo = max(0, i - half)
        hi = min(n_steps, i + half + 1)
        win = arr[lo:hi]
        med = np.median(win, axis=0)
        mad = np.median(np.abs(win - med), axis=0)
        sigma = 1.4826 * mad
        mask = (sigma > epsilon) & (np.abs(arr[i] - med) > n_sigmas * sigma)
        out[i] = np.where(mask, med, arr[i])
        outliers[i] = mask

    return out, outliers


def _noise_filter_segment(
    arr: np.ndarray,
    config: PreprocessingConfig,
) -> np.ndarray:
    """Apply light noise filtering to a contiguous valid array [T, C] without over-smoothing."""
    if config.filter_method == "none" or arr.shape[0] < 4:
        return arr.copy()

    if config.filter_method == "moving_median":
        k = config.median_kernel_size
        out = arr.copy()
        half = k // 2
        for i in range(arr.shape[0]):
            lo = max(0, i - half)
            hi = min(arr.shape[0], i + half + 1)
            out[i] = np.median(arr[lo:hi], axis=0)
        return out

    # Butterworth low-pass (zero-phase filtfilt along time axis)
    nyquist = 0.5 * config.target_rate_hz
    wn = min(max(config.lowpass_cutoff_hz / nyquist, 1e-4), 0.99)
    b, a = scipy_signal.butter(config.lowpass_order, wn, btype="low", analog=False)
    default_pad = 3 * max(len(a), len(b))
    if arr.shape[0] <= 3:
        return arr.copy()
    padlen = min(default_pad, arr.shape[0] - 1)
    return scipy_signal.filtfilt(b, a, arr, axis=0, padlen=padlen)


def evaluate_movement_preservation(
    raw_segment: np.ndarray,
    processed_segment: np.ndarray,
    config: PreprocessingConfig,
    segment_label: str = "active_segment",
) -> MovementPreservationReport:
    """Compare distinct movement-band spectral energy, variance, and peak-to-peak range.

    Evaluated on pre-normalization amplitudes so z-score rescaling does not
    collapse the ratios. Band energy focuses on [0.5 Hz, lowpass_cutoff_hz],
    which is distinct from total time-domain variance and peak-to-peak excursion.
    """
    valid_rows = np.all(np.isfinite(raw_segment), axis=1) & np.all(
        np.isfinite(processed_segment), axis=1
    )
    raw_valid = raw_segment[valid_rows]
    proc_valid = processed_segment[valid_rows]

    if raw_valid.shape[0] < 4:
        return MovementPreservationReport(
            segment_label=segment_label,
            sample_count=int(raw_valid.shape[0]),
            raw_band_energy=0.0,
            processed_band_energy=0.0,
            energy_ratio=0.0,
            raw_variance=0.0,
            processed_variance=0.0,
            variance_ratio=0.0,
            raw_peak_to_peak=0.0,
            processed_peak_to_peak=0.0,
            peak_to_peak_ratio=0.0,
            mean_subcarrier_correlation=0.0,
            passed=False,
        )

    raw_centered = raw_valid - np.mean(raw_valid, axis=0, keepdims=True)
    proc_centered = proc_valid - np.mean(proc_valid, axis=0, keepdims=True)

    # Distinct metric 1: Movement-band FFT energy ([0.5 Hz, lowpass_cutoff_hz])
    freqs = np.fft.rfftfreq(raw_valid.shape[0], d=1.0 / config.target_rate_hz)
    band_mask = (freqs >= 0.5) & (freqs <= config.lowpass_cutoff_hz)
    if not np.any(band_mask):
        band_mask = freqs > 0.0
    raw_fft_power = np.abs(np.fft.rfft(raw_centered, axis=0)) ** 2
    proc_fft_power = np.abs(np.fft.rfft(proc_centered, axis=0)) ** 2
    raw_band_energy = float(np.sum(raw_fft_power[band_mask]))
    proc_band_energy = float(np.sum(proc_fft_power[band_mask]))
    energy_ratio = proc_band_energy / max(raw_band_energy, config.epsilon)

    # Distinct metric 2: Mean per-subcarrier variance
    raw_var = float(np.mean(np.var(raw_valid, axis=0)))
    proc_var = float(np.mean(np.var(proc_valid, axis=0)))
    variance_ratio = proc_var / max(raw_var, config.epsilon)

    # Distinct metric 3: Mean per-subcarrier peak-to-peak dynamic range
    raw_p2p = float(np.mean(np.ptp(raw_valid, axis=0)))
    proc_p2p = float(np.mean(np.ptp(proc_valid, axis=0)))
    peak_to_peak_ratio = proc_p2p / max(raw_p2p, config.epsilon)

    corrs: list[float] = []
    for col in range(raw_valid.shape[1]):
        r_std = float(np.std(raw_valid[:, col]))
        p_std = float(np.std(proc_valid[:, col]))
        if r_std > config.epsilon and p_std > config.epsilon:
            c = float(np.corrcoef(raw_valid[:, col], proc_valid[:, col])[0, 1])
            if math.isfinite(c):
                corrs.append(c)
    mean_corr = float(np.mean(corrs)) if corrs else 0.0

    passed = (
        energy_ratio >= config.movement_preservation_min_energy_ratio
        and variance_ratio >= config.movement_preservation_min_variance_ratio
        and peak_to_peak_ratio >= config.movement_preservation_min_variance_ratio
    )

    return MovementPreservationReport(
        segment_label=segment_label,
        sample_count=int(raw_valid.shape[0]),
        raw_band_energy=round(raw_band_energy, 4),
        processed_band_energy=round(proc_band_energy, 4),
        energy_ratio=round(energy_ratio, 4),
        raw_variance=round(raw_var, 4),
        processed_variance=round(proc_var, 4),
        variance_ratio=round(variance_ratio, 4),
        raw_peak_to_peak=round(raw_p2p, 4),
        processed_peak_to_peak=round(proc_p2p, 4),
        peak_to_peak_ratio=round(peak_to_peak_ratio, 4),
        mean_subcarrier_correlation=round(mean_corr, 4),
        passed=passed,
    )


class CSIPreprocessor:
    """Configurable, deterministic CSI preprocessing and windowing pipeline."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config

    def _clean_and_align(
        self, frames: Sequence[CSIFrame]
    ) -> tuple[
        list[datetime],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[Optional[str]],
        int,
        int,
        int,
    ]:
        expected_sub = _majority_subcarrier_count(frames)
        valid_frames: list[CSIFrame] = []
        dropped = 0

        for frame in frames:
            amps = frame.amplitudes
            if not amps or len(amps) != expected_sub:
                dropped += 1
                continue
            if self.config.drop_first_word_invalid and frame.first_word_invalid:
                dropped += 1
                continue
            if self.config.drop_non_finite and any(not math.isfinite(v) for v in amps):
                dropped += 1
                continue
            if self.config.drop_negative_amplitudes and any(v < 0.0 for v in amps):
                dropped += 1
                continue
            valid_frames.append(frame)

        if len(valid_frames) < 2:
            raise ValueError(
                f"Need at least 2 valid frames after cleaning, got {len(valid_frames)}."
            )

        valid_frames.sort(key=lambda f: f.timestamp_utc)
        raw_ts = [f.timestamp_utc for f in valid_frames]
        raw_mat = np.array([f.amplitudes for f in valid_frames], dtype=float)
        raw_labels = [f.activity_label for f in valid_frames]

        if not self.config.resample_enabled:
            n = raw_mat.shape[0]
            valid_mask = np.ones(n, dtype=bool)
            gap_mask = np.zeros(n, dtype=bool)
            return raw_ts, raw_mat, valid_mask, gap_mask, raw_labels, dropped, 0, 0

        t0 = raw_ts[0]
        raw_sec = np.array([(ts - t0).total_seconds() for ts in raw_ts], dtype=float)
        # Deduplicate identical timestamps by retaining latest sample at same timestamp.
        unique_mask = np.ones(len(raw_sec), dtype=bool)
        for idx in range(len(raw_sec) - 1):
            if raw_sec[idx + 1] <= raw_sec[idx]:
                unique_mask[idx] = False
        raw_sec = raw_sec[unique_mask]
        raw_mat = raw_mat[unique_mask]
        raw_labels = [lbl for lbl, keep in zip(raw_labels, unique_mask) if keep]

        dt = 1.0 / self.config.target_rate_hz
        total_dur = float(raw_sec[-1])
        n_grid = max(2, int(math.floor(total_dur / dt)) + 1)
        grid_sec = np.arange(n_grid, dtype=float) * dt
        grid_ts = [t0 + timedelta(seconds=float(s)) for s in grid_sec]

        aligned = np.full((n_grid, raw_mat.shape[1]), np.nan, dtype=float)
        valid_mask = np.zeros(n_grid, dtype=bool)
        gap_mask = np.zeros(n_grid, dtype=bool)
        grid_labels: list[Optional[str]] = [None] * n_grid

        short_gaps_interpolated = 0
        long_gaps_marked = 0
        max_short_gap_s = self.config.short_gap_max_ms / 1000.0

        # Check intervals between consecutive original timestamps.
        for seg_idx in range(len(raw_sec) - 1):
            t_left = raw_sec[seg_idx]
            t_right = raw_sec[seg_idx + 1]
            gap_s = t_right - t_left
            in_interval = (grid_sec >= t_left - 1e-9) & (grid_sec <= t_right + 1e-9)
            if not np.any(in_interval):
                continue

            if gap_s <= max_short_gap_s + 1e-9:
                if gap_s > dt * 1.5:
                    short_gaps_interpolated += 1
                grid_indices = np.where(in_interval)[0]
                for g_idx in grid_indices:
                    gs = grid_sec[g_idx]
                    alpha = (gs - t_left) / max(gap_s, 1e-12)
                    if self.config.interpolation_method == "nearest":
                        val = raw_mat[seg_idx] if alpha < 0.5 else raw_mat[seg_idx + 1]
                        aligned[g_idx] = val
                        valid_mask[g_idx] = True
                    elif self.config.interpolation_method == "linear":
                        aligned[g_idx] = (1.0 - alpha) * raw_mat[seg_idx] + alpha * raw_mat[
                            seg_idx + 1
                        ]
                        valid_mask[g_idx] = True
                    else:
                        # No interpolation: snap only grid points close to original samples.
                        if min(gs - t_left, t_right - gs) <= 0.5 * dt:
                            aligned[g_idx] = raw_mat[seg_idx] if (gs - t_left) <= (t_right - gs) else raw_mat[seg_idx + 1]
                            valid_mask[g_idx] = True
                        else:
                            gap_mask[g_idx] = True
                    grid_labels[g_idx] = raw_labels[seg_idx] if alpha < 0.5 else raw_labels[seg_idx + 1]
            else:
                long_gaps_marked += 1
                grid_indices = np.where(in_interval)[0]
                for g_idx in grid_indices:
                    gs = grid_sec[g_idx]
                    # Keep the endpoints if they align within half a sample, mark interior invalid.
                    if abs(gs - t_left) <= 0.5 * dt:
                        aligned[g_idx] = raw_mat[seg_idx]
                        valid_mask[g_idx] = True
                        grid_labels[g_idx] = raw_labels[seg_idx]
                    elif abs(gs - t_right) <= 0.5 * dt:
                        aligned[g_idx] = raw_mat[seg_idx + 1]
                        valid_mask[g_idx] = True
                        grid_labels[g_idx] = raw_labels[seg_idx + 1]
                    else:
                        gap_mask[g_idx] = True
                        valid_mask[g_idx] = False
                        grid_labels[g_idx] = None

        return (
            grid_ts,
            aligned,
            valid_mask,
            gap_mask,
            grid_labels,
            dropped,
            short_gaps_interpolated,
            long_gaps_marked,
        )

    def fit_normalization(
        self,
        train_sessions: Sequence[Sequence[CSIFrame]],
        session_ids: Optional[Sequence[str]] = None,
    ) -> NormalizationStats:
        """Fit per-subcarrier mean/std strictly on training sessions only."""
        if not train_sessions:
            raise ValueError("train_sessions cannot be empty when fitting normalization.")

        collected: list[np.ndarray] = []
        fitted_ids: list[str] = []
        for idx, frames in enumerate(train_sessions):
            sid = session_ids[idx] if session_ids and idx < len(session_ids) else f"train_{idx}"
            # Run cleaning, subcarrier selection, outlier removal, and filtering without norm.
            temp_cfg = self.config.model_copy(update={"normalization_mode": "none"})
            temp_proc = CSIPreprocessor(temp_cfg)
            res = temp_proc.process(frames, session_id=sid)
            valid_rows = res.filtered_pre_norm[res.valid_mask]
            if valid_rows.shape[0] > 0:
                collected.append(valid_rows)
                fitted_ids.append(sid)

        if not collected:
            raise ValueError("No valid training samples available to fit normalization.")

        stacked = np.vstack(collected)
        mean = np.mean(stacked, axis=0)
        std = np.maximum(np.std(stacked, axis=0), self.config.epsilon)
        return NormalizationStats(
            mode="train_fit",
            mean=[float(x) for x in mean],
            std=[float(x) for x in std],
            fitted_on_session_ids=fitted_ids,
        )

    def _apply_normalization(
        self,
        filtered: np.ndarray,
        valid_mask: np.ndarray,
        session_id: str,
        train_stats: Optional[NormalizationStats],
    ) -> tuple[np.ndarray, Optional[NormalizationStats]]:
        mode = self.config.normalization_mode
        if mode == "none":
            return filtered.copy(), None

        out = filtered.copy()
        if mode == "train_fit":
            if train_stats is None:
                raise ValueError(
                    "normalization_mode='train_fit' requires pre-fitted NormalizationStats from training data only."
                )
            if len(train_stats.mean) != filtered.shape[1]:
                raise ValueError(
                    f"NormalizationStats width ({len(train_stats.mean)}) != subcarrier count ({filtered.shape[1]})."
                )
            mean_arr = np.asarray(train_stats.mean, dtype=float)
            std_arr = np.maximum(np.asarray(train_stats.std, dtype=float), self.config.epsilon)
            out[valid_mask] = (filtered[valid_mask] - mean_arr) / std_arr
            return out, train_stats

        # mode == "session_baseline": fit only on baseline_seconds from start of session.
        baseline_steps = max(
            2, int(round(self.config.baseline_seconds * self.config.target_rate_hz))
        )
        baseline_mask = valid_mask.copy()
        baseline_mask[baseline_steps:] = False
        baseline_rows = filtered[baseline_mask]
        if baseline_rows.shape[0] < 2:
            baseline_rows = filtered[valid_mask]

        mean_arr = np.mean(baseline_rows, axis=0)
        std_arr = np.maximum(np.std(baseline_rows, axis=0), self.config.epsilon)
        out[valid_mask] = (filtered[valid_mask] - mean_arr) / std_arr
        stats = NormalizationStats(
            mode="session_baseline",
            mean=[float(x) for x in mean_arr],
            std=[float(x) for x in std_arr],
            fitted_on_session_ids=[session_id],
        )
        return out, stats

    def _build_windows(
        self,
        session_id: str,
        participant_id: Optional[str],
        environment_id: Optional[str],
        source_type: DataSourceType,
        source_name: str,
        timestamps_utc: list[datetime],
        processed: np.ndarray,
        valid_mask: np.ndarray,
        gap_mask: np.ndarray,
        outlier_mask: np.ndarray,
        labels: list[Optional[str]],
        kept_subcarriers: list[int],
    ) -> list[CSIWindow]:
        rate = self.config.target_rate_hz
        win_len = max(1, int(round(self.config.window_seconds * rate)))
        stride_len = max(1, int(round(self.config.stride_seconds * rate)))
        n_total = processed.shape[0]
        if n_total < win_len:
            return []

        windows: list[CSIWindow] = []
        w_idx = 0
        for start in range(0, n_total - win_len + 1, stride_len):
            end = start + win_len
            w_valid = valid_mask[start:end]
            w_gaps = gap_mask[start:end]
            w_outliers = outlier_mask[start:end]
            w_vals = processed[start:end]

            valid_ratio = float(np.mean(w_valid))
            gap_fraction = float(np.mean(w_gaps))
            valid_cells = int(np.sum(w_valid)) * w_vals.shape[1]
            outlier_fraction = (
                float(np.sum(w_outliers[w_valid])) / valid_cells if valid_cells > 0 else 1.0
            )

            quality_score = max(
                0.0,
                min(
                    1.0,
                    valid_ratio * (1.0 - 0.5 * outlier_fraction) * (1.0 - 0.5 * gap_fraction),
                ),
            )

            insufficient = (
                valid_ratio < self.config.min_valid_sample_ratio
                or gap_fraction > self.config.max_gap_fraction
                or outlier_fraction > self.config.max_outlier_fraction
                or quality_score < self.config.min_quality_score
            )

            # Determine majority label over valid samples in window.
            w_lbls = [
                lbl
                for lbl, is_v in zip(labels[start:end], w_valid)
                if is_v and lbl is not None
            ]
            if w_lbls:
                top_lbl, top_count = Counter(w_lbls).most_common(1)[0]
                label_purity = top_count / len(w_lbls)
            else:
                top_lbl = None
                label_purity = 0.0

            # Serialize finite values (replace NaN inside invalid steps with 0.0 while keeping valid_mask).
            safe_vals = np.where(np.isfinite(w_vals), w_vals, 0.0)
            windows.append(
                CSIWindow(
                    window_id=f"{session_id}_w{w_idx:04d}",
                    session_id=session_id,
                    participant_id=participant_id,
                    environment_id=environment_id,
                    source_type=source_type,
                    source_name=source_name,
                    start_time_utc=timestamps_utc[start],
                    end_time_utc=timestamps_utc[end - 1],
                    start_index=start,
                    end_index=end,
                    sample_rate_hz=rate,
                    kept_subcarriers=kept_subcarriers,
                    values=[[round(float(v), 6) for v in row] for row in safe_vals],
                    valid_mask=[bool(v) for v in w_valid],
                    activity_label=top_lbl,
                    label_purity=round(float(label_purity), 4),
                    valid_sample_ratio=round(valid_ratio, 4),
                    gap_fraction=round(gap_fraction, 4),
                    outlier_fraction=round(outlier_fraction, 4),
                    quality_score=round(quality_score, 4),
                    insufficient_quality=insufficient,
                    phase_sanitization_status=self.config.phase_sanitization_status,
                )
            )
            w_idx += 1
        return windows

    def process(
        self,
        frames: Sequence[CSIFrame],
        session_id: str,
        participant_id: Optional[str] = None,
        environment_id: Optional[str] = None,
        metadata: Optional[SessionMetadata] = None,
        train_stats: Optional[NormalizationStats] = None,
    ) -> PreprocessedSession:
        """Run full configurable preprocessing and window segmentation on a session."""
        if not frames:
            raise ValueError("Cannot preprocess an empty frame sequence.")

        source_type = metadata.source_type if metadata else frames[0].source_type
        source_name = metadata.source_name if metadata else frames[0].source_name
        p_id = participant_id if participant_id is not None else (metadata.participant_id if metadata else None)
        e_id = environment_id if environment_id is not None else (metadata.environment_id if metadata else None)

        (
            grid_ts,
            aligned,
            valid_mask,
            gap_mask,
            labels,
            dropped,
            short_gaps,
            long_gaps,
        ) = self._clean_and_align(frames)

        selected, kept_indices = _select_subcarriers(aligned, self.config)
        filtered = np.full_like(selected, np.nan, dtype=float)
        outlier_mask = np.zeros(selected.shape, dtype=bool)

        for seg_start, seg_end in _contiguous_true_runs(valid_mask):
            seg = selected[seg_start:seg_end]
            if self.config.outlier_method == "hampel":
                cleaned_seg, seg_outliers = _hampel_filter_segment(
                    seg,
                    window_size=self.config.hampel_window_size,
                    n_sigmas=self.config.hampel_n_sigmas,
                    epsilon=self.config.epsilon,
                )
            else:
                cleaned_seg = seg.copy()
                seg_outliers = np.zeros(seg.shape, dtype=bool)

            filtered_seg = _noise_filter_segment(cleaned_seg, self.config)
            filtered[seg_start:seg_end] = filtered_seg
            outlier_mask[seg_start:seg_end] = seg_outliers

        processed, norm_stats = self._apply_normalization(
            filtered=filtered,
            valid_mask=valid_mask,
            session_id=session_id,
            train_stats=train_stats,
        )

        windows = self._build_windows(
            session_id=session_id,
            participant_id=p_id,
            environment_id=e_id,
            source_type=source_type,
            source_name=source_name,
            timestamps_utc=grid_ts,
            processed=processed,
            valid_mask=valid_mask,
            gap_mask=gap_mask,
            outlier_mask=outlier_mask,
            labels=labels,
            kept_subcarriers=kept_indices,
        )

        return PreprocessedSession(
            session_id=session_id,
            participant_id=p_id,
            environment_id=e_id,
            source_type=source_type,
            source_name=source_name,
            config=self.config,
            timestamps_utc=grid_ts,
            kept_subcarrier_indices=kept_indices,
            raw_aligned=selected,
            filtered_pre_norm=filtered,
            processed=processed,
            valid_mask=valid_mask,
            gap_mask=gap_mask,
            outlier_mask=outlier_mask,
            labels=labels,
            dropped_input_frames=dropped,
            short_gaps_interpolated=short_gaps,
            long_gaps_marked=long_gaps,
            normalization_stats=norm_stats,
            windows=windows,
            phase_sanitization_status=self.config.phase_sanitization_status,
        )
