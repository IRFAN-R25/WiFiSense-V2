"""Deterministic, vectorised CSI feature extraction for Phase 3."""

from __future__ import annotations

import math
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import signal as scipy_signal

from backend.features.config import FeatureConfig
from backend.preprocessing.pipeline import CSIWindow


class FeatureExtractionReport(BaseModel):
    """Summary of a batch feature extraction run."""

    total_windows: int
    extracted_windows: int
    skipped_insufficient_quality: int
    marked_insufficient_quality: int
    feature_names: list[str]
    elapsed_ms: float
    ms_per_window: float
    phase_features_status: str = "PENDING"


def _band_feature_name(lo: float, hi: float) -> str:
    lo_s = str(int(lo)) if float(lo).is_integer() else str(lo).replace(".", "_")
    hi_s = str(int(hi)) if float(hi).is_integer() else str(hi).replace(".", "_")
    return f"spec_energy_{lo_s}_{hi_s}hz"


def get_feature_names(config: FeatureConfig) -> list[str]:
    """Return the exact ordered list of feature names for a FeatureConfig."""
    names = [
        "amp_mean",
        "amp_std",
        "amp_var",
        "amp_min",
        "amp_max",
        "amp_range",
        "amp_skewness",
        "amp_kurtosis",
        "signal_energy",
        "mean_abs_diff",
        "zero_crossing_count",
        "peak_count",
        "movement_duration_s",
        "movement_duration_ratio",
    ]
    for lo, hi in config.spectral_bands_hz:
        names.append(_band_feature_name(lo, hi))
    names.extend(["dominant_freq_hz", "spectral_entropy"])
    names.extend(
        [
            "subcarrier_std_across_channels",
            "subcarrier_cv_across_channels",
            "mean_pairwise_subcarrier_corr",
        ]
    )
    for idx in range(1, config.pca_n_components + 1):
        names.append(f"pca_evr_{idx}")
    names.extend(
        [
            "peak_change_rate",
            "pre_peak_activity",
            "post_peak_activity",
            "post_to_pre_activity_ratio",
            "peak_to_post_energy_ratio",
            "peak_time_fraction",
        ]
    )
    return names


class CSIFeatureExtractor:
    """Config-driven, vectorised feature extractor operating on CSIWindow objects."""

    def __init__(self, config: FeatureConfig) -> None:
        self.config = config
        self.feature_names = get_feature_names(config)

    def extract_window(self, window: CSIWindow) -> Optional[dict[str, float]]:
        """Extract deterministic features for one CSIWindow.

        Returns None if handle_insufficient_quality='skip' and window is flagged.
        Never silently imputes missing samples when insufficient valid samples exist.
        """
        if window.insufficient_quality and self.config.handle_insufficient_quality == "skip":
            return None

        eps = self.config.epsilon
        arr = np.asarray(window.values, dtype=float)
        valid_mask = np.asarray(window.valid_mask, dtype=bool)
        if arr.ndim != 2 or arr.shape[0] != len(valid_mask):
            raise ValueError(f"Window {window.window_id} shape mismatch.")

        valid_arr = arr[valid_mask]
        if valid_arr.shape[0] < 2 or not np.all(np.isfinite(valid_arr)):
            return {name: math.nan for name in self.feature_names}

        t_valid, n_sub = valid_arr.shape
        fs = float(window.sample_rate_hz)

        # 1. Amplitude statistics (vectorized over [T_valid, C])
        amp_mean = float(np.mean(valid_arr))
        amp_std = float(np.std(valid_arr))
        amp_var = float(np.var(valid_arr))
        amp_min = float(np.min(valid_arr))
        amp_max = float(np.max(valid_arr))
        amp_range = amp_max - amp_min

        centered_flat = valid_arr - amp_mean
        if amp_std > eps:
            z_flat = centered_flat / amp_std
            amp_skew = float(np.mean(z_flat ** 3))
            amp_kurt = float(np.mean(z_flat ** 4) - 3.0)
        else:
            amp_skew = 0.0
            amp_kurt = 0.0

        signal_energy = float(np.mean(valid_arr ** 2))

        diffs = np.diff(valid_arr, axis=0)
        mean_abs_diff = float(np.mean(np.abs(diffs)))

        # Spatial-mean temporal envelope across subcarriers
        envelope = np.mean(valid_arr, axis=1)
        env_centered = envelope - float(np.mean(envelope))
        env_std = float(np.std(env_centered))

        if env_std > eps:
            signs = np.signbit(env_centered)
            zero_crossings = float(np.sum(signs[1:] != signs[:-1]))
            prom_thresh = float(np.mean(envelope)) + self.config.peak_prominence_sigma * env_std
            peaks, _ = scipy_signal.find_peaks(envelope, height=prom_thresh)
            peak_count = float(len(peaks))
        else:
            zero_crossings = 0.0
            peak_count = 0.0

        # Movement duration within the window based on robust deviation from median
        env_med = float(np.median(envelope))
        env_mad = 1.4826 * float(np.median(np.abs(envelope - env_med)))
        scale = max(env_mad, env_std, eps)
        active_steps = int(
            np.sum(np.abs(envelope - env_med) > self.config.movement_activity_threshold_std * scale)
        )
        movement_duration_ratio = active_steps / t_valid
        movement_duration_s = active_steps / fs

        # 2. Frequency-domain features (Hann-windowed rfft of centered subcarriers)
        centered_cols = valid_arr - np.mean(valid_arr, axis=0, keepdims=True)
        hann = np.hanning(t_valid)[:, None]
        fft_vals = np.fft.rfft(centered_cols * hann, axis=0)
        psd = np.mean(np.abs(fft_vals) ** 2, axis=1) / max(float(np.sum(hann ** 2)), eps)
        freqs = np.fft.rfftfreq(t_valid, d=1.0 / fs)

        feats: dict[str, float] = {
            "amp_mean": amp_mean,
            "amp_std": amp_std,
            "amp_var": amp_var,
            "amp_min": amp_min,
            "amp_max": amp_max,
            "amp_range": amp_range,
            "amp_skewness": amp_skew,
            "amp_kurtosis": amp_kurt,
            "signal_energy": signal_energy,
            "mean_abs_diff": mean_abs_diff,
            "zero_crossing_count": zero_crossings,
            "peak_count": peak_count,
            "movement_duration_s": movement_duration_s,
            "movement_duration_ratio": movement_duration_ratio,
        }

        for lo, hi in self.config.spectral_bands_hz:
            mask = (freqs >= lo) & (freqs < hi)
            feats[_band_feature_name(lo, hi)] = float(np.sum(psd[mask])) if np.any(mask) else 0.0

        # Exclude DC bin (idx 0) for dominant frequency & normalized spectral entropy
        if len(psd) > 1 and float(np.sum(psd[1:])) > eps:
            ac_psd = psd[1:]
            ac_freqs = freqs[1:]
            dominant_freq = float(ac_freqs[int(np.argmax(ac_psd))])
            p_norm = ac_psd / float(np.sum(ac_psd))
            p_pos = p_norm[p_norm > 0.0]
            if len(ac_psd) > 1:
                spectral_entropy = float(
                    -np.sum(p_pos * np.log2(p_pos)) / math.log2(len(ac_psd))
                )
            else:
                spectral_entropy = 0.0
        else:
            dominant_freq = 0.0
            spectral_entropy = 0.0

        feats["dominant_freq_hz"] = dominant_freq
        feats["spectral_entropy"] = spectral_entropy

        # 3. Subcarrier-level statistics, pairwise correlation, and PCA EVRs
        if n_sub >= 2:
            sub_stds = np.std(valid_arr, axis=1)
            sub_means = np.mean(valid_arr, axis=1)
            subcarrier_std = float(np.mean(sub_stds))
            subcarrier_cv = float(np.mean(sub_stds / np.maximum(np.abs(sub_means), eps)))

            col_stds = np.std(valid_arr, axis=0)
            active_cols = valid_arr[:, col_stds > eps]
            if active_cols.shape[1] >= 2:
                corr_mat = np.corrcoef(active_cols, rowvar=False)
                triu = np.triu_indices(corr_mat.shape[0], k=1)
                mean_corr = float(np.nanmean(corr_mat[triu]))
                if not math.isfinite(mean_corr):
                    mean_corr = 0.0
            else:
                mean_corr = 0.0
        else:
            subcarrier_std = 0.0
            subcarrier_cv = 0.0
            mean_corr = 0.0

        feats["subcarrier_std_across_channels"] = subcarrier_std
        feats["subcarrier_cv_across_channels"] = subcarrier_cv
        feats["mean_pairwise_subcarrier_corr"] = mean_corr

        # SVD on centered [T_valid, C]
        total_var = float(np.sum(centered_cols ** 2))
        if total_var > eps and min(t_valid, n_sub) >= 1:
            _, s_vals, _ = np.linalg.svd(centered_cols, full_matrices=False)
            evr = (s_vals ** 2) / total_var
        else:
            evr = np.zeros(0, dtype=float)

        for idx in range(1, self.config.pca_n_components + 1):
            feats[f"pca_evr_{idx}"] = float(evr[idx - 1]) if idx - 1 < len(evr) else 0.0

        # 4. Fall-relevant temporal features (peak rate + pre/post peak activity)
        env_diff = np.abs(np.diff(envelope)) * fs
        if len(env_diff) >= 1:
            peak_idx = int(np.argmax(env_diff))
            peak_change_rate = float(env_diff[peak_idx])
            pre_seg = env_diff[:peak_idx]
            post_seg = env_diff[peak_idx + 1 :]
            pre_act = float(np.sqrt(np.mean(pre_seg ** 2))) if len(pre_seg) > 0 else 0.0
            post_act = float(np.sqrt(np.mean(post_seg ** 2))) if len(post_seg) > 0 else 0.0
            post_to_pre = (post_act + eps) / (pre_act + eps)
            peak_to_post = (peak_change_rate ** 2 + eps) / (post_act ** 2 + eps)
            peak_time_frac = peak_idx / max(1, len(env_diff) - 1)
        else:
            peak_change_rate = 0.0
            pre_act = 0.0
            post_act = 0.0
            post_to_pre = 1.0
            peak_to_post = 1.0
            peak_time_frac = 0.0

        feats["peak_change_rate"] = peak_change_rate
        feats["pre_peak_activity"] = pre_act
        feats["post_peak_activity"] = post_act
        feats["post_to_pre_activity_ratio"] = post_to_pre
        feats["peak_to_post_energy_ratio"] = peak_to_post
        feats["peak_time_fraction"] = peak_time_frac

        return feats

    def extract_table(
        self, windows: Sequence[CSIWindow]
    ) -> tuple[pd.DataFrame, FeatureExtractionReport]:
        """Extract a feature DataFrame + metadata columns for a sequence of windows."""
        t0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        skipped = 0
        marked = 0

        for w in windows:
            feats = self.extract_window(w)
            if feats is None:
                skipped += 1
                continue
            if w.insufficient_quality:
                marked += 1
            row: dict[str, Any] = {
                "window_id": w.window_id,
                "session_id": w.session_id,
                "participant_id": w.participant_id,
                "environment_id": w.environment_id,
                "source_type": w.source_type.value,
                "source_name": w.source_name,
                "activity_label": w.activity_label,
                "start_time_utc": w.start_time_utc.isoformat(),
                "end_time_utc": w.end_time_utc.isoformat(),
                "quality_score": w.quality_score,
                "insufficient_quality": w.insufficient_quality,
            }
            row.update(feats)
            rows.append(row)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_ext = len(rows)
        ms_per_win = (elapsed_ms / n_ext) if n_ext > 0 else 0.0

        df = pd.DataFrame(rows)
        report = FeatureExtractionReport(
            total_windows=len(windows),
            extracted_windows=n_ext,
            skipped_insufficient_quality=skipped,
            marked_insufficient_quality=marked,
            feature_names=self.feature_names,
            elapsed_ms=round(elapsed_ms, 3),
            ms_per_window=round(ms_per_win, 4),
            phase_features_status=self.config.phase_features_status,
        )
        return df, report
