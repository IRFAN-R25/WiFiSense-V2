"""Plotly diagnostic plots comparing raw vs preprocessed CSI signals."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal as scipy_signal

from backend.preprocessing.pipeline import PreprocessedSession


def _elapsed_seconds(session: PreprocessedSession) -> np.ndarray:
    t0 = session.timestamps_utc[0]
    return np.array([(ts - t0).total_seconds() for ts in session.timestamps_utc], dtype=float)


def build_raw_vs_processed_figure(
    session: PreprocessedSession,
    subcarrier_pos: int = 0,
    title_prefix: Optional[str] = None,
) -> go.Figure:
    """Build single-subcarrier, subcarrier heatmap, and spectrogram comparison plots."""
    if session.raw_aligned.shape[0] < 2:
        raise ValueError("Need at least 2 time steps to plot CSI diagnostics.")
    if not (0 <= subcarrier_pos < session.raw_aligned.shape[1]):
        raise ValueError(
            f"subcarrier_pos {subcarrier_pos} out of bounds for {session.raw_aligned.shape[1]} subcarriers."
        )

    t_sec = _elapsed_seconds(session)
    sub_idx = session.kept_subcarrier_indices[subcarrier_pos]
    raw_1d = session.raw_aligned[:, subcarrier_pos]
    filt_1d = session.filtered_pre_norm[:, subcarrier_pos]
    proc_1d = session.processed[:, subcarrier_pos]

    fig = make_subplots(
        rows=4,
        cols=2,
        specs=[
            [{"colspan": 2}, None],
            [{}, {}],
            [{}, {}],
            [{}, {}],
        ],
        subplot_titles=(
            f"Single Subcarrier #{sub_idx}: Raw vs Filtered (pre-norm) & Normalized",
            "Raw Aligned Subcarrier Heatmap",
            "Processed Subcarrier Heatmap",
            "Raw Mean-Subcarrier Spectrogram",
            "Filtered (Pre-Norm) Mean-Subcarrier Spectrogram",
            "Signal Quality & Outlier / Gap Mask",
            "Window Quality Scores",
        ),
        vertical_spacing=0.08,
        horizontal_spacing=0.07,
    )

    # Row 1: Single subcarrier trace
    fig.add_trace(
        go.Scatter(x=t_sec, y=raw_1d, mode="lines", name="Raw aligned", line=dict(width=1.3)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=filt_1d,
            mode="lines",
            name="Filtered (pre-norm)",
            line=dict(width=1.8),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=proc_1d,
            mode="lines",
            name=f"Processed ({session.config.normalization_mode})",
            line=dict(width=1.2, dash="dot"),
        ),
        row=1,
        col=1,
    )

    outlier_pts = session.outlier_mask[:, subcarrier_pos] & np.isfinite(raw_1d)
    if np.any(outlier_pts):
        fig.add_trace(
            go.Scatter(
                x=t_sec[outlier_pts],
                y=raw_1d[outlier_pts],
                mode="markers",
                name="Hampel outliers",
                marker=dict(size=6, symbol="x"),
            ),
            row=1,
            col=1,
        )

    # Row 2: Heatmaps (Subcarrier index vs Time)
    fig.add_trace(
        go.Heatmap(
            x=t_sec,
            y=session.kept_subcarrier_indices,
            z=session.raw_aligned.T,
            colorscale="Viridis",
            colorbar=dict(title="Amp", x=0.45, len=0.22, y=0.63),
            showscale=True,
            name="Raw heatmap",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(
            x=t_sec,
            y=session.kept_subcarrier_indices,
            z=session.processed.T,
            colorscale="RdBu",
            zmid=0.0 if session.config.normalization_mode != "none" else None,
            colorbar=dict(title="Norm", x=1.0, len=0.22, y=0.63),
            showscale=True,
            name="Processed heatmap",
        ),
        row=2,
        col=2,
    )

    # Row 3: Spectrograms of dynamic mean amplitude (zero-meaned over valid points)
    fs = session.config.target_rate_hz

    def _safe_mean_series(mat: np.ndarray) -> np.ndarray:
        row_has_val = np.any(np.isfinite(mat), axis=1)
        series = np.full(mat.shape[0], np.nan, dtype=float)
        if np.any(row_has_val):
            series[row_has_val] = np.nanmean(mat[row_has_val], axis=1)
            fill_val = float(np.nanmedian(series[row_has_val]))
        else:
            fill_val = 0.0
        filled = np.where(np.isfinite(series), series, fill_val)
        return filled - float(np.mean(filled))

    raw_filled = _safe_mean_series(session.raw_aligned)
    filt_filled = _safe_mean_series(session.filtered_pre_norm)

    nperseg = min(64, max(8, len(raw_filled) // 4))
    noverlap = min(nperseg - 1, max(0, int(0.75 * nperseg)))
    f_raw, t_spec_raw, sxx_raw = scipy_signal.spectrogram(
        raw_filled, fs=fs, nperseg=nperseg, noverlap=noverlap
    )
    f_flt, t_spec_flt, sxx_flt = scipy_signal.spectrogram(
        filt_filled, fs=fs, nperseg=nperseg, noverlap=noverlap
    )

    fig.add_trace(
        go.Heatmap(
            x=t_spec_raw,
            y=f_raw,
            z=10.0 * np.log10(np.maximum(sxx_raw, 1e-12)),
            colorscale="Plasma",
            showscale=False,
            name="Raw spectrogram (dB)",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(
            x=t_spec_flt,
            y=f_flt,
            z=10.0 * np.log10(np.maximum(sxx_flt, 1e-12)),
            colorscale="Plasma",
            showscale=False,
            name="Filtered spectrogram (dB)",
        ),
        row=3,
        col=2,
    )

    # Row 4: Quality / gap diagnostics & window scores
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=session.valid_mask.astype(int),
            mode="lines",
            name="Valid sample (1/0)",
        ),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=session.gap_mask.astype(int),
            mode="lines",
            name="Long gap invalid (1/0)",
        ),
        row=4,
        col=1,
    )

    if session.windows:
        w_t = [
            (w.start_time_utc - session.timestamps_utc[0]).total_seconds()
            for w in session.windows
        ]
        w_q = [w.quality_score for w in session.windows]
        fig.add_trace(
            go.Bar(x=w_t, y=w_q, name="Window quality score"),
            row=4,
            col=2,
        )

    prefix = f"{title_prefix} | " if title_prefix else ""
    fig.update_layout(
        height=1250,
        title_text=(
            f"{prefix}[{session.source_type.value}] {session.source_name} "
            f"(Session: {session.session_id}, Phase: {session.phase_sanitization_status})"
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0),
    )
    fig.update_xaxes(title_text="Elapsed time (s)", row=1, col=1)
    fig.update_yaxes(title_text="Amplitude / Z", row=1, col=1)
    fig.update_xaxes(title_text="Elapsed time (s)", row=2, col=1)
    fig.update_yaxes(title_text="Subcarrier", row=2, col=1)
    fig.update_xaxes(title_text="Elapsed time (s)", row=2, col=2)
    fig.update_yaxes(title_text="Subcarrier", row=2, col=2)
    fig.update_xaxes(title_text="Time (s)", row=3, col=1)
    fig.update_yaxes(title_text="Freq (Hz)", row=3, col=1)
    fig.update_xaxes(title_text="Time (s)", row=3, col=2)
    fig.update_yaxes(title_text="Freq (Hz)", row=3, col=2)
    fig.update_xaxes(title_text="Elapsed time (s)", row=4, col=1)
    fig.update_xaxes(title_text="Window start (s)", row=4, col=2)
    fig.update_yaxes(title_text="Quality [0..1]", row=4, col=2, range=[0, 1.05])
    return fig


def save_preprocessing_plot(
    session: PreprocessedSession,
    output_html: str | Path,
    subcarrier_pos: int = 0,
    title_prefix: Optional[str] = None,
) -> Path:
    """Render and save a raw-vs-processed Plotly comparison HTML artifact."""
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = build_raw_vs_processed_figure(
        session=session,
        subcarrier_pos=subcarrier_pos,
        title_prefix=title_prefix,
    )
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    return out_path
