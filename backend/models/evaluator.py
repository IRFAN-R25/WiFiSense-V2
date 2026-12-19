"""Phase 4 evaluation, metric computation, model comparison, and Markdown reporting."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from backend.models.baseline import PredictionResult, TrainedBaselineModel
from backend.models.config import ALL_ACTIVITY_CLASSES

FALL_PENDING_STATEMENT = (
    "PENDING: No labelled fall data available. This report contains zero fall-detection "
    "accuracy, recall, or false alarm rate."
)


class ClassMetricEntry(BaseModel):
    """Per-class evaluation entry; missing classes report 'no data' instead of 0.0."""

    status: str  # "evaluated" | "no data" | "rejection_sink"
    support: Union[int, str]
    precision: Union[float, str]
    recall: Union[float, str]
    f1: Union[float, str]


class RepeatedSplitSpread(BaseModel):
    """Repeated session-split stability summary."""

    n_repeats: int
    accuracy_mean: float
    accuracy_std: float
    macro_f1_mean: float
    macro_f1_std: float


class ModelEvaluationReport(BaseModel):
    """Complete evaluation report for one baseline classifier on held-out unseen sessions."""

    model_name: str
    version: str
    source_types: list[str]
    fall_detection_status: str = FALL_PENDING_STATEMENT
    result_scope_note: str
    n_train_windows: int
    n_train_sessions: int
    n_val_windows: int
    n_val_sessions: int
    n_test_windows: int
    n_test_sessions: int
    trained_classes: list[str]
    best_params: dict[str, Any]
    cv_score_train_sessions: float
    confidence_threshold: float
    accuracy_raw_top_class: float
    balanced_accuracy_raw_top_class: float
    macro_f1_raw_top_class: float
    accuracy_wilson_95_ci: tuple[float, float]
    rejection_rate: float
    accepted_count: int
    rejected_count: int
    accepted_accuracy: Optional[float]
    per_class_metrics: dict[str, ClassMetricEntry]
    confusion_matrix_labels: list[str]
    confusion_matrix: list[list[int]]
    latency_mean_ms: float
    latency_p95_ms: float
    throughput_windows_per_sec: float
    model_size_bytes: Optional[int] = None
    repeated_split_spread: Optional[RepeatedSplitSpread] = None
    rejection_tradeoff_curve: list[dict[str, Any]] = Field(default_factory=list)


class ModelComparisonReport(BaseModel):
    """Comparison summary selecting the baseline model."""

    selected_model: str
    rationale: str
    models: dict[str, ModelEvaluationReport]


def wilson_confidence_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson 95% binomial confidence interval for k successes in n trials."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def evaluate_baseline_model(
    model: TrainedBaselineModel,
    test_df: pd.DataFrame,
    source_types: Sequence[str],
    version: str,
    n_train_windows: int,
    n_train_sessions: int,
    n_val_windows: int,
    n_val_sessions: int,
    result_scope_note: str,
    label_col: str = "activity_label",
    session_col: str = "session_id",
    model_size_bytes: Optional[int] = None,
    repeated_split_spread: Optional[RepeatedSplitSpread] = None,
) -> ModelEvaluationReport:
    """Evaluate a trained baseline model on an unseen held-out test DataFrame."""
    te = test_df.copy()
    if "insufficient_quality" in te.columns:
        te = te[~te["insufficient_quality"].astype(bool)]
    te = te[te[label_col].notna()].reset_index(drop=True)
    if te.empty:
        raise ValueError("Test split has no valid labelled windows to evaluate.")

    preds, mean_lat, p95_lat, throughput = model.predict_dataframe(te)
    y_true = te[label_col].astype(str).to_numpy()
    y_raw = np.array([p.raw_top_class for p in preds])
    y_final = np.array([p.predicted_label for p in preds])

    acc_raw = float(accuracy_score(y_true, y_raw))
    bal_acc_raw = float(balanced_accuracy_score(y_true, y_raw))
    macro_f1_raw = float(
        f1_score(y_true, y_raw, labels=model.classes, average="macro", zero_division=0)
    )
    ci_low, ci_high = wilson_confidence_interval(int(np.sum(y_true == y_raw)), len(y_true))

    accepted_mask = np.array([not p.rejected_as_unknown for p in preds])
    accepted_count = int(np.sum(accepted_mask))
    rejected_count = int(len(preds) - accepted_count)
    rejection_rate = rejected_count / len(preds)
    accepted_acc = (
        round(float(accuracy_score(y_true[accepted_mask], y_final[accepted_mask])), 4)
        if accepted_count > 0
        else None
    )

    # Per-class metrics over ALL 7 Core classes; missing classes report "no data".
    active_labels = sorted(set(y_true.tolist()) | set(model.classes))
    prec, rec, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_raw, labels=active_labels, average=None, zero_division=0
    )
    active_map = {
        lbl: (float(p), float(r), float(f), int(s))
        for lbl, p, r, f, s in zip(active_labels, prec, rec, f1_arr, sup_arr)
    }

    per_class: dict[str, ClassMetricEntry] = {}
    ordered_classes = list(ALL_ACTIVITY_CLASSES) + [
        c for c in active_labels if c not in ALL_ACTIVITY_CLASSES
    ]
    for cls_name in ordered_classes:
        if cls_name == "unknown":
            per_class["unknown"] = ClassMetricEntry(
                status="rejection_sink",
                support=rejected_count,
                precision="no data",
                recall="no data",
                f1="no data",
            )
        elif cls_name not in active_map or active_map[cls_name][3] == 0:
            per_class[cls_name] = ClassMetricEntry(
                status="no data",
                support="no data",
                precision="no data",
                recall="no data",
                f1="no data",
            )
        else:
            p_v, r_v, f_v, s_v = active_map[cls_name]
            per_class[cls_name] = ClassMetricEntry(
                status="evaluated",
                support=s_v,
                precision=round(p_v, 4),
                recall=round(r_v, 4),
                f1=round(f_v, 4),
            )

    cm_labels = active_labels + ["unknown"]
    cm = confusion_matrix(y_true, y_final, labels=cm_labels).tolist()

    n_test_sessions = int(te[session_col].nunique()) if session_col in te.columns else 0

    return ModelEvaluationReport(
        model_name=model.model_name,
        version=version,
        source_types=list(source_types),
        fall_detection_status=FALL_PENDING_STATEMENT,
        result_scope_note=result_scope_note,
        n_train_windows=n_train_windows,
        n_train_sessions=n_train_sessions,
        n_val_windows=n_val_windows,
        n_val_sessions=n_val_sessions,
        n_test_windows=len(te),
        n_test_sessions=n_test_sessions,
        trained_classes=model.classes,
        best_params=model.best_params,
        cv_score_train_sessions=model.cv_score,
        confidence_threshold=model.confidence_threshold,
        accuracy_raw_top_class=round(acc_raw, 4),
        balanced_accuracy_raw_top_class=round(bal_acc_raw, 4),
        macro_f1_raw_top_class=round(macro_f1_raw, 4),
        accuracy_wilson_95_ci=(ci_low, ci_high),
        rejection_rate=round(rejection_rate, 4),
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        accepted_accuracy=accepted_acc,
        per_class_metrics=per_class,
        confusion_matrix_labels=cm_labels,
        confusion_matrix=cm,
        latency_mean_ms=mean_lat,
        latency_p95_ms=p95_lat,
        throughput_windows_per_sec=throughput,
        model_size_bytes=model_size_bytes,
        repeated_split_spread=repeated_split_spread,
        rejection_tradeoff_curve=[pt.model_dump() for pt in model.rejection_curve],
    )


def compare_and_select_baseline(
    reports: dict[str, ModelEvaluationReport],
) -> ModelComparisonReport:
    """Select the preferred baseline model based on unseen performance, size, and latency."""
    if not reports:
        raise ValueError("Cannot compare empty model reports.")

    def _rank_key(rep: ModelEvaluationReport) -> tuple[float, float, float, float]:
        acc_accept = rep.accepted_accuracy if rep.accepted_accuracy is not None else 0.0
        return (
            rep.macro_f1_raw_top_class,
            acc_accept,
            -rep.latency_mean_ms,
            -float(rep.model_size_bytes or 0),
        )

    winner_name = max(reports.keys(), key=lambda name: _rank_key(reports[name]))
    w = reports[winner_name]

    other_parts = []
    for name, r in reports.items():
        if name == winner_name:
            continue
        other_parts.append(
            f"{name} achieved macro F1={r.macro_f1_raw_top_class:.4f}, "
            f"mean latency={r.latency_mean_ms:.3f} ms/window, "
            f"size={r.model_size_bytes or 'N/A'} bytes"
        )
    other_summary = "; ".join(other_parts) if other_parts else "no other candidate evaluated"

    rationale = (
        f"Selected {winner_name} as the Phase 4 baseline because it achieved "
        f"macro F1={w.macro_f1_raw_top_class:.4f} and balanced accuracy={w.balanced_accuracy_raw_top_class:.4f} "
        f"on {w.n_test_windows} unseen test windows ({w.n_test_sessions} sessions), with "
        f"accepted-sample accuracy={w.accepted_accuracy} at rejection rate={w.rejection_rate:.4f}, "
        f"mean inference latency={w.latency_mean_ms:.3f} ms/window (p95={w.latency_p95_ms:.3f} ms), "
        f"and serialized bundle size={w.model_size_bytes or 'N/A'} bytes (compared to {other_summary}). "
        f"Scope note: {w.result_scope_note}."
    )

    return ModelComparisonReport(
        selected_model=winner_name,
        rationale=rationale,
        models=reports,
    )


def render_evaluation_markdown(comparison: ModelComparisonReport) -> str:
    """Render a human-readable Markdown evaluation report."""
    first = next(iter(comparison.models.values()))
    lines = [
        f"# Wi-FiSense Baseline Evaluation Report ({first.version})",
        "",
        f"> **FALL DETECTION STATUS:** {first.fall_detection_status}",
        f">",
        f"> **DATA SOURCE TYPE(S):** {', '.join(first.source_types)}",
        f">",
        f"> **SCOPE NOTE:** {first.result_scope_note}",
        "",
        f"**Selected Baseline:** `{comparison.selected_model}`",
        "",
        comparison.rationale,
        "",
        "## Dataset Split Summary",
        "",
        f"- Train: **{first.n_train_windows}** windows across **{first.n_train_sessions}** sessions",
        f"- Validation: **{first.n_val_windows}** windows across **{first.n_val_sessions}** sessions",
        f"- Test (unseen): **{first.n_test_windows}** windows across **{first.n_test_sessions}** sessions",
        "",
        "## Model Comparison (Unseen Test Split)",
        "",
        "| Model | Macro F1 | Balanced Acc | Raw Acc (95% Wilson CI) | Rejection Rate | Accepted Acc | Latency Mean / p95 (ms) | Throughput (win/s) | Model Size (bytes) |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for name, rep in comparison.models.items():
        ci = f"{rep.accuracy_raw_top_class:.4f} ({rep.accuracy_wilson_95_ci[0]:.4f}-{rep.accuracy_wilson_95_ci[1]:.4f})"
        acc_a = f"{rep.accepted_accuracy:.4f}" if rep.accepted_accuracy is not None else "no data"
        lat = f"{rep.latency_mean_ms:.3f} / {rep.latency_p95_ms:.3f}"
        sz = str(rep.model_size_bytes) if rep.model_size_bytes is not None else "N/A"
        lines.append(
            f"| `{name}` | {rep.macro_f1_raw_top_class:.4f} | {rep.balanced_accuracy_raw_top_class:.4f} | "
            f"{ci} | {rep.rejection_rate:.4f} | {acc_a} | {lat} | {rep.throughput_windows_per_sec:.1f} | {sz} |"
        )

    for name, rep in comparison.models.items():
        lines.extend(
            [
                "",
                f"## Per-Class Metrics — `{name}`",
                "",
                "| Class | Status | Support | Precision | Recall | F1 |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for cls_name, m in rep.per_class_metrics.items():
            lines.append(
                f"| `{cls_name}` | {m.status} | {m.support} | {m.precision} | {m.recall} | {m.f1} |"
            )

        lines.extend(
            [
                "",
                f"### Confusion Matrix (`{name}`, rows=true, cols=predicted)",
                "",
                "Labels: " + ", ".join(f"`{lbl}`" for lbl in rep.confusion_matrix_labels),
                "",
                "```",
                "\n".join(str(row) for row in rep.confusion_matrix),
                "```",
            ]
        )
        if rep.repeated_split_spread is not None:
            sp = rep.repeated_split_spread
            lines.extend(
                [
                    "",
                    f"**Repeated Session-Split Spread ({sp.n_repeats} repeats):** "
                    f"Accuracy = `{sp.accuracy_mean:.4f} ± {sp.accuracy_std:.4f}`, "
                    f"Macro F1 = `{sp.macro_f1_mean:.4f} ± {sp.macro_f1_std:.4f}`.",
                ]
            )

    return "\n".join(lines) + "\n"
