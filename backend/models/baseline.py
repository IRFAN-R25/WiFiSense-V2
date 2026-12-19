"""Baseline Random Forest and calibrated RBF-SVM classifiers with unknown rejection."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.svm import SVC

from backend.features.selector import FeaturePipeline
from backend.models.config import ModelTrainingConfig


class RejectionTradeoffPoint(BaseModel):
    """Single validation point on the rejection-rate vs accepted-accuracy curve."""

    threshold: float
    total_samples: int
    accepted_samples: int
    rejected_samples: int
    rejection_rate: float
    accepted_accuracy: Optional[float]


class PredictionResult(BaseModel):
    """Per-window prediction with calibrated probabilities and unknown rejection."""

    window_id: str
    predicted_label: str
    raw_top_class: str
    max_confidence: float
    calibrated_probabilities: dict[str, float]
    novelty_score: Optional[float] = None
    novelty_outlier: bool = False
    rejected_as_unknown: bool = False
    rejection_reason: Optional[str] = None


@dataclass
class TrainedBaselineModel:
    """Container holding a trained baseline classifier, train-fitted pipeline, and thresholds."""

    model_name: str  # "random_forest" | "svm_rbf"
    classifier: Any
    feature_pipeline: FeaturePipeline
    classes: list[str]
    confidence_threshold: float
    novelty_detector: Optional[IsolationForest]
    best_params: dict[str, Any]
    cv_score: float
    cv_folds_used: int
    rejection_curve: list[RejectionTradeoffPoint] = field(default_factory=list)

    def predict_dataframe(
        self, df: pd.DataFrame
    ) -> tuple[list[PredictionResult], float, float, float]:
        """Run inference on a feature DataFrame and measure latency & throughput."""
        if df.empty:
            return [], 0.0, 0.0, 0.0

        X = self.feature_pipeline.transform(df)
        per_sample_ms: list[float] = []

        t_batch_start = time.perf_counter()
        probs = self.classifier.predict_proba(X)
        novelty_flags = (
            self.novelty_detector.predict(X) == -1
            if self.novelty_detector is not None
            else np.zeros(len(X), dtype=bool)
        )
        novelty_scores = (
            self.novelty_detector.decision_function(X)
            if self.novelty_detector is not None
            else np.zeros(len(X), dtype=float)
        )
        batch_elapsed_s = max(time.perf_counter() - t_batch_start, 1e-9)

        # Also time single-window latency across up to 50 windows for honest p95 reporting.
        sample_cap = min(len(X), 50)
        for idx in range(sample_cap):
            row = X[idx : idx + 1]
            t0 = time.perf_counter()
            _ = self.classifier.predict_proba(row)
            if self.novelty_detector is not None:
                _ = self.novelty_detector.predict(row)
            per_sample_ms.append((time.perf_counter() - t0) * 1000.0)

        results: list[PredictionResult] = []
        win_ids = (
            df["window_id"].astype(str).tolist()
            if "window_id" in df.columns
            else [f"w_{i}" for i in range(len(df))]
        )

        for idx in range(len(df)):
            prob_vec = probs[idx]
            prob_map = {cls: round(float(p), 6) for cls, p in zip(self.classes, prob_vec)}
            top_idx = int(np.argmax(prob_vec))
            top_cls = self.classes[top_idx]
            max_conf = float(prob_vec[top_idx])
            is_novel_out = bool(novelty_flags[idx])
            nov_score = (
                round(float(novelty_scores[idx]), 6)
                if self.novelty_detector is not None
                else None
            )

            reasons: list[str] = []
            if max_conf < self.confidence_threshold:
                reasons.append(
                    f"confidence {max_conf:.3f} < threshold {self.confidence_threshold:.3f}"
                )
            if is_novel_out:
                reasons.append("novelty_detector_out_of_distribution")

            rejected = len(reasons) > 0
            pred_label = "unknown" if rejected else top_cls

            results.append(
                PredictionResult(
                    window_id=win_ids[idx],
                    predicted_label=pred_label,
                    raw_top_class=top_cls,
                    max_confidence=round(max_conf, 6),
                    calibrated_probabilities=prob_map,
                    novelty_score=nov_score,
                    novelty_outlier=is_novel_out,
                    rejected_as_unknown=rejected,
                    rejection_reason="; ".join(reasons) if reasons else None,
                )
            )

        mean_lat = float(np.mean(per_sample_ms)) if per_sample_ms else 0.0
        p95_lat = float(np.percentile(per_sample_ms, 95)) if per_sample_ms else 0.0
        throughput = float(len(X) / batch_elapsed_s)
        return results, round(mean_lat, 4), round(p95_lat, 4), round(throughput, 2)


def _filter_valid_labeled_rows(
    df: pd.DataFrame, label_col: str = "activity_label"
) -> pd.DataFrame:
    """Keep sufficient-quality rows with valid known training labels."""
    out = df.copy()
    if "insufficient_quality" in out.columns:
        out = out[~out["insufficient_quality"].astype(bool)]
    out = out[out[label_col].notna()]
    out = out[out[label_col].astype(str) != "unknown"]
    return out.reset_index(drop=True)


def _session_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    max_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build CV folds strictly grouped by session_id (never by window)."""
    unique_groups = np.unique(groups)
    n_splits = min(max_folds, len(unique_groups))
    if n_splits < 2:
        raise ValueError(
            f"Need at least 2 distinct training sessions for session-grouped CV, got {len(unique_groups)}."
        )

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in splitter.split(X, y, groups):
        if len(np.unique(y[tr_idx])) >= 2:
            folds.append((tr_idx, va_idx))
    if len(folds) >= 2:
        return folds

    gkf = GroupKFold(n_splits=n_splits)
    return [
        (tr_idx, va_idx)
        for tr_idx, va_idx in gkf.split(X, y, groups)
        if len(np.unique(y[tr_idx])) >= 2
    ]


def _score_metric(y_true: np.ndarray, y_pred: np.ndarray, criterion: str) -> float:
    if criterion == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if criterion == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _tune_rejection_threshold(
    probs: np.ndarray,
    classes: list[str],
    y_val: np.ndarray,
    novelty_outliers: np.ndarray,
    thresholds: Sequence[float],
    min_accepted_fraction: float,
) -> tuple[float, list[RejectionTradeoffPoint]]:
    """Choose rejection threshold strictly on validation data only."""
    curve: list[RejectionTradeoffPoint] = []
    top_idx = np.argmax(probs, axis=1)
    max_conf = probs[np.arange(len(probs)), top_idx]
    pred_cls = np.array([classes[i] for i in top_idx])

    best_thr = float(min(thresholds))
    best_score = -1.0

    for thr in sorted(thresholds):
        rejected = (max_conf < thr) | novelty_outliers
        accepted = ~rejected
        n_total = len(y_val)
        n_acc = int(np.sum(accepted))
        n_rej = int(np.sum(rejected))
        rej_rate = n_rej / n_total if n_total > 0 else 0.0
        acc_on_accepted = (
            round(float(accuracy_score(y_val[accepted], pred_cls[accepted])), 4)
            if n_acc > 0
            else None
        )
        curve.append(
            RejectionTradeoffPoint(
                threshold=float(thr),
                total_samples=n_total,
                accepted_samples=n_acc,
                rejected_samples=n_rej,
                rejection_rate=round(rej_rate, 4),
                accepted_accuracy=acc_on_accepted,
            )
        )

        acc_frac = n_acc / n_total if n_total > 0 else 0.0
        if acc_frac >= min_accepted_fraction and acc_on_accepted is not None:
            # Prefer highest accepted accuracy, gently rewarding lower rejection on ties.
            candidate_score = acc_on_accepted - 0.05 * rej_rate
            if candidate_score > best_score:
                best_score = candidate_score
                best_thr = float(thr)

    return best_thr, curve


def _build_svm_estimator(
    c_val: float,
    gamma: str,
    min_class_count: int,
    seed: int,
    class_weight: Optional[str] = None,
) -> Any:
    base_svc = SVC(
        C=c_val,
        gamma=gamma,
        kernel="rbf",
        class_weight=class_weight,
        random_state=seed,
    )
    calib_cv = min(3, min_class_count)
    if calib_cv >= 2:
        return CalibratedClassifierCV(
            estimator=base_svc, method="sigmoid", cv=calib_cv, ensemble=False
        )
    return CalibratedClassifierCV(
        estimator=base_svc, method="sigmoid", cv=2, ensemble=False
    )


def train_baseline_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_pipeline: FeaturePipeline,
    config: ModelTrainingConfig,
    label_col: str = "activity_label",
    session_col: str = "session_id",
) -> dict[str, TrainedBaselineModel]:
    """Train & tune Random Forest and RBF-SVM using train+val splits only."""
    tr = _filter_valid_labeled_rows(train_df, label_col=label_col)
    va = _filter_valid_labeled_rows(val_df, label_col=label_col)
    if tr.empty or va.empty:
        raise ValueError("Both train and val splits must contain valid labelled rows.")

    y_tr = tr[label_col].astype(str).to_numpy()
    y_va = va[label_col].astype(str).to_numpy()
    classes = sorted(np.unique(y_tr).tolist())
    if len(classes) < 2:
        raise ValueError(f"Need >= 2 training classes, got {classes}.")

    X_tr = feature_pipeline.transform(tr)
    X_va = feature_pipeline.transform(va)
    groups_tr = tr[session_col].astype(str).to_numpy()

    folds = _session_cv_splits(X_tr, y_tr, groups_tr, config.cv_folds, config.random_seed)

    # Fit optional novelty detector strictly on training features only.
    novelty: Optional[IsolationForest] = None
    if config.novelty_method == "isolation_forest":
        novelty = IsolationForest(
            contamination=config.novelty_contamination,
            random_state=config.random_seed,
            n_jobs=1,
        )
        novelty.fit(X_tr)
    val_novelty_out = (
        novelty.predict(X_va) == -1
        if novelty is not None
        else np.zeros(len(X_va), dtype=bool)
    )

    trained: dict[str, TrainedBaselineModel] = {}

    # 1. Random Forest hyperparameter search (session-grouped CV on train only)
    best_rf_score = -1.0
    best_rf_params: dict[str, Any] = {}
    best_rf_est: Optional[RandomForestClassifier] = None

    for n_est, max_d, min_leaf in itertools.product(
        config.rf_n_estimators, config.rf_max_depth, config.rf_min_samples_leaf
    ):
        est = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_d,
            min_samples_leaf=min_leaf,
            class_weight=config.class_weight,
            random_state=config.random_seed,
            n_jobs=1,
        )
        fold_scores = []
        for f_tr, f_va in folds:
            m = clone(est)
            m.fit(X_tr[f_tr], y_tr[f_tr])
            preds = m.predict(X_tr[f_va])
            fold_scores.append(_score_metric(y_tr[f_va], preds, config.selection_criterion))
        mean_cv = float(np.mean(fold_scores))
        if mean_cv > best_rf_score:
            best_rf_score = mean_cv
            best_rf_params = {
                "n_estimators": n_est,
                "max_depth": max_d,
                "min_samples_leaf": min_leaf,
            }
            best_rf_est = est

    assert best_rf_est is not None
    best_rf_est.fit(X_tr, y_tr)
    rf_val_probs = best_rf_est.predict_proba(X_va)
    rf_classes = best_rf_est.classes_.tolist()
    rf_thr, rf_curve = _tune_rejection_threshold(
        rf_val_probs,
        rf_classes,
        y_va,
        val_novelty_out,
        config.rejection_thresholds,
        config.min_accepted_fraction,
    )
    trained["random_forest"] = TrainedBaselineModel(
        model_name="random_forest",
        classifier=best_rf_est,
        feature_pipeline=feature_pipeline,
        classes=rf_classes,
        confidence_threshold=rf_thr,
        novelty_detector=novelty,
        best_params=best_rf_params,
        cv_score=round(best_rf_score, 4),
        cv_folds_used=len(folds),
        rejection_curve=rf_curve,
    )

    # 2. RBF-SVM with probability calibration (session-grouped CV on train only)
    best_svm_score = -1.0
    best_svm_params: dict[str, Any] = {}
    best_svm_c = config.svm_c_values[0]
    best_svm_g = config.svm_gamma_values[0]

    for c_val, gamma in itertools.product(config.svm_c_values, config.svm_gamma_values):
        fold_scores = []
        for f_tr, f_va in folds:
            _, counts = np.unique(y_tr[f_tr], return_counts=True)
            est = _build_svm_estimator(
                c_val, gamma, int(np.min(counts)), config.random_seed, config.class_weight
            )
            est.fit(X_tr[f_tr], y_tr[f_tr])
            preds = est.predict(X_tr[f_va])
            fold_scores.append(_score_metric(y_tr[f_va], preds, config.selection_criterion))
        mean_cv = float(np.mean(fold_scores))
        if mean_cv > best_svm_score:
            best_svm_score = mean_cv
            best_svm_c = c_val
            best_svm_g = gamma
            best_svm_params = {"C": c_val, "gamma": gamma, "kernel": "rbf", "calibration": "sigmoid"}

    _, full_counts = np.unique(y_tr, return_counts=True)
    final_svm = _build_svm_estimator(
        best_svm_c,
        best_svm_g,
        int(np.min(full_counts)),
        config.random_seed,
        config.class_weight,
    )
    final_svm.fit(X_tr, y_tr)
    svm_val_probs = final_svm.predict_proba(X_va)
    svm_classes = final_svm.classes_.tolist()
    svm_thr, svm_curve = _tune_rejection_threshold(
        svm_val_probs,
        svm_classes,
        y_va,
        val_novelty_out,
        config.rejection_thresholds,
        config.min_accepted_fraction,
    )
    trained["svm_rbf"] = TrainedBaselineModel(
        model_name="svm_rbf",
        classifier=final_svm,
        feature_pipeline=feature_pipeline,
        classes=svm_classes,
        confidence_threshold=svm_thr,
        novelty_detector=novelty,
        best_params=best_svm_params,
        cv_score=round(best_svm_score, 4),
        cv_folds_used=len(folds),
        rejection_curve=svm_curve,
    )

    return trained
