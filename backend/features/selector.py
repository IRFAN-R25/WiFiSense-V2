"""Train-only feature scaling and feature selection for Wi-FiSense."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.preprocessing import StandardScaler

from backend.features.config import FeatureSelectionConfig


class FeatureSelectionReport(BaseModel):
    """Audit report of features kept/dropped by train-only selection."""

    initial_features: list[str]
    dropped_non_finite: list[str] = Field(default_factory=list)
    dropped_low_variance: list[str] = Field(default_factory=list)
    dropped_high_correlation: list[str] = Field(default_factory=list)
    dropped_low_importance: list[str] = Field(default_factory=list)
    kept_features: list[str]
    importance_method: str
    feature_importances: dict[str, float] = Field(default_factory=dict)
    fitted_on_session_ids: list[str] = Field(default_factory=list)


class FeaturePipeline:
    """Fits scaling, variance threshold, correlation filter, and importance on train only."""

    def __init__(self, config: FeatureSelectionConfig) -> None:
        self.config = config
        self._fitted = False
        self._scaler = StandardScaler()
        self._kept_features: list[str] = []
        self._report: Optional[FeatureSelectionReport] = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def kept_features(self) -> list[str]:
        if not self._fitted:
            raise RuntimeError("FeaturePipeline must be fitted before accessing kept_features.")
        return list(self._kept_features)

    @property
    def report(self) -> FeatureSelectionReport:
        if not self._fitted or self._report is None:
            raise RuntimeError("FeaturePipeline must be fitted before accessing report.")
        return self._report

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_names: Sequence[str],
        label_col: str = "activity_label",
        session_col: str = "session_id",
    ) -> FeatureSelectionReport:
        """Fit variance filter, correlation filter, importance selector, and scaler on train only."""
        if train_df.empty:
            raise ValueError("Cannot fit FeaturePipeline on an empty training DataFrame.")

        # Exclude windows explicitly marked insufficient_quality if any slipped through.
        df = train_df.copy()
        if "insufficient_quality" in df.columns:
            df = df[~df["insufficient_quality"].astype(bool)]
        if df.empty:
            raise ValueError("No sufficient-quality training rows available to fit FeaturePipeline.")

        initial = list(feature_names)
        X_df = df[initial].astype(float)

        # 1. Drop columns containing NaN/Inf in training rows
        finite_cols = [c for c in initial if np.all(np.isfinite(X_df[c].to_numpy()))]
        dropped_non_finite = [c for c in initial if c not in finite_cols]
        if not finite_cols:
            raise ValueError("All features contain non-finite values in training data.")
        X_df = X_df[finite_cols]

        # 2. Variance threshold (on raw training feature scale)
        vt = VarianceThreshold(threshold=self.config.variance_threshold)
        vt.fit(X_df.to_numpy())
        vt_mask = vt.get_support()
        after_vt = [c for c, keep in zip(finite_cols, vt_mask) if keep]
        dropped_low_var = [c for c, keep in zip(finite_cols, vt_mask) if not keep]
        if not after_vt:
            after_vt = finite_cols[:1]
            dropped_low_var = [c for c in finite_cols if c not in after_vt]

        # 3. Correlation filter on training data only
        corr_matrix = X_df[after_vt].corr().abs()
        upper_mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
        upper = corr_matrix.where(upper_mask)
        dropped_corr = [
            col for col in upper.columns if any(upper[col] > self.config.correlation_threshold)
        ]
        after_corr = [c for c in after_vt if c not in set(dropped_corr)]
        if not after_corr:
            after_corr = after_vt[:1]
            dropped_corr = [c for c in after_vt if c not in after_corr]

        # 4. Importance-based selection (fitted on train features + train labels only)
        importances: dict[str, float] = {}
        dropped_imp: list[str] = []
        kept = list(after_corr)

        has_labels = (
            label_col in df.columns
            and df[label_col].notna().all()
            and df[label_col].nunique() >= 2
        )

        if self.config.importance_method != "none" and has_labels and len(after_corr) > 1:
            X_imp = X_df[after_corr].to_numpy()
            y_imp = df[label_col].astype(str).to_numpy()

            if self.config.importance_method == "random_forest":
                rf = RandomForestClassifier(
                    n_estimators=100,
                    random_state=self.config.seed,
                    n_jobs=1,
                )
                rf.fit(X_imp, y_imp)
                scores = rf.feature_importances_
            else:
                scores = mutual_info_classif(
                    X_imp, y_imp, random_state=self.config.seed
                )

            importances = {
                col: round(float(score), 6) for col, score in zip(after_corr, scores)
            }
            ranked = sorted(after_corr, key=lambda c: (-importances[c], c))
            kept = [c for c in ranked if importances[c] >= self.config.min_importance]
            if self.config.top_k_features is not None:
                kept = kept[: self.config.top_k_features]
            if not kept:
                kept = [ranked[0]]
            # Preserve deterministic original feature order
            kept_set = set(kept)
            kept = [c for c in after_corr if c in kept_set]
            dropped_imp = [c for c in after_corr if c not in kept_set]
        else:
            importances = {c: 1.0 for c in after_corr}

        # 5. Fit scaler strictly on training rows and selected features
        self._scaler.fit(X_df[kept].to_numpy())
        self._kept_features = kept
        self._fitted = True

        sess_ids = (
            sorted(df[session_col].astype(str).unique().tolist())
            if session_col in df.columns
            else []
        )
        self._report = FeatureSelectionReport(
            initial_features=initial,
            dropped_non_finite=dropped_non_finite,
            dropped_low_variance=dropped_low_var,
            dropped_high_correlation=dropped_corr,
            dropped_low_importance=dropped_imp,
            kept_features=kept,
            importance_method=self.config.importance_method,
            feature_importances=importances,
            fitted_on_session_ids=sess_ids,
        )
        return self._report

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Apply train-fitted feature selection and scaling without refitting."""
        if not self._fitted:
            raise RuntimeError("FeaturePipeline must be fitted on training data before transform.")
        if df.empty:
            return np.empty((0, len(self._kept_features)), dtype=float)
        X = df[self._kept_features].astype(float).to_numpy()
        return self._scaler.transform(X)
