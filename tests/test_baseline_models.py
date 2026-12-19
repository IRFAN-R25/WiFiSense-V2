"""Unit tests for Phase 4 baseline models, rejection, metrics, and SHA-256 artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.features.config import FeatureConfig, FeatureSelectionConfig, SplittingConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.features.selector import FeaturePipeline
from backend.features.splitter import SessionRecord, preprocess_and_window_splits, split_sessions
from backend.hardware.models import DataSourceType
from backend.hardware.simulator import SimulatedCSIAdapter
from backend.models.artifacts import (
    ArtifactIntegrityError,
    load_verified_bundle,
    save_model_bundle,
    verify_bundle_hashes,
)
from backend.models.baseline import TrainedBaselineModel, train_baseline_models
from backend.models.config import ALL_ACTIVITY_CLASSES, ModelTrainingConfig
from backend.models.evaluator import (
    FALL_PENDING_STATEMENT,
    compare_and_select_baseline,
    evaluate_baseline_model,
    render_evaluation_markdown,
    wilson_confidence_interval,
)
from backend.preprocessing.config import PreprocessingConfig


def _build_two_class_splits(seed_offset: int = 0):
    pre_cfg = PreprocessingConfig(
        target_rate_hz=100.0,
        outlier_method="none",
        filter_method="none",
        window_seconds=1.5,
        stride_seconds=0.5,
    )
    feat_cfg = FeatureConfig()
    sel_cfg = FeatureSelectionConfig(
        variance_threshold=1e-6,
        correlation_threshold=0.98,
        importance_method="random_forest",
        top_k_features=10,
        seed=42,
    )

    sessions: list[SessionRecord] = []
    for seg in range(4):
        for act in ("walking", "standing"):
            sim = SimulatedCSIAdapter(
                num_frames=250,
                num_subcarriers=10,
                activity_label="walking" if act == "walking" else "sitting",
                seed=seed_offset + seg * 10 + (1 if act == "walking" else 2),
            )
            with sim:
                frames = list(sim.iter_frames())
            for f in frames:
                f.activity_label = act
            sessions.append(
                SessionRecord(
                    session_id=f"{act}_s{seg}",
                    frames=frames,
                    participant_id=f"P{seg}",
                    environment_id="room_test",
                )
            )

    splits = split_sessions(
        sessions,
        SplittingConfig(mode="participant_grouped", train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=42),
    )
    win_splits = preprocess_and_window_splits(splits, pre_cfg)
    ext = CSIFeatureExtractor(feat_cfg)
    df_tr, _ = ext.extract_table(win_splits["train"])
    df_va, _ = ext.extract_table(win_splits["val"])
    df_te, _ = ext.extract_table(win_splits["test"])
    return pre_cfg, feat_cfg, sel_cfg, ext, splits, df_tr, df_va, df_te


def test_reproducibility_missing_classes_and_report_headers() -> None:
    pre_cfg, feat_cfg, sel_cfg, ext, splits, df_tr, df_va, df_te = _build_two_class_splits()

    pipe1 = FeaturePipeline(sel_cfg)
    pipe1.fit(df_tr, ext.feature_names)
    pipe2 = FeaturePipeline(sel_cfg)
    pipe2.fit(df_tr, ext.feature_names)

    mod_cfg = ModelTrainingConfig(
        random_seed=42,
        cv_folds=2,
        rf_n_estimators=[20],
        rf_max_depth=[5],
        rf_min_samples_leaf=[1],
        svm_c_values=[1.0],
        svm_gamma_values=["scale"],
    )
    m1 = train_baseline_models(df_tr, df_va, pipe1, mod_cfg)
    m2 = train_baseline_models(df_tr, df_va, pipe2, mod_cfg)

    p1, _, _, _ = m1["random_forest"].predict_dataframe(df_te)
    p2, _, _, _ = m2["random_forest"].predict_dataframe(df_te)
    assert p1 == p2

    rep_rf = evaluate_baseline_model(
        m1["random_forest"],
        df_te,
        source_types=[DataSourceType.SIMULATED.value],
        version="test-v1",
        n_train_windows=len(df_tr),
        n_train_sessions=len(splits.train),
        n_val_windows=len(df_va),
        n_val_sessions=len(splits.val),
        result_scope_note="SIMULATED software test only",
    )
    rep_svm = evaluate_baseline_model(
        m1["svm_rbf"],
        df_te,
        source_types=[DataSourceType.SIMULATED.value],
        version="test-v1",
        n_train_windows=len(df_tr),
        n_train_sessions=len(splits.train),
        n_val_windows=len(df_va),
        n_val_sessions=len(splits.val),
        result_scope_note="SIMULATED software test only",
    )

    assert rep_rf.fall_detection_status == FALL_PENDING_STATEMENT
    assert rep_rf.source_types == ["SIMULATED"]
    # Missing classes must report "no data", never 0.0
    for missing_cls in ("sitting", "lying_down", "other_normal", "fall_like"):
        entry = rep_rf.per_class_metrics[missing_cls]
        assert entry.status == "no data"
        assert entry.precision == "no data"
        assert entry.recall == "no data"
        assert entry.f1 == "no data"
        assert entry.support == "no data"

    comp = compare_and_select_baseline({"random_forest": rep_rf, "svm_rbf": rep_svm})
    md = render_evaluation_markdown(comp)
    assert FALL_PENDING_STATEMENT in md
    assert "SIMULATED" in md
    for cls_name in ALL_ACTIVITY_CLASSES:
        assert cls_name in md


def test_ood_rejection_and_no_test_fit() -> None:
    pre_cfg, feat_cfg, sel_cfg, ext, splits, df_tr, df_va, df_te = _build_two_class_splits()
    pipe = FeaturePipeline(sel_cfg)
    pipe.fit(df_tr, ext.feature_names)

    mod_cfg = ModelTrainingConfig(
        random_seed=42,
        cv_folds=2,
        rf_n_estimators=[20],
        rf_max_depth=[5],
        rf_min_samples_leaf=[1],
        svm_c_values=[1.0],
        svm_gamma_values=["scale"],
    )
    models = train_baseline_models(df_tr, df_va, pipe, mod_cfg)
    rf = models["random_forest"]

    # Out-of-distribution input (1000x magnitude shift across selected features)
    ood_df = df_te.copy()
    for col in pipe.kept_features:
        ood_df[col] = ood_df[col] * 1000.0 + 5000.0

    preds, _, _, _ = rf.predict_dataframe(ood_df)
    assert all(p.rejected_as_unknown for p in preds)
    assert all(p.predicted_label == "unknown" for p in preds)

    # Pipeline & novelty detector statistics must remain untouched by test inference
    mean_before = pipe._scaler.mean_.copy()  # noqa: SLF001
    _ = rf.predict_dataframe(ood_df)
    assert np.array_equal(mean_before, pipe._scaler.mean_)  # noqa: SLF001


def test_artifact_sha256_verification_and_tamper_refusal(tmp_path: Path) -> None:
    pre_cfg, feat_cfg, sel_cfg, ext, splits, df_tr, df_va, df_te = _build_two_class_splits()
    pipe = FeaturePipeline(sel_cfg)
    pipe.fit(df_tr, ext.feature_names)
    mod_cfg = ModelTrainingConfig(
        random_seed=42,
        cv_folds=2,
        rf_n_estimators=[20],
        rf_max_depth=[5],
        rf_min_samples_leaf=[1],
        svm_c_values=[1.0],
        svm_gamma_values=["scale"],
    )
    models = train_baseline_models(df_tr, df_va, pipe, mod_cfg)
    rf = models["random_forest"]

    bundle_dir = tmp_path / "bundle_v1"
    save_model_bundle(
        bundle_dir=bundle_dir,
        model=rf,
        version="v_test",
        preproc_config=pre_cfg,
        feature_config=feat_cfg,
        selection_config=sel_cfg,
        split_manifest=splits.manifest,
        split_manifest_id="split_test",
        source_types=["SIMULATED"],
        seed=42,
    )

    loaded = load_verified_bundle(bundle_dir)
    p_orig, _, _, _ = rf.predict_dataframe(df_te)
    p_load, _, _, _ = loaded.predict_dataframe(df_te)
    assert p_orig == p_load

    # Tamper with thresholds.json -> must refuse
    (bundle_dir / "thresholds.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 hash mismatch"):
        load_verified_bundle(bundle_dir)

    # Restore hash check test for stray untrusted .pkl file
    verify_bundle_hashes  # referenced cleanly
    bad_dir = tmp_path / "bundle_pkl"
    save_model_bundle(
        bundle_dir=bad_dir,
        model=rf,
        version="v_test2",
        preproc_config=pre_cfg,
        feature_config=feat_cfg,
        selection_config=sel_cfg,
        split_manifest=splits.manifest,
        split_manifest_id="split_test",
        source_types=["SIMULATED"],
        seed=42,
    )
    (bad_dir / "untrusted.pkl").write_bytes(b"pickle_bytes")
    with pytest.raises(ArtifactIntegrityError, match="Untrusted pickle"):
        load_verified_bundle(bad_dir)


def test_metrics_match_hand_calculated_tiny_example() -> None:
    """Verify accuracy, balanced acc, precision, recall, F1, and CM on exact hand math."""

    class TinyMockClassifier:
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            # 4 samples: [walk, walk, stand, stand] predicted as [walk, stand, stand, stand]
            return np.array(
                [
                    [0.9, 0.1],  # true walk -> pred walk (TP_walk)
                    [0.3, 0.7],  # true walk -> pred stand (FN_walk, FP_stand)
                    [0.2, 0.8],  # true stand -> pred stand (TP_stand)
                    [0.1, 0.9],  # true stand -> pred stand (TP_stand)
                ]
            )

    class IdentityPipeline:
        def transform(self, df: pd.DataFrame) -> np.ndarray:
            return df[["f1"]].to_numpy(dtype=float)

    mock_model = TrainedBaselineModel(
        model_name="tiny_mock",
        classifier=TinyMockClassifier(),
        feature_pipeline=IdentityPipeline(),  # type: ignore[arg-type]
        classes=["standing", "walking"],
        confidence_threshold=0.5,
        novelty_detector=None,
        best_params={},
        cv_score=1.0,
        cv_folds_used=2,
    )
    # Note: classes order ["standing", "walking"] -> col 0 is standing, col 1 is walking.
    # Let's swap cols in TinyMockClassifier return to match ["standing", "walking"] cleanly:
    class TinyMockAligned:
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            # col 0 = standing, col 1 = walking
            return np.array(
                [
                    [0.1, 0.9],  # true walking -> pred walking
                    [0.7, 0.3],  # true walking -> pred standing
                    [0.8, 0.2],  # true standing -> pred standing
                    [0.9, 0.1],  # true standing -> pred standing
                ]
            )

    mock_model.classifier = TinyMockAligned()
    tiny_df = pd.DataFrame(
        {
            "window_id": ["w0", "w1", "w2", "w3"],
            "session_id": ["s0", "s0", "s1", "s1"],
            "activity_label": ["walking", "walking", "standing", "standing"],
            "f1": [1.0, 2.0, 3.0, 4.0],
        }
    )

    rep = evaluate_baseline_model(
        mock_model,
        tiny_df,
        source_types=["SIMULATED"],
        version="tiny",
        n_train_windows=4,
        n_train_sessions=2,
        n_val_windows=2,
        n_val_sessions=1,
        result_scope_note="hand-math unit test",
    )

    # Hand calculations:
    # Accuracy = 3/4 = 0.75
    # walking: TP=1, FP=0, FN=1 -> P=1.0, R=0.5, F1=2/3=0.6667
    # standing: TP=2, FP=1, FN=0 -> P=2/3=0.6667, R=1.0, F1=4/5=0.8
    # Balanced acc = (0.5 + 1.0)/2 = 0.75
    # Macro F1 = (0.6667 + 0.8)/2 = 0.7333
    assert rep.accuracy_raw_top_class == pytest.approx(0.75, abs=1e-4)
    assert rep.balanced_accuracy_raw_top_class == pytest.approx(0.75, abs=1e-4)
    assert rep.macro_f1_raw_top_class == pytest.approx(0.7333, abs=1e-3)
    assert rep.per_class_metrics["walking"].precision == pytest.approx(1.0, abs=1e-4)
    assert rep.per_class_metrics["walking"].recall == pytest.approx(0.5, abs=1e-4)
    assert rep.per_class_metrics["walking"].f1 == pytest.approx(0.6667, abs=1e-4)
    assert rep.per_class_metrics["standing"].precision == pytest.approx(0.6667, abs=1e-4)
    assert rep.per_class_metrics["standing"].recall == pytest.approx(1.0, abs=1e-4)
    assert rep.per_class_metrics["standing"].f1 == pytest.approx(0.8, abs=1e-4)
    assert rep.rejection_rate == 0.0
    assert wilson_confidence_interval(3, 4)[0] < 0.75 < wilson_confidence_interval(3, 4)[1]


def test_class_weight_balanced_mode_trains_cleanly() -> None:
    pre_cfg, feat_cfg, sel_cfg, ext, splits, df_tr, df_va, df_te = _build_two_class_splits()
    pipe = FeaturePipeline(sel_cfg)
    pipe.fit(df_tr, ext.feature_names)
    mod_cfg = ModelTrainingConfig(
        random_seed=42,
        cv_folds=2,
        rf_n_estimators=[20],
        rf_max_depth=[5],
        rf_min_samples_leaf=[1],
        svm_c_values=[1.0],
        svm_gamma_values=["scale"],
        class_weight="balanced",
    )
    models = train_baseline_models(df_tr, df_va, pipe, mod_cfg)
    assert models["random_forest"].classifier.class_weight == "balanced"
    preds, _, _, _ = models["svm_rbf"].predict_dataframe(df_te)
    assert len(preds) == len(df_te)
