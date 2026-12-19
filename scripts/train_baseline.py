"""Phase 4 training, validation thresholding, evaluation, and artifact persistence."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.features.config import FeatureConfig, FeatureSelectionConfig, SplittingConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.features.selector import FeaturePipeline
from backend.features.splitter import (
    SessionRecord,
    preprocess_and_window_splits,
    split_sessions,
)
from backend.hardware.file_playback import FilePlaybackAdapter
from backend.hardware.models import DataSourceType
from backend.models.artifacts import save_model_bundle
from backend.models.baseline import train_baseline_models
from backend.models.config import ModelTrainingConfig
from backend.models.evaluator import (
    RepeatedSplitSpread,
    compare_and_select_baseline,
    evaluate_baseline_model,
    render_evaluation_markdown,
)
from backend.preprocessing.config import PreprocessingConfig


def _load_zenodo_class_sessions(
    zip_path: Path,
    activity_label: str,
    n_segments: int = 6,
    seg_len: int = 3600,
    buffer_gap: int = 400,
    nominal_rate_hz: float = 100.0,
) -> list[SessionRecord]:
    """Slice a single Zenodo .zip trace into non-overlapping contiguous segment sessions.

    Drops a `buffer_gap`-sample guard between consecutive segments so windows
    from adjacent segments can never overlap.
    """
    adapter = FilePlaybackAdapter(
        file_path=zip_path,
        source_type=DataSourceType.PUBLIC_DATASET,
        source_name=f"zenodo_7791532_{activity_label}",
        assumed_rate_hz=nominal_rate_hz,
    )
    with adapter:
        all_frames = list(adapter.iter_frames())

    sessions: list[SessionRecord] = []
    stride = seg_len + buffer_gap
    for seg_idx in range(n_segments):
        start = seg_idx * stride
        end = start + seg_len
        if end > len(all_frames):
            break
        chunk = [f.model_copy(deep=True) for f in all_frames[start:end]]
        # Give each segment its own isolated timeline offset so temporal leakage checks are exact.
        seg_base = datetime(2026, 1, 1 + seg_idx, 0, 0, 0, tzinfo=timezone.utc)
        for j, frame in enumerate(chunk):
            frame.activity_label = activity_label
            frame.timestamp_utc = seg_base + timedelta(seconds=j / nominal_rate_hz)
            frame.seq_id = j
        sessions.append(
            SessionRecord(
                session_id=f"zenodo7791532_{activity_label}_seg{seg_idx:02d}",
                frames=chunk,
                participant_id=None,
                environment_id=None,
                hardware_profile="zenodo_7791532_30sub",
            )
        )
    return sessions


def _balanced_session_split(
    by_class: dict[str, list[SessionRecord]],
    split_cfg: SplittingConfig,
) -> tuple[list[SessionRecord], list[SessionRecord], list[SessionRecord]]:
    """Split each class's sessions independently via Phase 3 splitter so all classes appear in train/val/test."""
    tr, va, te = [], [], []
    for _, cls_sessions in sorted(by_class.items()):
        s_splits = split_sessions(cls_sessions, split_cfg)
        tr.extend(s_splits.train)
        va.extend(s_splits.val)
        te.extend(s_splits.test)
    return tr, va, te


def main() -> int:
    cfg_path = "config/default_config.yaml"
    pre_cfg = PreprocessingConfig.from_yaml(cfg_path)
    feat_cfg = FeatureConfig.from_yaml(cfg_path)
    sel_cfg = FeatureSelectionConfig.from_yaml(cfg_path)
    mod_cfg = ModelTrainingConfig.from_yaml(cfg_path)

    raw_dir = Path("datasets/raw/zenodo_7791532_csi_traces")
    classes_files = {
        "walking": raw_dir / "walking.zip",
        "standing": raw_dir / "standing.zip",
        "empty": raw_dir / "empty.zip",
    }
    for cls_name, zp in classes_files.items():
        if not zp.exists():
            raise FileNotFoundError(f"Missing Zenodo 7791532 file for {cls_name}: {zp}")

    by_class = {
        cls_name: _load_zenodo_class_sessions(
            zp, cls_name, nominal_rate_hz=pre_cfg.target_rate_hz
        )
        for cls_name, zp in classes_files.items()
    }

    split_cfg = SplittingConfig(
        mode="session",
        train_ratio=0.50,
        val_ratio=0.17,
        test_ratio=0.33,
        seed=mod_cfg.random_seed,
    )
    all_sessions = [s for lst in by_class.values() for s in lst]
    # Use class-stratified session split built on Phase 3 split_sessions
    train_s, val_s, test_s = _balanced_session_split(by_class, split_cfg)

    from backend.features.splitter import SessionSplits, SplitManifest, verify_no_window_leakage

    manifest = SplitManifest(
        requested_mode="session_stratified_per_class",
        effective_mode="session",
        fallback_used=True,
        warnings=[
            "Zenodo 7791532 lacks participant/room metadata; split by non-overlapping recording segments per class."
        ],
        seed=mod_cfg.random_seed,
        source_types=[DataSourceType.PUBLIC_DATASET.value],
        hardware_profiles=["zenodo_7791532_30sub"],
        mixed_hardware_detected=False,
        train_session_ids=[s.session_id for s in train_s],
        val_session_ids=[s.session_id for s in val_s],
        test_session_ids=[s.session_id for s in test_s],
    )
    splits = SessionSplits(train=train_s, val=val_s, test=test_s, manifest=manifest)

    # Preprocess and window with train-only normalization if configured
    win_splits = preprocess_and_window_splits(splits, pre_cfg)
    verify_no_window_leakage(win_splits["train"], win_splits["val"], win_splits["test"])

    extractor = CSIFeatureExtractor(feat_cfg)
    df_train, _ = extractor.extract_table(win_splits["train"])
    df_val, _ = extractor.extract_table(win_splits["val"])
    df_test, _ = extractor.extract_table(win_splits["test"])

    # Re-fit feature selection strictly on Phase 4 train split only
    feat_pipeline = FeaturePipeline(sel_cfg)
    sel_report = feat_pipeline.fit(df_train, extractor.feature_names)

    models = train_baseline_models(
        train_df=df_train,
        val_df=df_val,
        feature_pipeline=feat_pipeline,
        config=mod_cfg,
    )

    # Repeated-split spread across 3 seeds over the same non-overlapping segments
    spread_records: dict[str, tuple[list[float], list[float]]] = {
        "random_forest": ([], []),
        "svm_rbf": ([], []),
    }
    for rep_seed in (42, 101, 202):
        rep_cfg = split_cfg.model_copy(update={"seed": rep_seed})
        r_tr, r_va, r_te = _balanced_session_split(by_class, rep_cfg)
        r_splits = SessionSplits(train=r_tr, val=r_va, test=r_te, manifest=manifest)
        r_wins = preprocess_and_window_splits(r_splits, pre_cfg)
        r_df_tr, _ = extractor.extract_table(r_wins["train"])
        r_df_va, _ = extractor.extract_table(r_wins["val"])
        r_df_te, _ = extractor.extract_table(r_wins["test"])
        r_pipe = FeaturePipeline(sel_cfg)
        r_pipe.fit(r_df_tr, extractor.feature_names)
        r_models = train_baseline_models(r_df_tr, r_df_va, r_pipe, mod_cfg)
        for mname, mod in r_models.items():
            ev = evaluate_baseline_model(
                mod,
                r_df_te,
                source_types=[DataSourceType.PUBLIC_DATASET.value],
                version="repeat",
                n_train_windows=len(r_df_tr),
                n_train_sessions=len(r_tr),
                n_val_windows=len(r_df_va),
                n_val_sessions=len(r_va),
                result_scope_note="repeat",
            )
            spread_records[mname][0].append(ev.accuracy_raw_top_class)
            spread_records[mname][1].append(ev.macro_f1_raw_top_class)

    scope_note = (
        "PIPELINE VERIFICATION, NOT ACTIVITY ACCURACY — Zenodo 7791532 walking, standing, and empty "
        "traces are three separate single-archive recordings without participant/session metadata, so a "
        "classifier may learn recording-session conditions rather than pure activity dynamics."
    )
    version = "v0.1.0-zenodo7791532-baseline"
    split_manifest_id = f"zenodo7791532_seed{mod_cfg.random_seed}"

    # Save each candidate bundle first to measure exact serialized model_size_bytes, then evaluate
    eval_reports = {}
    artifacts_root = Path(mod_cfg.artifacts_dir)
    for mname, mod in models.items():
        tmp_dir = artifacts_root / f"{version}_{mname}"
        save_model_bundle(
            bundle_dir=tmp_dir,
            model=mod,
            version=f"{version}-{mname}",
            preproc_config=pre_cfg,
            feature_config=feat_cfg,
            selection_config=sel_cfg,
            split_manifest=manifest,
            split_manifest_id=split_manifest_id,
            source_types=[DataSourceType.PUBLIC_DATASET.value],
            seed=mod_cfg.random_seed,
        )
        m_size = (tmp_dir / "model.joblib").stat().st_size
        accs, f1s = spread_records[mname]
        spread = RepeatedSplitSpread(
            n_repeats=len(accs),
            accuracy_mean=round(float(np.mean(accs)), 4),
            accuracy_std=round(float(np.std(accs)), 4),
            macro_f1_mean=round(float(np.mean(f1s)), 4),
            macro_f1_std=round(float(np.std(f1s)), 4),
        )
        eval_reports[mname] = evaluate_baseline_model(
            model=mod,
            test_df=df_test,
            source_types=[DataSourceType.PUBLIC_DATASET.value],
            version=version,
            n_train_windows=len(df_train),
            n_train_sessions=len(train_s),
            n_val_windows=len(df_val),
            n_val_sessions=len(val_s),
            result_scope_note=scope_note,
            model_size_bytes=m_size,
            repeated_split_spread=spread,
        )

    comparison = compare_and_select_baseline(eval_reports)
    winner = models[comparison.selected_model]

    # Save final selected baseline bundle with full comparison report
    final_bundle_dir = artifacts_root / version
    save_model_bundle(
        bundle_dir=final_bundle_dir,
        model=winner,
        version=version,
        preproc_config=pre_cfg,
        feature_config=feat_cfg,
        selection_config=sel_cfg,
        split_manifest=manifest,
        split_manifest_id=split_manifest_id,
        source_types=[DataSourceType.PUBLIC_DATASET.value],
        seed=mod_cfg.random_seed,
        comparison_report=comparison,
    )

    eval_dir = Path(mod_cfg.evaluation_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "baseline_evaluation.json").write_text(
        comparison.model_dump_json(indent=2), encoding="utf-8"
    )
    (eval_dir / "baseline_evaluation.md").write_text(
        render_evaluation_markdown(comparison), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "selected_model": comparison.selected_model,
                "bundle_dir": str(final_bundle_dir),
                "kept_features_count": len(sel_report.kept_features),
                "kept_features": sel_report.kept_features,
                "rationale": comparison.rationale,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
