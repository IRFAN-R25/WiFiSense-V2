"""Leave-one-environment-out and leave-one-participant-out evaluation scaffolding."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence

from backend.features.config import FeatureConfig, FeatureSelectionConfig, SplittingConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.features.selector import FeaturePipeline
from backend.features.splitter import (
    SessionRecord,
    preprocess_and_window_splits,
    split_sessions,
)
from backend.models.baseline import train_baseline_models
from backend.models.config import ModelTrainingConfig
from backend.models.evaluator import (
    ModelComparisonReport,
    compare_and_select_baseline,
    evaluate_baseline_model,
    render_evaluation_markdown,
)
from backend.preprocessing.config import PreprocessingConfig


def run_grouped_holdout_evaluation(
    sessions: Sequence[SessionRecord],
    mode: Literal["leave_one_environment_out", "leave_one_participant_out"],
    holdout_group: Optional[str] = None,
    pre_cfg: Optional[PreprocessingConfig] = None,
    feat_cfg: Optional[FeatureConfig] = None,
    sel_cfg: Optional[FeatureSelectionConfig] = None,
    mod_cfg: Optional[ModelTrainingConfig] = None,
    seed: int = 42,
    version: str = "cross-eval-v0",
    output_dir: Optional[str | Path] = None,
) -> ModelComparisonReport:
    """Run LOEO or LOPO evaluation on any labelled dataset with metadata."""
    pre_cfg = pre_cfg or PreprocessingConfig.from_yaml("config/default_config.yaml")
    feat_cfg = feat_cfg or FeatureConfig.from_yaml("config/default_config.yaml")
    sel_cfg = sel_cfg or FeatureSelectionConfig.from_yaml("config/default_config.yaml")
    mod_cfg = mod_cfg or ModelTrainingConfig.from_yaml("config/default_config.yaml")

    split_cfg = SplittingConfig(mode=mode, seed=seed)
    splits = split_sessions(sessions, split_cfg, holdout_group=holdout_group)
    if not splits.train or not splits.val or not splits.test:
        raise ValueError(
            f"Mode {mode} requires non-empty train, val, and test splits "
            f"(got {len(splits.train)}/{len(splits.val)}/{len(splits.test)} sessions)."
        )

    win_splits = preprocess_and_window_splits(splits, pre_cfg)
    extractor = CSIFeatureExtractor(feat_cfg)
    df_tr, _ = extractor.extract_table(win_splits["train"])
    df_va, _ = extractor.extract_table(win_splits["val"])
    df_te, _ = extractor.extract_table(win_splits["test"])

    feat_pipe = FeaturePipeline(sel_cfg)
    feat_pipe.fit(df_tr, extractor.feature_names)
    models = train_baseline_models(df_tr, df_va, feat_pipe, mod_cfg)

    source_types = splits.manifest.source_types
    scope_note = (
        f"Cross-group evaluation ({mode}, holdout={splits.manifest.holdout_group}); "
        f"source_type={','.join(source_types)}. "
        + (
            "SIMULATED software scaffolding verification only — never report as real accuracy."
            if "SIMULATED" in source_types
            else "Real cross-group evaluation."
        )
    )

    eval_reports = {
        mname: evaluate_baseline_model(
            model=mod,
            test_df=df_te,
            source_types=source_types,
            version=version,
            n_train_windows=len(df_tr),
            n_train_sessions=len(splits.train),
            n_val_windows=len(df_va),
            n_val_sessions=len(splits.val),
            result_scope_note=scope_note,
        )
        for mname, mod in models.items()
    }
    comparison = compare_and_select_baseline(eval_reports)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{mode}_report.json").write_text(
            comparison.model_dump_json(indent=2), encoding="utf-8"
        )
        (out / f"{mode}_report.md").write_text(
            render_evaluation_markdown(comparison), encoding="utf-8"
        )
        splits.manifest.save_json(out / f"{mode}_split_manifest.json")

    return comparison
