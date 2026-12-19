"""Phase 9-lite evaluation on PUBLIC DATASET: RS2002/WiFall (single room, 10 participants)."""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.features.config import FeatureConfig, FeatureSelectionConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.features.selector import FeaturePipeline
from backend.features.splitter import SplitManifest
from backend.hardware.file_playback import FilePlaybackAdapter
from backend.hardware.models import DataSourceType
from backend.models.artifacts import save_model_bundle
from backend.models.baseline import train_baseline_models
from backend.models.config import ALL_ACTIVITY_CLASSES, ModelTrainingConfig
from backend.models.evaluator import (
    compare_and_select_baseline,
    evaluate_baseline_model,
    wilson_confidence_interval,
)
from backend.preprocessing.config import PreprocessingConfig
from backend.preprocessing.pipeline import CSIPreprocessor
from backend.verification.config import Stage1Config, Stage2Config
from backend.verification.stage1 import Stage1CandidateDetector, Stage1Input
from backend.verification.stage2 import Stage2Verifier

WIFALL_DIR = Path("datasets/raw/wifall/WiFall")
OUT_DIR = Path("evaluation/models/wifall")

WIFALL_CLASS_MAP: dict[str, str] = {
    "fall": "fall_like",
    "sit": "sitting",
    "stand": "standing",
    "walk": "walking",
    "jump": "other_normal",
}

SCOPE_BANNER = (
    "PUBLIC DATASET (WiFall: RS2002/WiFall, ESP32-S3 52 subcarriers, single meeting room, "
    "10 people ID0-ID9). NOT evidence of performance on user's own ESP32-S3 boards, rooms, or unseen environments. "
    "REAL hardware & continuous fall-detection results remain PENDING."
)


def extract_or_load_wifall_features(force: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run leakage-free per-file preprocessing + feature extraction and cache to OUT_DIR."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat_csv = OUT_DIR / "wifall_features.csv"
    insp_json = OUT_DIR / "wifall_preprocessing_summary.json"
    if feat_csv.exists() and insp_json.exists() and not force:
        return pd.read_csv(feat_csv), json.loads(insp_json.read_text(encoding="utf-8"))

    pre_cfg = PreprocessingConfig.from_yaml("config/default_config.yaml")
    feat_cfg = FeatureConfig.from_yaml("config/default_config.yaml")
    pre = CSIPreprocessor(pre_cfg)
    ext = CSIFeatureExtractor(feat_cfg)

    all_dfs: list[pd.DataFrame] = []
    skipped_files: list[dict[str, Any]] = []
    file_stats: list[dict[str, Any]] = []
    total_files = 0
    t0 = time.perf_counter()

    for pdir in sorted(WIFALL_DIR.iterdir()):
        if not pdir.is_dir():
            continue
        pid = pdir.name
        for adir in sorted(pdir.iterdir()):
            if not adir.is_dir():
                continue
            raw_act = adir.name.lower()
            if raw_act not in WIFALL_CLASS_MAP:
                continue
            mapped = WIFALL_CLASS_MAP[raw_act]
            for cf in sorted(adir.glob("*.csv")):
                total_files += 1
                sid = f"{pid}_{raw_act}_{cf.stem}"
                try:
                    with FilePlaybackAdapter(
                        cf, source_type=DataSourceType.PUBLIC_DATASET, source_name="wifall"
                    ) as adapter:
                        frames = list(adapter.iter_frames())
                    if len(frames) < 10:
                        skipped_files.append({"session_id": sid, "reason": "too_few_frames", "frames": len(frames)})
                        continue
                    for fr in frames:
                        fr.activity_label = mapped
                    sess = pre.process(
                        frames,
                        session_id=sid,
                        participant_id=pid,
                        environment_id="wifall_meeting_room",
                    )
                    if not sess.windows:
                        dur_s = (frames[-1].timestamp_utc - frames[0].timestamp_utc).total_seconds()
                        skipped_files.append(
                            {
                                "session_id": sid,
                                "reason": "shorter_than_window",
                                "frames": len(frames),
                                "duration_s": round(dur_s, 3),
                            }
                        )
                        continue
                    df_w, _ = ext.extract_table(sess.windows)
                    df_w["raw_action"] = raw_act
                    all_dfs.append(df_w)
                    file_stats.append(
                        {
                            "session_id": sid,
                            "participant_id": pid,
                            "raw_action": raw_act,
                            "mapped_label": mapped,
                            "frames": len(frames),
                            "windows": len(df_w),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    skipped_files.append({"session_id": sid, "reason": str(exc)})

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv(feat_csv, index=False)
    summary = {
        "source_type": DataSourceType.PUBLIC_DATASET.value,
        "dataset": "RS2002/WiFall",
        "total_csv_files": total_files,
        "files_with_windows": len(file_stats),
        "skipped_files_count": len(skipped_files),
        "skipped_files_sample": skipped_files[:15],
        "total_windows": int(len(full_df)),
        "insufficient_quality_windows": int(full_df["insufficient_quality"].sum()),
        "windows_per_class": {str(k): int(v) for k, v in full_df["activity_label"].value_counts().items()},
        "windows_per_person": {str(k): int(v) for k, v in full_df["participant_id"].value_counts().sort_index().items()},
        "extraction_elapsed_s": round(time.perf_counter() - t0, 2),
        "window_seconds": pre_cfg.window_seconds,
        "stride_seconds": pre_cfg.stride_seconds,
        "normalization_mode": pre_cfg.normalization_mode,
    }
    insp_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return full_df, summary


def _tune_signal_only_on_val(val_df: pd.DataFrame) -> tuple[float, float]:
    """Tune (min_peak_change_rate, max_post_to_pre_ratio) strictly on validation split."""
    y_bin = (val_df["activity_label"].astype(str) == "fall_like").to_numpy()
    pcr = val_df["peak_change_rate"].to_numpy(dtype=float)
    p2p = val_df["post_to_pre_activity_ratio"].to_numpy(dtype=float)
    qual_ok = (~val_df["insufficient_quality"].to_numpy(dtype=bool)) & (
        val_df["quality_score"].to_numpy(dtype=float) >= 0.60
    )

    best_score = -1.0
    best_pair = (55.0, 0.75)
    for thr_pcr in [15.0, 25.0, 35.0, 45.0, 55.0, 75.0, 95.0]:
        for thr_p2p in [0.65, 0.85, 1.05, 1.25]:
            pred = qual_ok & (pcr >= thr_pcr) & (p2p <= thr_p2p)
            score = float(balanced_accuracy_score(y_bin, pred))
            if score > best_score:
                best_score = score
                best_pair = (thr_pcr, thr_p2p)
    return best_pair


def _tune_classifier_assisted_on_val(val_probs: np.ndarray, val_classes: list[str], val_df: pd.DataFrame) -> float:
    """Tune min_fall_like_confidence strictly on validation split."""
    fall_idx = val_classes.index("fall_like")
    p_fall = val_probs[:, fall_idx]
    top_is_fall = np.argmax(val_probs, axis=1) == fall_idx
    y_bin = (val_df["activity_label"].astype(str) == "fall_like").to_numpy()
    qual_ok = (~val_df["insufficient_quality"].to_numpy(dtype=bool)) & (
        val_df["quality_score"].to_numpy(dtype=float) >= 0.60
    )
    best_score = -1.0
    best_thr = 0.55
    for thr in [0.35, 0.45, 0.55, 0.65, 0.75]:
        pred = qual_ok & top_is_fall & (p_fall >= thr)
        score = float(balanced_accuracy_score(y_bin, pred))
        if score > best_score:
            best_score = score
            best_thr = thr
    return best_thr


def _eval_stage1_and_stage2_rows(
    df_te: pd.DataFrame,
    preds_classes: list[str],
    preds_confs: list[float],
    avail_classes: list[str],
    s1_cfg: Stage1Config,
) -> dict[str, Any]:
    """Evaluate Stage 1 (window & file level) and Stage 2 on short WiFall clips."""
    det = Stage1CandidateDetector(s1_cfg)
    s2_default = Stage2Verifier(Stage2Config())  # follow_window_count=5
    s2_short = Stage2Verifier(
        Stage2Config(
            follow_window_count=1,
            min_consistent_windows=1,
            max_post_event_activity=2.5,
            min_post_reduction_ratio=0.10,
        )
    )

    win_true: list[bool] = []
    win_s1_pred: list[bool] = []
    file_truth: dict[str, bool] = {}
    file_s1_hit: dict[str, bool] = defaultdict(bool)
    file_s2_def_hit: dict[str, bool] = defaultdict(bool)
    file_s2_def_uncertain: dict[str, bool] = defaultdict(bool)
    file_s2_short_hit: dict[str, bool] = defaultdict(bool)

    df_reset = df_te.reset_index(drop=True)
    # Process chronologically per file/session
    for sid, grp in df_reset.groupby("session_id", sort=False):
        s2_default.reset()
        s2_short.reset()
        g = grp.sort_values("start_time_utc")
        t_lbl = str(g["activity_label"].iloc[0])
        is_fall_file = t_lbl == "fall_like"
        file_truth[str(sid)] = is_fall_file

        rows = list(g.iterrows())
        for pos, (r_idx, row) in enumerate(rows):
            ts = pd.to_datetime(row["end_time_utc"]).to_pydatetime()
            pcr = float(row["peak_change_rate"]) if np.isfinite(row["peak_change_rate"]) else 0.0
            p2p = float(row["post_to_pre_activity_ratio"]) if np.isfinite(row["post_to_pre_activity_ratio"]) else 1.0
            p2e = float(row["peak_to_post_energy_ratio"]) if np.isfinite(row["peak_to_post_energy_ratio"]) else 1.0
            mad = float(row["mean_abs_diff"]) if np.isfinite(row["mean_abs_diff"]) else 0.0
            item = Stage1Input(
                window_id=str(row["window_id"]),
                timestamp_utc=ts,
                predicted_class=preds_classes[r_idx],
                calibrated_confidence=preds_confs[r_idx],
                available_classes=avail_classes,
                quality_score=float(row["quality_score"]),
                insufficient_quality=bool(row["insufficient_quality"]),
                peak_change_rate=pcr,
                post_to_pre_activity_ratio=p2p,
                peak_to_post_energy_ratio=p2e,
                mean_abs_diff=mad,
            )
            res = det.evaluate(item)
            cand = res.status == "CANDIDATE"
            win_true.append(is_fall_file)
            win_s1_pred.append(cand)
            if cand:
                file_s1_hit[str(sid)] = True

            r_def = s2_default.step(item, res)
            if r_def and r_def.status == "VERIFIED_SUSPECTED":
                file_s2_def_hit[str(sid)] = True
            r_sh = s2_short.step(item, res)
            if r_sh and r_sh.status == "VERIFIED_SUSPECTED":
                file_s2_short_hit[str(sid)] = True

        # Stream ends after ~3s file: flush Stage 2
        f_def = s2_default.handle_disconnect()
        if f_def and f_def.status == "UNCERTAIN":
            file_s2_def_uncertain[str(sid)] = True
        _ = s2_short.handle_disconnect()

    wt = np.array(win_true, dtype=bool)
    wp = np.array(win_s1_pred, dtype=bool)
    ft = np.array([file_truth[s] for s in file_truth], dtype=bool)
    fs1 = np.array([file_s1_hit[s] for s in file_truth], dtype=bool)
    fs2_sh = np.array([file_s2_short_hit[s] for s in file_truth], dtype=bool)
    fs2_def = np.array([file_s2_def_hit[s] for s in file_truth], dtype=bool)

    return {
        "n_windows": int(len(wt)),
        "n_files": int(len(ft)),
        "win_fall_recall": round(float(wt[wp].sum() / max(wt.sum(), 1)), 4) if wt.sum() else 0.0,
        "win_nonfall_fpr": round(float(wp[~wt].sum() / max((~wt).sum(), 1)), 4),
        "file_s1_fall_recall": round(float((ft & fs1).sum() / max(ft.sum(), 1)), 4),
        "file_s1_nonfall_fpr": round(float(((~ft) & fs1).sum() / max((~ft).sum(), 1)), 4),
        "file_s2_default5_verified_count": int(fs2_def.sum()),
        "file_s2_default5_uncertain_files": int(sum(1 for v in file_s2_def_uncertain.values() if v)),
        "file_s2_short1_fall_recall": round(float((ft & fs2_sh).sum() / max(ft.sum(), 1)), 4),
        "file_s2_short1_nonfall_fpr": round(float(((~ft) & fs2_sh).sum() / max((~ft).sum(), 1)), 4),
    }


def run_wifall_lopo() -> dict[str, Any]:
    full_df, prep_summary = extract_or_load_wifall_features()
    feat_cfg = FeatureConfig.from_yaml("config/default_config.yaml")
    sel_cfg = FeatureSelectionConfig.from_yaml("config/default_config.yaml")
    mod_cfg = ModelTrainingConfig.from_yaml("config/default_config.yaml")
    pre_cfg = PreprocessingConfig.from_yaml("config/default_config.yaml")

    persons = sorted(full_df["participant_id"].astype(str).unique().tolist())
    assert len(persons) == 10, f"Expected 10 persons, got {persons}"

    valid_df = full_df[~full_df["insufficient_quality"].astype(bool)].copy()
    feat_cols = CSIFeatureExtractor(feat_cfg).feature_names
    present_classes = sorted(valid_df["activity_label"].astype(str).unique().tolist())

    fold_results: dict[str, list[dict[str, Any]]] = {"random_forest": [], "svm_rbf": []}
    oof_preds: dict[str, list[dict[str, Any]]] = {"random_forest": [], "svm_rbf": []}
    stage1_folds: dict[str, list[dict[str, Any]]] = {"signal_only": [], "classifier_assisted": []}
    saved_consensus_bundle: dict[str, Any] = {}

    for i, test_pid in enumerate(persons):
        val_pids = [persons[(i + 1) % len(persons)], persons[(i + 2) % len(persons)]]
        train_pids = [p for p in persons if p != test_pid and p not in val_pids]

        # Strict person & file separation invariant
        assert test_pid not in val_pids and test_pid not in train_pids
        assert not (set(train_pids) & set(val_pids))

        df_tr = valid_df[valid_df["participant_id"].isin(train_pids)].reset_index(drop=True)
        df_va = valid_df[valid_df["participant_id"].isin(val_pids)].reset_index(drop=True)
        df_te = valid_df[valid_df["participant_id"] == test_pid].reset_index(drop=True)

        assert not (set(df_tr["session_id"]) & set(df_te["session_id"]))
        assert not (set(df_va["session_id"]) & set(df_te["session_id"]))

        feat_pipe = FeaturePipeline(sel_cfg)
        feat_pipe.fit(df_tr, feat_cols)
        trained = train_baseline_models(df_tr, df_va, feat_pipe, mod_cfg)

        fold_reports = {}
        for mname, model in trained.items():
            preds, mean_ms, p95_ms, tput = model.predict_dataframe(df_te)
            y_true = df_te["activity_label"].astype(str).tolist()
            y_raw = [p.raw_top_class for p in preds]
            y_final = [p.predicted_label for p in preds]

            acc = float(accuracy_score(y_true, y_raw))
            bal_acc = float(balanced_accuracy_score(y_true, y_raw))
            mf1 = float(f1_score(y_true, y_raw, average="macro", zero_division=0))
            fall_mask = np.array([yt == "fall_like" for yt in y_true])
            raw_fall = np.array([yr == "fall_like" for yr in y_raw])
            fall_rec = float(raw_fall[fall_mask].sum() / max(fall_mask.sum(), 1))
            nonfall_fpr = float(raw_fall[~fall_mask].sum() / max((~fall_mask).sum(), 1))
            rej_rate = float(np.mean([p.rejected_as_unknown for p in preds]))
            acc_pairs = [(yt, yf) for yt, yf in zip(y_true, y_final) if yf != "unknown"]
            acc_acc = (
                float(np.mean([1.0 if yt == yf else 0.0 for yt, yf in acc_pairs]))
                if acc_pairs
                else None
            )

            fold_results[mname].append(
                {
                    "fold": i,
                    "test_person": test_pid,
                    "val_persons": val_pids,
                    "n_train_windows": len(df_tr),
                    "n_val_windows": len(df_va),
                    "n_test_windows": len(df_te),
                    "n_test_sessions": int(df_te["session_id"].nunique()),
                    "accuracy": round(acc, 4),
                    "balanced_accuracy": round(bal_acc, 4),
                    "macro_f1": round(mf1, 4),
                    "fall_like_recall": round(fall_rec, 4),
                    "non_fall_fpr": round(nonfall_fpr, 4),
                    "rejection_rate": round(rej_rate, 4),
                    "accepted_accuracy": round(acc_acc, 4) if acc_acc is not None else None,
                    "latency_mean_ms": round(mean_ms, 4),
                    "latency_p95_ms": round(p95_ms, 4),
                    "confidence_threshold": model.confidence_threshold,
                }
            )
            for row_idx, pred in enumerate(preds):
                oof_preds[mname].append(
                    {
                        "person": test_pid,
                        "session_id": str(df_te.loc[row_idx, "session_id"]),
                        "y_true": y_true[row_idx],
                        "y_raw": pred.raw_top_class,
                        "y_final": pred.predicted_label,
                        "rejected": pred.rejected_as_unknown,
                        "max_conf": pred.max_confidence,
                    }
                )
            fold_reports[mname] = evaluate_baseline_model(
                model=model,
                test_df=df_te,
                source_types=[DataSourceType.PUBLIC_DATASET.value],
                version="v0.2.0-wifall-public-lopo",
                n_train_windows=len(df_tr),
                n_train_sessions=int(df_tr["session_id"].nunique()),
                n_val_windows=len(df_va),
                n_val_sessions=int(df_va["session_id"].nunique()),
                result_scope_note=SCOPE_BANNER,
            )

        # Save representative fold-0 verified bundle (ID0 holdout) under trained_models/ for controlled switching demo
        if i == 0:
            comp_f0 = compare_and_select_baseline(fold_reports)
            win_mod = trained[comp_f0.selected_model]
            bundle_dir = Path("trained_models/v0.2.0-wifall-public-lopo")
            manifest = SplitManifest(
                requested_mode="leave_one_participant_out",
                effective_mode="leave_one_participant_out",
                warnings=["Single environment (wifall_meeting_room): LOEO remains PENDING."],
                seed=mod_cfg.random_seed,
                holdout_group=test_pid,
                source_types=[DataSourceType.PUBLIC_DATASET.value],
                hardware_profiles=["wifall:52sc"],
                train_session_ids=sorted(df_tr["session_id"].astype(str).unique().tolist()),
                val_session_ids=sorted(df_va["session_id"].astype(str).unique().tolist()),
                test_session_ids=sorted(df_te["session_id"].astype(str).unique().tolist()),
                train_participants=train_pids,
                val_participants=val_pids,
                test_participants=[test_pid],
                train_environments=["wifall_meeting_room"],
                val_environments=["wifall_meeting_room"],
                test_environments=["wifall_meeting_room"],
            )
            save_model_bundle(
                bundle_dir=bundle_dir,
                model=win_mod,
                version="v0.2.0-wifall-public-lopo",
                preproc_config=pre_cfg,
                feature_config=feat_cfg,
                selection_config=sel_cfg,
                split_manifest=manifest,
                split_manifest_id=f"wifall_lopo_{test_pid}_holdout",
                source_types=[DataSourceType.PUBLIC_DATASET.value],
                seed=mod_cfg.random_seed,
                comparison_report=comp_f0,
            )
            saved_consensus_bundle = {
                "bundle_dir": str(bundle_dir),
                "selected_model": comp_f0.selected_model,
                "fold0_test_person": test_pid,
            }

        # Stage 1 & Stage 2 evaluation on unseen test participant using validation-tuned thresholds
        # Include insufficient_quality windows in df_te_full so quality gating is tested truthfully
        df_te_full = full_df[full_df["participant_id"] == test_pid].reset_index(drop=True)
        svm_mod = trained["svm_rbf"]
        svm_val_probs = svm_mod.classifier.predict_proba(svm_mod.feature_pipeline.transform(df_va))
        thr_pcr, thr_p2p = _tune_signal_only_on_val(df_va)
        thr_conf = _tune_classifier_assisted_on_val(svm_val_probs, svm_mod.classes, df_va)

        te_svm_preds, _, _, _ = svm_mod.predict_dataframe(df_te_full)
        te_classes = [p.raw_top_class for p in te_svm_preds]
        te_confs = [p.max_confidence for p in te_svm_preds]

        s1_sig = _eval_stage1_and_stage2_rows(
            df_te_full,
            te_classes,
            te_confs,
            svm_mod.classes,
            Stage1Config(
                rule_mode="signal_only",
                min_peak_change_rate=thr_pcr,
                max_post_to_pre_ratio=thr_p2p,
                min_peak_to_post_energy_ratio=9999.0,  # enforce reduced_post explicitly with tuned ratio
            ),
        )
        s1_sig["test_person"] = test_pid
        s1_sig["tuned_pcr"] = thr_pcr
        s1_sig["tuned_p2p"] = thr_p2p
        stage1_folds["signal_only"].append(s1_sig)

        s1_clf = _eval_stage1_and_stage2_rows(
            df_te_full,
            te_classes,
            te_confs,
            svm_mod.classes,
            Stage1Config(
                rule_mode="classifier_assisted",
                min_fall_like_confidence=thr_conf,
                min_peak_change_rate=thr_pcr,
                max_post_to_pre_ratio=thr_p2p,
            ),
        )
        s1_clf["test_person"] = test_pid
        s1_clf["tuned_conf"] = thr_conf
        stage1_folds["classifier_assisted"].append(s1_clf)

    # Pooled OOF summaries across all 10 unseen participants
    pooled_models: dict[str, Any] = {}
    for mname in ("random_forest", "svm_rbf"):
        fdf = pd.DataFrame(fold_results[mname])
        odf = pd.DataFrame(oof_preds[mname])
        yt = odf["y_true"].tolist()
        yr = odf["y_raw"].tolist()
        yf = odf["y_final"].tolist()
        cm_labels = present_classes
        cm = confusion_matrix(yt, yr, labels=cm_labels).tolist()
        prec, rec, f1v, sup = precision_recall_fscore_support(yt, yr, labels=cm_labels, zero_division=0)
        per_class: dict[str, Any] = {}
        for cls in ALL_ACTIVITY_CLASSES:
            if cls in cm_labels:
                idx = cm_labels.index(cls)
                per_class[cls] = {
                    "status": "evaluated",
                    "support": int(sup[idx]),
                    "precision": round(float(prec[idx]), 4),
                    "recall": round(float(rec[idx]), 4),
                    "f1": round(float(f1v[idx]), 4),
                }
            elif cls == "unknown":
                rej_n = int(odf["rejected"].sum())
                per_class[cls] = {
                    "status": "no data (rejection sink only)",
                    "support": "no data",
                    "routed_rejected_count": rej_n,
                    "precision": "no data",
                    "recall": "no data",
                    "f1": "no data",
                }
            else:
                per_class[cls] = {
                    "status": "no data",
                    "support": "no data",
                    "precision": "no data",
                    "recall": "no data",
                    "f1": "no data",
                }

        yt_bin = np.array([v == "fall_like" for v in yt])
        yr_bin = np.array([v == "fall_like" for v in yr])
        acc_oof = float(accuracy_score(yt, yr))
        acc_pairs = [(a, b) for a, b in zip(yt, yf) if b != "unknown"]

        pooled_models[mname] = {
            "fold_spread": {
                "n_folds": len(fdf),
                "accuracy_mean": round(float(fdf["accuracy"].mean()), 4),
                "accuracy_std": round(float(fdf["accuracy"].std(ddof=1)), 4),
                "balanced_accuracy_mean": round(float(fdf["balanced_accuracy"].mean()), 4),
                "balanced_accuracy_std": round(float(fdf["balanced_accuracy"].std(ddof=1)), 4),
                "macro_f1_mean": round(float(fdf["macro_f1"].mean()), 4),
                "macro_f1_std": round(float(fdf["macro_f1"].std(ddof=1)), 4),
                "fall_recall_mean": round(float(fdf["fall_like_recall"].mean()), 4),
                "fall_recall_std": round(float(fdf["fall_like_recall"].std(ddof=1)), 4),
                "non_fall_fpr_mean": round(float(fdf["non_fall_fpr"].mean()), 4),
                "non_fall_fpr_std": round(float(fdf["non_fall_fpr"].std(ddof=1)), 4),
            },
            "pooled_oof": {
                "total_windows": int(len(odf)),
                "accuracy": round(acc_oof, 4),
                "accuracy_wilson_95_ci": list(wilson_confidence_interval(int(sum(a == b for a, b in zip(yt, yr))), len(yt))),
                "balanced_accuracy": round(float(balanced_accuracy_score(yt, yr)), 4),
                "macro_f1": round(float(f1_score(yt, yr, average="macro", zero_division=0)), 4),
                "fall_like_recall": round(float(yr_bin[yt_bin].sum() / max(yt_bin.sum(), 1)), 4),
                "non_fall_fpr": round(float(yr_bin[~yt_bin].sum() / max((~yt_bin).sum(), 1)), 4),
                "rejection_rate": round(float(odf["rejected"].mean()), 4),
                "accepted_accuracy": round(float(np.mean([a == b for a, b in acc_pairs])), 4) if acc_pairs else None,
                "latency_mean_ms": round(float(fdf["latency_mean_ms"].mean()), 4),
                "latency_p95_ms": round(float(fdf["latency_p95_ms"].mean()), 4),
                "per_class_metrics": per_class,
                "confusion_matrix_labels": cm_labels,
                "confusion_matrix": cm,
            },
            "folds": fold_results[mname],
        }

    # Aggregate Stage 1/2 LOPO across all 10 folds
    stage_summary = {}
    for rule_name, rows in stage1_folds.items():
        sdf = pd.DataFrame(rows)
        stage_summary[rule_name] = {
            "source_type": DataSourceType.PUBLIC_DATASET.value,
            "scope": "PUBLIC DATASET (WiFall, single room, 10 people) - short ~3s clips",
            "win_fall_recall_mean": round(float(sdf["win_fall_recall"].mean()), 4),
            "win_fall_recall_std": round(float(sdf["win_fall_recall"].std(ddof=1)), 4),
            "win_nonfall_fpr_mean": round(float(sdf["win_nonfall_fpr"].mean()), 4),
            "file_s1_fall_recall_mean": round(float(sdf["file_s1_fall_recall"].mean()), 4),
            "file_s1_fall_recall_std": round(float(sdf["file_s1_fall_recall"].std(ddof=1)), 4),
            "file_s1_nonfall_fpr_mean": round(float(sdf["file_s1_nonfall_fpr"].mean()), 4),
            "file_s2_default5_verified_total": int(sdf["file_s2_default5_verified_count"].sum()),
            "file_s2_default5_uncertain_total": int(sdf["file_s2_default5_uncertain_files"].sum()),
            "file_s2_short1_fall_recall_mean": round(float(sdf["file_s2_short1_fall_recall"].mean()), 4),
            "file_s2_short1_nonfall_fpr_mean": round(float(sdf["file_s2_short1_nonfall_fpr"].mean()), 4),
            "detection_delay": "PENDING (REAL continuous recordings required; WiFall provides ~3s file labels only)",
            "false_alarms_per_hour": "PENDING (REAL continuous recordings required; WiFall provides ~3s clips without inter-event gaps)",
            "folds": rows,
        }

    report = {
        "source_type": DataSourceType.PUBLIC_DATASET.value,
        "scope_warning": SCOPE_BANNER,
        "leave_one_environment_out_status": "PENDING (WiFall contains 1 meeting room only)",
        "real_hardware_status": "PENDING",
        "class_mapping": WIFALL_CLASS_MAP,
        "missing_classes": ["lying_down", "unknown"],
        "preprocessing_summary": prep_summary,
        "models": pooled_models,
        "stage1_stage2_lopo": stage_summary,
        "representative_bundle": saved_consensus_bundle,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "wifall_lopo_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_wifall_lopo()
    print(
        json.dumps(
            {
                "prep": rep["preprocessing_summary"],
                "rf_spread": rep["models"]["random_forest"]["fold_spread"],
                "rf_oof": {k: v for k, v in rep["models"]["random_forest"]["pooled_oof"].items() if k not in ("per_class_metrics", "confusion_matrix")},
                "svm_spread": rep["models"]["svm_rbf"]["fold_spread"],
                "svm_oof": {k: v for k, v in rep["models"]["svm_rbf"]["pooled_oof"].items() if k not in ("per_class_metrics", "confusion_matrix")},
                "stage1_sig": {k: v for k, v in rep["stage1_stage2_lopo"]["signal_only"].items() if k != "folds"},
                "stage1_clf": {k: v for k, v in rep["stage1_stage2_lopo"]["classifier_assisted"].items() if k != "folds"},
            },
            indent=2,
        )
    )
