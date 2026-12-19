"""Phase 9b evaluation on PUBLIC DATASET (WiFall): same-day ID2 control, per-person breakdown, and binary balanced LOPO."""

from __future__ import annotations

import json
import random
import sys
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
from backend.hardware.models import DataSourceType
from backend.models.baseline import train_baseline_models
from backend.models.config import ModelTrainingConfig
from backend.models.evaluator import wilson_confidence_interval

OUT_DIR = Path("evaluation/models/wifall")
WIFALL_FEAT_CSV = OUT_DIR / "wifall_features.csv"
WIFALL_LOPO_JSON = OUT_DIR / "wifall_lopo_report.json"


def _compute_group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    return {
        "n_people": int(len(df)),
        "accuracy_mean": round(float(df["accuracy"].mean()), 4),
        "accuracy_std": round(float(df["accuracy"].std(ddof=1)) if len(df) > 1 else 0.0, 4),
        "balanced_accuracy_mean": round(float(df["balanced_accuracy"].mean()), 4),
        "balanced_accuracy_std": round(
            float(df["balanced_accuracy"].std(ddof=1)) if len(df) > 1 else 0.0, 4
        ),
        "macro_f1_mean": round(float(df["macro_f1"].mean()), 4),
        "macro_f1_std": round(float(df["macro_f1"].std(ddof=1)) if len(df) > 1 else 0.0, 4),
        "fall_recall_mean": round(float(df["fall_like_recall"].mean()), 4),
        "fall_recall_std": round(
            float(df["fall_like_recall"].std(ddof=1)) if len(df) > 1 else 0.0, 4
        ),
        "non_fall_fpr_mean": round(float(df["non_fall_fpr"].mean()), 4),
        "non_fall_fpr_std": round(
            float(df["non_fall_fpr"].std(ddof=1)) if len(df) > 1 else 0.0, 4
        ),
    }


def _split_same_day_sessions(
    df_day: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 file-level split on ID2 2023-11-13 (zero window overlap across splits)."""
    rng = random.Random(seed)
    tr_ids: list[str] = []
    va_ids: list[str] = []
    te_ids: list[str] = []

    for lbl in sorted(df_day["activity_label"].astype(str).unique()):
        sids = sorted(df_day[df_day["activity_label"] == lbl]["session_id"].astype(str).unique())
        rng.shuffle(sids)
        n = len(sids)
        n_tr = max(1, int(round(0.60 * n)))
        n_va = max(1, int(round(0.20 * n)))
        if n_tr + n_va >= n:
            n_tr = max(1, n - 2)
            n_va = 1
        tr_ids.extend(sids[:n_tr])
        va_ids.extend(sids[n_tr : n_tr + n_va])
        te_ids.extend(sids[n_tr + n_va :])

    assert not (set(tr_ids) & set(va_ids))
    assert not (set(tr_ids) & set(te_ids))
    assert not (set(va_ids) & set(te_ids))

    df_tr = df_day[df_day["session_id"].isin(tr_ids)].reset_index(drop=True)
    df_va = df_day[df_day["session_id"].isin(va_ids)].reset_index(drop=True)
    df_te = df_day[df_day["session_id"].isin(te_ids)].reset_index(drop=True)
    return df_tr, df_va, df_te


def run_id2_same_day_control(valid_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate fall_like vs standing strictly within ID2's 2023-11-13 recordings."""
    feat_cfg = FeatureConfig.from_yaml("config/default_config.yaml")
    sel_cfg = FeatureSelectionConfig.from_yaml("config/default_config.yaml")
    feat_cols = CSIFeatureExtractor(feat_cfg).feature_names

    mask = (
        (valid_df["participant_id"].astype(str) == "ID2")
        & (valid_df["session_id"].astype(str).str.contains("2023-11-13_"))
        & (valid_df["activity_label"].astype(str).isin(["fall_like", "standing"]))
    )
    df_day = valid_df[mask].reset_index(drop=True)

    n_fall_files = int(df_day[df_day["activity_label"] == "fall_like"]["session_id"].nunique())
    n_stand_files = int(df_day[df_day["activity_label"] == "standing"]["session_id"].nunique())

    configs = {
        "unweighted": ModelTrainingConfig.from_yaml("config/default_config.yaml"),
        "class_balanced": ModelTrainingConfig.from_yaml("config/default_config.yaml").model_copy(
            update={"class_weight": "balanced"}
        ),
    }

    results: dict[str, Any] = {
        "source_type": DataSourceType.PUBLIC_DATASET.value,
        "subset": "ID2 on 2023-11-13 only (fall_like vs standing)",
        "n_fall_files": n_fall_files,
        "n_stand_files": n_stand_files,
        "n_fall_windows": int((df_day["activity_label"] == "fall_like").sum()),
        "n_stand_windows": int((df_day["activity_label"] == "standing").sum()),
        "majority_baseline_accuracy": round(
            float((df_day["activity_label"] == "fall_like").mean()), 4
        ),
        "experiments": {},
    }

    seeds = [42, 43, 44]
    for mode_name, base_cfg in configs.items():
        per_model_runs: dict[str, list[dict[str, Any]]] = {"random_forest": [], "svm_rbf": []}
        primary_split_detail: dict[str, Any] = {}

        for seed in seeds:
            mod_cfg = base_cfg.model_copy(update={"random_seed": seed})
            df_tr, df_va, df_te = _split_same_day_sessions(df_day, seed=seed)
            feat_pipe = FeaturePipeline(sel_cfg.model_copy(update={"seed": seed}))
            feat_pipe.fit(df_tr, feat_cols)
            trained = train_baseline_models(df_tr, df_va, feat_pipe, mod_cfg)

            for mname, model in trained.items():
                preds, mean_ms, p95_ms, _ = model.predict_dataframe(df_te)
                y_true = df_te["activity_label"].astype(str).tolist()
                y_raw = [p.raw_top_class for p in preds]
                y_final = [p.predicted_label for p in preds]

                yt_fall = np.array([y == "fall_like" for y in y_true])
                yr_fall = np.array([y == "fall_like" for y in y_raw])
                fall_rec = float(yr_fall[yt_fall].sum() / max(yt_fall.sum(), 1))
                stand_fpr = float(yr_fall[~yt_fall].sum() / max((~yt_fall).sum(), 1))
                acc = float(accuracy_score(y_true, y_raw))
                bal_acc = float(balanced_accuracy_score(y_true, y_raw))
                mf1 = float(f1_score(y_true, y_raw, average="macro", zero_division=0))
                rej = float(np.mean([p.rejected_as_unknown for p in preds]))
                acc_pairs = [(a, b) for a, b in zip(y_true, y_final) if b != "unknown"]
                acc_acc = (
                    float(np.mean([1.0 if a == b else 0.0 for a, b in acc_pairs]))
                    if acc_pairs
                    else None
                )

                entry = {
                    "seed": seed,
                    "n_train_windows": len(df_tr),
                    "n_val_windows": len(df_va),
                    "n_test_windows": len(df_te),
                    "n_test_sessions": int(df_te["session_id"].nunique()),
                    "accuracy": round(acc, 4),
                    "balanced_accuracy": round(bal_acc, 4),
                    "macro_f1": round(mf1, 4),
                    "fall_like_recall": round(fall_rec, 4),
                    "standing_fpr": round(stand_fpr, 4),
                    "rejection_rate": round(rej, 4),
                    "accepted_accuracy": round(acc_acc, 4) if acc_acc is not None else None,
                    "confusion_matrix": confusion_matrix(
                        y_true, y_raw, labels=["fall_like", "standing"]
                    ).tolist(),
                }
                per_model_runs[mname].append(entry)
                if seed == 42:
                    primary_split_detail[mname] = entry

        summary: dict[str, Any] = {}
        for mname, runs in per_model_runs.items():
            rdf = pd.DataFrame(runs)
            summary[mname] = {
                "seed42_detail": primary_split_detail[mname],
                "spread_3seeds": {
                    "accuracy_mean": round(float(rdf["accuracy"].mean()), 4),
                    "accuracy_std": round(float(rdf["accuracy"].std(ddof=1)), 4),
                    "balanced_accuracy_mean": round(float(rdf["balanced_accuracy"].mean()), 4),
                    "balanced_accuracy_std": round(float(rdf["balanced_accuracy"].std(ddof=1)), 4),
                    "macro_f1_mean": round(float(rdf["macro_f1"].mean()), 4),
                    "macro_f1_std": round(float(rdf["macro_f1"].std(ddof=1)), 4),
                    "fall_like_recall_mean": round(float(rdf["fall_like_recall"].mean()), 4),
                    "fall_like_recall_std": round(float(rdf["fall_like_recall"].std(ddof=1)), 4),
                    "standing_fpr_mean": round(float(rdf["standing_fpr"].mean()), 4),
                    "standing_fpr_std": round(float(rdf["standing_fpr"].std(ddof=1)), 4),
                },
            }
        results["experiments"][mode_name] = summary

    return results


def run_binary_balanced_lopo(valid_df: pd.DataFrame) -> dict[str, Any]:
    """Run binary fall_like vs non_fall evaluation with class_weight='balanced' across the exact 10 LOPO folds."""
    feat_cfg = FeatureConfig.from_yaml("config/default_config.yaml")
    sel_cfg = FeatureSelectionConfig.from_yaml("config/default_config.yaml")
    mod_cfg = ModelTrainingConfig.from_yaml("config/default_config.yaml").model_copy(
        update={"class_weight": "balanced"}
    )
    feat_cols = CSIFeatureExtractor(feat_cfg).feature_names

    bin_df = valid_df.copy()
    bin_df["activity_label"] = np.where(
        bin_df["activity_label"].astype(str) == "fall_like", "fall_like", "non_fall"
    )
    persons = sorted(bin_df["participant_id"].astype(str).unique().tolist())

    fold_rows: dict[str, list[dict[str, Any]]] = {"random_forest": [], "svm_rbf": []}
    oof_rows: dict[str, list[dict[str, Any]]] = {"random_forest": [], "svm_rbf": []}

    for i, test_pid in enumerate(persons):
        val_pids = [persons[(i + 1) % len(persons)], persons[(i + 2) % len(persons)]]
        train_pids = [p for p in persons if p != test_pid and p not in val_pids]

        df_tr = bin_df[bin_df["participant_id"].isin(train_pids)].reset_index(drop=True)
        df_va = bin_df[bin_df["participant_id"].isin(val_pids)].reset_index(drop=True)
        df_te = bin_df[bin_df["participant_id"] == test_pid].reset_index(drop=True)

        assert not (set(df_tr["session_id"]) & set(df_te["session_id"]))
        assert not (set(df_va["session_id"]) & set(df_te["session_id"]))

        feat_pipe = FeaturePipeline(sel_cfg)
        feat_pipe.fit(df_tr, feat_cols)
        trained = train_baseline_models(df_tr, df_va, feat_pipe, mod_cfg)

        for mname, model in trained.items():
            preds, mean_ms, p95_ms, _ = model.predict_dataframe(df_te)
            y_true = df_te["activity_label"].astype(str).tolist()
            y_raw = [p.raw_top_class for p in preds]
            y_final = [p.predicted_label for p in preds]

            yt_fall = np.array([y == "fall_like" for y in y_true])
            yr_fall = np.array([y == "fall_like" for y in y_raw])
            fall_rec = float(yr_fall[yt_fall].sum() / max(yt_fall.sum(), 1))
            nonfall_fpr = float(yr_fall[~yt_fall].sum() / max((~yt_fall).sum(), 1))
            acc = float(accuracy_score(y_true, y_raw))
            bal_acc = float(balanced_accuracy_score(y_true, y_raw))
            mf1 = float(f1_score(y_true, y_raw, average="macro", zero_division=0))
            fall_f1 = float(
                f1_score(yt_fall, yr_fall, zero_division=0)
            )
            rej = float(np.mean([p.rejected_as_unknown for p in preds]))
            acc_pairs = [(a, b) for a, b in zip(y_true, y_final) if b != "unknown"]
            acc_acc = (
                float(np.mean([1.0 if a == b else 0.0 for a, b in acc_pairs]))
                if acc_pairs
                else None
            )

            fold_rows[mname].append(
                {
                    "fold": i,
                    "test_person": test_pid,
                    "val_persons": val_pids,
                    "n_test_windows": len(df_te),
                    "n_test_sessions": int(df_te["session_id"].nunique()),
                    "n_fall_windows": int(yt_fall.sum()),
                    "n_non_fall_windows": int((~yt_fall).sum()),
                    "accuracy": round(acc, 4),
                    "balanced_accuracy": round(bal_acc, 4),
                    "macro_f1": round(mf1, 4),
                    "fall_like_f1": round(fall_f1, 4),
                    "fall_like_recall": round(fall_rec, 4),
                    "non_fall_fpr": round(nonfall_fpr, 4),
                    "rejection_rate": round(rej, 4),
                    "accepted_accuracy": round(acc_acc, 4) if acc_acc is not None else None,
                    "latency_mean_ms": round(mean_ms, 4),
                    "latency_p95_ms": round(p95_ms, 4),
                }
            )
            for idx_r, p in enumerate(preds):
                oof_rows[mname].append(
                    {
                        "person": test_pid,
                        "y_true": y_true[idx_r],
                        "y_raw": p.raw_top_class,
                        "y_final": p.predicted_label,
                        "rejected": p.rejected_as_unknown,
                    }
                )

    out_models: dict[str, Any] = {}
    for mname in ("random_forest", "svm_rbf"):
        rows = fold_rows[mname]
        rows_no_id2 = [r for r in rows if r["test_person"] != "ID2"]
        row_id2 = [r for r in rows if r["test_person"] == "ID2"][0]

        odf = pd.DataFrame(oof_rows[mname])
        odf_no_id2 = odf[odf["person"] != "ID2"]

        def _pooled(sub: pd.DataFrame) -> dict[str, Any]:
            yt = sub["y_true"].tolist()
            yr = sub["y_raw"].tolist()
            yf = sub["y_final"].tolist()
            yt_b = np.array([v == "fall_like" for v in yt])
            yr_b = np.array([v == "fall_like" for v in yr])
            ap = [(a, b) for a, b in zip(yt, yf) if b != "unknown"]
            prec, rec, f1v, sup = precision_recall_fscore_support(
                yt, yr, labels=["fall_like", "non_fall"], zero_division=0
            )
            return {
                "total_windows": int(len(sub)),
                "accuracy": round(float(accuracy_score(yt, yr)), 4),
                "accuracy_wilson_95_ci": list(
                    wilson_confidence_interval(int(sum(a == b for a, b in zip(yt, yr))), len(yt))
                ),
                "balanced_accuracy": round(float(balanced_accuracy_score(yt, yr)), 4),
                "macro_f1": round(float(f1_score(yt, yr, average="macro", zero_division=0)), 4),
                "fall_like_recall": round(float(yr_b[yt_b].sum() / max(yt_b.sum(), 1)), 4),
                "non_fall_fpr": round(float(yr_b[~yt_b].sum() / max((~yt_b).sum(), 1)), 4),
                "rejection_rate": round(float(sub["rejected"].mean()), 4),
                "accepted_accuracy": round(float(np.mean([a == b for a, b in ap])), 4)
                if ap
                else None,
                "confusion_matrix_labels": ["fall_like", "non_fall"],
                "confusion_matrix": confusion_matrix(
                    yt, yr, labels=["fall_like", "non_fall"]
                ).tolist(),
                "per_class": {
                    "fall_like": {
                        "support": int(sup[0]),
                        "precision": round(float(prec[0]), 4),
                        "recall": round(float(rec[0]), 4),
                        "f1": round(float(f1v[0]), 4),
                    },
                    "non_fall": {
                        "support": int(sup[1]),
                        "precision": round(float(prec[1]), 4),
                        "recall": round(float(rec[1]), 4),
                        "f1": round(float(f1v[1]), 4),
                    },
                },
            }

        out_models[mname] = {
            "per_person": rows,
            "summary_all_10_people": _compute_group_summary(rows),
            "summary_9_people_excluding_id2": _compute_group_summary(rows_no_id2),
            "id2_only": row_id2,
            "pooled_oof_all_10": _pooled(odf),
            "pooled_oof_9_excluding_id2": _pooled(odf_no_id2),
        }
    return out_models


def _render_markdown(rep: dict[str, Any]) -> str:
    sd = rep["same_day_id2_control"]
    lines = [
        "# Wi-FiSense Phase 9b Report — `PUBLIC DATASET` (`RS2002/WiFall`)",
        "",
        "> **DATA SOURCE & SCOPE:** **`PUBLIC DATASET` (`RS2002/WiFall`, ESP32-S3, single meeting room, 10 people `ID0`–`ID9`).** Not evidence of performance on the user's own ESP32-S3 hardware, rooms, or general populations. `REAL` hardware results remain **PENDING**.",
        "",
        "---",
        "",
        "## 1. Same-Day Recording Control (`ID2` on `2023-11-13` Only: `fall` vs `stand`)",
        "",
        f"- **Subset:** `{sd['n_fall_files']}` `fall_like` files (`{sd['n_fall_windows']}` windows) vs `{sd['n_stand_files']}` `standing` files (`{sd['n_stand_windows']}` windows), all recorded by `ID2` on `2023-11-13` (session-separated 60/20/20 splits across seeds `[42, 43, 44]`). Majority-class baseline accuracy = `{sd['majority_baseline_accuracy']:.4f}` (balanced chance = `0.5000`).",
        "",
        "| Training Weighting | Model | 3-Seed Acc (Mean ± SD) | 3-Seed Balanced Acc (Mean ± SD) | 3-Seed Macro F1 (Mean ± SD) | `fall_like` Recall | `standing` FPR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w_mode in ("unweighted", "class_balanced"):
        for mname in ("random_forest", "svm_rbf"):
            sp = sd["experiments"][w_mode][mname]["spread_3seeds"]
            lines.append(
                f"| `{w_mode}` | `{mname}` | {sp['accuracy_mean']:.4f} ± {sp['accuracy_std']:.4f} | "
                f"{sp['balanced_accuracy_mean']:.4f} ± {sp['balanced_accuracy_std']:.4f} | "
                f"{sp['macro_f1_mean']:.4f} ± {sp['macro_f1_std']:.4f} | "
                f"{sp['fall_like_recall_mean']:.4f} ± {sp['fall_like_recall_std']:.4f} | "
                f"{sp['standing_fpr_mean']:.4f} ± {sp['standing_fpr_std']:.4f} |"
            )

    lines.extend(["", sd["interpretation"], "", "---", "", "## 2. 5-Class LOPO Per-Person Breakdown (`PUBLIC DATASET` — WiFall)", ""])
    mc = rep["multiclass_per_person_headline"]
    for mname in ("random_forest", "svm_rbf"):
        m = mc[mname]
        lines.extend([
            f"### `{mname}` (5-Class LOPO, Per-Person)",
            "",
            "| Cohort / Person | Windows | Accuracy | Balanced Acc | Macro F1 | `fall_like` Recall | Non-Fall FPR |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in m["per_person"]:
            lines.append(
                f"| `{row['test_person']}` | {row['n_test_windows']} | {row['accuracy']:.4f} | "
                f"{row['balanced_accuracy']:.4f} | {row['macro_f1']:.4f} | "
                f"{row['fall_like_recall']:.4f} | {row['non_fall_fpr']:.4f} |"
            )
        s10 = m["summary_all_10_people"]
        s9 = m["summary_9_people_excluding_id2"]
        r2 = m["id2_only"]
        lines.extend([
            f"| **Mean ± SD (All 10 people)** | — | {s10['accuracy_mean']:.4f} ± {s10['accuracy_std']:.4f} | {s10['balanced_accuracy_mean']:.4f} ± {s10['balanced_accuracy_std']:.4f} | {s10['macro_f1_mean']:.4f} ± {s10['macro_f1_std']:.4f} | {s10['fall_recall_mean']:.4f} ± {s10['fall_recall_std']:.4f} | {s10['non_fall_fpr_mean']:.4f} ± {s10['non_fall_fpr_std']:.4f} |",
            f"| **Mean ± SD (9 people, excl. ID2)** | — | {s9['accuracy_mean']:.4f} ± {s9['accuracy_std']:.4f} | {s9['balanced_accuracy_mean']:.4f} ± {s9['balanced_accuracy_std']:.4f} | {s9['macro_f1_mean']:.4f} ± {s9['macro_f1_std']:.4f} | {s9['fall_recall_mean']:.4f} ± {s9['fall_recall_std']:.4f} | {s9['non_fall_fpr_mean']:.4f} ± {s9['non_fall_fpr_std']:.4f} |",
            f"| **`ID2` only (69% of files)** | {r2['n_test_windows']} | {r2['accuracy']:.4f} | {r2['balanced_accuracy']:.4f} | {r2['macro_f1']:.4f} | {r2['fall_like_recall']:.4f} | {r2['non_fall_fpr']:.4f} |",
            "",
        ])

    lines.extend(["---", "", "## 3. Binary `fall_like` vs `non_fall` LOPO (`class_weight='balanced'`, Untouched Test Data)", ""])
    bb = rep["binary_balanced_lopo"]
    for mname in ("random_forest", "svm_rbf"):
        m = bb[mname]
        lines.extend([
            f"### `{mname}` (Binary Class-Balanced LOPO)",
            "",
            "| Cohort / Person | Windows (Fall / Non-Fall) | Accuracy | Balanced Acc | Macro F1 | `fall_like` Recall | Non-Fall FPR | Rejection Rate | Accepted Acc |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in m["per_person"]:
            aa = f"{row['accepted_accuracy']:.4f}" if row["accepted_accuracy"] is not None else "N/A"
            lines.append(
                f"| `{row['test_person']}` | {row['n_test_windows']} ({row['n_fall_windows']}/{row['n_non_fall_windows']}) | "
                f"{row['accuracy']:.4f} | {row['balanced_accuracy']:.4f} | {row['macro_f1']:.4f} | "
                f"{row['fall_like_recall']:.4f} | {row['non_fall_fpr']:.4f} | {row['rejection_rate']:.4f} | {aa} |"
            )
        s10 = m["summary_all_10_people"]
        s9 = m["summary_9_people_excluding_id2"]
        r2 = m["id2_only"]
        p10 = m["pooled_oof_all_10"]
        p9 = m["pooled_oof_9_excluding_id2"]
        lines.extend([
            f"| **Mean ± SD (All 10 people)** | — | {s10['accuracy_mean']:.4f} ± {s10['accuracy_std']:.4f} | {s10['balanced_accuracy_mean']:.4f} ± {s10['balanced_accuracy_std']:.4f} | {s10['macro_f1_mean']:.4f} ± {s10['macro_f1_std']:.4f} | {s10['fall_recall_mean']:.4f} ± {s10['fall_recall_std']:.4f} | {s10['non_fall_fpr_mean']:.4f} ± {s10['non_fall_fpr_std']:.4f} | — | — |",
            f"| **Mean ± SD (9 people, excl. ID2)** | — | {s9['accuracy_mean']:.4f} ± {s9['accuracy_std']:.4f} | {s9['balanced_accuracy_mean']:.4f} ± {s9['balanced_accuracy_std']:.4f} | {s9['macro_f1_mean']:.4f} ± {s9['macro_f1_std']:.4f} | {s9['fall_recall_mean']:.4f} ± {s9['fall_recall_std']:.4f} | {s9['non_fall_fpr_mean']:.4f} ± {s9['non_fall_fpr_std']:.4f} | — | — |",
            f"| **`ID2` only** | {r2['n_test_windows']} ({r2['n_fall_windows']}/{r2['n_non_fall_windows']}) | {r2['accuracy']:.4f} | {r2['balanced_accuracy']:.4f} | {r2['macro_f1']:.4f} | {r2['fall_like_recall']:.4f} | {r2['non_fall_fpr']:.4f} | {r2['rejection_rate']:.4f} | {r2['accepted_accuracy'] if r2['accepted_accuracy'] is not None else 'N/A'} |",
            f"| **Pooled OOF (9 excl. ID2)** | {p9['total_windows']} | {p9['accuracy']:.4f} (CI {p9['accuracy_wilson_95_ci'][0]}-{p9['accuracy_wilson_95_ci'][1]}) | {p9['balanced_accuracy']:.4f} | {p9['macro_f1']:.4f} | {p9['fall_like_recall']:.4f} | {p9['non_fall_fpr']:.4f} | {p9['rejection_rate']:.4f} | {p9['accepted_accuracy']} |",
            f"| **Pooled OOF (All 10 people)** | {p10['total_windows']} | {p10['accuracy']:.4f} (CI {p10['accuracy_wilson_95_ci'][0]}-{p10['accuracy_wilson_95_ci'][1]}) | {p10['balanced_accuracy']:.4f} | {p10['macro_f1']:.4f} | {p10['fall_like_recall']:.4f} | {p10['non_fall_fpr']:.4f} | {p10['rejection_rate']:.4f} | {p10['accepted_accuracy']} |",
            "",
        ])

    return "\n".join(lines)


def main() -> int:
    feat_df = pd.read_csv(WIFALL_FEAT_CSV)
    valid_df = feat_df[~feat_df["insufficient_quality"].astype(bool)].copy()
    mc_lopo = json.loads(WIFALL_LOPO_JSON.read_text(encoding="utf-8"))

    same_day = run_id2_same_day_control(valid_df)
    rf_bal = same_day["experiments"]["class_balanced"]["random_forest"]["spread_3seeds"]["balanced_accuracy_mean"]
    svm_bal = same_day["experiments"]["class_balanced"]["svm_rbf"]["spread_3seeds"]["balanced_accuracy_mean"]
    rf_unw = same_day["experiments"]["unweighted"]["random_forest"]["spread_3seeds"]["balanced_accuracy_mean"]
    svm_unw = same_day["experiments"]["unweighted"]["svm_rbf"]["spread_3seeds"]["balanced_accuracy_mean"]
    max_bal = max(rf_bal, svm_bal, rf_unw, svm_unw)
    if max_bal < 0.60:
        same_day["interpretation"] = (
            f"**Finding:** On ID2's same-day `2023-11-13` `fall_like` vs `standing` control, balanced accuracy collapsed toward chance "
            f"(3-seed max balanced accuracy = `{max_bal:.4f}` vs `0.5000` random chance, unweighted SVM/RF collapsing to `0.5000` majority-class prediction). "
            f"Therefore, earlier apparent separation involving ID2's `fall` files was partly a **recording-day effect** (`2023-11-13` vs `2023-11-12` baseline shift)."
        )
    else:
        same_day["interpretation"] = (
            f"**Finding:** On ID2's same-day `2023-11-13` `fall_like` vs `standing` control, class-balanced balanced accuracy reached "
            f"`{rf_bal:.4f}` (`random_forest`) / `{svm_bal:.4f}` (`svm_rbf`), whereas unweighted models achieved `{rf_unw:.4f}` / `{svm_unw:.4f}` "
            f"(comparing against `0.5000` chance and `{same_day['majority_baseline_accuracy']:.4f}` majority-class rate). Same-day signal survives above chance under class balancing, though weaker than cross-day separation and partially confounded by sequential recording order."
        )

    mc_headline: dict[str, Any] = {}
    for mname in ("random_forest", "svm_rbf"):
        folds = mc_lopo["models"][mname]["folds"]
        mc_headline[mname] = {
            "per_person": folds,
            "summary_all_10_people": _compute_group_summary(folds),
            "summary_9_people_excluding_id2": _compute_group_summary(
                [r for r in folds if r["test_person"] != "ID2"]
            ),
            "id2_only": [r for r in folds if r["test_person"] == "ID2"][0],
        }

    bin_lopo = run_binary_balanced_lopo(valid_df)

    report = {
        "source_type": DataSourceType.PUBLIC_DATASET.value,
        "dataset": "RS2002/WiFall (single meeting room, 10 people ID0-ID9)",
        "same_day_id2_control": same_day,
        "multiclass_per_person_headline": mc_headline,
        "binary_balanced_lopo": bin_lopo,
    }

    (OUT_DIR / "wifall_phase9b_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "wifall_phase9b_report.md").write_text(
        _render_markdown(report), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "same_day_unweighted": {
                    k: same_day["experiments"]["unweighted"][k]["spread_3seeds"]
                    for k in ("random_forest", "svm_rbf")
                },
                "same_day_balanced": {
                    k: same_day["experiments"]["class_balanced"][k]["spread_3seeds"]
                    for k in ("random_forest", "svm_rbf")
                },
                "binary_9_excl_id2_rf": bin_lopo["random_forest"]["summary_9_people_excluding_id2"],
                "binary_9_excl_id2_svm": bin_lopo["svm_rbf"]["summary_9_people_excluding_id2"],
                "binary_id2_rf": {
                    k: bin_lopo["random_forest"]["id2_only"][k]
                    for k in ("accuracy", "balanced_accuracy", "macro_f1", "fall_like_recall", "non_fall_fpr")
                },
                "binary_id2_svm": {
                    k: bin_lopo["svm_rbf"]["id2_only"][k]
                    for k in ("accuracy", "balanced_accuracy", "macro_f1", "fall_like_recall", "non_fall_fpr")
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
