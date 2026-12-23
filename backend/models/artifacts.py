"""Versioned model artifact persistence with strict SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from backend.features.config import FeatureConfig, FeatureSelectionConfig
from backend.features.splitter import SplitManifest
from backend.models.baseline import TrainedBaselineModel
from backend.models.evaluator import ModelComparisonReport, render_evaluation_markdown
from backend.preprocessing.config import PreprocessingConfig


class ArtifactIntegrityError(RuntimeError):
    """Raised when SHA-256 verification fails or an untrusted artifact is encountered."""


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model_bundle(
    bundle_dir: str | Path,
    model: TrainedBaselineModel,
    version: str,
    preproc_config: PreprocessingConfig,
    feature_config: FeatureConfig,
    selection_config: FeatureSelectionConfig,
    split_manifest: SplitManifest,
    split_manifest_id: str,
    source_types: list[str],
    seed: int,
    comparison_report: Optional[ModelComparisonReport] = None,
) -> Path:
    """Save model, configs, selected features, thresholds, metadata, reports, and SHA-256 manifest."""
    out_dir = Path(bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Serialize model + train-fitted pipeline + novelty detector via joblib
    model_path = out_dir / "model.joblib"
    payload = {
        "version": version,
        "model_name": model.model_name,
        "classifier": model.classifier,
        "feature_pipeline": model.feature_pipeline,
        "classes": model.classes,
        "confidence_threshold": model.confidence_threshold,
        "novelty_detector": model.novelty_detector,
        "best_params": model.best_params,
        "cv_score": model.cv_score,
        "cv_folds_used": model.cv_folds_used,
    }
    joblib.dump(payload, model_path)

    # 2. Save structured JSON artifacts with normalized LF newlines for cross-platform SHA-256 portability
    (out_dir / "preprocessing_config.json").write_text(
        preproc_config.model_dump_json(indent=2), encoding="utf-8", newline="\n"
    )
    (out_dir / "feature_config.json").write_text(
        feature_config.model_dump_json(indent=2), encoding="utf-8", newline="\n"
    )
    (out_dir / "selected_features.json").write_text(
        json.dumps(
            {
                "selection_config": selection_config.model_dump(),
                "selection_report": model.feature_pipeline.report.model_dump(),
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "thresholds.json").write_text(
        json.dumps(
            {
                "confidence_threshold": model.confidence_threshold,
                "rejection_tradeoff_curve": [pt.model_dump() for pt in model.rejection_curve],
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "split_manifest.json").write_text(
        split_manifest.model_dump_json(indent=2), encoding="utf-8", newline="\n"
    )

    training_meta = {
        "version": version,
        "model_name": model.model_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_types": source_types,
        "split_manifest_id": split_manifest_id,
        "random_seed": seed,
        "best_params": model.best_params,
        "model_size_bytes": model_path.stat().st_size,
        "library_versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    (out_dir / "training_metadata.json").write_text(
        json.dumps(training_meta, indent=2), encoding="utf-8", newline="\n"
    )

    if comparison_report is not None:
        (out_dir / "evaluation_report.json").write_text(
            comparison_report.model_dump_json(indent=2), encoding="utf-8", newline="\n"
        )
        (out_dir / "evaluation_report.md").write_text(
            render_evaluation_markdown(comparison_report), encoding="utf-8", newline="\n"
        )

    # 3. Record SHA-256 hashes of every artifact file in manifest.json
    hashes: dict[str, str] = {}
    for file_path in sorted(out_dir.iterdir()):
        if file_path.is_file() and file_path.name != "manifest.json":
            hashes[file_path.name] = compute_sha256(file_path)

    manifest_data = {
        "version": version,
        "created_at_utc": training_meta["created_at_utc"],
        "hash_algorithm": "sha256",
        "files": hashes,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_data, indent=2), encoding="utf-8", newline="\n"
    )
    return out_dir


def verify_bundle_hashes(bundle_dir: str | Path) -> dict[str, str]:
    """Verify every file in a model bundle against manifest.json SHA-256 digests."""
    bdir = Path(bundle_dir)
    manifest_path = bdir / "manifest.json"
    if not manifest_path.exists():
        raise ArtifactIntegrityError(
            f"Refusing to load unverified model directory (missing manifest.json): {bdir}"
        )

    # Refuse stray untrusted pickle files inside bundle directory
    for p in bdir.iterdir():
        if p.suffix.lower() in {".pkl", ".pickle"}:
            raise ArtifactIntegrityError(
                f"Untrusted pickle file detected and refused: {p.name}"
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("hash_algorithm") != "sha256" or "files" not in manifest:
        raise ArtifactIntegrityError("Invalid manifest.json format.")

    expected_files: dict[str, str] = manifest["files"]
    if "model.joblib" not in expected_files:
        raise ArtifactIntegrityError("manifest.json does not cover model.joblib.")

    for rel_name, expected_hash in expected_files.items():
        if not rel_name or ".." in rel_name or "/" in rel_name or "\\" in rel_name:
            raise ArtifactIntegrityError(f"Unsafe artifact filename in manifest: {rel_name!r}")
        fpath = (bdir / rel_name).resolve()
        if bdir.resolve() not in fpath.parents:
            raise ArtifactIntegrityError(f"Artifact path escapes bundle directory: {rel_name!r}")
        if not fpath.exists():
            raise ArtifactIntegrityError(f"Missing artifact file listed in manifest: {rel_name}")
        actual_hash = compute_sha256(fpath)
        if actual_hash != expected_hash:
            raise ArtifactIntegrityError(
                f"SHA-256 hash mismatch for {rel_name}: expected {expected_hash}, got {actual_hash}."
            )

    return expected_files


def load_verified_bundle(bundle_dir: str | Path) -> TrainedBaselineModel:
    """Verify SHA-256 manifest strictly BEFORE loading model.joblib."""
    bdir = Path(bundle_dir)
    verify_bundle_hashes(bdir)
    payload = joblib.load(bdir / "model.joblib")
    return TrainedBaselineModel(
        model_name=payload["model_name"],
        classifier=payload["classifier"],
        feature_pipeline=payload["feature_pipeline"],
        classes=payload["classes"],
        confidence_threshold=payload["confidence_threshold"],
        novelty_detector=payload["novelty_detector"],
        best_params=payload["best_params"],
        cv_score=payload["cv_score"],
        cv_folds_used=payload["cv_folds_used"],
    )
