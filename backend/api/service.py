"""Central FastAPI service owning the Wi-FiSense pipeline and SQLite state."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from backend.acquisition.recorder import AcquisitionSessionRunner
from backend.acquisition.validator import CSIStreamValidator
from backend.alerts.manager import AlertManager, ReviewStatus
from backend.database.repository import DatabaseRepository, utc_now_iso
from backend.features.config import FeatureConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.hardware.file_playback import FilePlaybackAdapter
from backend.hardware.models import CSIFrame, DataSourceType
from backend.models.artifacts import (
    ArtifactIntegrityError,
    compute_sha256,
    load_verified_bundle,
    verify_bundle_hashes,
)
from backend.models.baseline import TrainedBaselineModel
from backend.preprocessing.config import PreprocessingConfig
from backend.preprocessing.pipeline import CSIPreprocessor
from backend.verification.ablation import generate_continuous_stream
from backend.verification.activity_timeline import build_activity_timeline
from backend.verification.config import AlertConfig, VerificationConfig
from backend.verification.decision import CONFIDENCE_DISCLAIMER, DecisionEngine
from backend.verification.stage1 import Stage1CandidateDetector, Stage1Input
from backend.verification.stage2 import Stage2Verifier
from scripts.check_hardware import check_hardware_capabilities

MAX_UI_FILE_BYTES = 20 * 1024 * 1024  # 20 MB housekeeping limit
MODEL_VERIFICATION_LABEL = "Pipeline verification model, not validated for fall detection"
CLASSIFIER_RULE_UNTESTED_NOTE = "classifier-assisted rule untested on real falls"


class PipelineService:
    """Thread-safe backend orchestrator owned exclusively by FastAPI."""

    def __init__(
        self,
        db_path: str | Path = "datasets/wifisense.db",
        config_path: str | Path = "config/default_config.yaml",
        models_dir: str | Path = "trained_models",
        datasets_dir: str | Path = "datasets",
        evaluation_dir: str | Path = "evaluation",
    ) -> None:
        self.config_path = Path(config_path)
        self.models_dir = Path(models_dir)
        self.datasets_dir = Path(datasets_dir)
        self.evaluation_dir = Path(evaluation_dir)
        self.repo = DatabaseRepository(db_path)

        self.pre_cfg = PreprocessingConfig.from_yaml(self.config_path)
        self.feat_cfg = FeatureConfig.from_yaml(self.config_path)
        self.ver_cfg = VerificationConfig.from_yaml(self.config_path)
        self.alert_cfg = AlertConfig.from_yaml(self.config_path)
        raw_cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        self.hw_cfg: dict[str, Any] = raw_cfg.get("hardware", {})
        self.retention_days: int = int(os.environ.get("WIFISENSE_RETENTION_DAYS", "30"))

        self.active_model: Optional[TrainedBaselineModel] = None
        self.active_model_version: str = "none"
        self.previous_model_version: Optional[str] = None
        self.latest_live_snapshot: Optional[dict[str, Any]] = None
        self._model_lock = threading.RLock()

        self._bootstrap_reference_data()
        self._bootstrap_admin_from_env()

    def _bootstrap_admin_from_env(self) -> None:
        """Create first-run admin from environment variables when users table is empty."""
        if self.repo.user_count() > 0:
            return
        admin_user = os.environ.get("WIFISENSE_ADMIN_USER", "admin").strip()
        admin_pw = os.environ.get("WIFISENSE_ADMIN_PASSWORD", "")
        if admin_user and admin_pw:
            self.repo.create_user(admin_user, admin_pw, role="admin", actor="env_bootstrap")
            self.repo.add_log("admin_bootstrapped", actor="system", target=admin_user)

    def _bootstrap_reference_data(self) -> None:
        """Ensure default devices and available verified model bundles are registered."""
        self.repo.upsert_device(
            device_id="esp32s3_rx_01",
            board_type="ESP32-S3-DevKitC-1",
            role="receiver",
            serial_port=self.hw_cfg.get("serial_port"),
            baud_rate=self.hw_cfg.get("baud_rate", 921600),
            channel=self.hw_cfg.get("fixed_channel_24ghz", 6),
            hardware_verified=False,
        )
        self.repo.upsert_device(
            device_id="sim_rx_01",
            board_type="SimulatedCSIAdapter",
            role="simulator",
            hardware_verified=False,
        )
        self.repo.upsert_device(
            device_id="playback_rx_01",
            board_type="FilePlaybackAdapter",
            role="playback",
            hardware_verified=False,
        )
        self.discover_and_register_models()

    def discover_and_register_models(self) -> None:
        """Scan trained_models/ for manifest-verified bundles and load default."""
        if not self.models_dir.exists():
            return
        candidates = sorted(
            p for p in self.models_dir.iterdir() if p.is_dir() and (p / "manifest.json").exists()
        )
        existing_active = any(m["is_active"] for m in self.repo.list_model_versions())
        for bdir in candidates:
            try:
                verify_bundle_hashes(bdir)
            except ArtifactIntegrityError:
                continue
            meta_file = bdir / "training_metadata.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            manifest_sha = compute_sha256(bdir / "manifest.json")
            version = bdir.name
            set_active = (not existing_active) and (version == "v0.1.0-zenodo7791532-baseline")
            self.repo.register_model_version(
                version=version,
                model_name=meta.get("model_name", "unknown"),
                source_types=meta.get("source_types", ["PUBLIC DATASET"]),
                label_tag=MODEL_VERIFICATION_LABEL,
                bundle_path=str(bdir),
                manifest_sha256=manifest_sha,
                set_active=set_active,
            )
            if set_active:
                existing_active = True

        # Load active model into memory
        for m in self.repo.list_model_versions():
            if m["is_active"]:
                try:
                    self.active_model = load_verified_bundle(m["bundle_path"])
                    self.active_model_version = m["version"]
                except ArtifactIntegrityError:
                    self.active_model = None
                    self.active_model_version = "none"
                break

    def _resolve_stage1_rule(self) -> tuple[str, str]:
        s1 = Stage1CandidateDetector(self.ver_cfg.stage1)
        avail = self.active_model.classes if self.active_model else []
        rule = s1.resolve_active_rule(avail)
        note = (
            CLASSIFIER_RULE_UNTESTED_NOTE
            if rule == "classifier_assisted"
            else f"signal_only active ({CLASSIFIER_RULE_UNTESTED_NOTE})"
        )
        return rule, note

    def get_overview(self) -> dict[str, Any]:
        hw = check_hardware_capabilities(port_lister=lambda: []) if not self.hw_cfg.get("serial_port") else check_hardware_capabilities(port=self.hw_cfg.get("serial_port"), duration_seconds=0.5)
        stats = self.repo.count_alert_stats()
        active_rule, rule_note = self._resolve_stage1_rule()
        alerts = self.repo.list_alerts(limit=1)
        latest_event = alerts[0] if alerts else None

        current_activity = "no data"
        if self.latest_live_snapshot and self.latest_live_snapshot.get("decisions"):
            last_dec = self.latest_live_snapshot["decisions"][-1]
            current_activity = last_dec["predicted_activity"]

        return {
            "system_status": "running",
            "mode": "offline_replay" if not hw.connected else "live_serial",
            "disclaimer": "Research prototype only. Suspected falls require human check. Not a medical or emergency device.",
            "receiver": hw.model_dump(mode="json"),
            "active_model": {
                "version": self.active_model_version,
                "model_name": self.active_model.model_name if self.active_model else "no data",
                "classes": self.active_model.classes if self.active_model else [],
                "honesty_label": MODEL_VERIFICATION_LABEL,
            },
            "stage1_rule": active_rule,
            "stage1_rule_note": rule_note,
            "current_activity": current_activity,
            "latest_event": latest_event,
            "alert_stats": stats,
        }

    def _check_model_compatibility(
        self, frames: list[CSIFrame], feat_df: Any
    ) -> tuple[bool, str]:
        """Verify feature schema, preprocessing config, and subcarrier profile before inference."""
        if self.active_model is None:
            return False, "No trained model loaded; using signal_only Stage 1 fallback."
        required_cols = list(self.active_model.feature_pipeline.report.kept_features)
        missing_cols = [c for c in required_cols if c not in feat_df.columns]
        if missing_cols:
            return (
                False,
                f"Incompatible feature schema (missing {len(missing_cols)} required features); "
                "using signal_only Stage 1 fallback.",
            )
        # Verify preprocessing configuration (sample rate, window duration, normalization mode)
        bdir = self.models_dir / self.active_model_version
        pre_meta_path = bdir / "preprocessing_config.json"
        if pre_meta_path.exists():
            try:
                model_pre = json.loads(pre_meta_path.read_text(encoding="utf-8"))
                if float(model_pre.get("target_rate_hz", self.pre_cfg.target_rate_hz)) != float(self.pre_cfg.target_rate_hz):
                    return (
                        False,
                        f"Incompatible sample rate for {self.active_model_version} "
                        f"(expected {model_pre.get('target_rate_hz')} Hz, got {self.pre_cfg.target_rate_hz} Hz); "
                        "using signal_only Stage 1 fallback.",
                    )
                if float(model_pre.get("window_seconds", self.pre_cfg.window_seconds)) != float(self.pre_cfg.window_seconds):
                    return (
                        False,
                        f"Incompatible window duration for {self.active_model_version} "
                        f"(expected {model_pre.get('window_seconds')} s, got {self.pre_cfg.window_seconds} s); "
                        "using signal_only Stage 1 fallback.",
                    )
                if model_pre.get("normalization_mode", self.pre_cfg.normalization_mode) != self.pre_cfg.normalization_mode:
                    return (
                        False,
                        f"Incompatible normalization mode for {self.active_model_version} "
                        f"(expected {model_pre.get('normalization_mode')}, got {self.pre_cfg.normalization_mode}); "
                        "using signal_only Stage 1 fallback.",
                    )
            except Exception:  # noqa: BLE001
                pass
        # Enforce hardware subcarrier profile compatibility when model metadata declares it
        sub_count = len(frames[0].amplitudes) if frames and frames[0].amplitudes else None
        if sub_count is not None:
            ver = self.active_model_version
            if "zenodo7791532" in ver and sub_count not in (30,):
                return (
                    False,
                    f"Incompatible subcarrier count for {ver} (expected 30-subchannel Zenodo format, "
                    f"got {sub_count}); using signal_only Stage 1 fallback.",
                )
            if "wifall" in ver and sub_count not in (52,):
                return (
                    False,
                    f"Incompatible subcarrier count for {ver} (expected 52-subcarrier WiFall ESP32-S3 format, "
                    f"got {sub_count}); using signal_only Stage 1 fallback.",
                )
        return True, MODEL_VERIFICATION_LABEL

    def run_replay_pipeline(
        self,
        frames: list[CSIFrame],
        session_id: str,
        source_type: DataSourceType,
        source_name: str,
        device_id: str,
        participant_id: Optional[str] = None,
        environment_id: Optional[str] = None,
        data_path: Optional[str] = None,
        actor: str = "operator",
        is_replay: bool = True,
        validation_passed: bool = True,
    ) -> dict[str, Any]:
        """Run full acquisition -> preprocessing -> features -> model -> Stage 1/2 -> alerts -> DB.

        `is_replay` is strictly separated from `source_type` so that replaying a `REAL`
        recording from disk is never misclassified as a live hardware detection.
        """
        preproc = CSIPreprocessor(self.pre_cfg)
        extractor = CSIFeatureExtractor(self.feat_cfg)

        sess = preproc.process(
            frames,
            session_id=session_id,
            participant_id=participant_id,
            environment_id=environment_id,
        )
        feat_df, ext_report = extractor.extract_table(sess.windows)
        if feat_df.empty:
            raise ValueError(f"Replay {session_id} produced zero sliding windows.")

        self.repo.save_session(
            session_id=session_id,
            source_type=source_type.value,
            source_name=source_name,
            device_id=device_id,
            participant_id=participant_id,
            environment_id=environment_id,
            receiver_placement="replay_offline" if is_replay else "desk",
            data_path=data_path,
            frame_count=len(frames),
            validation_passed=validation_passed,
            is_replay=is_replay,
            started_at_utc=frames[0].timestamp_utc.isoformat(),
            ended_at_utc=frames[-1].timestamp_utc.isoformat(),
        )

        # Run classifier only if active_model exists AND passes schema + subcarrier compatibility checks
        pred_classes = ["unknown"] * len(feat_df)
        pred_confs = [0.0] * len(feat_df)
        avail_classes: list[str] = []
        classifier_note = "Signal-only mode (no fall_like class in active model)"
        with self._model_lock:
            active_model = self.active_model
            active_version = self.active_model_version
            compatible, compat_note = self._check_model_compatibility(frames, feat_df)
        if active_model is not None and compatible:
            try:
                preds, _, _, _ = active_model.predict_dataframe(feat_df)
                pred_classes = [p.predicted_label for p in preds]
                pred_confs = [p.max_confidence for p in preds]
                avail_classes = active_model.classes
                classifier_note = compat_note
            except Exception as exc:  # noqa: BLE001
                classifier_note = f"Classifier skipped ({exc}); using signal_only Stage 1."
        elif active_model is not None and not compatible:
            classifier_note = compat_note

        s1 = Stage1CandidateDetector(self.ver_cfg.stage1)
        s2 = Stage2Verifier(self.ver_cfg.stage2)
        dec_engine = DecisionEngine(self.ver_cfg.decision)
        alert_mgr = AlertManager(self.alert_cfg)

        decisions_out: list[dict[str, Any]] = []
        alerts_raised: list[dict[str, Any]] = []
        window_records: list[dict[str, Any]] = []
        verified_fall_window_ids: set[str] = set()
        verified_fall_timestamps: list[datetime] = []
        active_rule = s1.resolve_active_rule(avail_classes)
        compatible_clf = bool(active_model is not None and compatible)

        window_map = {w.window_id: w for w in sess.windows}

        for pos, (_, row) in enumerate(feat_df.iterrows()):
            win_id = str(row["window_id"])
            win = window_map.get(win_id)
            if win is None:
                raise ValueError(f"Feature row references unknown window_id: {win_id!r}")
            s1_in = Stage1Input(
                window_id=win.window_id,
                timestamp_utc=win.end_time_utc,
                predicted_class=pred_classes[pos],
                calibrated_confidence=pred_confs[pos],
                available_classes=avail_classes,
                quality_score=float(row["quality_score"]),
                insufficient_quality=bool(row["insufficient_quality"]),
                peak_change_rate=float(row["peak_change_rate"]) if np.isfinite(row["peak_change_rate"]) else 0.0,
                post_to_pre_activity_ratio=(
                    float(row["post_to_pre_activity_ratio"])
                    if np.isfinite(row["post_to_pre_activity_ratio"])
                    else 1.0
                ),
                peak_to_post_energy_ratio=(
                    float(row["peak_to_post_energy_ratio"])
                    if np.isfinite(row["peak_to_post_energy_ratio"])
                    else 1.0
                ),
                mean_abs_diff=float(row["mean_abs_diff"]) if np.isfinite(row["mean_abs_diff"]) else 0.0,
            )
            s1_res = s1.evaluate(s1_in)
            s2_res = s2.step(s1_in, s1_res)
            dec = dec_engine.decide(s1_in, s1_res, stage2_result=s2_res, is_tracking=s2.is_tracking)

            self.repo.save_prediction(
                session_id=session_id,
                window_id=win.window_id,
                timestamp_utc=win.end_time_utc.isoformat(),
                model_version=self.active_model_version,
                source_type=source_type.value,
                predicted_activity=dec.predicted_activity,
                confidence_score=dec.confidence_score,
                confidence_category=dec.confidence_category.value,
                signal_quality=dec.signal_quality,
                insufficient_quality=bool(win.insufficient_quality),
                final_decision=dec.final_decision,
                is_replay=is_replay,
            )

            if s1_res.status != "NONE" or s2_res is not None:
                self.repo.save_verification(
                    session_id=session_id,
                    candidate_window_id=s2_res.candidate_window_id if s2_res else win.window_id,
                    timestamp_utc=win.end_time_utc.isoformat(),
                    stage1_rule=s1_res.active_rule,
                    stage1_status=s1_res.status,
                    stage2_status=s2_res.status if s2_res else None,
                    evidence=s2_res.evidence if s2_res else s1_res.evidence,
                    detection_delay_seconds=s2_res.detection_delay_seconds if s2_res else None,
                    is_replay=is_replay,
                )

            if s2_res is not None and s2_res.status == "VERIFIED_SUSPECTED":
                outcome = alert_mgr.raise_alert(
                    event_timestamp_utc=s2_res.resolved_at_utc,
                    predicted_activity=dec.predicted_activity,
                    confidence_score=dec.confidence_score,
                    confidence_category=dec.confidence_category,
                    signal_quality=dec.signal_quality,
                    verification_evidence={
                        "stage1_rule": s1_res.active_rule,
                        "stage2": s2_res.evidence,
                    },
                    source_type=source_type,
                    model_version=self.active_model_version,
                )
                if outcome.raised and outcome.alert is not None:
                    al = outcome.alert
                    self.repo.save_alert(
                        alert_id=al.alert_id,
                        session_id=session_id,
                        created_at_utc=al.created_at_utc.isoformat(),
                        alert_text=al.alert_text,
                        predicted_activity=al.predicted_activity,
                        confidence_score=al.confidence_score,
                        confidence_category=al.confidence_category.value,
                        signal_quality=al.signal_quality,
                        verification_evidence=al.verification_evidence,
                        source_type=source_type.value,
                        is_replay=is_replay,
                        model_version=self.active_model_version,
                        stage1_rule=s1_res.active_rule,
                        external_notification_status=al.external_notification_status.value,
                    )
                    alerts_raised.append(al.model_dump(mode="json"))
                    verified_fall_window_ids.add(s2_res.candidate_window_id)
                    verified_fall_timestamps.append(s2_res.resolved_at_utc)

            window_records.append(
                {
                    "window_id": win.window_id,
                    "timestamp_utc": win.end_time_utc,
                    "predicted_class": pred_classes[pos],
                    "confidence_score": pred_confs[pos],
                    "mean_abs_diff": s1_in.mean_abs_diff,
                    "quality_score": s1_in.quality_score,
                    "insufficient_quality": s1_in.insufficient_quality,
                }
            )
            decisions_out.append(dec.model_dump(mode="json"))

        # Resolve any in-flight Stage 1 candidate as UNCERTAIN when the recording ends
        pending_resolved_at_end: Optional[dict[str, Any]] = None
        end_s2 = s2.handle_disconnect()
        if end_s2 is not None:
            self.repo.save_verification(
                session_id=session_id,
                candidate_window_id=end_s2.candidate_window_id,
                timestamp_utc=end_s2.resolved_at_utc.isoformat(),
                stage1_rule=active_rule,
                stage1_status="CANDIDATE",
                stage2_status=end_s2.status,
                evidence=end_s2.evidence,
                detection_delay_seconds=end_s2.detection_delay_seconds,
                is_replay=is_replay,
            )
            pending_resolved_at_end = end_s2.model_dump(mode="json")

        # Keep bounded UI trace (<= 600 points) for the Live page Plotly/Recharts view
        stride = max(1, len(sess.timestamps_utc) // 600)
        t0 = sess.timestamps_utc[0]
        activity_timeline, post_fall_status = build_activity_timeline(
            window_records=window_records,
            t0_utc=t0,
            active_stage1_rule=active_rule,
            compatible_classifier=compatible_clf,
            verified_fall_window_ids=verified_fall_window_ids,
            verified_fall_timestamps=verified_fall_timestamps,
            inactivity_threshold=self.ver_cfg.stage2.max_post_event_activity,
            stride_seconds=self.pre_cfg.stride_seconds,
            prolonged_inactivity_seconds=self.alert_cfg.prolonged_inactivity_seconds,
            min_sustained_movement_windows=self.alert_cfg.min_sustained_movement_windows,
            has_incomplete_candidate=(end_s2 is not None),
        )
        live_snap = {
            "session_id": session_id,
            "source_type": source_type.value,
            "source_name": source_name,
            "is_replay": is_replay,
            "frames_total": len(frames),
            "truncated": False,
            "model_version": self.active_model_version,
            "model_label": MODEL_VERIFICATION_LABEL,
            "classifier_note": classifier_note,
            "active_stage1_rule": active_rule,
            "stage1_rule_note": CLASSIFIER_RULE_UNTESTED_NOTE,
            "confidence_disclaimer": CONFIDENCE_DISCLAIMER,
            "timestamps_s": [
                round((ts - t0).total_seconds(), 3) for ts in sess.timestamps_utc[::stride]
            ],
            "raw_sub0": [
                float(x) if np.isfinite(x) else None for x in sess.raw_aligned[::stride, 0]
            ],
            "proc_sub0": [
                float(x) if np.isfinite(x) else None for x in sess.processed[::stride, 0]
            ],
            "decisions": decisions_out,
            "alerts_raised": alerts_raised,
            "pending_resolved_at_end": pending_resolved_at_end,
            "activity_timeline": [e.model_dump(mode="json") for e in activity_timeline],
            "post_fall_status": post_fall_status.model_dump(mode="json"),
            "extraction_ms_per_window": ext_report.ms_per_window,
        }
        self.latest_live_snapshot = live_snap
        self.repo.add_log(
            "replay_completed",
            actor=actor,
            target=session_id,
            details={
                "source_type": source_type.value,
                "windows": len(decisions_out),
                "alerts_raised": len(alerts_raised),
            },
        )
        return live_snap

    def replay_simulated_demo(
        self, seed: int = 101, duration_seconds: float = 45.0, actor: str = "operator"
    ) -> dict[str, Any]:
        """Run a short SIMULATED stream containing a scripted fall-like event for E2E replay."""
        frames, _ = generate_continuous_stream(
            seed=seed, duration_seconds=duration_seconds, sample_rate_hz=self.pre_cfg.target_rate_hz
        )
        sess_id = f"sim_replay_{uuid.uuid4().hex[:8]}"
        runner = AcquisitionSessionRunner(storage_dir=self.datasets_dir / "recordings")
        # Persist simulated frames cleanly as a recording artifact
        out_path = self.datasets_dir / "recordings" / f"{sess_id}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for fr in frames:
                fh.write(fr.model_dump_json() + "\n")
        return self.run_replay_pipeline(
            frames=frames,
            session_id=sess_id,
            source_type=DataSourceType.SIMULATED,
            source_name="continuous_ablation_sim",
            device_id="sim_rx_01",
            participant_id="P_SIM_01",
            environment_id="sim_room_01",
            data_path=str(out_path),
            actor=actor,
            is_replay=True,
            validation_passed=True,
        )

    def replay_file(
        self,
        file_path: str | Path,
        source_type: Optional[DataSourceType] = None,
        max_frames: Optional[int] = None,
        actor: str = "operator",
    ) -> dict[str, Any]:
        """Replay a complete recording from disk without silently truncating frames."""
        path = Path(file_path)
        adapter = FilePlaybackAdapter(
            file_path=path,
            source_type=source_type,
            assumed_rate_hz=self.pre_cfg.target_rate_hz,
            strict=False,
        )
        with adapter:
            frames = list(adapter.iter_frames(max_frames=max_frames))
        if not frames:
            raise ValueError(f"No valid CSI frames loaded from {path}.")
        report = CSIStreamValidator().validate_recording(frames)
        if not report.passed:
            issue_codes = sorted({i.code for i in report.issues if i.severity == "error"})
            raise ValueError(
                f"Replay file {path.name} failed CSI validation: {', '.join(issue_codes) or 'insufficient valid frames'}."
            )
        resolved_source = frames[0].source_type
        sess_id = f"replay_{path.stem}_{uuid.uuid4().hex[:6]}"
        return self.run_replay_pipeline(
            frames=frames,
            session_id=sess_id,
            source_type=resolved_source,
            source_name=frames[0].source_name,
            device_id="playback_rx_01",
            data_path=str(path),
            actor=actor,
            is_replay=True,
            validation_passed=report.passed,
        )

    def list_datasets(self) -> list[dict[str, Any]]:
        """List stored DB sessions plus raw/recording/upload files with >20 MB guard flags."""
        files: list[dict[str, Any]] = []
        for sub, is_ignored in (("recordings", True), ("uploads", True), ("raw", True)):
            root = self.datasets_dir / sub
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".jsonl", ".csv", ".zip", ".data"}:
                    sz = p.stat().st_size
                    files.append(
                        {
                            "path": str(p),
                            "name": p.name,
                            "category": sub,
                            "size_bytes": sz,
                            "size_mb": round(sz / (1024 * 1024), 2),
                            "git_ignored": is_ignored,
                            "exceeds_20mb_limit": sz > MAX_UI_FILE_BYTES,
                            "renderable_in_ui": sz <= MAX_UI_FILE_BYTES,
                        }
                    )
        return files

    def save_validated_upload(
        self,
        original_filename: str,
        content: bytes,
        source_type: DataSourceType,
        actor: str = "admin",
    ) -> dict[str, Any]:
        """Validate extension, traversal, size, and CSI content; store under generated UUID name."""
        if not original_filename or ".." in original_filename or "/" in original_filename or "\\" in original_filename:
            raise ValueError("Invalid filename (path traversal characters not allowed).")
        suffix = Path(original_filename).suffix.lower()
        if suffix in {".pkl", ".pickle"}:
            raise ValueError("Refusing untrusted pickle upload (.pkl/.pickle forbidden).")
        if suffix not in {".csv", ".jsonl"}:
            raise ValueError("Only .csv and .jsonl dataset uploads are supported.")
        if len(content) == 0:
            raise ValueError("Uploaded file is empty.")
        if len(content) > MAX_UI_FILE_BYTES:
            raise ValueError(f"Upload exceeds 20 MB limit ({len(content)} bytes).")

        uploads_dir = (self.datasets_dir / "uploads").resolve()
        uploads_dir.mkdir(parents=True, exist_ok=True)
        generated_name = f"upload_{uuid.uuid4().hex}{suffix}"
        dest = uploads_dir / generated_name
        dest.write_bytes(content)

        # Content validation: validate the ENTIRE uploaded recording (not just first 10 frames).
        try:
            adapter = FilePlaybackAdapter(
                file_path=dest,
                source_type=source_type,
                assumed_rate_hz=self.pre_cfg.target_rate_hz,
                strict=True,
            )
            with adapter:
                all_frames = list(adapter.iter_frames())
            if not all_frames:
                raise ValueError("Uploaded file contains no valid CSI frames.")
            report = CSIStreamValidator(min_valid_frames=1).validate_recording(all_frames)
            if not report.passed:
                err_codes = sorted({i.code for i in report.issues if i.severity == "error"})
                raise ValueError(
                    f"Full recording validation failed ({', '.join(err_codes) or 'insufficient valid frames'})."
                )
        except Exception as exc:  # noqa: BLE001
            dest.unlink(missing_ok=True)
            raise ValueError(f"Uploaded content failed CSI validation: {exc}") from exc

        self.repo.add_log(
            "dataset_uploaded",
            actor=actor,
            target=generated_name,
            details={
                "source_type": source_type.value,
                "size_bytes": len(content),
                "frames_validated": len(all_frames),
                "validation_passed": report.passed,
            },
        )
        return {
            "generated_filename": generated_name,
            "path": str(dest),
            "source_type": source_type.value,
            "size_bytes": len(content),
            "frames_validated": len(all_frames),
            "validation_passed": report.passed,
        }

    def purge_retention(self, retention_days: Optional[int] = None, dry_run: bool = True, actor: str = "admin") -> dict[str, Any]:
        days = retention_days if retention_days is not None else self.retention_days
        if days < 1:
            raise ValueError("retention_days must be >= 1.")
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        managed = (self.datasets_dir / "recordings", self.datasets_dir / "uploads")
        return self.repo.purge_expired_sessions(
            cutoff_utc_iso=cutoff,
            managed_dirs=managed,
            dry_run=dry_run,
            actor=actor,
        )

    def delete_participant(self, participant_id: str, actor: str = "admin") -> dict[str, Any]:
        managed = (self.datasets_dir / "recordings", self.datasets_dir / "uploads")
        return self.repo.delete_participant_data(
            participant_id=participant_id,
            managed_dirs=managed,
            actor=actor,
        )

    def preview_dataset_file(self, file_path: str | Path, max_rows: int = 200) -> dict[str, Any]:
        """Return bounded preview rows; refuse rendering files > 20 MB."""
        path = Path(file_path).resolve()
        root = self.datasets_dir.resolve()
        if root not in path.parents:
            raise ValueError("Access denied: file path must be inside datasets/ directory.")
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        sz = path.stat().st_size
        if sz > MAX_UI_FILE_BYTES:
            raise ValueError(
                f"Refusing to render {path.name} ({sz / (1024 * 1024):.2f} MB > 20 MB limit) in UI. "
                "Use bounded replay instead."
            )
        adapter = FilePlaybackAdapter(path, strict=False)
        with adapter:
            frames = list(adapter.iter_frames(max_frames=min(max_rows, 500)))
        return {
            "path": str(path),
            "size_bytes": sz,
            "source_type": frames[0].source_type.value if frames else "UNKNOWN",
            "preview_count": len(frames),
            "rows": [
                {
                    "timestamp_utc": f.timestamp_utc.isoformat(),
                    "seq_id": f.seq_id,
                    "source_type": f.source_type.value,
                    "activity_label": f.activity_label,
                    "subcarrier_count": len(f.amplitudes),
                    "amp_mean": round(float(np.mean(f.amplitudes)), 4) if f.amplitudes else None,
                }
                for f in frames
            ],
        }

    def get_analytics(self) -> dict[str, Any]:
        """Return Phase 4 & 5 reports verbatim alongside SQLite history counts."""
        p4_path = self.evaluation_dir / "models" / "baseline_evaluation.json"
        p5_path = self.evaluation_dir / "verification" / "ablation_report.json"

        p4_data = json.loads(p4_path.read_text(encoding="utf-8")) if p4_path.exists() else None
        p5_data = json.loads(p5_path.read_text(encoding="utf-8")) if p5_path.exists() else None

        return {
            "banners": [
                "Pipeline verification, not activity accuracy",
                "Real false-alarm reduction: PENDING",
                MODEL_VERIFICATION_LABEL,
            ],
            "phase4_evaluation": p4_data,
            "phase5_ablation": p5_data,
            "activity_distribution": self.repo.get_activity_distribution(),
            "alert_stats": self.repo.count_alert_stats(),
        }

    def switch_model(self, version: str, actor: str = "admin") -> dict[str, Any]:
        """Verify SHA-256 hashes before switching; roll back automatically on failure."""
        with self._model_lock:
            models = {m["version"]: m for m in self.repo.list_model_versions()}
            if version not in models:
                raise KeyError(f"Unknown model version: {version}")
            bundle_path = models[version]["bundle_path"]
            prev_model = self.active_model
            prev_version = self.active_model_version
            try:
                loaded = load_verified_bundle(bundle_path)
                self.repo.set_active_model(version, actor=actor)
                self.previous_model_version = prev_version if prev_version != "none" else None
                self.active_model = loaded
                self.active_model_version = version
            except Exception as exc:
                self.active_model = prev_model
                self.active_model_version = prev_version
                self.repo.add_log(
                    "model_switch_rolled_back",
                    actor=actor,
                    level="ERROR",
                    target=version,
                    details={"reason": str(exc), "restored_version": prev_version},
                )
                raise ValueError(f"Model switch failed verification; rolled back to {prev_version}.") from exc

            return {
                "active_version": version,
                "previous_version": self.previous_model_version,
                "model_name": loaded.model_name,
                "honesty_label": MODEL_VERIFICATION_LABEL,
                "sha256_verified": True,
            }

    def rollback_model(self, actor: str = "admin") -> dict[str, Any]:
        """Roll back to the previous verified model version."""
        with self._model_lock:
            target = self.previous_model_version or self.repo.get_previous_model_version()
            if not target:
                raise ValueError("No previous model version recorded to roll back to.")
            models = {m["version"]: m for m in self.repo.list_model_versions()}
            if target not in models:
                raise KeyError(f"Previous model version not found: {target}")
            loaded = load_verified_bundle(models[target]["bundle_path"])
            current = self.active_model_version
            self.repo.set_active_model(target, actor=actor)
            self.active_model = loaded
            self.active_model_version = target
            self.previous_model_version = current if current != "none" else None
            self.repo.add_log(
                "model_rollback",
                actor=actor,
                target=target,
                details={"rolled_back_from": current},
            )
            return {
                "active_version": target,
                "rolled_back_from": current,
                "model_name": loaded.model_name,
                "honesty_label": MODEL_VERIFICATION_LABEL,
                "sha256_verified": True,
            }
