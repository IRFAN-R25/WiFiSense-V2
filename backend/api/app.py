"""FastAPI application factory for Wi-FiSense."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.api.service import MAX_UI_FILE_BYTES, MODEL_VERIFICATION_LABEL, PipelineService
from backend.hardware.models import DataSourceType


class ReplayRequest(BaseModel):
    mode: str = "simulated_demo"  # "simulated_demo" | "file"
    file_path: Optional[str] = None
    source_type: Optional[str] = None
    seed: int = 101
    duration_seconds: float = 45.0
    max_frames: int = 3600
    actor: str = "operator"


class AcknowledgeRequest(BaseModel):
    actor: str = "operator"


class ReviewRequest(BaseModel):
    review_status: str
    reviewer: str = "operator"
    notes: Optional[str] = None


class SwitchModelRequest(BaseModel):
    version: str
    actor: str = "operator"


class SettingsUpdateRequest(BaseModel):
    duplicate_suppression_seconds: Optional[float] = None
    min_peak_change_rate: Optional[float] = None
    cooldown_seconds: Optional[float] = None
    retention_days: Optional[int] = None
    actor: str = "operator"


class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: str = "operator"


class LoginRequest(BaseModel):
    username: str
    password: str


def create_app(
    db_path: str | Path = "datasets/wifisense.db",
    config_path: str | Path = "config/default_config.yaml",
    models_dir: str | Path = "trained_models",
    datasets_dir: str | Path = "datasets",
    evaluation_dir: str | Path = "evaluation",
) -> FastAPI:
    """Create and configure the FastAPI instance owning the Wi-FiSense pipeline."""
    app = FastAPI(title="Wi-FiSense API", version="0.6.0")
    svc = PipelineService(
        db_path=db_path,
        config_path=config_path,
        models_dir=models_dir,
        datasets_dir=datasets_dir,
        evaluation_dir=evaluation_dir,
    )
    app.state.service = svc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/overview")
    def get_overview() -> dict[str, Any]:
        return svc.get_overview()

    @app.get("/live/latest")
    def get_live_latest() -> dict[str, Any]:
        if svc.latest_live_snapshot is None:
            return {"status": "no data", "snapshot": None}
        return {"status": "ok", "snapshot": svc.latest_live_snapshot}

    @app.post("/pipeline/replay")
    def trigger_replay(req: ReplayRequest) -> dict[str, Any]:
        try:
            if req.mode == "simulated_demo":
                return svc.replay_simulated_demo(
                    seed=req.seed,
                    duration_seconds=req.duration_seconds,
                    actor=req.actor,
                )
            if req.mode == "file":
                if not req.file_path:
                    raise HTTPException(status_code=400, detail="file_path is required for file replay.")
                src = DataSourceType(req.source_type) if req.source_type else None
                return svc.replay_file(
                    file_path=req.file_path,
                    source_type=src,
                    max_frames=req.max_frames,
                    actor=req.actor,
                )
            raise HTTPException(status_code=400, detail=f"Unsupported replay mode: {req.mode}")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/alerts")
    def list_alerts(limit: int = 200) -> dict[str, Any]:
        active_rule, rule_note = svc._resolve_stage1_rule()  # noqa: SLF001
        return {
            "stage1_rule": active_rule,
            "stage1_rule_note": rule_note,
            "stats": svc.repo.count_alert_stats(),
            "alerts": svc.repo.list_alerts(limit=limit),
        }

    @app.post("/alerts/{alert_id}/acknowledge")
    def acknowledge_alert(alert_id: str, req: AcknowledgeRequest) -> dict[str, Any]:
        try:
            return svc.repo.acknowledge_alert(alert_id, actor=req.actor)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/alerts/{alert_id}/review")
    def review_alert(alert_id: str, req: ReviewRequest) -> dict[str, Any]:
        try:
            return svc.repo.review_alert(
                alert_id=alert_id,
                new_status=req.review_status,
                reviewer=req.reviewer,
                notes=req.notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/analytics")
    def get_analytics() -> dict[str, Any]:
        return svc.get_analytics()

    @app.get("/datasets")
    def list_datasets() -> dict[str, Any]:
        return {
            "sessions": svc.repo.list_sessions(),
            "files": svc.list_datasets(),
        }

    @app.get("/datasets/preview")
    def preview_dataset(file_path: str, max_rows: int = 200) -> dict[str, Any]:
        try:
            return svc.preview_dataset_file(file_path, max_rows=max_rows)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/datasets/upload")
    async def upload_dataset(
        file: UploadFile = File(...),
        source_type: str = Form(...),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "upload.csv").name
        suffix = Path(filename).suffix.lower()
        if suffix in {".pkl", ".pickle"}:
            raise HTTPException(
                status_code=400,
                detail="Refusing untrusted pickle upload (.pkl/.pickle forbidden).",
            )
        if suffix not in {".csv", ".jsonl"}:
            raise HTTPException(
                status_code=400,
                detail="Only .csv and .jsonl dataset uploads are supported.",
            )
        try:
            src = DataSourceType(source_type)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid source_type: {source_type}") from exc

        content = await file.read()
        if len(content) > MAX_UI_FILE_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"Upload exceeds 20 MB limit ({len(content)} bytes).",
            )

        dest = svc.datasets_dir / "recordings" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        svc.repo.add_log(
            "dataset_uploaded",
            actor="operator",
            target=str(dest),
            details={"source_type": src.value, "size_bytes": len(content)},
        )
        return {"path": str(dest), "source_type": src.value, "size_bytes": len(content)}

    @app.get("/datasets/{session_id}/export")
    def export_session(session_id: str) -> FileResponse:
        sess = svc.repo.get_session(session_id)
        if not sess or not sess.get("data_path"):
            raise HTTPException(status_code=404, detail="Session or recording file not found.")
        p = Path(sess["data_path"])
        if not p.exists():
            raise HTTPException(status_code=404, detail="Recording file missing on disk.")
        return FileResponse(path=p, filename=p.name)

    @app.get("/models")
    def list_models() -> dict[str, Any]:
        return {
            "active_version": svc.active_model_version,
            "honesty_label": MODEL_VERIFICATION_LABEL,
            "models": svc.repo.list_model_versions(),
        }

    @app.post("/models/switch")
    def switch_model(req: SwitchModelRequest) -> dict[str, Any]:
        try:
            return svc.switch_model(req.version, actor=req.actor)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/settings")
    def get_settings() -> dict[str, Any]:
        return {
            "hardware": svc.hw_cfg,
            "preprocessing": svc.pre_cfg.model_dump(),
            "verification": svc.ver_cfg.model_dump(),
            "alerts": svc.alert_cfg.model_dump(),
            "retention_days": svc.retention_days,
            "users": svc.repo.list_users(),
        }

    @app.post("/settings")
    def update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        if req.duplicate_suppression_seconds is not None:
            svc.alert_cfg = svc.alert_cfg.model_copy(
                update={"duplicate_suppression_seconds": req.duplicate_suppression_seconds}
            )
        if req.min_peak_change_rate is not None:
            svc.ver_cfg = svc.ver_cfg.model_copy(
                update={
                    "stage1": svc.ver_cfg.stage1.model_copy(
                        update={"min_peak_change_rate": req.min_peak_change_rate}
                    )
                }
            )
        if req.cooldown_seconds is not None:
            svc.ver_cfg = svc.ver_cfg.model_copy(
                update={
                    "stage2": svc.ver_cfg.stage2.model_copy(
                        update={"cooldown_seconds": req.cooldown_seconds}
                    )
                }
            )
        if req.retention_days is not None:
            if req.retention_days < 1:
                raise HTTPException(status_code=400, detail="retention_days must be >= 1.")
            svc.retention_days = req.retention_days

        svc.repo.add_log("settings_updated", actor=req.actor, details=req.model_dump(exclude_none=True))
        return get_settings()

    @app.post("/users")
    def create_user(req: CreateUserRequest) -> dict[str, Any]:
        try:
            return svc.repo.create_user(req.username, req.password, req.role)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/auth/login")
    def login(req: LoginRequest) -> dict[str, Any]:
        user = svc.repo.verify_user(req.username, req.password)
        if user is None:
            svc.repo.add_log("login_failed", actor=req.username, level="WARNING")
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        svc.repo.add_log("login_success", actor=req.username)
        return {"authenticated": True, "user": user}

    @app.post("/database/backup")
    def backup_database() -> dict[str, str]:
        ts = svc.repo.list_logs(limit=1)
        _ = ts
        dest = svc.datasets_dir / "backups" / "wifisense_backup.db"
        out = svc.repo.backup_database(dest)
        return {"backup_path": str(out)}

    @app.get("/logs")
    def list_logs(limit: int = 100) -> dict[str, Any]:
        return {"logs": svc.repo.list_logs(limit=limit)}

    return app


app = create_app()
