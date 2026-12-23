"""Hardened FastAPI application factory for Wi-FiSense."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from backend.api.security import (
    LoginRateLimiter,
    TokenManager,
    get_current_user,
    require_roles,
    resolve_secret_key,
)
from backend.api.service import (
    MAX_UI_FILE_BYTES,
    MODEL_VERIFICATION_LABEL,
    PipelineService,
)
from backend.hardware.models import DataSourceType


class ReplayRequest(BaseModel):
    mode: str = "simulated_demo"
    file_path: Optional[str] = None
    source_type: Optional[str] = None
    seed: int = 101
    duration_seconds: float = Field(default=45.0, ge=5.0, le=300.0)
    max_frames: Optional[int] = Field(default=None, ge=10)


class AcknowledgeRequest(BaseModel):
    note: Optional[str] = None


class ReviewRequest(BaseModel):
    review_status: str
    notes: Optional[str] = None


class SwitchModelRequest(BaseModel):
    version: str


class SettingsUpdateRequest(BaseModel):
    duplicate_suppression_seconds: Optional[float] = Field(default=None, ge=0.0, le=3600.0)
    min_peak_change_rate: Optional[float] = Field(default=None, gt=0.0, le=1000.0)
    cooldown_seconds: Optional[float] = Field(default=None, ge=0.0, le=3600.0)
    retention_days: Optional[int] = Field(default=None, ge=1, le=3650)


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = "viewer"


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class AddLabelRequest(BaseModel):
    start_time_utc: str
    end_time_utc: str
    activity_label: str = Field(..., min_length=1, max_length=64)
    notes: Optional[str] = Field(default=None, max_length=500)


class PurgeRequest(BaseModel):
    retention_days: Optional[int] = Field(default=None, ge=1, le=3650)
    dry_run: bool = True


def _allowed_origins() -> list[str]:
    raw = os.environ.get(
        "WIFISENSE_ALLOWED_ORIGINS",
        "http://127.0.0.1:8501,http://localhost:8501",
    )
    return [o.strip() for o in raw.split(",") if o.strip()]


def create_app(
    db_path: str | Path | None = None,
    config_path: str | Path = "config/default_config.yaml",
    models_dir: str | Path = "trained_models",
    datasets_dir: str | Path = "datasets",
    evaluation_dir: str | Path = "evaluation",
) -> FastAPI:
    """Create and configure the hardened FastAPI instance owning Wi-FiSense."""
    load_dotenv(override=False)
    resolved_db = db_path if db_path is not None else os.environ.get("WIFISENSE_DB_PATH", "datasets/wifisense.db")
    resolved_datasets = (
        datasets_dir
        if str(datasets_dir) != "datasets"
        else os.environ.get("WIFISENSE_DATASETS_DIR", "datasets")
    )
    app = FastAPI(title="Wi-FiSense API", version="0.7.0", docs_url=None, redoc_url=None)
    svc = PipelineService(
        db_path=resolved_db,
        config_path=config_path,
        models_dir=models_dir,
        datasets_dir=resolved_datasets,
        evaluation_dir=evaluation_dir,
    )
    secret_key, ephemeral_secret = resolve_secret_key()
    ttl_minutes = int(os.environ.get("WIFISENSE_TOKEN_TTL_MINUTES", "60"))
    max_attempts = int(os.environ.get("WIFISENSE_MAX_LOGIN_ATTEMPTS", "5"))
    lockout_s = float(os.environ.get("WIFISENSE_LOCKOUT_SECONDS", "60"))

    app.state.service = svc
    app.state.token_manager = TokenManager(secret_key=secret_key, ttl_minutes=ttl_minutes)
    app.state.rate_limiter = LoginRateLimiter(
        max_attempts=max_attempts, base_lockout_seconds=lockout_s
    )
    if ephemeral_secret:
        svc.repo.add_log(
            "ephemeral_secret_generated",
            actor="system",
            level="WARNING",
            details={"note": "Set WIFISENSE_SECRET_KEY in .env for persistent sessions."},
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def security_and_size_middleware(request: Request, call_next):
        content_len = request.headers.get("content-length")
        if content_len and content_len.isdigit():
            if int(content_len) > MAX_UI_FILE_BYTES + 65536:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload exceeds 20 MB limit."},
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'"
        return response

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        svc.repo.add_log(
            "unhandled_server_error",
            actor="system",
            level="ERROR",
            target=request.url.path,
            details={"error_type": type(exc).__name__},
        )
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    # --- Public Endpoints ---
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/auth/login")
    def login(req: LoginRequest, request: Request) -> dict[str, Any]:
        client_host = request.client.host if request.client else "local"
        key = f"{req.username.strip()}:{client_host}"
        locked_for = app.state.rate_limiter.check_allowed(key)
        if locked_for is not None:
            svc.repo.add_log(
                "login_rate_limited",
                actor=req.username.strip(),
                level="WARNING",
                details={"retry_after_seconds": locked_for},
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many failed login attempts. Try again later.",
                headers={"Retry-After": str(locked_for)},
            )

        user = svc.repo.verify_user(req.username.strip(), req.password)
        if user is None:
            lock_s = app.state.rate_limiter.record_failure(key)
            svc.repo.add_log(
                "login_failed",
                actor=req.username.strip(),
                level="WARNING",
                details={"locked_seconds": lock_s},
            )
            if lock_s is not None:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed login attempts. Account temporarily locked.",
                    headers={"Retry-After": str(lock_s)},
                )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
            )

        app.state.rate_limiter.reset(key)
        token, exp = app.state.token_manager.create_token(user["username"], user["role"])
        svc.repo.add_log("login_success", actor=user["username"], details={"role": user["role"]})
        return {
            "authenticated": True,
            "access_token": token,
            "token_type": "bearer",
            "expires_at": exp,
            "user": user,
        }

    # --- Viewer+ Read Endpoints ---
    @app.get("/overview")
    def get_overview(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        return svc.get_overview()

    @app.get("/live/latest")
    def get_live_latest(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if svc.latest_live_snapshot is None:
            return {"status": "no data", "snapshot": None}
        return {"status": "ok", "snapshot": svc.latest_live_snapshot}

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        token = websocket.query_params.get("token", "")
        if not token:
            auth_h = websocket.headers.get("authorization", "")
            if auth_h.startswith("Bearer "):
                token = auth_h[7:].strip()
        try:
            app.state.token_manager.verify_token(token)
        except ValueError:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        await websocket.accept()
        try:
            snap = svc.latest_live_snapshot
            await websocket.send_json(
                {"status": "ok" if snap else "no data", "snapshot": snap}
            )
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    snap = svc.latest_live_snapshot
                    await websocket.send_json(
                        {"status": "ok" if snap else "no data", "snapshot": snap}
                    )
        except WebSocketDisconnect:
            return

    @app.get("/alerts")
    def list_alerts(
        limit: int = 200, user: dict[str, Any] = Depends(get_current_user)
    ) -> dict[str, Any]:
        active_rule, rule_note = svc._resolve_stage1_rule()  # noqa: SLF001
        return {
            "stage1_rule": active_rule,
            "stage1_rule_note": rule_note,
            "stats": svc.repo.count_alert_stats(),
            "alerts": svc.repo.list_alerts(limit=limit),
        }

    @app.get("/analytics")
    def get_analytics(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        return svc.get_analytics()

    @app.get("/datasets")
    def list_datasets(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        return {"sessions": svc.repo.list_sessions(), "files": svc.list_datasets()}

    @app.get("/datasets/preview")
    def preview_dataset(
        file_path: str,
        max_rows: int = 200,
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        try:
            return svc.preview_dataset_file(file_path, max_rows=max_rows)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Requested file not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/datasets/{session_id}/export")
    def export_session(
        session_id: str, user: dict[str, Any] = Depends(get_current_user)
    ) -> FileResponse:
        sess = svc.repo.get_session(session_id)
        if not sess or not sess.get("data_path"):
            raise HTTPException(status_code=404, detail="Session or recording file not found.")
        p = Path(sess["data_path"]).resolve()
        if svc.datasets_dir.resolve() not in p.parents or not p.exists():
            raise HTTPException(status_code=404, detail="Recording file missing.")
        svc.repo.add_log("dataset_exported", actor=str(user["sub"]), target=session_id)
        return FileResponse(path=p, filename=p.name)

    @app.get("/models")
    def list_models(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        return {
            "active_version": svc.active_model_version,
            "previous_version": svc.previous_model_version,
            "honesty_label": MODEL_VERIFICATION_LABEL,
            "models": svc.repo.list_model_versions(),
        }

    @app.get("/settings")
    def get_settings(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        data: dict[str, Any] = {
            "hardware": svc.hw_cfg,
            "preprocessing": svc.pre_cfg.model_dump(),
            "verification": svc.ver_cfg.model_dump(),
            "alerts": svc.alert_cfg.model_dump(),
            "retention_days": svc.retention_days,
        }
        if user.get("role") == "admin":
            data["users"] = svc.repo.list_users()
        return data

    # --- Reviewer+ Alert & Replay Actions ---
    @app.post("/alerts/{alert_id}/acknowledge")
    def acknowledge_alert(
        alert_id: str,
        req: AcknowledgeRequest,
        user: dict[str, Any] = Depends(require_roles("admin", "reviewer")),
    ) -> dict[str, Any]:
        try:
            return svc.repo.acknowledge_alert(alert_id, actor=str(user["sub"]))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Alert not found.") from exc

    @app.post("/alerts/{alert_id}/review")
    def review_alert(
        alert_id: str,
        req: ReviewRequest,
        user: dict[str, Any] = Depends(require_roles("admin", "reviewer")),
    ) -> dict[str, Any]:
        try:
            return svc.repo.review_alert(
                alert_id=alert_id,
                new_status=req.review_status,
                reviewer=str(user["sub"]),
                notes=req.notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Alert not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/pipeline/replay")
    def trigger_replay(
        req: ReplayRequest,
        user: dict[str, Any] = Depends(require_roles("admin", "reviewer")),
    ) -> dict[str, Any]:
        actor = str(user["sub"])
        try:
            if req.mode == "simulated_demo":
                return svc.replay_simulated_demo(
                    seed=req.seed,
                    duration_seconds=req.duration_seconds,
                    actor=actor,
                )
            if req.mode == "file":
                if not req.file_path:
                    raise HTTPException(status_code=400, detail="file_path is required for file replay.")
                resolved = Path(req.file_path).resolve()
                if svc.datasets_dir.resolve() not in resolved.parents:
                    raise HTTPException(status_code=400, detail="Replay path must be inside datasets/ directory.")
                src = DataSourceType(req.source_type) if req.source_type else None
                return svc.replay_file(
                    file_path=resolved,
                    source_type=src,
                    max_frames=req.max_frames,
                    actor=actor,
                )
            raise HTTPException(status_code=400, detail="Unsupported replay mode.")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Replay file not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Admin-Only Endpoints ---
    @app.post("/datasets/upload")
    async def upload_dataset(
        file: UploadFile = File(...),
        source_type: str = Form(...),
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
        try:
            src = DataSourceType(source_type)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid source_type.") from exc
        content = await file.read()
        try:
            return svc.save_validated_upload(
                original_filename=file.filename or "",
                content=content,
                source_type=src,
                actor=str(user["sub"]),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/datasets/{session_id}/label")
    def label_session(
        session_id: str,
        req: AddLabelRequest,
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, str]:
        if svc.repo.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        svc.repo.add_label(
            session_id=session_id,
            start_time_utc=req.start_time_utc,
            end_time_utc=req.end_time_utc,
            activity_label=req.activity_label,
            notes=req.notes,
        )
        svc.repo.add_log(
            "session_labeled",
            actor=str(user["sub"]),
            target=session_id,
            details={"activity_label": req.activity_label},
        )
        return {"status": "ok", "session_id": session_id, "activity_label": req.activity_label}

    @app.delete("/datasets/sessions/{session_id}")
    def delete_session(
        session_id: str,
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
        deleted = svc.repo.delete_session(session_id, actor=str(user["sub"]))
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {"deleted": True, "session_id": session_id}

    @app.delete("/datasets/participants/{participant_id}")
    def delete_participant(
        participant_id: str,
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
        return svc.delete_participant(participant_id, actor=str(user["sub"]))

    @app.post("/models/switch")
    def switch_model(
        req: SwitchModelRequest,
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
        try:
            return svc.switch_model(req.version, actor=str(user["sub"]))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Model version not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/models/rollback")
    def rollback_model(
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
        try:
            return svc.rollback_model(actor=str(user["sub"]))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Previous model version not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/settings")
    def update_settings(
        req: SettingsUpdateRequest,
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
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
            svc.retention_days = req.retention_days

        svc.repo.add_log(
            "settings_updated",
            actor=str(user["sub"]),
            details=req.model_dump(exclude_none=True),
        )
        return get_settings(user)

    @app.post("/users")
    def create_user(
        req: CreateUserRequest,
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
        try:
            return svc.repo.create_user(
                req.username, req.password, req.role, actor=str(user["sub"])
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/retention/purge")
    def purge_retention(
        req: PurgeRequest,
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
        try:
            return svc.purge_retention(
                retention_days=req.retention_days,
                dry_run=req.dry_run,
                actor=str(user["sub"]),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/database/backup")
    def backup_database(
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, str]:
        dest = svc.datasets_dir / "backups" / "wifisense_backup.db"
        out = svc.repo.backup_database(dest)
        return {"backup_path": str(out)}

    @app.get("/logs")
    def list_logs(
        limit: int = 100,
        user: dict[str, Any] = Depends(require_roles("admin")),
    ) -> dict[str, Any]:
        return {"logs": svc.repo.list_logs(limit=limit)}

    return app


def __getattr__(name: str) -> Any:
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
