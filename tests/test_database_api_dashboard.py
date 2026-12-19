"""Phase 6 tests: SQLite schema, FastAPI E2E replay->alert->review, honesty, and security."""

from __future__ import annotations

import py_compile
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.api.service import (
    CLASSIFIER_RULE_UNTESTED_NOTE,
    MAX_UI_FILE_BYTES,
    MODEL_VERIFICATION_LABEL,
)
from backend.database.repository import DatabaseRepository


def test_sqlite_12_tables_argon2_auth_and_backup(tmp_path: Path) -> None:
    db_path = tmp_path / "wifisense.db"
    repo = DatabaseRepository(db_path)

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
    expected_tables = {
        "users",
        "devices",
        "environments",
        "participants",
        "sessions",
        "labels",
        "model_versions",
        "predictions",
        "verifications",
        "alerts",
        "reviews",
        "logs",
    }
    assert expected_tables <= tables

    created = repo.create_user("alice", "StrongPass!123", role="operator")
    assert created["username"] == "alice"
    assert repo.verify_user("alice", "WrongPass!") is None
    verified = repo.verify_user("alice", "StrongPass!123")
    assert verified is not None and verified["role"] == "operator"
    users = repo.list_users()
    assert "password_hash" not in users[0]

    backup_path = repo.backup_database(tmp_path / "backup.db")
    assert backup_path.exists() and backup_path.stat().st_size > 0
    snap_path = repo.export_snapshot_json(tmp_path / "snapshot.json")
    assert snap_path.exists()


def test_end_to_end_replay_raises_and_reviews_alert_and_separates_real_fa(tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(
        db_path=tmp_path / "e2e.db",
        config_path="config/default_config.yaml",
        models_dir="trained_models",
        datasets_dir=datasets_dir,
        evaluation_dir="evaluation",
    )
    client = TestClient(app)

    # 1. Empty state shows "no data" instead of placeholders & enforces model honesty label
    ov0 = client.get("/overview").json()
    assert ov0["current_activity"] == "no data"
    assert ov0["latest_event"] is None
    assert ov0["active_model"]["honesty_label"] == MODEL_VERIFICATION_LABEL
    assert ov0["alert_stats"]["real_false_alarms"] == 0
    assert ov0["alert_stats"]["replay_alerts"] == 0

    live0 = client.get("/live/latest").json()
    assert live0["status"] == "no data"

    # 2. Trigger SIMULATED replay containing scripted fall-like event (at t ~ 25s inside 45s)
    rep = client.post(
        "/pipeline/replay",
        json={"mode": "simulated_demo", "seed": 101, "duration_seconds": 45.0},
    )
    assert rep.status_code == 200
    rep_data = rep.json()
    assert rep_data["is_replay"] is True
    assert rep_data["source_type"] == "SIMULATED"
    assert rep_data["model_label"] == MODEL_VERIFICATION_LABEL
    assert len(rep_data["alerts_raised"]) >= 1

    # 3. Verify alert appears in /alerts with replay flags and active Stage 1 rule
    alerts_resp = client.get("/alerts").json()
    assert CLASSIFIER_RULE_UNTESTED_NOTE in alerts_resp["stage1_rule_note"]
    alerts = alerts_resp["alerts"]
    assert len(alerts) >= 1
    alert = alerts[0]
    assert alert["alert_text"] == "Suspected fall: human check required"
    assert alert["is_replay"] == 1
    assert alert["source_type"] == "SIMULATED"
    assert alert["review_status"] == "not_reviewed"

    # 4. Acknowledge and review alert as false_alarm -> REAL false_alarms MUST remain 0
    ack = client.post(f"/alerts/{alert['alert_id']}/acknowledge", json={"actor": "tester"})
    assert ack.status_code == 200
    assert ack.json()["acknowledged"] == 1

    rev = client.post(
        f"/alerts/{alert['alert_id']}/review",
        json={"review_status": "false_alarm", "reviewer": "tester", "notes": "Simulated test"},
    )
    assert rev.status_code == 200
    assert rev.json()["review_status"] == "false_alarm"

    ov1 = client.get("/overview").json()
    assert ov1["alert_stats"]["real_false_alarms"] == 0
    assert ov1["alert_stats"]["replay_false_alarms"] == 1


def test_analytics_banners_upload_security_and_large_file_guard(tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    (datasets_dir / "raw").mkdir(parents=True, exist_ok=True)
    app = create_app(
        db_path=tmp_path / "sec.db",
        config_path="config/default_config.yaml",
        models_dir="trained_models",
        datasets_dir=datasets_dir,
        evaluation_dir="evaluation",
    )
    client = TestClient(app)

    ana = client.get("/analytics").json()
    assert "Pipeline verification, not activity accuracy" in ana["banners"]
    assert "Real false-alarm reduction: PENDING" in ana["banners"]
    assert MODEL_VERIFICATION_LABEL in ana["banners"]

    # Refuse .pkl uploads
    bad_up = client.post(
        "/datasets/upload",
        files={"file": ("evil.pkl", b"pickle_payload")},
        data={"source_type": "SIMULATED"},
    )
    assert bad_up.status_code == 400

    # Refuse UI preview on > 20 MB file
    huge_file = datasets_dir / "raw" / "huge.csv"
    with huge_file.open("wb") as fh:
        fh.seek(MAX_UI_FILE_BYTES + 1024)
        fh.write(b"\n")
    prev = client.get("/datasets/preview", params={"file_path": str(huge_file)})
    assert prev.status_code == 400
    assert "20 MB" in prev.json()["detail"]

    # Model switching verifies SHA-256 and logs audit event
    mods = client.get("/models").json()
    assert mods["honesty_label"] == MODEL_VERIFICATION_LABEL
    if mods["models"]:
        ver = mods["models"][0]["version"]
        sw = client.post("/models/switch", json={"version": ver, "actor": "tester"})
        assert sw.status_code == 200
        assert sw.json()["sha256_verified"] is True


def test_streamlit_dashboard_compiles_cleanly() -> None:
    py_compile.compile("frontend/api_client.py", doraise=True)
    py_compile.compile("frontend/app.py", doraise=True)
