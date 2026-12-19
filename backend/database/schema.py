"""SQLite schema definition for Wi-FiSense (UTC timestamps across all tables)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin', 'reviewer', 'viewer')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    board_type TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('receiver', 'transmitter', 'simulator', 'playback')),
    serial_port TEXT,
    baud_rate INTEGER,
    channel INTEGER,
    hardware_verified INTEGER NOT NULL DEFAULT 0,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS environments (
    environment_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS participants (
    participant_id TEXT PRIMARY KEY,
    consent_recorded INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL CHECK(source_type IN ('REAL', 'PUBLIC DATASET', 'SIMULATED')),
    source_name TEXT NOT NULL,
    device_id TEXT NOT NULL,
    participant_id TEXT,
    environment_id TEXT,
    receiver_placement TEXT,
    data_path TEXT,
    frame_count INTEGER NOT NULL DEFAULT 0,
    validation_passed INTEGER NOT NULL DEFAULT 0,
    is_replay INTEGER NOT NULL DEFAULT 0,
    started_at_utc TEXT NOT NULL,
    ended_at_utc TEXT,
    FOREIGN KEY(device_id) REFERENCES devices(device_id),
    FOREIGN KEY(participant_id) REFERENCES participants(participant_id),
    FOREIGN KEY(environment_id) REFERENCES environments(environment_id)
);

CREATE TABLE IF NOT EXISTS labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    start_time_utc TEXT NOT NULL,
    end_time_utc TEXT NOT NULL,
    activity_label TEXT NOT NULL,
    notes TEXT,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_versions (
    version TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    source_types_json TEXT NOT NULL,
    label_tag TEXT NOT NULL,
    bundle_path TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    previous_model_version TEXT,
    is_active INTEGER NOT NULL DEFAULT 0,
    registered_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    window_id TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    model_version TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK(source_type IN ('REAL', 'PUBLIC DATASET', 'SIMULATED')),
    predicted_activity TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    confidence_category TEXT NOT NULL,
    signal_quality REAL NOT NULL,
    insufficient_quality INTEGER NOT NULL DEFAULT 0,
    final_decision TEXT NOT NULL,
    is_replay INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS verifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    candidate_window_id TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    stage1_rule TEXT NOT NULL,
    stage1_status TEXT NOT NULL,
    stage2_status TEXT,
    evidence_json TEXT NOT NULL,
    detection_delay_seconds REAL,
    is_replay INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    session_id TEXT,
    created_at_utc TEXT NOT NULL,
    alert_text TEXT NOT NULL,
    predicted_activity TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    confidence_category TEXT NOT NULL,
    signal_quality REAL NOT NULL,
    verification_evidence_json TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK(source_type IN ('REAL', 'PUBLIC DATASET', 'SIMULATED')),
    is_replay INTEGER NOT NULL DEFAULT 0,
    model_version TEXT NOT NULL,
    stage1_rule TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    acknowledged_at_utc TEXT,
    acknowledged_by TEXT,
    review_status TEXT NOT NULL CHECK(review_status IN ('not_reviewed', 'confirmed', 'false_alarm', 'uncertain')),
    external_notification_status TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    previous_status TEXT NOT NULL,
    new_status TEXT NOT NULL CHECK(new_status IN ('not_reviewed', 'confirmed', 'false_alarm', 'uncertain')),
    notes TEXT,
    reviewed_at_utc TEXT NOT NULL,
    FOREIGN KEY(alert_id) REFERENCES alerts(alert_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    level TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT,
    details_json TEXT NOT NULL
);
"""


def init_database(db_path: str | Path) -> Path:
    """Create parent directories and initialize all 12 Wi-FiSense SQLite tables."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.executescript(SCHEMA_SQL)
            conn.commit()
    return path
