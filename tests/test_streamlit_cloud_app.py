"""Tests for self-contained Streamlit Community Cloud entrypoint and 5 CSV scenarios."""

from __future__ import annotations

import py_compile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from backend.api.service import PipelineService
from backend.hardware.models import DataSourceType
from backend.verification.ablation import generate_continuous_stream


def _to_csv_bytes(frames, bad_row: int | None = None) -> bytes:
    n_sub = len(frames[0].amplitudes)
    lines = ["timestamp_utc,activity_label," + ",".join(f"subcarrier_{i}" for i in range(n_sub))]
    for i, fr in enumerate(frames):
        amps = fr.amplitudes[:-2] if (bad_row is not None and i == bad_row) else fr.amplitudes
        lines.append(
            f"{fr.timestamp_utc.isoformat()},{fr.activity_label or ''},"
            + ",".join(f"{a:.4f}" for a in amps)
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_streamlit_cloud_entrypoint_compiles_cleanly() -> None:
    entry = Path("streamlit_app.py")
    assert entry.exists()
    py_compile.compile(str(entry), doraise=True)


def test_cloud_signal_only_all_five_csv_acceptance_scenarios(tmp_path: Path) -> None:
    # Simulate Streamlit Community Cloud: isolated temp DB, NO model.joblib bundles
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    svc = PipelineService(
        db_path=tmp_path / "cloud_session.db",
        models_dir=empty_models,
        datasets_dir=tmp_path / "cloud_datasets",
        evaluation_dir="evaluation",
    )
    assert svc.active_model_version == "none"
    rule, _ = svc._resolve_stage1_rule()  # noqa: SLF001
    assert rule == "signal_only"

    full_sim, _ = generate_continuous_stream(seed=101, duration_seconds=45.0, sample_rate_hz=100.0)

    # 1. Normal movement CSV
    s1 = svc.save_validated_upload("normal.csv", _to_csv_bytes(full_sim[:1400]), DataSourceType.SIMULATED)
    r1 = svc.replay_file(s1["path"], source_type=DataSourceType.SIMULATED)
    assert len(r1["alerts_raised"]) == 0
    assert r1["post_fall_status"]["alert_priority"] == "none"

    # 2. Fall + sustained resumed movement CSV
    s2 = svc.save_validated_upload("fall_walk.csv", _to_csv_bytes(full_sim), DataSourceType.SIMULATED)
    r2 = svc.replay_file(s2["path"], source_type=DataSourceType.SIMULATED)
    assert len(r2["alerts_raised"]) == 1
    assert r2["frames_total"] == 4500
    assert r2["truncated"] is False
    assert r2["post_fall_status"]["status"] == "movement_resumed_after_event"
    assert r2["post_fall_status"]["alert_priority"] == "standard"
    assert r2["post_fall_status"]["alert_preserved"] is True

    # 3. Fall + prolonged inactivity CSV (>= 10s demo threshold)
    base_fr = full_sim[2679]
    rng = np.random.default_rng(77)
    base_amps = np.array(base_fr.amplitudes, dtype=float)
    still_tail = [
        base_fr.model_copy(
            update={
                "timestamp_utc": base_fr.timestamp_utc + timedelta(milliseconds=10 * k),
                "seq_id": (base_fr.seq_id or 0) + k,
                "activity_label": "lying_down",
                "amplitudes": [float(x) for x in np.clip(base_amps + rng.normal(0.0, 0.22, size=base_amps.shape), 0.1, None)],
            }
        )
        for k in range(1, 1401)
    ]
    s3 = svc.save_validated_upload("fall_prolonged.csv", _to_csv_bytes(full_sim[:2680] + still_tail), DataSourceType.SIMULATED)
    r3 = svc.replay_file(s3["path"], source_type=DataSourceType.SIMULATED)
    assert len(r3["alerts_raised"]) == 1
    assert r3["post_fall_status"]["alert_priority"] == "high_priority"
    assert r3["post_fall_status"]["escalated_due_to_prolonged_inactivity"] is True
    assert r3["post_fall_status"]["alert_preserved"] is True

    # 4. Incomplete CSV (truncated right after fall spike)
    s4 = svc.save_validated_upload("incomplete.csv", _to_csv_bytes(full_sim[:2680]), DataSourceType.SIMULATED)
    r4 = svc.replay_file(s4["path"], source_type=DataSourceType.SIMULATED)
    assert len(r4["alerts_raised"]) == 0
    assert r4["post_fall_status"]["alert_priority"] == "uncertain"
    assert r4["post_fall_status"]["status"] == "insufficient_post_fall_data"

    # 5. Invalid CSV (subcarrier mismatch at frame 15)
    with pytest.raises(ValueError, match="Invalid CSV row 15"):
        svc.save_validated_upload("invalid.csv", _to_csv_bytes(full_sim[:30], bad_row=15), DataSourceType.SIMULATED)
