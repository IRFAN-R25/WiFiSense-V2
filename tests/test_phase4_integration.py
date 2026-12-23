"""Phase 4 integration & compatibility regression tests."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.api.service import PipelineService
from backend.hardware.models import CSIFrame, DataSourceType
from backend.verification.ablation import generate_continuous_stream


def _make_subcarrier_frames(n_sub: int, count: int = 350) -> list[CSIFrame]:
    t0 = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
    return [
        CSIFrame(
            timestamp_utc=t0 + timedelta(milliseconds=10 * i),
            seq_id=i,
            device_id="sim_rx_01",
            source_type=DataSourceType.SIMULATED,
            source_name="compat_test",
            amplitudes=[10.0 + (i % 7) * 0.3] * n_sub,
        )
        for i in range(count)
    ]


def test_model_compatibility_guard_falls_back_to_signal_only_on_subcarrier_mismatch(tmp_path: Path) -> None:
    models_root = Path("trained_models")
    if not (models_root / "v0.1.0-zenodo7791532-baseline" / "model.joblib").exists():
        return
    if not (models_root / "v0.2.0-wifall-public-lopo" / "model.joblib").exists():
        return

    svc = PipelineService(
        db_path=tmp_path / "compat.db",
        models_dir=models_root,
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    assert svc.active_model_version == "v0.1.0-zenodo7791532-baseline"

    # 52-subcarrier WiFall-shaped input into 30-subchannel Zenodo model -> signal_only fallback
    snap_zen = svc.run_replay_pipeline(
        frames=_make_subcarrier_frames(n_sub=52),
        session_id="compat_zen_mismatch",
        source_type=DataSourceType.SIMULATED,
        source_name="compat_test",
        device_id="sim_rx_01",
        is_replay=True,
        validation_passed=True,
    )
    assert snap_zen["active_stage1_rule"] == "signal_only"
    assert "Incompatible subcarrier count" in snap_zen["classifier_note"]

    # Switch to WiFall 52-subcarrier model; feed 30-subchannel input -> signal_only fallback
    svc.switch_model("v0.2.0-wifall-public-lopo", actor="admin")
    snap_wf = svc.run_replay_pipeline(
        frames=_make_subcarrier_frames(n_sub=30),
        session_id="compat_wf_mismatch",
        source_type=DataSourceType.SIMULATED,
        source_name="compat_test",
        device_id="sim_rx_01",
        is_replay=True,
        validation_passed=True,
    )
    assert snap_wf["active_stage1_rule"] == "signal_only"
    assert "Incompatible subcarrier count" in snap_wf["classifier_note"]


def test_model_switch_and_rollback_persist_across_restart(tmp_path: Path) -> None:
    models_root = Path("trained_models")
    if not (models_root / "v0.1.0-zenodo7791532-baseline" / "model.joblib").exists():
        return
    if not (models_root / "v0.2.0-wifall-public-lopo" / "model.joblib").exists():
        return

    db = tmp_path / "restart.db"
    svc1 = PipelineService(
        db_path=db,
        models_dir=models_root,
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    assert svc1.active_model_version == "v0.1.0-zenodo7791532-baseline"
    svc1.switch_model("v0.2.0-wifall-public-lopo", actor="admin")

    # Simulate server restart by instantiating a new PipelineService against the same SQLite DB
    svc2 = PipelineService(
        db_path=db,
        models_dir=models_root,
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    assert svc2.active_model_version == "v0.2.0-wifall-public-lopo"
    assert svc2._resolve_stage1_rule()[0] == "classifier_assisted"  # noqa: SLF001

    rb = svc2.rollback_model(actor="admin")
    assert rb["active_version"] == "v0.1.0-zenodo7791532-baseline"
    assert svc2._resolve_stage1_rule()[0] == "signal_only"  # noqa: SLF001


def test_concurrent_replay_and_model_switch_are_thread_safe(tmp_path: Path) -> None:
    models_root = Path("trained_models")
    if not (models_root / "v0.1.0-zenodo7791532-baseline" / "model.joblib").exists():
        return
    if not (models_root / "v0.2.0-wifall-public-lopo" / "model.joblib").exists():
        return

    svc = PipelineService(
        db_path=tmp_path / "concurrent.db",
        models_dir=models_root,
        datasets_dir=tmp_path / "datasets",
        evaluation_dir=tmp_path / "eval",
    )
    frames, _ = generate_continuous_stream(seed=101, duration_seconds=12.0, sample_rate_hz=100.0)
    errors: list[Exception] = []

    def _replay_worker(idx: int) -> None:
        try:
            svc.run_replay_pipeline(
                frames=frames,
                session_id=f"conc_sim_{idx}",
                source_type=DataSourceType.SIMULATED,
                source_name="concurrent_test",
                device_id="sim_rx_01",
                is_replay=True,
                validation_passed=True,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def _switch_worker() -> None:
        try:
            svc.switch_model("v0.2.0-wifall-public-lopo", actor="admin")
            svc.rollback_model(actor="admin")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_replay_worker, args=(1,))
    t2 = threading.Thread(target=_replay_worker, args=(2,))
    t3 = threading.Thread(target=_switch_worker)
    for t in (t1, t2, t3):
        t.start()
    for t in (t1, t2, t3):
        t.join(timeout=30.0)

    assert not errors, f"Concurrent errors: {errors}"
