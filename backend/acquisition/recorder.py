"""CSI acquisition runner, structured storage writer, and replay loader."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from backend.acquisition.validator import CSIStreamValidator, ValidationReport
from backend.hardware.base import (
    AdapterDisconnectedError,
    AdapterTimeoutError,
    CSISourceAdapter,
)
from backend.hardware.file_playback import FilePlaybackAdapter
from backend.hardware.models import CSIFrame, DataSourceType, SessionMetadata


@dataclass
class RecordingResult:
    """Result of an acquisition or replay run."""

    metadata: SessionMetadata
    report: ValidationReport
    data_path: Path
    meta_path: Path
    frames: list[CSIFrame]


def _write_jsonl(frames: list[CSIFrame], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for frame in frames:
            fh.write(frame.model_dump_json() + "\n")


def _write_csv(frames: list[CSIFrame], path: Path) -> None:
    fieldnames = [
        "timestamp_utc",
        "seq_id",
        "device_id",
        "tx_device_id",
        "source_type",
        "source_name",
        "rssi",
        "noise_floor",
        "channel",
        "bandwidth_mhz",
        "first_word_invalid",
        "local_timestamp_us",
        "activity_label",
        "quality_flags",
        "amplitudes_json",
        "phases_json",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for frame in frames:
            writer.writerow(
                {
                    "timestamp_utc": frame.timestamp_utc.isoformat(),
                    "seq_id": frame.seq_id if frame.seq_id is not None else "",
                    "device_id": frame.device_id,
                    "tx_device_id": frame.tx_device_id or "",
                    "source_type": frame.source_type.value,
                    "source_name": frame.source_name,
                    "rssi": frame.rssi if frame.rssi is not None else "",
                    "noise_floor": frame.noise_floor if frame.noise_floor is not None else "",
                    "channel": frame.channel if frame.channel is not None else "",
                    "bandwidth_mhz": frame.bandwidth_mhz if frame.bandwidth_mhz is not None else "",
                    "first_word_invalid": str(frame.first_word_invalid),
                    "local_timestamp_us": (
                        frame.local_timestamp_us if frame.local_timestamp_us is not None else ""
                    ),
                    "activity_label": frame.activity_label or "",
                    "quality_flags": ";".join(frame.quality_flags),
                    "amplitudes_json": json.dumps(frame.amplitudes),
                    "phases_json": json.dumps(frame.phases) if frame.phases is not None else "",
                }
            )


class AcquisitionSessionRunner:
    """Captures frames from a CSISourceAdapter, validates them, and stores artifacts."""

    def __init__(
        self,
        storage_dir: str | Path = "datasets/recordings",
        validator: Optional[CSIStreamValidator] = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.validator = validator or CSIStreamValidator()

    def record(
        self,
        adapter: CSISourceAdapter,
        session_id: str,
        participant_id: Optional[str] = None,
        environment_id: Optional[str] = None,
        receiver_placement: Optional[str] = None,
        activity_label: Optional[str] = None,
        max_frames: Optional[int] = None,
        export_format: str = "jsonl",
        drop_invalid: bool = False,
        notes: Optional[str] = None,
    ) -> RecordingResult:
        """Acquire frames from adapter, handle disconnections, validate, and save."""
        if export_format not in {"jsonl", "csv"}:
            raise ValueError(f"Unsupported export_format: {export_format!r}")

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now(timezone.utc)
        collected: list[CSIFrame] = []
        disconnected = False
        disconnect_reason: Optional[str] = None

        try:
            with adapter:
                for frame in adapter.iter_frames(max_frames=max_frames):
                    if activity_label and not frame.activity_label:
                        frame.activity_label = activity_label
                    collected.append(frame)
        except (AdapterDisconnectedError, AdapterTimeoutError) as exc:
            disconnected = True
            disconnect_reason = str(exc)

        ended_at = datetime.now(timezone.utc)
        report = self.validator.validate_recording(collected, disconnected=disconnected)

        frames_to_store = collected
        if drop_invalid and collected:
            expected_len = report.subcarrier_count
            frames_to_store = [
                f
                for idx, f in enumerate(collected)
                if not any(
                    i.severity == "error"
                    for i in self.validator.validate_frame(f, idx, expected_len)
                )
            ]

        first_frame = collected[0] if collected else None
        metadata = SessionMetadata(
            session_id=session_id,
            source_type=adapter.source_type,
            source_name=adapter.source_name,
            device_id=adapter.device_id,
            tx_device_id=first_frame.tx_device_id if first_frame else None,
            participant_id=participant_id,
            environment_id=environment_id,
            receiver_placement=receiver_placement,
            activity_label=activity_label,
            channel=first_frame.channel if first_frame else None,
            expected_rate_hz=report.observed_rate_hz,
            started_at_utc=started_at,
            ended_at_utc=ended_at,
            disconnected=disconnected,
            disconnect_reason=disconnect_reason,
            hardware_verified=(adapter.source_type == DataSourceType.REAL and not disconnected),
            notes=notes,
        )

        data_path = self.storage_dir / f"{session_id}.{export_format}"
        meta_path = self.storage_dir / f"{session_id}.meta.json"

        if export_format == "jsonl":
            _write_jsonl(frames_to_store, data_path)
        else:
            _write_csv(frames_to_store, data_path)

        meta_payload = {
            "metadata": metadata.model_dump(mode="json"),
            "validation": report.model_dump(mode="json"),
            "stored_frame_count": len(frames_to_store),
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        return RecordingResult(
            metadata=metadata,
            report=report,
            data_path=data_path,
            meta_path=meta_path,
            frames=frames_to_store,
        )

    def replay(
        self,
        data_path: str | Path,
        source_type: Optional[DataSourceType] = None,
        playback_speed: float = 0.0,
    ) -> tuple[list[CSIFrame], ValidationReport]:
        """Load and validate an existing recording via FilePlaybackAdapter."""
        adapter = FilePlaybackAdapter(
            file_path=data_path,
            source_type=source_type,
            playback_speed=playback_speed,
        )
        with adapter:
            frames = list(adapter.iter_frames())
        report = self.validator.validate_recording(frames)
        return frames, report
