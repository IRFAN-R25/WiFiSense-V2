"""File and public-dataset playback adapter for Wi-FiSense."""

from __future__ import annotations

import csv
import io
import json
import math
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, TextIO

import numpy as np
import scipy.io

from backend.hardware.base import (
    AdapterConnectionError,
    AdapterDisconnectedError,
    CSISourceAdapter,
    MalformedFrameError,
)
from backend.hardware.esp32_serial import parse_esp_csi_line
from backend.hardware.models import CSIFrame, DataSourceType


def _parse_source_type(raw_value: Optional[str], fallback: Optional[DataSourceType]) -> DataSourceType:
    """Resolve and strictly enforce DataSourceType provenance."""
    if raw_value is not None and str(raw_value).strip():
        normalized = str(raw_value).strip().upper()
        for member in DataSourceType:
            if normalized == member.value:
                return member
        raise MalformedFrameError(f"Invalid source_type label: {raw_value!r}")
    if fallback is not None:
        return fallback
    raise MalformedFrameError(
        "Recording row is missing required source_type (REAL, PUBLIC DATASET, or SIMULATED)."
    )


def _parse_timestamp(
    raw_ts: Optional[str],
    fallback_idx: int,
    assumed_rate_hz: float,
    default_tz: timezone = timezone.utc,
) -> datetime:
    if raw_ts is not None and str(raw_ts).strip():
        text = str(raw_ts).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text.replace(" ", "T") if " " in text and "T" not in text else text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=default_tz)
        return dt.astimezone(timezone.utc)
    base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    return base + timedelta(seconds=fallback_idx / assumed_rate_hz)


class FilePlaybackAdapter(CSISourceAdapter):
    """Replays Wi-FiSense JSONL/CSV files, esp-csi logs, or public dataset CSVs."""

    def __init__(
        self,
        file_path: str | Path,
        source_type: Optional[DataSourceType] = None,
        source_name: Optional[str] = None,
        device_id: str = "playback_rx_01",
        assumed_rate_hz: float = 100.0,
        playback_speed: float = 0.0,
        strict: bool = True,
    ) -> None:
        super().__init__(device_id=device_id)
        self.file_path = Path(file_path)
        self._override_source_type = source_type
        self.source_type = source_type or DataSourceType.PUBLIC_DATASET
        self.source_name = source_name or self.file_path.stem
        self.assumed_rate_hz = assumed_rate_hz
        self.playback_speed = playback_speed
        self.strict = strict

        self._handle: Optional[TextIO] = None
        self._csv_reader: Optional[csv.DictReader[str]] = None
        self._zip_frames: list[CSIFrame] = []
        self._mode: str = "jsonl"
        self._row_index: int = 0
        self._prev_ts: Optional[datetime] = None

    def _load_zenodo_mat_zip(self) -> list[CSIFrame]:
        """Load 30-subchannel .mat archive (e.g. Zenodo 7791532) as PUBLIC DATASET frames."""
        subchannels: list[np.ndarray] = []
        with zipfile.ZipFile(self.file_path) as zf:
            mat_names = sorted(
                (n for n in zf.namelist() if n.endswith(".mat")),
                key=lambda n: int(Path(n).stem) if Path(n).stem.isdigit() else 0,
            )
            if not mat_names:
                raise AdapterConnectionError(
                    f"No .mat files found inside zip archive: {self.file_path}"
                )
            for name in mat_names:
                mat = scipy.io.loadmat(io.BytesIO(zf.read(name)))
                if "Q" not in mat:
                    raise AdapterConnectionError(
                        f"Expected 'Q' amplitude array in {name} inside {self.file_path}"
                    )
                q_arr = np.asarray(mat["Q"], dtype=float)
                # Use antenna stream 0 when multiple Rx columns exist.
                col = q_arr[:, 0] if q_arr.ndim == 2 else q_arr.ravel()
                subchannels.append(col)

        mat_2d = np.column_stack(subchannels)  # [T, n_subchannels]
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        activity = self.file_path.stem
        frames: list[CSIFrame] = []
        for idx in range(mat_2d.shape[0]):
            ts = base + timedelta(seconds=idx / self.assumed_rate_hz)
            frames.append(
                CSIFrame(
                    timestamp_utc=ts,
                    seq_id=idx,
                    device_id=self.device_id,
                    source_type=self._override_source_type or DataSourceType.PUBLIC_DATASET,
                    source_name=self.source_name,
                    amplitudes=[float(x) for x in mat_2d[idx]],
                    activity_label=activity,
                    quality_flags=["nominal_assumed_rate"],
                )
            )
        return frames

    def connect(self) -> None:
        if not self.file_path.exists():
            raise AdapterConnectionError(f"Playback file not found: {self.file_path}")

        suffix = self.file_path.suffix.lower()
        self._row_index = 0
        self._prev_ts = None
        self._zip_frames = []

        if suffix == ".zip":
            self._mode = "mat_zip"
            self._zip_frames = self._load_zenodo_mat_zip()
            self._connected = True
            return

        self._handle = self.file_path.open("r", encoding="utf-8", newline="")

        if suffix == ".jsonl":
            self._mode = "jsonl"
        elif suffix in {".csv", ".log", ".txt", ".data"}:
            first_line = self._handle.readline()
            second_line = self._handle.readline()
            self._handle.seek(0)
            has_csv_header = suffix == ".csv" and (
                "timestamp_utc" in first_line
                or ("timestamp" in first_line and "data" in first_line)
            )
            if not has_csv_header and ("CSI_DATA," in first_line or "CSI_DATA," in second_line):
                self._mode = "esp_csi_raw"
            elif suffix == ".csv":
                self._mode = "csv_dict"
                self._csv_reader = csv.DictReader(self._handle)
                if not self._csv_reader.fieldnames:
                    self.close()
                    raise AdapterConnectionError(
                        f"CSV playback file has no header row: {self.file_path}"
                    )
            else:
                self._mode = "esp_csi_raw"
        else:
            self.close()
            raise AdapterConnectionError(
                f"Unsupported playback file extension: {self.file_path.suffix}"
            )

        self._connected = True

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            finally:
                self._handle = None
        self._csv_reader = None
        self._connected = False

    def _pace_playback(self, current_ts: datetime) -> None:
        if self.playback_speed > 0.0 and self._prev_ts is not None:
            delta_s = (current_ts - self._prev_ts).total_seconds()
            if delta_s > 0:
                time.sleep(min(delta_s / self.playback_speed, 2.0))
        self._prev_ts = current_ts

    def _parse_csv_row(self, row: dict[str, Any], idx: int) -> CSIFrame:
        src_type = _parse_source_type(row.get("source_type"), self._override_source_type)
        src_name = (row.get("source_name") or self.source_name).strip()
        dev_id = (row.get("device_id") or self.device_id).strip()
        if row.get("timestamp_utc"):
            ts = _parse_timestamp(row.get("timestamp_utc"), idx, self.assumed_rate_hz)
        elif row.get("timestamp"):
            # WiFall ESP32 CSV files record timestamp in UTC+8 per dataset card.
            ts = _parse_timestamp(
                row.get("timestamp"),
                idx,
                self.assumed_rate_hz,
                default_tz=timezone(timedelta(hours=8)),
            )
        else:
            ts = _parse_timestamp(None, idx, self.assumed_rate_hz)

        if "amplitudes_json" in row and row["amplitudes_json"]:
            amps = [float(x) for x in json.loads(row["amplitudes_json"])]
        elif "csi_subcarriers" in row and row["csi_subcarriers"]:
            amps = [float(x) for x in json.loads(row["csi_subcarriers"])]
        elif row.get("data"):
            raw_iq = json.loads(row["data"])
            amps = [
                float(math.hypot(raw_iq[i], raw_iq[i + 1]))
                for i in range(0, len(raw_iq) - 1, 2)
            ]
        else:
            sub_cols = sorted(
                (
                    k
                    for k in row.keys()
                    if k
                    and (
                        k.startswith("subcarrier_")
                        or k.startswith("sc_")
                        or k.startswith("amp_")
                    )
                ),
                key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 0,
            )
            if not sub_cols:
                raise MalformedFrameError(
                    "CSV row lacks 'amplitudes_json', 'csi_subcarriers', and 'subcarrier_*'/'sc_*'/'amp_*' columns."
                )
            amps = [float(row[c]) if row[c] != "" else math.nan for c in sub_cols]

        phases: Optional[list[float]] = None
        if row.get("phases_json"):
            phases = [float(x) for x in json.loads(row["phases_json"])]

        qflags: list[str] = []
        if row.get("quality_flags"):
            raw_flags = row["quality_flags"]
            qflags = (
                json.loads(raw_flags)
                if raw_flags.strip().startswith("[")
                else [f.strip() for f in raw_flags.split(";") if f.strip()]
            )

        seq_raw = row.get("seq_id") if row.get("seq_id") not in (None, "") else row.get("seq")
        seq_id = int(seq_raw) if seq_raw not in (None, "") else idx

        chan_raw = (
            row.get("channel")
            if row.get("channel") not in (None, "")
            else row.get("channel_primary")
        )
        local_raw = (
            row.get("local_timestamp_us")
            if row.get("local_timestamp_us") not in (None, "")
            else row.get("local_timestamp")
        )

        return CSIFrame(
            timestamp_utc=ts,
            seq_id=seq_id,
            device_id=dev_id,
            tx_device_id=row.get("tx_device_id") or row.get("mac") or None,
            source_type=src_type,
            source_name=src_name,
            amplitudes=amps,
            phases=phases,
            rssi=int(row["rssi"]) if row.get("rssi") not in (None, "") else None,
            noise_floor=(
                int(row["noise_floor"])
                if row.get("noise_floor") not in (None, "")
                else None
            ),
            channel=int(chan_raw) if chan_raw not in (None, "") else None,
            bandwidth_mhz=(
                int(row["bandwidth_mhz"])
                if row.get("bandwidth_mhz") not in (None, "")
                else None
            ),
            first_word_invalid=str(row.get("first_word_invalid", "")).strip().lower()
            in {"true", "1"},
            local_timestamp_us=(
                int(local_raw) if local_raw not in (None, "") else None
            ),
            activity_label=row.get("activity_label")
            or row.get("label")
            or row.get("taget")
            or None,
            quality_flags=qflags,
        )

    def read_frame(self) -> Optional[CSIFrame]:
        if not self._connected:
            raise AdapterDisconnectedError("Playback adapter is not connected.")

        if self._mode == "mat_zip":
            if self._row_index >= len(self._zip_frames):
                return None
            frame = self._zip_frames[self._row_index]
            self._row_index += 1
            self._pace_playback(frame.timestamp_utc)
            return frame

        if self._handle is None:
            raise AdapterDisconnectedError("Playback adapter is not connected.")

        if self._mode == "jsonl":
            for raw_line in self._handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    if self._override_source_type is not None and not payload.get("source_type"):
                        payload["source_type"] = self._override_source_type.value
                    frame = CSIFrame.model_validate(payload)
                except Exception as exc:  # noqa: BLE001
                    if self.strict:
                        raise MalformedFrameError(
                            f"Invalid JSONL frame at row {self._row_index}: {exc}"
                        ) from exc
                    self._row_index += 1
                    continue
                self._row_index += 1
                self._pace_playback(frame.timestamp_utc)
                return frame
            return None

        if self._mode == "esp_csi_raw":
            for raw_line in self._handle:
                try:
                    frame = parse_esp_csi_line(
                        line=raw_line,
                        device_id=self.device_id,
                        received_at=_parse_timestamp(
                            None, self._row_index, self.assumed_rate_hz
                        ),
                    )
                except MalformedFrameError:
                    if self.strict:
                        raise
                    self._row_index += 1
                    continue
                if frame is None:
                    continue
                frame.source_type = self._override_source_type or self.source_type
                frame.source_name = self.source_name
                self._row_index += 1
                self._pace_playback(frame.timestamp_utc)
                return frame
            return None

        if self._mode == "csv_dict" and self._csv_reader is not None:
            for row in self._csv_reader:
                try:
                    frame = self._parse_csv_row(row, self._row_index)
                except Exception as exc:  # noqa: BLE001
                    if self.strict:
                        raise MalformedFrameError(
                            f"Invalid CSV row {self._row_index}: {exc}"
                        ) from exc
                    self._row_index += 1
                    continue
                self._row_index += 1
                self._pace_playback(frame.timestamp_utc)
                return frame
            return None

        return None
