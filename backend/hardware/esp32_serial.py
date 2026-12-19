"""ESP32-S3 USB serial adapter for Espressif esp-csi streams.

Note: Untested against physical ESP32-S3-DevKitC-1 hardware until boards are
connected and flashed. Packet rate, subcarrier length, and phase stability are
marked PENDING until measured on real captures.
"""

from __future__ import annotations

import csv
import io
import json
import math
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from backend.hardware.base import (
    AdapterConnectionError,
    AdapterDisconnectedError,
    AdapterTimeoutError,
    CSISourceAdapter,
    MalformedFrameError,
)
from backend.hardware.models import CSIFrame, DataSourceType

try:
    import serial
    from serial import SerialException
except ImportError:  # pragma: no cover - covered via mocked factory when pyserial absent
    serial = None  # type: ignore[assignment]
    SerialException = OSError  # type: ignore[misc, assignment]


# Standard 25-column layout emitted by espressif/esp-csi csi_recv / csi_recv_router.
ESP_CSI_MIN_COLUMNS = 25


def _parse_int_array(raw_field: str) -> list[int]:
    """Parse the trailing '[v0,v1,...]' integer array safely without eval."""
    cleaned = raw_field.strip()
    if cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1].strip()
    if not (cleaned.startswith("[") and cleaned.endswith("]")):
        raise MalformedFrameError(f"Expected bracketed CSI byte array, got: {raw_field[:40]!r}")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise MalformedFrameError(f"Invalid JSON integer array in CSI data: {exc}") from exc
    if not isinstance(parsed, list) or not all(isinstance(v, int) for v in parsed):
        raise MalformedFrameError("CSI data array must contain integers only.")
    return parsed


def _split_esp_csi_row(line: str) -> list[str]:
    """Split a single CSI_DATA CSV line while preserving the bracketed data array."""
    stripped = line.strip()
    # Fast-path unquoted trailing '[...]' array so standard csv.reader does not split inside brackets.
    bracket_idx = stripped.find("[")
    if bracket_idx > 0 and stripped[bracket_idx - 1] == ",":
        head = stripped[: bracket_idx - 1]
        tail = stripped[bracket_idx:]
        parts = next(csv.reader(io.StringIO(head)))
        parts.append(tail)
        return parts
    return next(csv.reader(io.StringIO(stripped)))


def _extract_prefix_timestamp(line: str) -> tuple[Optional[datetime], str]:
    """Handle optional leading timestamp before 'CSI_DATA,' (e.g., logged ESP32 captures)."""
    stripped = line.strip()
    if stripped.startswith("CSI_DATA,"):
        return None, stripped
    marker = " CSI_DATA,"
    if marker not in stripped:
        return None, stripped
    ts_part, rest = stripped.split(marker, 1)
    csi_part = "CSI_DATA," + rest
    for fmt in ("%d.%m.%Y %H:%M:%S.%f %z", "%d.%m.%Y %H:%M:%S %z"):
        try:
            dt = datetime.strptime(ts_part.strip(), fmt).astimezone(timezone.utc)
            return dt, csi_part
        except ValueError:
            continue
    try:
        iso = ts_part.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc), csi_part
    except ValueError:
        return None, csi_part


def parse_esp_csi_line(
    line: str,
    device_id: str,
    tx_device_id: Optional[str] = None,
    received_at: Optional[datetime] = None,
) -> Optional[CSIFrame]:
    """Parse one line from ESP-CSI serial output (with or without timestamp prefix).

    Returns None for non-CSI boot/diagnostic log lines so callers can skip logs.
    Raises MalformedFrameError for corrupt CSI_DATA lines.
    """
    parsed_ts, stripped = _extract_prefix_timestamp(line)
    if not stripped or not stripped.startswith("CSI_DATA,"):
        return None

    fields = _split_esp_csi_row(stripped)
    if len(fields) < ESP_CSI_MIN_COLUMNS:
        raise MalformedFrameError(
            f"Expected at least {ESP_CSI_MIN_COLUMNS} CSI_DATA columns, got {len(fields)}."
        )

    try:
        seq_id = int(fields[1])
        mac = fields[2].strip()
        rssi = int(fields[3])
        bw_code = int(fields[7])
        noise_floor = int(fields[14])
        channel = int(fields[16])
        local_ts_us = int(fields[18])
        declared_len = int(fields[22])
        first_word_flag = int(fields[23]) != 0
    except ValueError as exc:
        raise MalformedFrameError(f"Non-numeric header field in CSI_DATA: {exc}") from exc

    raw_iq = _parse_int_array(fields[24])
    quality_flags: list[str] = ["phase_unverified"]
    if first_word_flag:
        quality_flags.append("first_word_invalid")
    if declared_len != len(raw_iq):
        quality_flags.append("length_mismatch")
    if len(raw_iq) == 0 or len(raw_iq) % 2 != 0:
        quality_flags.append("odd_or_empty_iq_buffer")

    # Espressif esp-csi stores interleaved [Imag, Real] byte pairs per subcarrier.
    pair_count = len(raw_iq) // 2
    amplitudes: list[float] = []
    phases: list[float] = []
    for idx in range(0, pair_count * 2, 2):
        im = float(raw_iq[idx])
        re = float(raw_iq[idx + 1])
        amplitudes.append(math.hypot(re, im))
        phases.append(math.atan2(im, re))

    bandwidth_mhz = 40 if bw_code == 1 else 20

    return CSIFrame(
        timestamp_utc=parsed_ts or received_at or datetime.now(timezone.utc),
        seq_id=seq_id,
        device_id=device_id,
        tx_device_id=tx_device_id or mac or None,
        source_type=DataSourceType.REAL,
        source_name="esp32_s3_esp_csi",
        amplitudes=amplitudes,
        phases=phases,
        raw_iq=raw_iq,
        rssi=rssi,
        noise_floor=noise_floor,
        channel=channel,
        bandwidth_mhz=bandwidth_mhz,
        first_word_invalid=first_word_flag,
        local_timestamp_us=local_ts_us,
        quality_flags=quality_flags,
        metadata={"source_mac": mac, "declared_len": declared_len},
    )


class ESP32SerialAdapter(CSISourceAdapter):
    """Live USB-serial adapter for ESP32-S3-DevKitC-1 running esp-csi."""

    source_type = DataSourceType.REAL
    source_name = "esp32_s3_esp_csi"

    def __init__(
        self,
        port: str,
        baud_rate: int = 921600,
        device_id: str = "esp32s3_rx_01",
        tx_device_id: Optional[str] = None,
        read_timeout_seconds: float = 1.0,
        disconnect_timeout_seconds: float = 5.0,
        serial_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        super().__init__(device_id=device_id)
        self.port = port
        self.baud_rate = baud_rate
        self.tx_device_id = tx_device_id
        self.read_timeout_seconds = read_timeout_seconds
        self.disconnect_timeout_seconds = disconnect_timeout_seconds
        self._serial_factory = serial_factory
        self._conn: Any = None
        self._last_valid_read_monotonic: Optional[float] = None

    def connect(self) -> None:
        if self._connected:
            return
        factory = self._serial_factory
        if factory is None:
            if serial is None:
                raise AdapterConnectionError(
                    "pyserial is not installed; cannot open serial port."
                )
            factory = serial.Serial
        try:
            self._conn = factory(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=self.read_timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - wrap pyserial/OS errors uniformly
            raise AdapterConnectionError(
                f"Failed to open ESP32-S3 serial port {self.port} @ {self.baud_rate}: {exc}"
            ) from exc
        self._connected = True
        self._last_valid_read_monotonic = time.monotonic()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
        self._connected = False

    def read_frame(self) -> Optional[CSIFrame]:
        if not self._connected or self._conn is None:
            raise AdapterDisconnectedError("Serial adapter is not connected.")

        while True:
            try:
                raw_bytes = self._conn.readline()
            except (SerialException, OSError) as exc:
                self.close()
                raise AdapterDisconnectedError(
                    f"Serial connection lost on {self.port}: {exc}"
                ) from exc

            if not raw_bytes:
                elapsed = time.monotonic() - (
                    self._last_valid_read_monotonic or time.monotonic()
                )
                if elapsed >= self.disconnect_timeout_seconds:
                    raise AdapterTimeoutError(
                        f"No serial data received on {self.port} for {elapsed:.2f}s."
                    )
                continue

            if isinstance(raw_bytes, bytes):
                line = raw_bytes.decode("utf-8", errors="replace")
            else:
                line = str(raw_bytes)

            frame = parse_esp_csi_line(
                line=line,
                device_id=self.device_id,
                tx_device_id=self.tx_device_id,
            )
            if frame is None:
                # Boot log or info line; keep reading within timeout window.
                continue

            self._last_valid_read_monotonic = time.monotonic()
            return frame
