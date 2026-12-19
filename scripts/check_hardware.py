"""Hardware capability check script for Wi-FiSense (ESP32-S3 + esp-csi).

Reports active COM ports and measures packet rate, subcarrier count, and raw
phase availability when a board is present. Reports PENDING whenever no board
is connected or measurements cannot be obtained.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

# Ensure repo root is importable when invoked as `python scripts/check_hardware.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.hardware.base import AdapterConnectionError, AdapterDisconnectedError, AdapterTimeoutError
from backend.hardware.esp32_serial import ESP32SerialAdapter
from backend.hardware.models import HardwareCapabilities

try:
    from serial.tools import list_ports
except ImportError:  # pragma: no cover
    list_ports = None  # type: ignore[assignment]


def list_serial_ports() -> list[dict[str, str]]:
    """Return available serial ports with descriptions."""
    if list_ports is None:
        return []
    return [
        {
            "device": port.device,
            "description": port.description or "",
            "hwid": port.hwid or "",
        }
        for port in list_ports.comports()
    ]


def check_hardware_capabilities(
    port: Optional[str] = None,
    baud_rate: int = 921600,
    duration_seconds: float = 5.0,
    port_lister: Optional[Callable[[], list[dict[str, str]]]] = None,
    serial_factory: Optional[Callable[..., Any]] = None,
) -> HardwareCapabilities:
    """Inspect COM ports and optionally sample live CSI from an ESP32-S3 board."""
    lister = port_lister or list_serial_ports
    ports = lister()
    port_names = [p["device"] for p in ports]

    if not port_names and port is None:
        return HardwareCapabilities(
            available_ports=[],
            port=None,
            connected=False,
            csi_available="PENDING",
            packet_rate_hz=None,
            packet_rate_status="PENDING",
            subcarrier_count=None,
            subcarrier_status="PENDING",
            phase_available="PENDING",
            aoa_supported=False,
            baud_rate=baud_rate,
            sample_count=0,
            notes=[
                "No serial COM ports detected. Connect ESP32-S3-DevKitC-1 UART port and re-run.",
                "Packet rate, subcarrier count, and phase stability remain PENDING until measured.",
            ],
        )

    target_port = port or port_names[0]
    if port is not None and port_names and port not in port_names:
        return HardwareCapabilities(
            available_ports=port_names,
            port=port,
            connected=False,
            csi_available="PENDING",
            packet_rate_hz=None,
            packet_rate_status="PENDING",
            subcarrier_count=None,
            subcarrier_status="PENDING",
            phase_available="PENDING",
            aoa_supported=False,
            baud_rate=baud_rate,
            sample_count=0,
            notes=[
                f"Requested port {port} is not in detected COM ports: {port_names}.",
                "Hardware measurements remain PENDING.",
            ],
        )

    adapter = ESP32SerialAdapter(
        port=target_port,
        baud_rate=baud_rate,
        read_timeout_seconds=0.5,
        disconnect_timeout_seconds=min(duration_seconds, 3.0),
        serial_factory=serial_factory,
    )

    frames = []
    notes: list[str] = []
    try:
        adapter.connect()
    except AdapterConnectionError as exc:
        return HardwareCapabilities(
            available_ports=port_names,
            port=target_port,
            connected=False,
            csi_available="PENDING",
            packet_rate_hz=None,
            packet_rate_status="PENDING",
            subcarrier_count=None,
            subcarrier_status="PENDING",
            phase_available="PENDING",
            aoa_supported=False,
            baud_rate=baud_rate,
            sample_count=0,
            notes=[f"Could not open {target_port}: {exc}"],
        )

    start_mono = time.monotonic()
    try:
        while (time.monotonic() - start_mono) < duration_seconds:
            try:
                frame = adapter.read_frame()
            except AdapterTimeoutError:
                notes.append("Timed out waiting for CSI_DATA frames on serial port.")
                break
            except AdapterDisconnectedError as exc:
                notes.append(f"Serial disconnected during check: {exc}")
                break
            if frame is None:
                break
            frames.append(frame)
    finally:
        adapter.close()

    if not frames:
        return HardwareCapabilities(
            available_ports=port_names,
            port=target_port,
            connected=True,
            csi_available="PENDING",
            packet_rate_hz=None,
            packet_rate_status="PENDING",
            subcarrier_count=None,
            subcarrier_status="PENDING",
            phase_available="PENDING",
            aoa_supported=False,
            baud_rate=baud_rate,
            sample_count=0,
            notes=notes
            + [
                "Opened serial port, but no valid CSI_DATA lines were received.",
                "Ensure esp-csi csi_recv is flashed and csi_send is transmitting on the same 2.4 GHz channel.",
            ],
        )

    elapsed = max(
        (frames[-1].timestamp_utc - frames[0].timestamp_utc).total_seconds(),
        1e-6,
    )
    measured_rate = round((len(frames) - 1) / elapsed, 2) if len(frames) > 1 else None
    subcarrier_counts = {len(f.amplitudes) for f in frames if f.amplitudes}
    subcarrier_count = next(iter(subcarrier_counts)) if len(subcarrier_counts) == 1 else None
    has_phases = any(f.phases is not None and len(f.phases) > 0 for f in frames)
    invalid_first_words = sum(1 for f in frames if f.first_word_invalid)

    if len(subcarrier_counts) > 1:
        notes.append(f"Inconsistent subcarrier counts observed: {sorted(subcarrier_counts)}")
    if has_phases:
        notes.append(
            "Raw phase bytes are present, but phase stability is UNVERIFIED on ESP32-S3 (CFO/SFO present)."
        )

    return HardwareCapabilities(
        available_ports=port_names,
        port=target_port,
        connected=True,
        csi_available="YES",
        packet_rate_hz=measured_rate,
        packet_rate_status="MEASURED" if measured_rate is not None else "PENDING",
        subcarrier_count=subcarrier_count,
        subcarrier_status="MEASURED" if subcarrier_count is not None else "PENDING",
        phase_available="UNVERIFIED" if has_phases else "NO",
        aoa_supported=False,
        baud_rate=baud_rate,
        sample_count=len(frames),
        first_word_invalid_count=invalid_first_words,
        notes=notes,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect COM ports and verify ESP32-S3 esp-csi hardware capabilities."
    )
    parser.add_argument("--port", default=None, help="Serial COM port (e.g. COM5).")
    parser.add_argument("--baud", type=int, default=921600, help="UART baud rate.")
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Seconds to sample live CSI frames when a port is present.",
    )
    parser.add_argument(
        "--require-hardware",
        action="store_true",
        help="Exit non-zero if no CSI hardware is detected.",
    )
    args = parser.parse_args()

    report = check_hardware_capabilities(
        port=args.port,
        baud_rate=args.baud,
        duration_seconds=args.duration,
    )
    print(report.model_dump_json(indent=2))

    if args.require_hardware and report.csi_available != "YES":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
