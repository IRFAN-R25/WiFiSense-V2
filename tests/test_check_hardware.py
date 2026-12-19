"""Unit tests for hardware capability check script."""

from __future__ import annotations

import json

from scripts.check_hardware import check_hardware_capabilities


def test_check_hardware_reports_pending_when_no_ports_found() -> None:
    caps = check_hardware_capabilities(port_lister=lambda: [])
    assert caps.connected is False
    assert caps.available_ports == []
    assert caps.csi_available == "PENDING"
    assert caps.packet_rate_status == "PENDING"
    assert caps.packet_rate_hz is None
    assert caps.subcarrier_status == "PENDING"
    assert caps.subcarrier_count is None
    assert caps.phase_available == "PENDING"
    assert caps.aoa_supported is False


def test_check_hardware_measures_when_mock_esp32_present() -> None:
    iq = [3, 4] * 52
    sample_lines = [
        (
            f"CSI_DATA,{seq},aa:bb:cc:dd:ee:ff,-42,11,1,0,0,0,1,0,0,0,0,-94,0,6,0,"
            f"{seq * 10000},0,0,0,{len(iq)},0,{json.dumps(iq)}\n"
        ).encode("utf-8")
        for seq in range(1, 6)
    ]

    class FakeSerial:
        def __init__(self, **kwargs):
            self._idx = 0

        def readline(self) -> bytes:
            if self._idx < len(sample_lines):
                out = sample_lines[self._idx]
                self._idx += 1
                return out
            return b""

        def close(self) -> None:
            pass

    caps = check_hardware_capabilities(
        port="COM5",
        duration_seconds=0.5,
        port_lister=lambda: [{"device": "COM5", "description": "CP2102", "hwid": "USB"}],
        serial_factory=FakeSerial,
    )
    assert caps.connected is True
    assert caps.csi_available == "YES"
    assert caps.subcarrier_status == "MEASURED"
    assert caps.subcarrier_count == 52
    assert caps.packet_rate_status == "MEASURED"
    assert caps.packet_rate_hz is not None
    assert caps.phase_available == "UNVERIFIED"
    assert caps.aoa_supported is False
