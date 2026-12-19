"""Unit tests for ESP32 serial, file/public-dataset playback, and simulator adapters."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from backend.hardware.base import (
    AdapterConnectionError,
    AdapterDisconnectedError,
    AdapterTimeoutError,
    MalformedFrameError,
)
from backend.hardware.esp32_serial import ESP32SerialAdapter, parse_esp_csi_line
from backend.hardware.file_playback import FilePlaybackAdapter
from backend.hardware.models import DataSourceType
from backend.hardware.simulator import SimulatedCSIAdapter


def _make_esp_csi_line(
    seq: int = 1,
    iq: list[int] | None = None,
    declared_len: int | None = None,
    first_word: int = 0,
    channel: int = 6,
    bw: int = 0,
) -> str:
    payload = iq if iq is not None else [3, 4, 0, 5, -6, 8, 1, 0]
    length = declared_len if declared_len is not None else len(payload)
    cols = [
        "CSI_DATA",
        str(seq),
        "aa:bb:cc:dd:ee:ff",
        "-45",
        "11",
        "1",
        "0",
        str(bw),
        "0",
        "1",
        "0",
        "0",
        "0",
        "0",
        "-95",
        "0",
        str(channel),
        "0",
        str(10000 + seq * 10000),
        "0",
        "0",
        "0",
        str(length),
        str(first_word),
        json.dumps(payload),
    ]
    return ",".join(cols) + "\n"


def test_parse_esp_csi_line_extracts_amplitudes_and_flags() -> None:
    line = _make_esp_csi_line(seq=7, iq=[3, 4, 0, 5], channel=6)
    frame = parse_esp_csi_line(line, device_id="esp32s3_rx_01")
    assert frame is not None
    assert frame.source_type == DataSourceType.REAL
    assert frame.seq_id == 7
    assert frame.channel == 6
    assert frame.bandwidth_mhz == 20
    assert len(frame.amplitudes) == 2
    assert math.isclose(frame.amplitudes[0], 5.0, rel_tol=1e-6)
    assert math.isclose(frame.amplitudes[1], 5.0, rel_tol=1e-6)
    assert frame.phases is not None and len(frame.phases) == 2
    assert "phase_unverified" in frame.quality_flags
    assert frame.first_word_invalid is False


def test_parse_esp_csi_line_ignores_boot_logs_and_flags_errors() -> None:
    assert parse_esp_csi_line("I (123) wifi: station connected", device_id="rx") is None

    bad_len_line = _make_esp_csi_line(seq=2, iq=[3, 4], declared_len=10, first_word=1)
    frame = parse_esp_csi_line(bad_len_line, device_id="rx")
    assert frame is not None
    assert frame.first_word_invalid is True
    assert "first_word_invalid" in frame.quality_flags
    assert "length_mismatch" in frame.quality_flags

    with pytest.raises(MalformedFrameError):
        parse_esp_csi_line("CSI_DATA,1,2,3", device_id="rx")


def test_esp32_serial_adapter_reads_skips_logs_and_handles_disconnect() -> None:
    lines = [
        b"I (10) boot: starting\n",
        _make_esp_csi_line(seq=1).encode("utf-8"),
        _make_esp_csi_line(seq=2).encode("utf-8"),
    ]

    class FakeSerial:
        def __init__(self, **kwargs):
            self.closed = False
            self._idx = 0

        def readline(self) -> bytes:
            if self._idx < len(lines):
                out = lines[self._idx]
                self._idx += 1
                return out
            raise OSError("USB device unplugged")

        def close(self) -> None:
            self.closed = True

    adapter = ESP32SerialAdapter(port="COM5", serial_factory=FakeSerial)
    adapter.connect()
    f1 = adapter.read_frame()
    f2 = adapter.read_frame()
    assert f1 is not None and f1.seq_id == 1
    assert f2 is not None and f2.seq_id == 2
    with pytest.raises(AdapterDisconnectedError):
        adapter.read_frame()
    assert adapter.is_connected is False


def test_esp32_serial_adapter_timeout_and_connection_failure() -> None:
    class SilentSerial:
        def __init__(self, **kwargs):
            pass

        def readline(self) -> bytes:
            return b""

        def close(self) -> None:
            pass

    adapter = ESP32SerialAdapter(
        port="COM9",
        disconnect_timeout_seconds=0.0,
        serial_factory=SilentSerial,
    )
    adapter.connect()
    with pytest.raises(AdapterTimeoutError):
        adapter.read_frame()
    adapter.close()

    def failing_factory(**kwargs):
        raise OSError("Port busy")

    bad_adapter = ESP32SerialAdapter(port="COM9", serial_factory=failing_factory)
    with pytest.raises(AdapterConnectionError):
        bad_adapter.connect()


def test_simulator_adapter_provenance_and_fault_injection() -> None:
    sim = SimulatedCSIAdapter(
        num_frames=10,
        num_subcarriers=16,
        drop_seq_indices={3},
        nan_indices={5},
    )
    with sim:
        frames = list(sim.iter_frames())
    assert len(frames) == 9
    assert all(f.source_type == DataSourceType.SIMULATED for f in frames)
    assert all(len(f.amplitudes) == 16 for f in frames)
    assert math.isnan(frames[4].amplitudes[0])  # original seq 5 shifted after drop of seq 3


def test_file_playback_public_csv_and_esp_log(tmp_path: Path) -> None:
    public_csv = tmp_path / "public_sample.csv"
    public_csv.write_text(
        "timestamp_utc,activity_label,subcarrier_0,subcarrier_1,subcarrier_2\n"
        "2026-01-01T00:00:00Z,walk,10.1,11.2,12.3\n"
        "2026-01-01T00:00:00.010Z,fall,25.0,22.4,19.8\n",
        encoding="utf-8",
    )

    # Without source_type column or override, playback refuses missing provenance.
    strict_adapter = FilePlaybackAdapter(public_csv, source_type=None)
    with strict_adapter:
        with pytest.raises(MalformedFrameError):
            strict_adapter.read_frame()

    pub_adapter = FilePlaybackAdapter(
        public_csv,
        source_type=DataSourceType.PUBLIC_DATASET,
        source_name="falldefi_sample",
    )
    with pub_adapter:
        frames = list(pub_adapter.iter_frames())
    assert len(frames) == 2
    assert all(f.source_type == DataSourceType.PUBLIC_DATASET for f in frames)
    assert frames[1].activity_label == "fall"
    assert frames[0].amplitudes == [10.1, 11.2, 12.3]

    esp_log = tmp_path / "esp_capture.csv"
    esp_log.write_text(
        _make_esp_csi_line(seq=10) + _make_esp_csi_line(seq=11),
        encoding="utf-8",
    )
    raw_adapter = FilePlaybackAdapter(
        esp_log,
        source_type=DataSourceType.REAL,
        source_name="esp32_capture",
    )
    with raw_adapter:
        raw_frames = list(raw_adapter.iter_frames())
    assert len(raw_frames) == 2
    assert raw_frames[0].source_type == DataSourceType.REAL
    assert raw_frames[0].seq_id == 10

    json_col_csv = tmp_path / "public_json_col.csv"
    json_col_csv.write_text(
        'timestamp_utc,label,csi_subcarriers\n'
        '2026-01-01T00:00:00Z,walk,"[1.5, 2.5, 3.5]"\n',
        encoding="utf-8",
    )
    json_col_adapter = FilePlaybackAdapter(
        json_col_csv,
        source_type=DataSourceType.PUBLIC_DATASET,
        source_name="wifi_wild_sample",
    )
    with json_col_adapter:
        jframes = list(json_col_adapter.iter_frames())
    assert len(jframes) == 1
    assert jframes[0].source_type == DataSourceType.PUBLIC_DATASET
    assert jframes[0].amplitudes == [1.5, 2.5, 3.5]
    assert jframes[0].activity_label == "walk"

    prefixed_log = tmp_path / "hf_sample.data"
    prefixed_log.write_text(
        "18.04.2026 22:44:41.102 +03:00 " + _make_esp_csi_line(seq=20)
        + "18.04.2026 22:44:41.142 +03:00 " + _make_esp_csi_line(seq=21),
        encoding="utf-8",
    )
    hf_adapter = FilePlaybackAdapter(
        prefixed_log,
        source_type=DataSourceType.PUBLIC_DATASET,
        source_name="hf_esp32",
    )
    with hf_adapter:
        hframes = list(hf_adapter.iter_frames())
    assert len(hframes) == 2
    assert hframes[0].source_type == DataSourceType.PUBLIC_DATASET
    assert hframes[0].timestamp_utc.hour == 19  # +03:00 converted to UTC
    assert (hframes[1].timestamp_utc - hframes[0].timestamp_utc).total_seconds() == pytest.approx(0.04)


def test_file_playback_wifall_csv_schema(tmp_path: Path) -> None:
    wf_csv = tmp_path / "wifall_sample.csv"
    iq_vals = [3, 4, 5, 12] + [0, 1] * 50  # 104 ints -> 52 subcarriers
    wf_csv.write_text(
        'type,seq,timestamp,taget_seq,taget,mac,rssi,channel_primary,local_timestamp,len,first_word_invalid,data\n'
        f'CSI_DATA,26816,2023-11-12 21:21:03.546,1,fall,d4:da:21:98:07:d9,-32,12,334538338,104,0,"{iq_vals}"\n',
        encoding="utf-8",
    )
    adapter = FilePlaybackAdapter(
        wf_csv,
        source_type=DataSourceType.PUBLIC_DATASET,
        source_name="wifall_test",
    )
    with adapter:
        frames = list(adapter.iter_frames())
    assert len(frames) == 1
    assert frames[0].source_type == DataSourceType.PUBLIC_DATASET
    assert len(frames[0].amplitudes) == 52
    assert frames[0].amplitudes[0] == pytest.approx(5.0)
    assert frames[0].amplitudes[1] == pytest.approx(13.0)
    assert frames[0].activity_label == "fall"
    assert frames[0].timestamp_utc.hour == 13  # 21:21 UTC+8 -> 13:21 UTC
    assert frames[0].seq_id == 26816
    assert frames[0].channel == 12
