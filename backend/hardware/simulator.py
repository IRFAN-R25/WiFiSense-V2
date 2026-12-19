"""Deterministic CSI simulator adapter for software and pipeline testing only.

IMPORTANT: Data produced by this adapter is ALWAYS labelled SIMULATED.
It tests software behavior (timestamps, packet loss, gaps, invalid samples,
disconnections, replay) and must NEVER be used to claim detection accuracy.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone
from typing import Optional

from backend.hardware.base import AdapterDisconnectedError, CSISourceAdapter
from backend.hardware.models import CSIFrame, DataSourceType


class SimulatedCSIAdapter(CSISourceAdapter):
    """Generates synthetic CSI amplitude streams with optional fault injection."""

    source_type = DataSourceType.SIMULATED
    source_name = "wifi_sense_simulator"

    def __init__(
        self,
        device_id: str = "sim_rx_01",
        tx_device_id: str = "sim_tx_01",
        num_frames: int = 200,
        num_subcarriers: int = 52,
        sample_rate_hz: float = 100.0,
        activity_label: str = "walking",
        seed: int = 42,
        drop_seq_indices: Optional[set[int]] = None,
        gap_after_index: Optional[dict[int, float]] = None,
        nan_indices: Optional[set[int]] = None,
        disconnect_at_index: Optional[int] = None,
        start_time_utc: Optional[datetime] = None,
    ) -> None:
        super().__init__(device_id=device_id)
        self.tx_device_id = tx_device_id
        self.num_frames = num_frames
        self.num_subcarriers = num_subcarriers
        self.sample_rate_hz = sample_rate_hz
        self.activity_label = activity_label
        self.seed = seed
        self.drop_seq_indices = drop_seq_indices or set()
        self.gap_after_index = gap_after_index or {}
        self.nan_indices = nan_indices or set()
        self.disconnect_at_index = disconnect_at_index
        self.start_time_utc = start_time_utc or datetime(
            2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc
        )
        self._index = 0
        self._elapsed_s = 0.0
        self._rng = random.Random(self.seed)

    def connect(self) -> None:
        self._index = 0
        self._elapsed_s = 0.0
        self._rng = random.Random(self.seed)
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def _synthesize_amplitudes(self, idx: int) -> list[float]:
        if idx in self.nan_indices:
            return [float("nan")] * self.num_subcarriers

        t = idx / self.sample_rate_hz
        vals: list[float] = []
        # Activity-specific synthetic envelope solely for pipeline testing.
        if self.activity_label == "fall_like":
            burst = math.exp(-((t - 1.0) ** 2) / 0.04) * 14.0
            post_quiet = 0.25 if t > 1.3 else 1.0
        elif self.activity_label == "sitting":
            burst = math.exp(-((t - 1.0) ** 2) / 0.12) * 5.0
            post_quiet = 0.5
        else:
            burst = 0.0
            post_quiet = 1.0

        for k in range(self.num_subcarriers):
            base = 18.0 + 4.0 * math.sin(2.0 * math.pi * k / self.num_subcarriers)
            motion = (
                post_quiet * 2.0 * math.sin(2.0 * math.pi * (1.5 + 0.05 * k) * t)
                + burst * math.cos(0.1 * k)
                + self._rng.gauss(0.0, 0.35)
            )
            vals.append(max(0.1, round(base + motion, 4)))
        return vals

    def read_frame(self) -> Optional[CSIFrame]:
        if not self._connected:
            raise AdapterDisconnectedError("Simulator adapter is not connected.")

        while self._index < self.num_frames:
            idx = self._index
            if self.disconnect_at_index is not None and idx >= self.disconnect_at_index:
                self.close()
                raise AdapterDisconnectedError(
                    f"Simulated stream disconnection at frame index {idx}."
                )

            dt_step = 1.0 / self.sample_rate_hz
            extra_gap_s = self.gap_after_index.get(idx, 0.0)
            self._elapsed_s += dt_step + extra_gap_s
            self._index += 1

            if idx in self.drop_seq_indices:
                # Skip emitting this sequence ID to simulate packet loss.
                continue

            ts = self.start_time_utc + timedelta(seconds=self._elapsed_s)
            amps = self._synthesize_amplitudes(idx)
            flags = ["simulated_only"]
            if idx in self.nan_indices:
                flags.append("injected_nan")

            return CSIFrame(
                timestamp_utc=ts,
                seq_id=idx,
                device_id=self.device_id,
                tx_device_id=self.tx_device_id,
                source_type=DataSourceType.SIMULATED,
                source_name=self.source_name,
                amplitudes=amps,
                phases=None,
                rssi=-48,
                noise_floor=-92,
                channel=6,
                bandwidth_mhz=20,
                activity_label=self.activity_label,
                quality_flags=flags,
                metadata={"simulation_seed": self.seed},
            )

        return None
