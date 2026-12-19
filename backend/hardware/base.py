"""Abstract hardware adapter interface and error hierarchy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, Optional

from backend.hardware.models import CSIFrame, DataSourceType


class AdapterError(RuntimeError):
    """Base error for CSI source adapters."""


class AdapterConnectionError(AdapterError):
    """Raised when an adapter fails to open its source."""


class AdapterDisconnectedError(AdapterError):
    """Raised when a connected stream drops unexpectedly."""


class AdapterTimeoutError(AdapterError):
    """Raised when a stream stalls past the configured timeout."""


class MalformedFrameError(AdapterError):
    """Raised when an incoming raw CSI line or record cannot be parsed."""


class CSISourceAdapter(ABC):
    """Uniform interface implemented by hardware, playback, and simulator adapters."""

    source_type: DataSourceType
    source_name: str

    def __init__(self, device_id: str) -> None:
        self.device_id = device_id
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """Whether the underlying source is currently open/connected."""
        return self._connected

    @abstractmethod
    def connect(self) -> None:
        """Open or initialize the CSI stream."""

    @abstractmethod
    def close(self) -> None:
        """Close the CSI stream and release resources."""

    @abstractmethod
    def read_frame(self) -> Optional[CSIFrame]:
        """Read the next CSIFrame, or return None on clean end-of-stream."""

    def iter_frames(self, max_frames: Optional[int] = None) -> Iterator[CSIFrame]:
        """Yield frames until end-of-stream or max_frames is reached."""
        if not self.is_connected:
            self.connect()
        count = 0
        while max_frames is None or count < max_frames:
            frame = self.read_frame()
            if frame is None:
                break
            yield frame
            count += 1

    def __enter__(self) -> "CSISourceAdapter":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
