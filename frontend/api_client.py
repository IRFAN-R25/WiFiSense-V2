"""Thin HTTP client connecting the Streamlit frontend strictly to FastAPI."""

from __future__ import annotations

from typing import Any, Optional

import httpx


class WiFiSenseAPIClient:
    """HTTP client talking exclusively to the FastAPI backend."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}{path}", params=params)
            resp.raise_for_status()
            return resp.json()

    def _post(self, path: str, json_body: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}{path}", json=json_body or {})
            resp.raise_for_status()
            return resp.json()

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def overview(self) -> dict[str, Any]:
        return self._get("/overview")

    def live_latest(self) -> dict[str, Any]:
        return self._get("/live/latest")

    def trigger_simulated_replay(self, seed: int = 101, duration_seconds: float = 45.0) -> dict[str, Any]:
        return self._post(
            "/pipeline/replay",
            {"mode": "simulated_demo", "seed": seed, "duration_seconds": duration_seconds},
        )

    def trigger_file_replay(self, file_path: str, source_type: Optional[str] = None) -> dict[str, Any]:
        return self._post(
            "/pipeline/replay",
            {"mode": "file", "file_path": file_path, "source_type": source_type},
        )

    def alerts(self) -> dict[str, Any]:
        return self._get("/alerts")

    def acknowledge_alert(self, alert_id: str, actor: str = "operator") -> dict[str, Any]:
        return self._post(f"/alerts/{alert_id}/acknowledge", {"actor": actor})

    def review_alert(
        self, alert_id: str, review_status: str, reviewer: str = "operator", notes: str = ""
    ) -> dict[str, Any]:
        return self._post(
            f"/alerts/{alert_id}/review",
            {"review_status": review_status, "reviewer": reviewer, "notes": notes},
        )

    def analytics(self) -> dict[str, Any]:
        return self._get("/analytics")

    def datasets(self) -> dict[str, Any]:
        return self._get("/datasets")

    def preview_dataset(self, file_path: str, max_rows: int = 200) -> dict[str, Any]:
        return self._get("/datasets/preview", {"file_path": file_path, "max_rows": max_rows})

    def upload_dataset(self, filename: str, content: bytes, source_type: str) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/datasets/upload",
                files={"file": (filename, content)},
                data={"source_type": source_type},
            )
            resp.raise_for_status()
            return resp.json()

    def models(self) -> dict[str, Any]:
        return self._get("/models")

    def switch_model(self, version: str, actor: str = "operator") -> dict[str, Any]:
        return self._post("/models/switch", {"version": version, "actor": actor})

    def settings(self) -> dict[str, Any]:
        return self._get("/settings")

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post("/settings", payload)

    def backup_database(self) -> dict[str, Any]:
        return self._post("/database/backup")

    def logs(self) -> dict[str, Any]:
        return self._get("/logs")
