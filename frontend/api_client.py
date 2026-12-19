"""Thin authenticated HTTP client connecting Streamlit strictly to FastAPI."""

from __future__ import annotations

from typing import Any, Optional

import httpx


class WiFiSenseAPIClient:
    """HTTP client talking exclusively to the FastAPI backend."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        token: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}

    def _client(self) -> httpx.Client:
        # Local single-machine API traffic must bypass environment HTTP(S)_PROXY settings.
        return httpx.Client(timeout=self.timeout, trust_env=False)

    def _get(self, path: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with self._client() as client:
            resp = client.get(f"{self.base_url}{path}", params=params, headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    def _post(self, path: str, json_body: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with self._client() as client:
            resp = client.post(
                f"{self.base_url}{path}", json=json_body or {}, headers=self._headers()
            )
            resp.raise_for_status()
            return resp.json()

    def _delete(self, path: str) -> dict[str, Any]:
        with self._client() as client:
            resp = client.delete(f"{self.base_url}{path}", headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def login(self, username: str, password: str) -> dict[str, Any]:
        return self._post("/auth/login", {"username": username, "password": password})

    def overview(self) -> dict[str, Any]:
        return self._get("/overview")

    def live_latest(self) -> dict[str, Any]:
        return self._get("/live/latest")

    def trigger_simulated_replay(
        self, seed: int = 101, duration_seconds: float = 45.0
    ) -> dict[str, Any]:
        return self._post(
            "/pipeline/replay",
            {"mode": "simulated_demo", "seed": seed, "duration_seconds": duration_seconds},
        )

    def trigger_file_replay(
        self, file_path: str, source_type: Optional[str] = None
    ) -> dict[str, Any]:
        return self._post(
            "/pipeline/replay",
            {"mode": "file", "file_path": file_path, "source_type": source_type},
        )

    def alerts(self) -> dict[str, Any]:
        return self._get("/alerts")

    def acknowledge_alert(self, alert_id: str) -> dict[str, Any]:
        return self._post(f"/alerts/{alert_id}/acknowledge", {})

    def review_alert(
        self, alert_id: str, review_status: str, notes: str = ""
    ) -> dict[str, Any]:
        return self._post(
            f"/alerts/{alert_id}/review",
            {"review_status": review_status, "notes": notes},
        )

    def analytics(self) -> dict[str, Any]:
        return self._get("/analytics")

    def datasets(self) -> dict[str, Any]:
        return self._get("/datasets")

    def preview_dataset(self, file_path: str, max_rows: int = 200) -> dict[str, Any]:
        return self._get("/datasets/preview", {"file_path": file_path, "max_rows": max_rows})

    def upload_dataset(self, filename: str, content: bytes, source_type: str) -> dict[str, Any]:
        with self._client() as client:
            resp = client.post(
                f"{self.base_url}/datasets/upload",
                files={"file": (filename, content)},
                data={"source_type": source_type},
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def label_session(
        self, session_id: str, start_utc: str, end_utc: str, label: str, notes: str = ""
    ) -> dict[str, Any]:
        return self._post(
            f"/datasets/{session_id}/label",
            {
                "start_time_utc": start_utc,
                "end_time_utc": end_utc,
                "activity_label": label,
                "notes": notes,
            },
        )

    def delete_participant(self, participant_id: str) -> dict[str, Any]:
        return self._delete(f"/datasets/participants/{participant_id}")

    def models(self) -> dict[str, Any]:
        return self._get("/models")

    def switch_model(self, version: str) -> dict[str, Any]:
        return self._post("/models/switch", {"version": version})

    def rollback_model(self) -> dict[str, Any]:
        return self._post("/models/rollback", {})

    def settings(self) -> dict[str, Any]:
        return self._get("/settings")

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post("/settings", payload)

    def create_user(self, username: str, password: str, role: str) -> dict[str, Any]:
        return self._post(
            "/users", {"username": username, "password": password, "role": role}
        )

    def purge_retention(self, retention_days: int, dry_run: bool = True) -> dict[str, Any]:
        return self._post(
            "/retention/purge", {"retention_days": retention_days, "dry_run": dry_run}
        )

    def backup_database(self) -> dict[str, Any]:
        return self._post("/database/backup")

    def logs(self) -> dict[str, Any]:
        return self._get("/logs")
