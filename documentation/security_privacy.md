# Wi-FiSense Security & Privacy Documentation

---

## 1. What Data Is Collected & Why

* **Collected:** Wi-Fi Channel State Information (CSI) subcarrier amplitudes, device IDs, Wi-Fi channel/RSSI/noise floor, UTC timestamps, pseudonymous participant IDs (e.g., `P001`), room/environment IDs (`room_a`), receiver placement notes, and activity/alert review logs.
* **Why:** To research indoor movement dynamics and two-stage suspected-fall verification without cameras or microphones.
* **Not collected:** **No video, no audio, no real names, and no biometric identifiers.**

---

## 2. Where Data Is Stored & Who Can Access It

* **SQLite database:** `datasets/wifisense.db` (UTC ISO-8601 timestamps across 12 tables).
* **Recordings & uploads:** `datasets/recordings/` and `datasets/uploads/` (outside any web-serving root; uploaded files receive generated UUID names `upload_<hex>.csv|.jsonl`).
* **Backups:** `datasets/backups/` (created via SQLite online `.backup()`).
* **Access control (RBAC):**
  * `viewer`: Read-only access to Overview, Live, Alerts, Analytics, Dataset previews, Models, and Settings (no user list, no audit logs).
  * `reviewer`: All `viewer` permissions plus Alert acknowledgement/review and running replays.
  * `admin`: All `reviewer` permissions plus Settings updates, User creation, Dataset uploads/labeling/deletions, Retention purges, Database backups, Model switching/rollback, and Audit Log access (`GET /logs`).

---

## 3. Authentication, API Hardening & Secrets

* **Passwords:** Hashed using **Argon2id** (`argon2-cffi`); plaintext passwords and password hashes are never returned by API endpoints or logged.
* **Tokens:** Expiring HMAC-SHA256 bearer tokens (`WIFISENSE_TOKEN_TTL_MINUTES`, default `60` minutes). Enforced on every HTTP endpoint and `/ws/live` WebSocket except `/health` and `/auth/login`.
* **Brute-force protection:** `LoginRateLimiter` enforces exponential lockout backoff (`WIFISENSE_MAX_LOGIN_ATTEMPTS=5`, `WIFISENSE_LOCKOUT_SECONDS=60` base, returning HTTP `429` + `Retry-After`).
* **HTTP hardening:** CORS restricted to `WIFISENSE_ALLOWED_ORIGINS` (`http://127.0.0.1:8501`, `http://localhost:8501`); security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, `Content-Security-Policy: default-src 'self'`); `20 MB` request/upload cap; generic `500` errors with no stack trace or path leaks; HTML escaping on all UI-rendered user text; parameterised SQLite queries only.
* **Model & upload safety:** `.pkl`/`.pickle` uploads and directory files are refused; model bundles require SHA-256 `manifest.json` verification before `joblib.load()`.
* **Secrets management:** `WIFISENSE_SECRET_KEY`, `WIFISENSE_ADMIN_USER`, and `WIFISENSE_ADMIN_PASSWORD` live in `.env` (git-ignored; templates in `.env.example`), never in committed code or Git history.

---

## 4. Retention & Data Deletion

* **Retention purge:** Configurable `retention_days` (`30` days default). Admins can preview impact (`POST /retention/purge` with `dry_run=true`) and execute purge (`dry_run=false`) to delete expired sessions, cascade-linked predictions/verifications/labels, and managed recording/upload files.
* **Right-to-be-deleted (Participant Deletion):** Admins can delete all data for any pseudonymous `participant_id` via `DELETE /datasets/participants/{participant_id}` (or from the **Dataset** page in the dashboard), removing the participant row, all linked sessions/predictions/verifications/labels, and managed files, while recording an audit entry.

---

## 5. Known Security Limitations

1. **Local single-machine prototype without TLS by default:** Traffic between Streamlit (`127.0.0.1:8501`) and FastAPI (`127.0.0.1:8000`) runs over localhost HTTP unless placed behind a TLS reverse proxy. Do not expose directly to untrusted networks.
2. **In-memory rate limiter:** Login lockout counters reset if the FastAPI process restarts.
3. **Model serialization:** Uses `joblib` for scikit-learn estimators protected by strict SHA-256 manifest verification (`manifest.json`) rather than arbitrary untrusted pickles; still, only load bundles created locally or verified from trusted sources.
