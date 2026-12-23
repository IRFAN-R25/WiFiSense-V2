# WiFiSense V2 — Deployment Readiness Checklist

> **Research Prototype Disclaimer:** Wi-FiSense is a local, single-machine research prototype — **not** a medical or emergency device. Every detection indicates *"Suspected fall: human check required"*. Real ESP32-S3 hardware validation and real-world fall detection accuracy remain **PENDING**.

---

## 1. Environment & Dependency Setup
- **Python:** `3.11+` supported (verified on `Python 3.12.10` in Windows `.venv`).
- **Dependencies:** Install pinned dependencies via `pip install -r requirements.txt` (`fastapi 0.168.3`, `streamlit 1.68.0`, `scikit-learn 1.10.0`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `argon2-cffi 25.1.0`).
- **Required secrets (`.env`, git-ignored, never commit):**
  - `WIFISENSE_SECRET_KEY`: random `>= 16`-char signing secret (recommended 64-char hex). API refuses to start without it unless `WIFISENSE_DEV_MODE=true`.
  - `WIFISENSE_ADMIN_USER` / `WIFISENSE_ADMIN_PASSWORD`: bootstrapped on first startup when `users` table is empty.
- **Database:** `datasets/wifisense.db` (12 tables, UTC timestamps, Argon2id password hashes, git-ignored). Initialize with `python scripts/setup_db.py`.

## 2. Fresh-Deployment Behavior (Missing Local Models)
- `trained_models/*/model.joblib` files are **git-ignored** by design.
- On a fresh clone without `.joblib` files:
  - FastAPI boots cleanly with `active_model: none`.
  - Detection automatically falls back to **`signal_only`** Stage 1 mode (never bypasses SHA-256 verification).
  - The dashboard **Overview** and **Models** pages display an explicit warning banner explaining that no trained model bundle is loaded.
  - Incompatible subcarrier inputs (e.g., 52-subcarrier data against 30-subchannel Zenodo model or vice versa) are rejected gracefully and fall back to `signal_only`.

## 3. Dataset & Model Redistribution Permissions
- **Zenodo 7791532 (`datasets/raw/zenodo_7791532_csi_traces/`):** Licensed under **`CC BY 4.0`**. Permitted for academic/research use with attribution; raw `.zip` archives stay git-ignored.
- **RS2002/WiFall (`datasets/raw/wifall/`):** Licence **not stated** on the Hugging Face dataset card (Zhao et al., `arXiv:2412.04783`). **Keep private** — use for non-commercial academic evaluation with citation only; do **not** redistribute raw data or derived `model.joblib` bundles without author permission.
- **Hardware / REAL data:** `PENDING` (`2 × ESP32-S3-DevKitC-1`, `921600` baud, fixed Channel `6`, amplitude-only).

## 4. Deployment Blockers (Do Not Deploy to Production Until Resolved)
1. **No TLS / Reverse Proxy:** Backend and frontend run over localhost HTTP (`127.0.0.1:8000` and `127.0.0.1:8501`). Terminate HTTPS externally before any non-localhost exposure.
2. **In-Memory Login Rate Limiter:** Resets on server restart; suitable for single-process local prototype only.
3. **No Real Hardware Validation:** Real ESP32-S3 packet loss, subcarrier layout, phase stability, continuous fall-detection delay, and hourly false-alarm rates are **`PENDING`**.
4. **External Notifications Disabled:** `external_notification_status` remains `PENDING` (`external_notifications_enabled: false`).
5. **Minor Deprecation Warnings:** `StarletteDeprecationWarning` (`httpx` vs `httpx2` in `TestClient`) and `argon2.__version__` deprecation notice.
