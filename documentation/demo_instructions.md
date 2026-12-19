# Wi-FiSense Demonstration Instructions

---

## 1. Offline Replay Demonstration (Works Today Without Hardware)

Use this procedure to demonstrate the full authenticated API, pipeline processing, two-stage verification, dashboard pages, and human alert review **without connecting ESP32-S3 hardware**.

### Step 1 — Start Backend & Dashboard

1. Activate `.venv` and configure environment variables from `.env` (or set `WIFISENSE_SECRET_KEY`, `WIFISENSE_ADMIN_USER`, and `WIFISENSE_ADMIN_PASSWORD` in PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   $env:WIFISENSE_SECRET_KEY="replace_with_a_strong_32_plus_char_secret"
   $env:WIFISENSE_ADMIN_USER="demo_admin"
   $env:WIFISENSE_ADMIN_PASSWORD="DemoPassword!2026"
   python scripts\setup_db.py --reset
   ```
2. Terminal 1 — Start FastAPI (`http://127.0.0.1:8000`):
   ```powershell
   python run.py serve-api
   ```
3. Terminal 2 — Start Streamlit (`http://127.0.0.1:8501`):
   ```powershell
   python run.py serve-dashboard
   ```
   *(Optional one-command CLI clean demo without browser: `python scripts\run_replay_demo.py`.)*

### Step 2 — Sign In & Inspect Empty State

1. Open `http://127.0.0.1:8501`.
2. Sign in on **Wi-FiSense Sign In** with your `admin` credentials (`demo_admin` / `DemoPassword!2026`).
3. Visit **Overview**:
   - Confirm `System Status: RUNNING`, `Receiver Status: PENDING`, `Current Activity: no data`, `Latest Event: no data`, and all alert counters at `0`.
   - Point out the honesty notice on the active model: `Pipeline verification model, not validated for fall detection` and Stage 1 rule `signal_only (classifier-assisted rule untested on real falls)`.

### Step 3 — Run Simulated Fall-Like Replay & Explain the Replay Badge

1. Open **Live** from the sidebar.
2. Under **Run Offline Replay Through FastAPI Pipeline**, keep default `Simulated stream seed = 101` and `Duration = 45.00`, then click **Run SIMULATED Fall-Like Replay**.
3. Wait for confirmation (e.g., `87 windows, 1 alert(s) raised`). Observe:
   - The Plotly chart `[SIMULATED] Raw vs Processed CSI Amplitude` showing movement transients surviving Hampel/smoothing preprocessing.
   - The 4 decision cards (`Latest Activity`, `Confidence Category`, `Signal Quality`, `Verification Status`) and the calibration disclaimer stating confidence is **not** fall probability.
4. Open **Alerts**:
   - Show the raised alert prefixed with the **`[REPLAY: SIMULATED]`** badge and exact wording **`Suspected fall: human check required`**.
   - **Explain the replay badge:** Every alert generated from `SIMULATED` or `PUBLIC DATASET` streams carries `[REPLAY: ...]` and is stored with `is_replay=1`. Replay alerts are **strictly excluded** from `REAL Alerts` and `REAL False Alarms` so demonstration or benchmark runs never pollute real operational statistics.
   - Click **Acknowledge**, select `false_alarm` under **Review Status**, add a note, and click **Save Review**.
5. Return to **Overview** and confirm `REAL False Alarms` stayed **`0`** while `Replay Alerts` is `1` and `Unreviewed Alerts` dropped back to `0`.
6. Open **Analytics**, **Dataset**, **Models**, and **Settings** to show honesty warning banners, SHA-256 model switching/rollback, retention dry-run purge, and admin audit logs.

---

## 2. Live Hardware Demonstration (PENDING Physical ESP32-S3 Arrival)

*Status: **PENDING** until the 2 × ESP32-S3-DevKitC-1 boards are flashed and connected.*

1. Flash `csi_send` and `csi_recv` onto the two ESP32-S3 boards on a fixed 2.4 GHz channel using [esp32_s3_esp_csi_setup.md](esp32_s3_esp_csi_setup.md).
2. Run hardware capability verification first:
   ```powershell
   python scripts\check_hardware.py --port COM5 --baud 921600 --duration 5
   ```
   Confirm actual packet rate (Hz), subcarrier length, and whether phase is usable or remains disabled (`PENDING`).
3. Follow [data_collection_protocol.md](data_collection_protocol.md) to collect safe supervised demonstrations on a crash mat (never real dangerous falls) with participant consent.
4. Once `REAL` streams are registered in FastAPI (`is_replay=False`), alerts from live operation appear with `[REAL]` instead of `[REPLAY: ...]`, and reviewer reviews update the `REAL False Alarms` counter on **Overview** and **Alerts**.

---

## 3. Honest Talking Points (What the System Does and Does Not Show)

- **What it DOES show today:**
  1. Complete privacy-preserving local architecture (no video/audio; Argon2id + expiring token RBAC; FastAPI-owned pipeline; SHA-256 verified model loading; parameterized SQLite audit trail).
  2. Verified signal preprocessing, leakage-free splitting, CPU-fast classical ML inference (`< 15 ms` per window), and deterministic two-stage temporal verification (`Stage 1` + `Stage 2`).
  3. Clean separation between `REAL`, `PUBLIC DATASET`, and `SIMULATED` data throughout database, API, and UI.
- **What it DOES NOT show today (state plainly):**
  1. It **does not show real fall detection accuracy, recall, or real false-alarm rates** — no real or public fall data has been collected yet (**PENDING**).
  2. Zenodo `7791532` baseline metrics (`0.7902` Macro F1) are **pipeline verification only**, not activity recognition accuracy, because Zenodo files vary by recording condition.
  3. Simulated ablation recall (`0.900`) reflects synthetic stream design assumptions and **cannot be generalised** to real homes.
  4. **Not a medical or emergency device:** Every alert means *"Suspected fall: human check required"* and never infers injury or consciousness.
