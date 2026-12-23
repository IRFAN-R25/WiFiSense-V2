# Wi-FiSense

> **RESEARCH PROTOTYPE DISCLAIMER:** **Wi-FiSense is a local, privacy-preserving research prototype — NOT a medical or emergency device.** Every detection indicates *"Suspected fall: human check required"* and never infers injury, consciousness, or medical conditions. It must never be anyone's sole protection.
>
> **CURRENT DATA & FALL-DETECTION STATUS:** **REAL ESP32-S3 hardware and real volunteer fall-detection accuracy remain PENDING.** Offline pipeline verification has been run on `PUBLIC DATASET` benchmarks (`Zenodo 7791532` and `RS2002/WiFall`, single meeting room / 10 people) and `SIMULATED` streams; public dataset scores are **NOT** evidence of performance on your own boards, rooms, or people.

Wi-FiSense detects sharp indoor motion anomalies and classifies coarse activity segments from Wi-Fi Channel State Information (CSI) amplitudes on a local CPU laptop—without cameras, microphones, or wearables.

---

## 1. Architecture

See [documentation/architecture.md](documentation/architecture.md) for the complete pipeline and FastAPI/Streamlit/SQLite boundary diagrams:

```text
CSI Adapter (ESP32 Serial / File Playback / Simulator)
  -> Acquisition & Validator (packet loss, gaps, provenance label)
  -> Preprocessor (Hampel outliers, Butterworth low-pass, uniform resample, 3 s windows)
  -> 32-Feature Extractor -> Verified Baseline Classifier (SVM-RBF / RF + unknown rejection)
  -> Stage 1 Candidate -> Stage 2 Multi-Window Verifier -> Decision Engine -> Alert Manager
  -> 12-Table SQLite DB + Authenticated FastAPI (RBAC) -> Local Streamlit Dashboard
```

- **Database & Pipeline Ownership:** FastAPI (`127.0.0.1:8000`) owns all signal processing, inference, RBAC, audit logs, and SQLite access (`datasets/wifisense.db`). Streamlit (`127.0.0.1:8501`) is a thin authenticated client.
- **Tech Stack Rationale:** See [documentation/tech_stack.md](documentation/tech_stack.md).

---

## 2. Hardware Requirements & Compatibility

- **Target Hardware:** `2 × ESP32-S3-DevKitC-1` boards flashed with `espressif/esp-csi` (`csi_send` + `csi_recv`), connected via USB UART at `921600` baud on a **fixed 2.4 GHz channel** (e.g., Channel `6`). Fallback: one receiver flashed with `csi_recv_router` paired with a 2.4 GHz router/hotspot on a fixed channel.
- **Signal Modality:** **Amplitude is the primary signal.** Raw CSI phase on ESP32-S3 is unverified and disabled (`hardware.use_phase: false`, marked **PENDING**). **Angle of Arrival (AoA) is not supported** (`aoa_supported: false`).
- **Offline Compatibility:** Without boards attached, Wi-FiSense runs end-to-end in offline replay mode (`FilePlaybackAdapter` and `SimulatedCSIAdapter`) and reports hardware status as **`PENDING`**.

---

## 3. Software Requirements & Installation (Windows 11, Python 3.13)

- **OS:** Windows 11 laptop, `8 GB+` RAM, CPU-only (no GPU required).
- **Python:** Verified on Python `3.13.15` (with Python `3.11+` supported). Git required.

```powershell
git clone <YOUR_REPO_URL> Wifisense
cd Wifisense
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify the offline test suite runs cleanly:

```powershell
python -m pytest -v
```

---

## 4. ESP-IDF v5.x Flashing & Hardware Check (When Boards Arrive)

Follow the step-by-step Windows setup guide in [documentation/esp32_s3_esp_csi_setup.md](documentation/esp32_s3_esp_csi_setup.md) using **ESP-IDF v5.5.x** (verified stable `v5.5.7`). Once flashed and connected, close any serial monitor and check the live stream:

```powershell
python scripts\check_hardware.py --port COM5 --baud 921600 --duration 5
```

When hardware is disconnected, `python run.py check-hardware` reports `PENDING` safely.

---

## 5. Dataset Preparation & Provenance Rules

Every recording and report must carry one explicit provenance tag: **`REAL`**, **`PUBLIC DATASET`**, or **`SIMULATED`**. Public/raw archives live in `datasets/raw/` (git-ignored; details and licences in [datasets/raw/README.md](datasets/raw/README.md)):

- **Included public verification fixtures (already documented in `datasets/raw/README.md`, download locally if cloning fresh):**
  - **Zenodo `7791532` (`CC BY 4.0`, 30-subchannel `.mat`):** `walking.zip`, `standing.zip`, `empty.zip` (`https://doi.org/10.5281/zenodo.7791532`). Used strictly for pipeline verification (`standing`/`walking`/`empty` come from separate recording sessions).
  - **Hugging Face `ilyakolosov/WIFI-CSI-Dataset` (`mit` metadata, 64-subcarrier ESP32 `CSI_DATA`):** `label_00..03` trials (`https://huggingface.co/datasets/ilyakolosov/WIFI-CSI-Dataset`). Used strictly for wire-format and irregular timing verification.
  - **Hugging Face `RS2002/WiFall` (52-subcarrier ESP32-S3 `CSI_DATA` CSV, 1 meeting room, 10 people `ID0`–`ID9`):** `https://huggingface.co/datasets/RS2002/WiFall` (paper: Zhao et al., `arXiv:2412.04783`). **Licence not stated on dataset card; use for non-commercial academic evaluation with citation; contact authors if redistribution is needed.** Never commit or redistribute.
  - **Simulated replay on a fresh clone:** `datasets/recordings/` is git-ignored; generate a sample local file anytime with `python run.py simulate` (or run the built-in simulated stream generator directly from the dashboard **Live** page or `python scripts\run_replay_demo.py`).
- **Manual Fall Dataset Downloads (Optional):** Public CSI fall datasets (`FallDeFi`, `UT-HAR`, `CSI-Bench`) require manual browser/Kaggle downloads into `datasets/raw/` under their respective licences; **never mix 30-subchannel `.mat` files with 64-subcarrier ESP32 captures in one model**.
- **Real Volunteer Trials:** Follow [documentation/data_collection_protocol.md](documentation/data_collection_protocol.md) and validate manifests via `scripts/create_recording_session.py`.

---

## 6. First-Run Configuration, Admin Bootstrap & Startup

1. Copy `.env.example` to `.env` (`.env` is git-ignored; **never commit `.env`**):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` (loaded automatically via `python-dotenv` on startup without overriding shell variables) with a random `32+` char signing secret and first-run admin credentials (**the API refuses to start without `WIFISENSE_SECRET_KEY` unless `WIFISENSE_DEV_MODE=true` is explicitly set**):
   ```ini
   WIFISENSE_SECRET_KEY=replace_with_a_strong_random_64_char_hex_secret
   WIFISENSE_ADMIN_USER=admin
   WIFISENSE_ADMIN_PASSWORD=ReplaceWithStrongPassword!2026
   ```
   *(Or set them directly in the current PowerShell session using `$env:WIFISENSE_SECRET_KEY=...`.)*
3. Initialize the SQLite database (`--reset` recreates an empty clean DB; note that on a fresh clone without untracked `.joblib` bundles, `Active model: none` is expected and replay verification runs safely in `signal_only` Stage 1 mode):
   ```powershell
   python scripts\setup_db.py
   ```
4. Start the **FastAPI backend** (Terminal 1, `http://127.0.0.1:8000`):
   ```powershell
   .\scripts\start_backend.ps1
   # or directly: python run.py serve-api
   ```
5. Start the **Streamlit dashboard** (Terminal 2, `http://127.0.0.1:8501`):
   ```powershell
   .\scripts\start_frontend.ps1
   # or launch both together: .\scripts\start_all.ps1
   ```
6. Open `http://127.0.0.1:8501` in your browser and sign in with `WIFISENSE_ADMIN_USER` / `WIFISENSE_ADMIN_PASSWORD` (created automatically on first startup when `users` is empty). Additional `reviewer` and `viewer` accounts can be added by an `admin` on the **Settings** page.

*(To verify the entire clean replay -> alert -> acknowledge -> review flow from CLI in one command: `python scripts\run_replay_demo.py`.)*

---

## 7. Training, Evaluation & Alert Configuration

- **Training Baseline (`PUBLIC DATASET` Zenodo `7791532`):** Requires `walking.zip`, `standing.zip`, `empty.zip` under `datasets/raw/zenodo_7791532_csi_traces/`:
  ```powershell
  python scripts\train_baseline.py
  ```
  Outputs SHA-256 verified bundles (`model.joblib`, `manifest.json`, `metadata.json`) in `trained_models/` and reports in `evaluation/models/`. Pre-verified bundle metadata/reports are tracked in git, while large `.joblib` files stay untracked (`> 20 MB` previews blocked in UI). If starting from a completely fresh git clone without `.joblib` files, re-run `scripts\train_baseline.py` (or use replay in signal-only Stage 1 mode if training datasets are not downloaded).
- **Phase 9-Lite WiFall LOPO Evaluation (`PUBLIC DATASET`, 10 people, 1 room):** Requires `RS2002/WiFall` extracted under `datasets/raw/wifall/WiFall/`:
  ```powershell
  python scripts\evaluate_wifall.py
  ```
  Writes LOPO spread, pooled OOF confusion matrices, and Stage 1/2 comparison to `evaluation/models/wifall/` (note: derived `wifall_features.csv` is git-ignored; keeps `REAL` hardware status **PENDING**).
- **Stage 1 & Stage 2 Ablation (`SIMULATED` + optional Zenodo replay):**
  ```powershell
  python scripts\run_phase5_ablation.py
  ```
- **Cross-Environment / Cross-Participant Runners (`SIMULATED` verification):**
  ```powershell
  python scripts\run_cross_eval_scaffolding.py
  ```
- **Alert & Verification Configuration:** Edit `verification` and `alerts` in [config/default_config.yaml](config/default_config.yaml) (`duplicate_suppression_seconds`, `cooldown_seconds`, `min_peak_change_rate`, `retention_days`) or update live as an `admin` via the dashboard **Settings** page (`POST /settings`, audit logged). External notifications remain `PENDING` and disabled by default (`external_hook_enabled: false`).

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Refusing to start: WIFISENSE_SECRET_KEY environment variable is required` | `WIFISENSE_SECRET_KEY` missing or still set to `CHANGE_ME...`. | Set a random `>= 16`-char `WIFISENSE_SECRET_KEY` in `.env`/shell, or set `WIFISENSE_DEV_MODE=true` for temporary local development only. |
| Dashboard shows `400 Bad Request` (`Direct IP access is not allowed`) contacting `127.0.0.1:8000` | Windows `HTTP_PROXY`/`HTTPS_PROXY` intercepting localhost traffic. | Fixed in `frontend/api_client.py` (`trust_env=False`); also ensure `NO_PROXY=127.0.0.1,localhost` if using custom tools. |
| `COM` port not found when plugging in ESP32-S3 | Charge-only cable, wrong USB-C port, or missing USB-UART driver. | Plug into the **`UART`** USB-C port with a data cable and install Silicon Labs CP210x driver ([esp32_s3_esp_csi_setup.md](documentation/esp32_s3_esp_csi_setup.md)). |
| Connected COM port prints no `CSI_DATA` lines | Baud mismatch or port held open by `idf.py monitor`. | Close `idf.py monitor` (`Ctrl+]`) and set `--baud 921600`. |
| `[WinError 32]` / SQLite database locked | Another server/script process has an open handle on `datasets/wifisense.db`. | Stop running `serve-api` processes before running `scripts\setup_db.py --reset`. |

---

## 9. Security, Privacy & Limitations

- **Security & Privacy Summary:** No audio/video; Argon2id passwords; HMAC-SHA256 expiring bearer tokens (`WIFISENSE_SECRET_KEY` required outside explicit dev mode); RBAC (`admin`, `reviewer`, `viewer`); login backoff rate limiter; strict CORS & headers; `20 MB` upload cap; `.pkl` refusal; UUID filenames stored outside web roots; SHA-256 verification before loading models; parameterised SQLite queries; retention purge (`dry_run` + execute) & participant deletion (`DELETE /datasets/participants/{participant_id}`). Full details in [documentation/security_privacy.md](documentation/security_privacy.md).
- **Plain-Language Limitations:** Zero real fall data; zero physical ESP32-S3 CSI data yet; Zenodo metrics verify pipeline behavior only; simulated detection ablation cannot generalize to real falls; single-machine localhost HTTP prototype (no TLS unless terminated externally). See [evaluation/final_report.md](evaluation/final_report.md) and [documentation/research_comparison.md](documentation/research_comparison.md).

---

## 10. Folder Structure

```text
Wifisense/
  backend/
    acquisition/     # Recording validation, packet loss/gap checks, replay runner
    alerts/          # Suspected-fall wording, duplicate suppression, review state machine
    api/             # Hardened FastAPI server, RBAC, rate limiting, PipelineService, WebSocket
    database/        # 12-table SQLite schema, UTC timestamps, Argon2id auth, purge/backup
    features/        # 32 vectorized CSI features, leakage-free LOPO/LOEO splitters
    hardware/        # ESP32SerialAdapter, FilePlaybackAdapter, SimulatedCSIAdapter
    models/          # SVM-RBF/RF training, OOD rejection, SHA-256 manifests, LOEO/LOPO runners
    preprocessing/   # Hampel outliers, Butterworth low-pass, uniform resampling, windows
    verification/    # Stage 1 candidate, Stage 2 temporal consistency, calibrated decisions
  frontend/          # 7-page Streamlit dashboard + thin authenticated API client
  config/            # default_config.yaml (no hardcoded pipeline magic numbers)
  datasets/          # raw/ & recordings/ (git-ignored), uploads/, wifisense.db
  trained_models/    # SHA-256 verified manifests, metadata, reports (.joblib git-ignored)
  evaluation/        # Preprocessing plots, feature summaries, baseline/ablation/final reports
  scripts/           # setup_db, check_hardware, train_baseline, run_replay_demo, session manifest
  tests/             # Automated unit, leakage, model, API, security & RBAC tests
  documentation/     # Architecture, tech stack, protocol, research, performance, Phase 9 plan
  run.py             # CLI entrypoint (check-hardware, simulate, replay, serve-api, serve-dashboard)
  requirements.txt   # Pinned Python dependencies
  .env.example       # Environment variable template (never commit .env)
```

---

## 11. Team Members

| Name | Roll Number | Role |
| --- | --- | --- |
| Madhumithra | 7376252AD228 | Team Lead, Wi-Fi Sensing Hardware |
| Gayathri devi V | `7376252AL124` | Wi-Fi Hardware Integration and Data Acquisition |
| Pradakshina A B H | `7376252AL181` | Signal Processing and Feature Extraction |
| DUL HIFUL L | `7376252AL123` | Machine Learning and Fall Detection |
| MOHAMED IRFAN R | `7376252AD242` | Temporal Verification and Alert Hardware |
| Amshini S | `7376252AL109` | Dashboard, Event Logging and System Integration |

---

## 12. WiFiSense V2 (React Dashboard, Post-Fall Tracking & Alert Prioritization)

- **Primary UI (React + Vite + TypeScript + Tailwind):**
  ```powershell
  cd frontend-react
  npm install
  npm run dev
  # Opens on http://127.0.0.1:5173 (proxies /api -> http://127.0.0.1:8000)
  ```
- **Backend & Fallback UI:**
  - FastAPI backend: `.\scripts\start_backend.ps1` (`http://127.0.0.1:8000`)
  - Streamlit fallback: `.\scripts\start_frontend.ps1` (`http://127.0.0.1:8501`)
- **Quick Demonstration Steps (Software-Only CSV Analysis):**
  1. Start backend (`:8000`) and React frontend (`:5173`).
  2. Sign in with your local `.env` `admin` account.
  3. On **Overview**, select a CSV source type (`PUBLIC DATASET` or `SIMULATED`) and click **Upload & Detect**.
  4. Review the **CSI Signal Graph** (suspected fall & resumed-movement highlights), **Two-Stage Verification State Machine**, **Post-Fall Movement & Alert Priority** card (`NORMAL`, `STANDARD ALERT`, `HIGH PRIORITY`, `UNCERTAIN`), and **Timestamped Activity Timeline**.
  5. Open **Alerts** to acknowledge and review events (`confirmed` / `false_alarm` / `uncertain`); open **Model Management** to verify SHA-256 hashes, switch, or roll back bundles.
- **Verified Benchmarks & Status:**
  - **Zenodo 7791532** (`PUBLIC DATASET`, `svm_rbf`, 3 classes, no fall class): Macro F1 `0.7902`, Balanced Acc `0.7947` (pipeline verification only).
  - **RS2002/WiFall** (`PUBLIC DATASET`, `random_forest`, 10-fold LOPO, single room): Pooled Acc `0.5792`, Macro F1 `0.4494`, `fall_like` Recall `0.8221`, Non-Fall FPR `0.3866`.
  - **Post-Fall Prioritization (Phase 8):** Research-only `prolonged_inactivity_seconds: 10.0` (not medically validated) and `min_sustained_movement_windows: 3` (filters brief trailing spikes).
  - **Automated Tests:** `70/70` backend `pytest` + `5/5` frontend `vitest` (`75/75` passing).
  - **Known Limitations:** Real ESP32-S3 hardware validation, raw phase, and real-world continuous fall detection accuracy remain `PENDING`. Keep `RS2002/WiFall` data and derived models private.
