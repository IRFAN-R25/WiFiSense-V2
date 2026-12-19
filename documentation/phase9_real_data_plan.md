# Phase 9 Plan: Real ESP32-S3 Hardware & Volunteer Data Execution

Execute these steps in order once the two **ESP32-S3-DevKitC-1** boards arrive and human-subject/ethics checks are cleared.

---

## Step 1 — Flash Firmware & Verify Hardware Capabilities

1. Follow [esp32_s3_esp_csi_setup.md](esp32_s3_esp_csi_setup.md) using **ESP-IDF v5.5.x** (e.g., `v5.5.7`) to flash `csi_send` (TX) and `csi_recv` (RX) on the **same fixed 2.4 GHz channel** (e.g., Channel `6`) at `921600` baud.
2. Run the capability check against the receiver's COM port (replace `COM5` if different):
   ```powershell
   .\.venv\Scripts\python.exe scripts\check_hardware.py --port COM5 --baud 921600 --duration 5
   ```
3. **Expected output & record:** Terminal JSON reporting `available_ports`, measured `observed_rate_hz` (verify against `100 Hz` target), measured `subcarrier_count` (`expected_subcarriers`), `first_word` behavior, and raw phase check. Update `config/default_config.yaml` (`hardware.serial_port`, `hardware.expected_packet_rate_hz`, `hardware.expected_subcarriers`, `hardware.use_phase: false` unless phase is verified linear/stable).

---

## Step 2 — Collect & Validate Real Recordings (Zero Real Falls)

1. Follow every safety rule in [data_collection_protocol.md](data_collection_protocol.md) (crash mat, spotter, written consent, adult volunteers, pseudonymous IDs `P001`..`P003+`, `>= 2` rooms `room_a`, `room_b`, confusing activities included).
2. Create a validated session metadata manifest **before** each trial:
   ```powershell
   .\.venv\Scripts\python.exe scripts\create_recording_session.py `
     --session-id room_a_p001_walking_01 `
     --participant P001 `
     --environment room_a `
     --placement "desk_1m_corner" `
     --label walking `
     --channel 6
   ```
   **Expected output file:** `datasets/recordings/room_a_p001_walking_01.session.json` (`"ready_for_training": true`).
3. Record CSI frames using `ESP32SerialAdapter` + `AcquisitionSessionRunner` (`source_type="REAL"`), then validate and inspect each saved file:
   ```powershell
   .\.venv\Scripts\python.exe run.py replay datasets\recordings\room_a_p001_walking_01.jsonl --source-type REAL
   ```
   **Expected output:** `passed: true`, zero negative/NaN frame bursts beyond threshold, and documented packet loss/gaps. Do **not** mix 30-subchannel `.mat` public data with ESP32-S3 frames.

---

## Step 3 — Retrain Baseline on REAL Data With LOPO / LOEO Splits

1. Inspect raw-vs-processed movement preservation plots on the real recordings first by adapting `CSIPreprocessor` diagnostics into `evaluation/preprocessing/` HTML plots to verify sharp crash-mat movement transients survive filtering.
2. Load the validated `REAL` `SessionRecord` objects (strictly carrying `session_id`, `participant_id`, `environment_id`, `source_type="REAL"`), re-fit `CSIPreprocessor` scaling and `FeaturePipeline` selection **strictly on the training split**, and train calibrated `svm_rbf` and `random_forest` bundles via `backend.models.baseline.train_baseline_models` + `backend.models.artifacts.save_model_bundle` (targeting a new version, e.g., `trained_models/v0.2.0-esp32s3-real/`).
3. Run participant-separated (LOPO) and environment-separated (LOEO) evaluations via `backend.models.cross_eval.run_grouped_holdout_evaluation` on the `REAL` sessions (using `scripts/run_cross_eval_scaffolding.py` as the pattern).
4. **Expected output files:**
   - `trained_models/v0.2.0-esp32s3-real/model.joblib` + `manifest.json` + `metadata.json` (SHA-256 verified)
   - `evaluation/models/real_lopo_report.json` & `.md`
   - `evaluation/models/real_loeo_report.json` & `.md`

---

## Step 4 — Re-Tune Stage 1 & Stage 2 Thresholds on Validation Split Only

1. Partition the `REAL` continuous multi-activity recordings by **session/participant/environment** into a strict **threshold-selection validation subset** and a strictly disjoint **reporting held-out test subset**.
2. Call `select_thresholds_on_selection_streams` (`backend/verification/ablation.py`) on the validation recordings only (enabling `classifier_assisted` Stage 1 once `fall_like` exists in the REAL bundle), then run Stage 1-only vs Stage 1 + Stage 2 ablation on the held-out `REAL` test streams.
3. Update `verification.stage1`, `verification.stage2`, and calibrated decision boundaries in `config/default_config.yaml` (and record exact numbers in `evaluation/verification/real_ablation_report.md`).

---

## Step 5 — Update Active Dashboard Model & Reports

1. Start the API (`python run.py serve-api`) and Dashboard (`python run.py serve-dashboard`), sign in as `admin`, open **Models**, and switch to `v0.2.0-esp32s3-real` (verifies SHA-256 `manifest.json` and logs audit entry `model_switched`).
2. Update [performance_report.md](performance_report.md) and [../evaluation/final_report.md](../evaluation/final_report.md) replacing `PENDING` rows with measured `REAL` results (keeping `SIMULATED` and `PUBLIC DATASET` rows clearly separated, and retaining `no data` for any still-uncollected classes).
