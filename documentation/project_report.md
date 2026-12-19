# Wi-FiSense Project Report

> **RESEARCH PROTOTYPE DISCLAIMER:** Wi-FiSense is a privacy-preserving indoor Wi-Fi Channel State Information (CSI) sensing research prototype. **It is NOT a medical or emergency device.** Every detection represents a *"Suspected fall: human check required"* and never infers injury, unconsciousness, or a medical condition. **Real fall detection accuracy is PENDING** because zero real or public fall CSI data is currently available.

---

## 1. Problem & Objectives

Elderly and solo-occupant indoor fall monitoring commonly depends on wearable pendants (which require charging and compliance) or cameras (which invade bedroom/bathroom privacy). Wi-FiSense investigates whether variations in indoor 2.4 GHz Wi-Fi CSI subcarrier amplitudes—captured without cameras, microphones, or wearables—can distinguish normal indoor motion from sharp transient fall-like events locally on a consumer CPU laptop.

Primary objectives:
1. Build an end-to-end, modular, CPU-only Python software stack covering hardware adapters, acquisition validation, preprocessing, feature extraction, leakage-free evaluation, classical ML baselines, two-stage temporal verification, SQLite persistence, and a local dashboard.
2. Enforce strict scientific honesty: separate **`REAL`**, **`PUBLIC DATASET`**, and **`SIMULATED`** provenance across files, database rows, APIs, and UI badges; reject uncertain inputs instead of forcing predictions; never cite synthetic or session-confounded benchmarks as fall accuracy.
3. Prepare reproducible hardware flashing, consent, and data-collection workflows so real ESP32-S3 volunteer trials can drop straight into the verified pipeline once hardware arrives.

---

## 2. System Design

Wi-FiSense isolates the processing pipeline inside a FastAPI service (`backend/`) backed by a 12-table SQLite database (`datasets/wifisense.db`), with Streamlit (`frontend/`) operating strictly as an authenticated thin HTTP client (`documentation/architecture.md`):

`Hardware Adapter (ESP32 Serial / File Playback / Simulator)` → `Acquisition & Validator` → `Preprocessing & Sliding Windows` → `32-Feature Extractor` → `SHA-256 Verified Classifier (SVM-RBF)` → `Stage 1 Candidate Detector` → `Stage 2 Multi-Window Verifier` → `Confidence & Decision Engine` → `Alert Manager` → `SQLite + RBAC FastAPI + Streamlit Dashboard`

Key architectural choices (`documentation/tech_stack.md`) favor small CPU models (`scikit-learn` `svm_rbf` / `random_forest`), deterministic signal processing (`NumPy` / `SciPy`), per-session/participant/environment splitting **prior** to sliding-window creation, and explicit rejection (`unknown` / `"insufficient signal quality"`) when inputs fall outside calibrated distributions or signal-quality bounds.

---

## 3. Implementation Summary by Phase

| Phase | Implemented Work | Key Outputs |
| --- | --- | --- |
| **0–1** | Environment audit, `.venv` setup (Python 3.13.15), repo layout, `ESP32SerialAdapter`, `FilePlaybackAdapter`, `SimulatedCSIAdapter`, validator (packet loss, gaps, invalid samples, disconnects), and `scripts/check_hardware.py`. | `backend/hardware/`, `backend/acquisition/`, `documentation/esp32_s3_esp_csi_setup.md` |
| **2** | Configurable preprocessing (`config/default_config.yaml`): invalid drop, bounded short-gap interpolation, uniform rate alignment, Hampel outliers, light low-pass filtering, train/baseline-only normalization, disabled phase sanitization (`PENDING`), 3 s windows + quality scores, and Plotly HTML raw-vs-processed comparisons. | `backend/preprocessing/`, `evaluation/preprocessing/` |
| **3** | 32 vectorized features (`documentation/features.md`), leakage-free session/participant/environment splitters (`backend/features/splitter.py`), and train-only feature selector. | `backend/features/`, `evaluation/features/` |
| **4** | Calibrated `svm_rbf` and `random_forest` baselines on Zenodo `7791532`, unknown/OOD rejection threshold tuning on validation split, and SHA-256 `manifest.json` bundle verification (`trained_models/`). | `backend/models/`, `evaluation/models/baseline_evaluation.md` |
| **5** | Stage 1 candidate rules (`signal_only` + untested `classifier_assisted` path), Stage 2 temporal consistency + disconnect handling (`UNCERTAIN`), 4-tier confidence engine, alert manager (`"Suspected fall: human check required"`), duplicate suppression, and threshold-separated ablation. | `backend/verification/`, `backend/alerts/`, `documentation/verification.md`, `evaluation/verification/` |
| **6–7** | 12-table SQLite repository (`utc` timestamps, backups, retention purge, participant delete), FastAPI RBAC (`admin`/`reviewer`/`viewer`), Argon2id passwords, expiring HMAC tokens, login lockout, CORS/headers/size guards, XSS/SQLi safety, live 7-page Streamlit UI verification, LOEO/LOPO scaffolding, and supervised volunteer protocol + consent templates. | `backend/database/`, `backend/api/`, `frontend/`, `documentation/security_privacy.md`, `documentation/data_collection_protocol.md` |
| **8** | Token secret fail-closed enforcement outside `WIFISENSE_DEV_MODE=true`, full documentation suite, verified literature comparison (`documentation/research_comparison.md`), fresh-install verification from `README.md`, `pip-audit`, and release tag `v0.1.0-prototype`. | `README.md`, `documentation/*.md`, `evaluation/final_report.md` |

---

## 4. Testing & Results So Far

- **Automated Verification (`pytest`):** All unit, leakage, security/RBAC, acquisition, preprocessing, baseline model, verification, replay-demo, and cross-eval scaffolding tests pass on CPU (`tests/`).
- **Dependency Audit (`pip-audit`):** Zero known vulnerabilities in pinned `requirements.txt`.
- **Measured Pipeline Results (Non-Fall Verification Only):**
  - `PUBLIC DATASET` — Zenodo `7791532` (`walking`, `standing`, `empty`, 30 subchannels, session-separated `621/207/414` windows): `svm_rbf` achieved `0.7902` Macro F1 (`0.7947` raw/balanced accuracy) and was selected over `random_forest` (`0.4571` Macro F1). **Labelled strictly as `"Pipeline verification, not activity accuracy"`** because classes originate from separate recording files/conditions.
  - `PUBLIC DATASET` — Hugging Face `ilyakolosov/WIFI-CSI-Dataset` (`label_00..03`, 64-subcarrier ESP32 CSI): `24` windows checked (`8` flagged insufficient quality due to irregular `23–28 Hz` timing); used strictly for wire-format and quality-gating verification.
  - `SIMULATED` — Two-stage ablation (`reporting_seeds=[101..105]` vs disjoint `selection_seeds=[11,12]`): Stage 1+2 raised simulated event recall from `0.600` to `0.900` and halved simulated false alarms (`40.00/hr` → `20.00/hr`). On Zenodo walking+standing replay (`0.1395 h`), false alarms dropped from `100.36/hr` (`Stage 1`) to `14.34/hr` (`Stage 1+2`). **Real false-alarm reduction: PENDING.**
- **Detailed numbers and laptop timing:** See `evaluation/final_report.md` and `documentation/performance_report.md`.

---

## 5. Limitations, Ethics & Privacy

1. **No real fall data & no connected ESP32-S3 boards yet:** Hardware metrics (packet rate, subcarrier count, phase stability) and every real fall-classification metric remain **PENDING**.
2. **Circular simulated-ablation caveat:** Synthetic fall streams encode the same physical heuristic (sharp amplitude transient + low post-event variance) checked by Stage 1/2, so synthetic scores do not generalize to real homes.
3. **Conflicting hardware profiles never mixed:** 30-subchannel `.mat` public traces and 64-subcarrier ESP32 logs are isolated.
4. **Privacy & Consent:** Zero cameras or microphones; pseudonymous participant IDs (`P001`), safe supervised crash-mat movements only (no real dangerous falls), explicit written participant information/consent template (`documentation/data_collection_protocol.md`), retention purges, and participant deletion controls (`documentation/security_privacy.md`). Institutional ethics/IRB approval must be checked before recruiting volunteers.
5. **Local security boundary:** Prototype runs over localhost HTTP (`127.0.0.1`) unless placed behind TLS; do not expose directly to untrusted networks.

---

## 6. Future Work

Follow `documentation/phase9_real_data_plan.md` once the two ESP32-S3-DevKitC-1 boards arrive, and defer PyTorch CNN/LSTM models and domain adaptation (`documentation/future_work.md`) until real multi-participant, multi-room fall data provides a verified classical baseline to beat.
