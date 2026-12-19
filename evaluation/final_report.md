# Wi-FiSense Consolidated Evaluation Report (Through Phase 7)

> **FALL DETECTION STATUS:** **PENDING** — No labelled real or public fall data has been collected or acquired. Zero fall-detection accuracy, recall, or real-world false-alarm figures exist in this report.
>
> **PUBLIC DATASET SCOPE:** All `PUBLIC DATASET` numbers (Zenodo `7791532` and Hugging Face `ai-sensor/wifi-csi-har`) represent **pipeline verification, not activity accuracy** or hardware validation for the user's ESP32-S3 setup.
>
> **VERIFICATION ABLATION SCOPE:** All Stage 1 vs Stage 1 + Stage 2 numbers carry the status: *"Software behaviour verification on SIMULATED/replayed data. Real false-alarm reduction: PENDING."*

---

## 1. Hardware & Data Inventory

| Item / Source | Source Label | Hardware / Format | Dataset Size | Current Status |
| --- | --- | --- | --- | --- |
| 2 × ESP32-S3-DevKitC-1 (`esp-csi`) | `REAL` | 2.4 GHz USB serial CSI | 0 recordings | **PENDING** (boards not connected; packet rate, subcarrier length, and phase stability untested) |
| Real volunteer supervised trials | `REAL` | 2 rooms, >=3 participants | 0 sessions | **PENDING** (protocol & consent templates ready in `documentation/data_collection_protocol.md`) |
| Zenodo `7791532` (`walking`, `standing`, `empty`) | `PUBLIC DATASET` | 30 subchannels (`.mat`), CC BY 4.0 | 18 sessions (`1,242` valid 3 s windows after split) | Used strictly for pipeline verification (`standing`/`empty`/`walking` appear recorded across separate files/conditions) |
| Hugging Face `ai-sensor/wifi-csi-har` (`label_00`..`label_03`) | `PUBLIC DATASET` | 64-subcarrier ESP32 `CSI_DATA` CSV, CC BY 4.0 | Sample subset (`24` windows; `8` flagged insufficient quality due to irregular `23–28 Hz` timing) | Format & irregular-rate quality verification only (unmapped labels, never mixed with 30-subcarrier Zenodo data) |
| Synthetic CSI stream generator | `SIMULATED` | 52-subcarrier `100 Hz` configurable stream | Generated deterministically per seed | Software, leakage, verification logic, and LOEO/LOPO scaffolding tests only |

---

## 2. Phase 2 — Preprocessing & Movement Preservation

Configuration: `config/default_config.yaml` (Hampel outlier filter, Savitzky-Golay/moving-median light smoothing, uniform resampling, per-subcarrier baseline/train normalization, `3.0 s` windows, `1.0 s` stride, phase sanitization **DISABLED / PENDING**).

| Segment | Source Type | Energy Ratio | Variance Ratio | Peak-to-Peak Ratio | Subcarrier Corr | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `fall_like` | `SIMULATED` | `0.9963` | `0.9840` | `0.9472` | — | Pass (software check) |
| `walking` | `SIMULATED` | `0.9842` | `0.9487` | `0.8456` | — | Pass (software check) |
| `zenodo_7791532_walking` | `PUBLIC DATASET` | `0.9604` | `0.8712` | `0.9927` | — | Pass (pipeline check) |
| `hf_esp32_router_csi` | `PUBLIC DATASET` | `0.9828` | `0.9859` | `0.9740` | `0.9988` | Pass (pipeline check) |

Output plots: HTML raw-vs-processed comparisons saved under `evaluation/preprocessing/` (git-ignored when large; e.g. large Plotly HTML files `> 20 MB` are excluded from the Streamlit dashboard).

---

## 3. Phase 3 — Feature Extraction & Leakage-Free Splitting

- **Amplitude / Spectral / Subcarrier Features:** 32 deterministic features (`documentation/features.md`). Phase features: **PENDING** (disabled).
- **Zenodo `walking` extraction speed (`PUBLIC DATASET`):** `57` windows in `281.427 ms` (`4.9373 ms/window`).
- **HF ESP32 extraction speed (`PUBLIC DATASET`):** `24` windows (`8` marked insufficient quality) in `277.459 ms` (`11.5608 ms/window`).
- **Simulated LOPO selection check (`SIMULATED`):** `16` windows in `180.829 ms` (`11.3018 ms/window`), `22` features kept after train-only variance/correlation/importance filtering.
- **Leakage invariants:** Automated unit tests confirm session-level separation, participant-level separation, environment-level separation, zero cross-split window time overlap, and failure on deliberately leaky splits.

---

## 4. Phase 4 — Baseline Classifier Verification

- **Source:** `PUBLIC DATASET` — Zenodo `7791532` (`walking`, `standing`, `empty` only; 30-subchannel `.mat`, never mixed with 64-subcarrier ESP32).
- **Interpretation guard:** **Pipeline verification, not activity accuracy.** Because recording sessions/conditions differ per class, classifiers may separate recording condition/session rather than true human posture.
- **Dataset Split (Session-separated prior to windowing):**
  - Train: `621` windows across `9` sessions
  - Validation: `207` windows across `3` sessions (used for confidence calibration / rejection threshold selection)
  - Test (unseen sessions): `414` windows across `6` sessions
- **Active Classes vs Missing Classes:**
  - Evaluated: `walking`, `standing`, `empty` (auxiliary background condition)
  - `sitting`, `lying_down`, `other_normal`, `fall_like`: **`no data`** (never reported as zero scores)

| Model | Macro F1 | Balanced Acc | Raw Acc (95% Wilson CI) | Rejection Rate | Accepted Acc | Mean / p95 Latency (ms) | Bundle Size (bytes) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| `svm_rbf` **(Selected)** | `0.7902` | `0.7947` | `0.7947` (`0.7532–0.8308`) | `0.2899` | `0.8333` | `6.3088` / `8.3411` | `1,358,483` |
| `random_forest` | `0.4571` | `0.5048` | — | `0.8961` | `0.6744` | `13.2815` / `24.5823` | `2,373,147` |

- **3-seed repeated split spread (`svm_rbf`):** Accuracy `0.8003 ± 0.0387`, Macro F1 `0.7858 ± 0.0526` (`random_forest` Accuracy `0.6385 ± 0.1424`).
- **Bundle Integrity:** SHA-256 manifest verification enforced on load (`trained_models/`); tampered artifacts are refused, and untrusted pickle loading is forbidden.

---

## 5. Phase 5 — Two-Stage Verification Ablation & Replay

- **Status statement:** *Software behaviour verification on SIMULATED/replayed data. Real false-alarm reduction: PENDING.*
- **Selection vs Reporting Separation:** Thresholds selected strictly on `selection_seeds = [11, 12]` (`min_peak_change_rate=55.0`, `max_post_to_pre_ratio=0.75`, `max_post_event_activity=0.25`, `min_post_reduction_ratio=0.35`, `min_consistent_windows=2.0`) and evaluated strictly on disjoint `reporting_seeds = [101, 102, 103, 104, 105]`.
- **Active Stage 1 Rule:** `signal_only` (`classifier_assisted` implemented behind flag, **untested on real falls**).

| Stream / Configuration | Source Type | Hours | Events | Detected | Event Recall | False Alarms | False Alarms / Hr | Mean Delay (s) | Suppressed Duplicates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simulated Stream — Stage 1 only | `SIMULATED` | `0.2500` | `10` | `6` | `0.600` | `10` | `40.00` | `1.288` | `163` |
| Simulated Stream — Stage 1 + Stage 2 | `SIMULATED` | `0.2500` | `10` | `9` | `0.900` | `5` | `20.00` | `3.722` | `5` |
| Zenodo Walking+Standing Replay — Stage 1 only | `PUBLIC DATASET` | `0.1395` | `0` | `0` | `N/A` (0 events) | `14` | `100.36` | `N/A` | `484` |
| Zenodo Walking+Standing Replay — Stage 1 + Stage 2 | `PUBLIC DATASET` | `0.1395` | `0` | `0` | `N/A` (0 events) | `2` | `14.34` | `N/A` | `0` |

> **Important disclaimer:** Simulated fall-like streams were generated using the same physical assumptions (sharp amplitude spike followed by quiescence) used to design Stage 1 + Stage 2. Simulated results verify software logic only and cannot be generalised to human falls. Confidence categories (`low`, `moderate`, `high`, `insufficient signal quality`) do not represent the probability that a fall occurred.

---

## 6. Phase 7 — Cross-Environment & Cross-Participant Scaffolding (`SIMULATED` Only)

Runners implemented in `backend/models/cross_eval.py` and executed via `scripts/run_cross_eval_scaffolding.py` (`evaluation/models/cross_eval_simulated/`). **No real cross-environment claim is made.** Per-session baseline normalization is the only environment-robustness mechanism currently implemented (`domain adaptation`: deferred / not implemented).

| Evaluation Mode | Source Type | Holdout Group | Train / Val / Test (Windows / Sessions) | Selected Model | Macro F1 (Test) | Balanced Acc (Test) | Rejection Rate | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Leave-One-Environment-Out (LOEO) | `SIMULATED` | `room_c` | `18/6`, `18/6`, `18/6` | `svm_rbf` | `1.0000` | `1.0000` | `0.0556` | Software pipeline test only |
| Leave-One-Participant-Out (LOPO) | `SIMULATED` | `P_SIM_03` | `18/6`, `18/6`, `18/6` | `svm_rbf` | `1.0000` | `1.0000` | `0.1111` | Software pipeline test only |

---

## 7. Required Test Matrix (Specification Sections 4, 5, 7, 8 — referenced as "section 15" in prompt)

*(Note: The specification text provided to the agent is numbered Sections 1–9; every required evaluation and test category from Sections 4, 5, 7, and 8 is tracked below.)*

| Required Test / Check Category | Status | Evidence / Reason |
| --- | --- | --- |
| Unit tests: hardware adapters, ESP-CSI parser, acquisition & validator | **DONE** | `tests/test_hardware_adapters.py`, `tests/test_acquisition_validation.py`, `tests/test_check_hardware.py` |
| Unit tests: preprocessing filters, Hampel outliers, quality flags, determinism | **DONE** | `tests/test_preprocessing.py` |
| Unit tests: feature extraction speed, quality skip/mark, determinism | **DONE** | `tests/test_features_and_splitting.py` |
| Data leakage tests (session, participant, environment, overlap, leaky-split fail) | **DONE** | `tests/test_features_and_splitting.py` |
| Model artifact verification (reproducibility, OOD rejection, SHA-256 tamper refusal, hand-checked metrics) | **DONE** | `tests/test_baseline_models.py` |
| Verification, confidence calibration & alert manager tests (cooldown, duplicate suppression, wording, disconnect) | **DONE** | `tests/test_verification_and_alerts.py` |
| Integration tests: SQLite 12 tables, FastAPI E2E replay, alert review, real-vs-replay FA separation | **DONE** | `tests/test_database_api_dashboard.py`, `scripts/run_replay_demo.py` |
| Security tests: Argon2id auth, expiring tokens, RBAC (`admin`/`reviewer`/`viewer`), login rate limit/lockout, headers, strict CORS, upload traversal/size/content checks, SQLi, XSS escaping, retention dry-run/purge, participant deletion, audit logging, `pip-audit` | **DONE** | `tests/test_security_and_phase7.py`, `pip-audit` (`No known vulnerabilities found`) |
| Dashboard live verification (all 7 pages rendered in empty + replay states) | **DONE** | Live FastAPI + Streamlit browser verification in Phase 7 (Overview, Live, Alerts, Analytics, Dataset, Models, Settings) |
| Cross-environment / cross-participant runner scaffolding | **DONE** | Verified on `SIMULATED` data (`evaluation/models/cross_eval_simulated/`); real-data execution **PENDING** |
| Recording protocol & session metadata validator script | **DONE** | `documentation/data_collection_protocol.md`, `scripts/create_recording_session.py` |
| Live ESP32-S3 hardware capability, packet rate (100 Hz check), subcarrier count & phase stability | **PENDING** | Physical 2 × ESP32-S3-DevKitC-1 boards have not yet arrived / been connected |
| Real fall-like vs normal activity classification metrics (Precision, Recall, F1, Confusion Matrix) | **PENDING** | No real or public fall-like CSI dataset available yet; `fall_like`, `sitting`, `lying_down`, `other_normal` are `no data` |
| Real continuous-stream evaluation (event-level recall, false alarms/hour, detection delay) | **PENDING** | Requires real multi-activity continuous recordings; Stage 2 real false-alarm reduction cannot be measured on synthetic streams |
| Confusing activities real-data test (fast sit, lie down, bend, object drop, second person/pet) | **PENDING** | Requires real volunteer recordings following `documentation/data_collection_protocol.md` |
| Real participant-separated (LOPO) generalization test (>=3 volunteers) | **PENDING** | Requires >=3 consenting adult participants recorded on real ESP32-S3 hardware |
| Real environment-separated (LOEO), furniture change & receiver-placement change tests (>=2 rooms) | **PENDING** | Requires >=2 rooms recorded on real hardware |
| Extended DL models (`CNN`/`LSTM`/`CNN-LSTM`), phase features, multi-receiver, AoA, domain adaptation, external alerts | **PENDING** | Deferred per Phase 7 scope until real baseline fall data exists (`documentation/future_work.md`) |
| Fresh-install verification end-to-end from README | **PENDING** | Scheduled for Phase 8 |

---

## 8. Plain-Language Limitations

1. **No real fall data:** No human fall or simulated human crash-mat fall CSI recordings exist yet. All fall-like streams are synthetic or heuristic checks (`SIMULATED`).
2. **No real hardware data:** Packet rate stability, effective subcarrier count, and phase reliability on the two ESP32-S3-DevKitC-1 boards remain **PENDING** physical arrival and serial verification.
3. **Zenodo `7791532` results are not activity accuracy:** Recording conditions across Zenodo classes (`walking`, `standing`, `empty`) differ across files; therefore the `0.7902` Macro F1 on `svm_rbf` proves software pipeline integrity on 30-subchannel `.mat` data, not real activity recognition accuracy.
4. **Simulated detection results are not generalisable:** Because Stage 1 and Stage 2 thresholds respond to transient amplitude spikes followed by low variance—the exact signature synthesized by the test generator—ablation numbers cannot predict false-alarm rates or sensitivity in real homes.
5. **Not a medical or life-safety device:** Detections mean `"Suspected fall: human check required"`. Wi-Fi CSI cannot measure injury, consciousness, posture risk, or medical emergencies, and relies on single-machine local prototype infrastructure without TLS unless externally terminated.
