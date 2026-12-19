# Wi-FiSense Performance Report

> **REPORTING RULE:** Every number in this file was directly measured on this codebase and workspace hardware. Unexecuted hardware or human-trial evaluations are explicitly marked **PENDING** with reasons and are never estimated.

---

## 1. Software Performance on Windows 11 Laptop (CPU-Only)

Measured strictly as **software execution timing and memory consumption** — **NOT** fall-detection accuracy (`Windows-11-10.0.26300-SP0`, `Python 3.13.15`, `Intel64 Family 6 Model 186 Stepping 3`, `12` logical CPUs, no GPU). Workload: `30.0 s` (`3,000` frames at `100 Hz`, `30` subcarriers, `SIMULATED`) segmented into `57` sliding `3.0 s` windows (`1.0 s` stride) against active verified bundle `v0.1.0-zenodo7791532-baseline` (`svm_rbf`):

| Operation | Measured Timing / Memory | Context & Scope |
| --- | --- | --- |
| **Batch Preprocessing** (`CSIPreprocessor.process`, 3,000 frames) | `4,629.19 ms` total (`81.214 ms` amortized / window) | Hampel outlier removal, smoothing, uniform rate alignment, normalization, sliding windowing (`SIMULATED`). |
| **Batch Feature Extraction** (`CSIFeatureExtractor.extract_table`, 57 windows) | `4.824 ms / window` | 32 amplitude, spectral, subcarrier, PCA, and temporal features across `57` windows (`SIMULATED`). |
| **Single-Window Feature Extraction** (unbatched 1 window) | `11.955 ms` mean (`19.150 ms` p95) | Real-time single-window dispatch overhead. |
| **End-to-End Window → Classifier → Stage 1/2 → Decision** (excluding preprocessing) | `113.990 ms` mean (`153.706 ms` p95) | Per-window unbatched feature + `svm_rbf` inference + verification + confidence decision (`SIMULATED` + Zenodo bundle). |
| **Amortized Full Pipeline Latency** (Preprocessing + Window → Decision) | `195.204 ms / window` | Fits within the `1,000 ms` (`1.0 s`) sliding-window stride on CPU (`< 20%` of stride budget). |
| **Peak Python Traced Memory (`tracemalloc`)** | `26.81 MB` | Incremental Python object allocations during full `30 s` pipeline pass. |
| **Process Working Set RAM (Windows OS `WorkingSet64`)** | `171.60 MB` baseline → `203.98 MB` after full pipeline (`+32.38 MB`) | Baseline includes Python + FastAPI/NumPy/SciPy/scikit-learn imports. |

Additional feature-extraction measurements (`evaluation/features/phase3_summary.json`):
- **Zenodo `walking` (`PUBLIC DATASET`, 57 windows):** `281.427 ms` total (`4.9373 ms / window`).
- **HF ESP32 `CSI_DATA` (`PUBLIC DATASET`, 24 windows, 8 insufficient-quality):** `277.459 ms` total (`11.5608 ms / window`).

---

## 2. Model Verification Results (`PUBLIC DATASET` — Not Activity Accuracy)

- **Source Type:** `PUBLIC DATASET` — Zenodo `7791532` (`walking`, `standing`, `empty`; 30 subchannels `.mat`, CC BY 4.0).
- **Split Method:** Session-separated **before** overlapping windowing (`621` train / `207` val / `414` unseen test windows across `9` / `3` / `6` sessions). Features & scalers fitted strictly on train; rejection threshold tuned strictly on validation.
- **Classes With No Data:** `sitting`, `lying_down`, `other_normal`, `fall_like` = **`no data`**.
- **Limitation:** Separate recording sessions/conditions exist per class; numbers confirm **pipeline verification only, not activity recognition accuracy**.

| Model | Macro F1 | Balanced Acc | Raw Acc (95% Wilson CI) | Rejection Rate | Accepted Acc | Mean / p95 Inference (ms) | Bundle Size (bytes) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| **`svm_rbf` (Selected)** | `0.7902` | `0.7947` | `0.7947` (`0.7532–0.8308`) | `0.2899` | `0.8333` | `6.3088` / `8.3411` | `1,358,483` |
| `random_forest` | `0.4571` | `0.5048` | — | `0.8961` | `0.6744` | `13.2815` / `24.5823` | `2,373,147` |

- **3-Seed Split Spread:** `svm_rbf` Acc `0.8003 ± 0.0387`, Macro F1 `0.7858 ± 0.0526`; `random_forest` Acc `0.6385 ± 0.1424`.

---

## 3. Two-Stage Verification Ablation (`SIMULATED` & `PUBLIC DATASET` Replay)

- **Status:** *"Software behaviour verification on SIMULATED/replayed data. Real false-alarm reduction: PENDING."*
- **Threshold Isolation:** Selected strictly on `selection_seeds = [11, 12]`; evaluated strictly on disjoint `reporting_seeds = [101..105]`.
- **Active Stage 1 Rule:** `signal_only` (`classifier_assisted` path is untested on real falls).
- **Limitation:** Synthetic falls share the same spike-then-quiescence assumption used to construct Stage 1 + Stage 2 rules.

| Stream & Stage | Source Type | Hours | Events | Recall | False Alarms | False Alarms / Hr | Mean Delay (s) | Suppressed Duplicates |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Simulated — Stage 1 only | `SIMULATED` | `0.2500` | `10` | `0.600` | `10` | `40.00` | `1.288` | `163` |
| Simulated — Stage 1 + Stage 2 | `SIMULATED` | `0.2500` | `10` | `0.900` | `5` | `20.00` | `3.722` | `5` |
| Zenodo Walking+Standing — Stage 1 only | `PUBLIC DATASET` | `0.1395` | `0` | `N/A` | `14` | `100.36` | `N/A` | `484` |
| Zenodo Walking+Standing — Stage 1 + Stage 2 | `PUBLIC DATASET` | `0.1395` | `0` | `N/A` | `2` | `14.34` | `N/A` | `0` |

---

## 4. Cross-Environment / Cross-Participant Scaffolding (`SIMULATED` Only)

- **Source Type:** `SIMULATED` multi-room / multi-participant streams (`18` train / `18` val / `18` test windows across `6` / `6` / `6` sessions).
- **Limitation:** Software evaluation-runner verification only; proves zero leakage across held-out groups and report generation format.

| Mode | Holdout Group | Selected Model | Test Macro F1 | Test Balanced Acc | Rejection Rate |
| --- | --- | --- | ---: | ---: | ---: |
| LOEO | `room_c` | `svm_rbf` | `1.0000` | `1.0000` | `0.0556` |
| LOPO | `P_SIM_03` | `svm_rbf` | `1.0000` | `1.0000` | `0.1111` |

---

## 5. Phase 9-Lite — `PUBLIC DATASET` (`RS2002/WiFall`, Single Room, 10 People)

- **Source Type:** `PUBLIC DATASET` (`RS2002/WiFall`, `arXiv:2412.04783`), ESP32-S3, `52` subcarriers (`104` ints), Channel `12`, single meeting room, `10` people (`ID0`–`ID9`), `927` usable files (`2,107` windows at `2.0 s` / `0.5 s` stride; `2,103` quality-passing).
- **Important Scope Warning:** Strictly **NOT evidence of performance on the user's own ESP32-S3 boards, rooms, or unseen participants**. Significant confounds exist (`ID2` = `69%` of files with Day-1 vs Day-2 `+3.7 dB` RSSI separation on `fall`; `8/10` participants recorded `fall` sequentially at the end).
- **Splits:** 10-fold person-separated LOPO with 2 disjoint validation participants per fold (`session_baseline` normalization, zero file splitting). **LOEO across rooms remains PENDING (1 room only).**
- **Classes:** `fall -> fall_like` (`1040`), `jump -> other_normal` (`266`), `sit -> sitting` (`263`), `stand -> standing` (`265`), `walk -> walking` (`269`). Missing: `lying_down` = `no data`, `unknown` = `no data (rejection sink)`.

| Model | 10-Fold Acc (Mean ± SD) | 10-Fold Macro F1 (Mean ± SD) | Pooled OOF Acc (95% CI) | Pooled OOF Macro F1 | Pooled `fall_like` Recall | Pooled Non-Fall FPR | Rejection Rate | Mean / p95 Latency (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `random_forest` **(Selected)** | `0.5691 ± 0.0800` | `0.3994 ± 0.1458` | `0.5792` (`0.5579–0.6001`) | `0.4494` | `0.8221` | `0.3866` | `0.4394` | `13.0286 / 17.2874` |
| `svm_rbf` | `0.5606 ± 0.0530` | `0.3575 ± 0.0801` | `0.5730` (`0.5517–0.5940`) | `0.3780` | `0.9067` | `0.5927` | `0.3628` | `8.7132 / 12.1538` |

### Phase 9b Per-Person Headline, Same-Day `ID2` Control & Binary Class-Balanced LOPO (`PUBLIC DATASET`)

1. **Same-Day `ID2` Control (`2023-11-13` only: `320` `fall` / `709` windows vs `52` `stand` / `112` windows; session-separated 60/20/20 × 3 seeds; majority baseline = `0.8636`, balanced chance = `0.5000`):**

| Weighting | Model | 3-Seed Acc (Mean ± SD) | 3-Seed Balanced Acc | 3-Seed Macro F1 | `fall_like` Recall | `standing` FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `unweighted` | `random_forest` | `0.9353 ± 0.0105` | `0.7954 ± 0.0278` | `0.8458 ± 0.0243` | `0.9930 ± 0.0002` | `0.4020 ± 0.0553` |
| `unweighted` | `svm_rbf` | `0.9010 ± 0.0213` | `0.6825 ± 0.0722` | `0.7285 ± 0.0844` | `0.9907 ± 0.0038` | `0.6256 ± 0.1456` |
| `class_balanced` | `random_forest` | `0.9091 ± 0.0140` | `0.8159 ± 0.0574` | `0.8151 ± 0.0315` | `0.9482 ± 0.0140` | `0.3163 ± 0.1240` |
| `class_balanced` | `svm_rbf` | `0.8869 ± 0.0160` | `0.6693 ± 0.0362` | `0.7084 ± 0.0403` | `0.9764 ± 0.0044` | `0.6378 ± 0.0716` |

*Same-day RF survives above chance (`0.8159` balanced acc) while SVM shows high `standing` FPR (`0.6378`), and `ID2` `2023-11-13` falls remain sequentially ordered.*

2. **Headline Per-Person Summary (`ID2` Shown Separately & Excluded Row, Same LOPO Folds, Binary `class_weight="balanced"`, Untouched Test Windows):**

| Experiment & Cohort | Model | Accuracy | Balanced Acc | Macro F1 | `fall_like` Recall | Non-Fall FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5-Class LOPO — 9 people (excl. `ID2`) | `random_forest` | `0.5673 ± 0.0846` | `0.4480 ± 0.1428` | `0.3942 ± 0.1536` | `0.7778 ± 0.2696` | `0.3088 ± 0.2278` |
| 5-Class LOPO — `ID2` only (`1,426` win) | `random_forest` | `0.5849` | `0.4300` | `0.4458` | `0.8449` | `0.4240` |
| 5-Class LOPO — 9 people (excl. `ID2`) | `svm_rbf` | `0.5585 ± 0.0558` | `0.4055 ± 0.1009` | `0.3558 ± 0.0848` | `0.8430 ± 0.1818` | `0.4639 ± 0.2790` |
| 5-Class LOPO — `ID2` only (`1,426` win) | `svm_rbf` | `0.5799` | `0.3651` | `0.3723` | `0.9379` | `0.6541` |
| Binary Balanced LOPO — 10 people | `random_forest` | `0.7315 ± 0.1188` | `0.7333 ± 0.1171` | `0.7162 ± 0.1357` | `0.7093 ± 0.2906` | `0.2428 ± 0.1778` |
| Binary Balanced LOPO — 9 excl. `ID2` | `random_forest` | `0.7357 ± 0.1252` | `0.7376 ± 0.1234` | `0.7186 ± 0.1437` | `0.7122 ± 0.3080` | `0.2370 ± 0.1876` |
| Binary Balanced LOPO — `ID2` only | `random_forest` | `0.6942` | `0.6942` | `0.6942` | `0.6827` | `0.2943` |
| Binary Balanced LOPO — 10 people | `svm_rbf` | `0.7100 ± 0.1184` | `0.7118 ± 0.1167` | `0.6865 ± 0.1449` | `0.6780 ± 0.3105` | `0.2543 ± 0.2239` |
| Binary Balanced LOPO — 9 excl. `ID2` | `svm_rbf` | `0.7091 ± 0.1255` | `0.7112 ± 0.1238` | `0.6831 ± 0.1532` | `0.6760 ± 0.3293` | `0.2538 ± 0.2375` |
| Binary Balanced LOPO — `ID2` only | `svm_rbf` | `0.7181` | `0.7180` | `0.7179` | `0.6953` | `0.2594` |

Per-person `ID0`–`ID9` rows and pooled OOF tables: [../evaluation/models/wifall/wifall_phase9b_report.md](../evaluation/models/wifall/wifall_phase9b_report.md).

- **Stage 1/2 on WiFall `~3 s` clips (validation-tuned per fold):**
  - `Stage 1 (signal_only)`: window recall `0.4564 ± 0.2503` (FPR `0.3986`), file recall `0.6366 ± 0.2557` (FPR `0.5793`).
  - `Stage 1 (classifier_assisted)`: window recall `0.8010 ± 0.2100` (FPR `0.4053`), file recall `0.8659 ± 0.1744` (FPR `0.4841`).
  - `Stage 2`: default `follow_window_count=5` resolves to `UNCERTAIN` (`384`/`649` files) on ~3 s clips shorter than the `4.5 s` horizon; `follow_window_count=1` reduces file FPR to `0.0504` (`signal_only`) / `0.0622` (`classifier_assisted`) at `0.2581` / `0.3672` file recall. **Detection delay & false alarms/hr: PENDING for REAL continuous recordings.**
- **Controlled Model Switching:** Verified switching to `v0.2.0-wifall-public-lopo` (`sha256_verified=True`) and rolling back to `v0.1.0-zenodo7791532-baseline` via FastAPI with `"Pipeline verification model, not validated for fall detection"` retained (no `REAL` unseen evaluation yet). Full tables: [../evaluation/models/wifall/wifall_lopo_report.md](../evaluation/models/wifall/wifall_lopo_report.md).

---

## 6. Required Evaluations Marked PENDING

| Required Evaluation | Status | Reason / Blocking Prerequisite |
| --- | --- | --- |
| Live ESP32-S3 packet rate (100 Hz target), subcarrier count & phase stability | **PENDING** | 2 × ESP32-S3-DevKitC-1 boards have not yet arrived / connected to Windows COM ports. |
| Real-hardware fall-like vs normal activity classification (Precision, Recall, F1, Confusion Matrix) | **PENDING** | Zero `REAL` recordings exist; WiFall is a single-room `PUBLIC DATASET` with `~3 s` clip confounds and cannot validate the user's own hardware. |
| Confusing-activity resistance on real data (fast sit, bend, object drop, second person/pet) | **PENDING** | Requires safe supervised human demonstrations recorded per `documentation/data_collection_protocol.md`. |
| Continuous real recording metrics (event-level recall, false alarms/hr, detection delay) | **PENDING** | Requires real multi-activity continuous streams on ESP32-S3 hardware (WiFall has ~3 s file labels only). |
| Real participant-separated (LOPO) generalization (`>= 3` volunteers on REAL hardware) | **PENDING** | Requires consented trials across `>= 3` participants on real hardware. |
| Real environment-separated (LOEO), furniture & device placement sensitivity (`>= 2` rooms) | **PENDING** | WiFall has 1 meeting room only; requires `REAL` trials across `>= 2` rooms. |
| Deep-learning CSI comparison (CNN / LSTM / CNN-LSTM), phase features, external notifications | **PENDING** | Deferred until real baseline fall data exists (`documentation/future_work.md`, `documentation/phase9_real_data_plan.md`). |
