# Wi-FiSense Baseline Evaluation Report (v0.1.0-zenodo7791532-baseline)

> **FALL DETECTION STATUS:** PENDING: No labelled fall data available. This report contains zero fall-detection accuracy, recall, or false alarm rate.
>
> **DATA SOURCE TYPE(S):** PUBLIC DATASET
>
> **SCOPE NOTE:** PIPELINE VERIFICATION, NOT ACTIVITY ACCURACY — Zenodo 7791532 walking, standing, and empty traces are three separate single-archive recordings without participant/session metadata, so a classifier may learn recording-session conditions rather than pure activity dynamics.

**Selected Baseline:** `svm_rbf`

Selected svm_rbf as the Phase 4 baseline because it achieved macro F1=0.7902 and balanced accuracy=0.7947 on 414 unseen test windows (6 sessions), with accepted-sample accuracy=0.8333 at rejection rate=0.2899, mean inference latency=16.268 ms/window (p95=21.467 ms), and serialized bundle size=1358483 bytes (compared to random_forest achieved macro F1=0.4571, mean latency=27.930 ms/window, size=2373147 bytes). Scope note: PIPELINE VERIFICATION, NOT ACTIVITY ACCURACY — Zenodo 7791532 walking, standing, and empty traces are three separate single-archive recordings without participant/session metadata, so a classifier may learn recording-session conditions rather than pure activity dynamics..

## Dataset Split Summary

- Train: **621** windows across **9** sessions
- Validation: **207** windows across **3** sessions
- Test (unseen): **414** windows across **6** sessions

## Model Comparison (Unseen Test Split)

| Model | Macro F1 | Balanced Acc | Raw Acc (95% Wilson CI) | Rejection Rate | Accepted Acc | Latency Mean / p95 (ms) | Throughput (win/s) | Model Size (bytes) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `random_forest` | 0.4571 | 0.5048 | 0.5048 (0.4568-0.5527) | 0.8961 | 0.6744 | 27.930 / 39.482 | 7425.8 | 2373147 |
| `svm_rbf` | 0.7902 | 0.7947 | 0.7947 (0.7532-0.8308) | 0.2899 | 0.8333 | 16.268 / 21.467 | 6745.4 | 1358483 |

## Per-Class Metrics — `random_forest`

| Class | Status | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `walking` | evaluated | 138 | 0.4237 | 0.9058 | 0.5774 |
| `sitting` | no data | no data | no data | no data | no data |
| `standing` | evaluated | 138 | 0.1667 | 0.0507 | 0.0778 |
| `lying_down` | no data | no data | no data | no data | no data |
| `other_normal` | no data | no data | no data | no data | no data |
| `fall_like` | no data | no data | no data | no data | no data |
| `unknown` | rejection_sink | 371 | no data | no data | no data |
| `empty` | evaluated | 138 | 1.0 | 0.558 | 0.7163 |

### Confusion Matrix (`random_forest`, rows=true, cols=predicted)

Labels: `empty`, `standing`, `walking`, `unknown`

```
[5, 0, 0, 133]
[0, 0, 14, 124]
[0, 0, 24, 114]
[0, 0, 0, 0]
```

**Repeated Session-Split Spread (3 repeats):** Accuracy = `0.6385 ± 0.1424`, Macro F1 = `0.6158 ± 0.1588`.

## Per-Class Metrics — `svm_rbf`

| Class | Status | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `walking` | evaluated | 138 | 0.6954 | 0.9928 | 0.8179 |
| `sitting` | no data | no data | no data | no data | no data |
| `standing` | evaluated | 138 | 0.8218 | 0.6014 | 0.6946 |
| `lying_down` | no data | no data | no data | no data | no data |
| `other_normal` | no data | no data | no data | no data | no data |
| `fall_like` | no data | no data | no data | no data | no data |
| `unknown` | rejection_sink | 120 | no data | no data | no data |
| `empty` | evaluated | 138 | 0.9397 | 0.7899 | 0.8583 |

### Confusion Matrix (`svm_rbf`, rows=true, cols=predicted)

Labels: `empty`, `standing`, `walking`, `unknown`

```
[103, 1, 3, 31]
[7, 68, 38, 25]
[0, 0, 74, 64]
[0, 0, 0, 0]
```

**Repeated Session-Split Spread (3 repeats):** Accuracy = `0.8003 ± 0.0387`, Macro F1 = `0.7858 ± 0.0526`.
