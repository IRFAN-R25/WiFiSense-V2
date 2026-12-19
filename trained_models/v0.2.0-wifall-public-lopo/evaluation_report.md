# Wi-FiSense Baseline Evaluation Report (v0.2.0-wifall-public-lopo)

> **FALL DETECTION STATUS:** PENDING: No labelled fall data available. This report contains zero fall-detection accuracy, recall, or false alarm rate.
>
> **DATA SOURCE TYPE(S):** PUBLIC DATASET
>
> **SCOPE NOTE:** PUBLIC DATASET (WiFall: RS2002/WiFall, ESP32-S3 52 subcarriers, single meeting room, 10 people ID0-ID9). NOT evidence of performance on user's own ESP32-S3 boards, rooms, or unseen environments. REAL hardware & continuous fall-detection results remain PENDING.

**Selected Baseline:** `random_forest`

Selected random_forest as the Phase 4 baseline because it achieved macro F1=0.5045 and balanced accuracy=0.5149 on 75 unseen test windows (32 sessions), with accepted-sample accuracy=0.7647 at rejection rate=0.3200, mean inference latency=15.526 ms/window (p95=19.268 ms), and serialized bundle size=N/A bytes (compared to svm_rbf achieved macro F1=0.4296, mean latency=12.002 ms/window, size=N/A bytes). Scope note: PUBLIC DATASET (WiFall: RS2002/WiFall, ESP32-S3 52 subcarriers, single meeting room, 10 people ID0-ID9). NOT evidence of performance on user's own ESP32-S3 boards, rooms, or unseen environments. REAL hardware & continuous fall-detection results remain PENDING..

## Dataset Split Summary

- Train: **526** windows across **223** sessions
- Validation: **1502** windows across **672** sessions
- Test (unseen): **75** windows across **32** sessions

## Model Comparison (Unseen Test Split)

| Model | Macro F1 | Balanced Acc | Raw Acc (95% Wilson CI) | Rejection Rate | Accepted Acc | Latency Mean / p95 (ms) | Throughput (win/s) | Model Size (bytes) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `random_forest` | 0.5045 | 0.5149 | 0.6667 (0.5542-0.7629) | 0.3200 | 0.7647 | 15.526 / 19.268 | 2414.8 | N/A |
| `svm_rbf` | 0.4296 | 0.4409 | 0.5867 (0.4737-0.6912) | 0.5467 | 0.7647 | 12.002 / 16.065 | 2764.2 | N/A |

## Per-Class Metrics — `random_forest`

| Class | Status | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `walking` | evaluated | 9 | 0.7143 | 0.5556 | 0.625 |
| `sitting` | evaluated | 9 | 0.0 | 0.0 | 0.0 |
| `standing` | evaluated | 10 | 0.5833 | 0.7 | 0.6364 |
| `lying_down` | no data | no data | no data | no data | no data |
| `other_normal` | evaluated | 10 | 0.5714 | 0.4 | 0.4706 |
| `fall_like` | evaluated | 37 | 0.6939 | 0.9189 | 0.7907 |
| `unknown` | rejection_sink | 24 | no data | no data | no data |

### Confusion Matrix (`random_forest`, rows=true, cols=predicted)

Labels: `fall_like`, `other_normal`, `sitting`, `standing`, `walking`, `unknown`

```
[33, 0, 0, 0, 0, 4]
[4, 1, 0, 0, 0, 5]
[6, 0, 0, 0, 0, 3]
[1, 0, 0, 2, 0, 7]
[0, 0, 0, 1, 3, 5]
[0, 0, 0, 0, 0, 0]
```

## Per-Class Metrics — `svm_rbf`

| Class | Status | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `walking` | evaluated | 9 | 0.6667 | 0.6667 | 0.6667 |
| `sitting` | evaluated | 9 | 0.0 | 0.0 | 0.0 |
| `standing` | evaluated | 10 | 0.5 | 0.4 | 0.4444 |
| `lying_down` | no data | no data | no data | no data | no data |
| `other_normal` | evaluated | 10 | 0.3333 | 0.3 | 0.3158 |
| `fall_like` | evaluated | 37 | 0.6327 | 0.8378 | 0.7209 |
| `unknown` | rejection_sink | 41 | no data | no data | no data |

### Confusion Matrix (`svm_rbf`, rows=true, cols=predicted)

Labels: `fall_like`, `other_normal`, `sitting`, `standing`, `walking`, `unknown`

```
[26, 0, 0, 0, 0, 11]
[1, 0, 0, 0, 0, 9]
[6, 0, 0, 0, 0, 3]
[1, 0, 0, 0, 0, 9]
[0, 0, 0, 0, 0, 9]
[0, 0, 0, 0, 0, 0]
```
