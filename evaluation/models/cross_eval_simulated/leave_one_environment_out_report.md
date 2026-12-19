# Wi-FiSense Baseline Evaluation Report (v0-sim-loeo)

> **FALL DETECTION STATUS:** PENDING: No labelled fall data available. This report contains zero fall-detection accuracy, recall, or false alarm rate.
>
> **DATA SOURCE TYPE(S):** SIMULATED
>
> **SCOPE NOTE:** Cross-group evaluation (leave_one_environment_out, holdout=room_c); source_type=SIMULATED. SIMULATED software scaffolding verification only — never report as real accuracy.

**Selected Baseline:** `svm_rbf`

Selected svm_rbf as the Phase 4 baseline because it achieved macro F1=1.0000 and balanced accuracy=1.0000 on 18 unseen test windows (6 sessions), with accepted-sample accuracy=1.0 at rejection rate=0.0556, mean inference latency=5.192 ms/window (p95=7.432 ms), and serialized bundle size=N/A bytes (compared to random_forest achieved macro F1=1.0000, mean latency=5.325 ms/window, size=N/A bytes). Scope note: Cross-group evaluation (leave_one_environment_out, holdout=room_c); source_type=SIMULATED. SIMULATED software scaffolding verification only — never report as real accuracy..

## Dataset Split Summary

- Train: **18** windows across **6** sessions
- Validation: **18** windows across **6** sessions
- Test (unseen): **18** windows across **6** sessions

## Model Comparison (Unseen Test Split)

| Model | Macro F1 | Balanced Acc | Raw Acc (95% Wilson CI) | Rejection Rate | Accepted Acc | Latency Mean / p95 (ms) | Throughput (win/s) | Model Size (bytes) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `random_forest` | 1.0000 | 1.0000 | 1.0000 (0.8241-1.0000) | 0.0556 | 1.0000 | 5.325 / 7.625 | 1918.8 | N/A |
| `svm_rbf` | 1.0000 | 1.0000 | 1.0000 (0.8241-1.0000) | 0.0556 | 1.0000 | 5.192 / 7.432 | 2389.4 | N/A |

## Per-Class Metrics — `random_forest`

| Class | Status | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `walking` | evaluated | 9 | 1.0 | 1.0 | 1.0 |
| `sitting` | evaluated | 9 | 1.0 | 1.0 | 1.0 |
| `standing` | no data | no data | no data | no data | no data |
| `lying_down` | no data | no data | no data | no data | no data |
| `other_normal` | no data | no data | no data | no data | no data |
| `fall_like` | no data | no data | no data | no data | no data |
| `unknown` | rejection_sink | 1 | no data | no data | no data |

### Confusion Matrix (`random_forest`, rows=true, cols=predicted)

Labels: `sitting`, `walking`, `unknown`

```
[8, 0, 1]
[0, 9, 0]
[0, 0, 0]
```

## Per-Class Metrics — `svm_rbf`

| Class | Status | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `walking` | evaluated | 9 | 1.0 | 1.0 | 1.0 |
| `sitting` | evaluated | 9 | 1.0 | 1.0 | 1.0 |
| `standing` | no data | no data | no data | no data | no data |
| `lying_down` | no data | no data | no data | no data | no data |
| `other_normal` | no data | no data | no data | no data | no data |
| `fall_like` | no data | no data | no data | no data | no data |
| `unknown` | rejection_sink | 1 | no data | no data | no data |

### Confusion Matrix (`svm_rbf`, rows=true, cols=predicted)

Labels: `sitting`, `walking`, `unknown`

```
[8, 0, 1]
[0, 9, 0]
[0, 0, 0]
```
