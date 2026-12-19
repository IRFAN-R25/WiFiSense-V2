# Wi-FiSense Baseline Evaluation Report (v0-sim-lopo)

> **FALL DETECTION STATUS:** PENDING: No labelled fall data available. This report contains zero fall-detection accuracy, recall, or false alarm rate.
>
> **DATA SOURCE TYPE(S):** SIMULATED
>
> **SCOPE NOTE:** Cross-group evaluation (leave_one_participant_out, holdout=P_SIM_03); source_type=SIMULATED. SIMULATED software scaffolding verification only — never report as real accuracy.

**Selected Baseline:** `svm_rbf`

Selected svm_rbf as the Phase 4 baseline because it achieved macro F1=1.0000 and balanced accuracy=1.0000 on 18 unseen test windows (6 sessions), with accepted-sample accuracy=1.0 at rejection rate=0.1111, mean inference latency=4.622 ms/window (p95=6.094 ms), and serialized bundle size=N/A bytes (compared to random_forest achieved macro F1=1.0000, mean latency=4.882 ms/window, size=N/A bytes). Scope note: Cross-group evaluation (leave_one_participant_out, holdout=P_SIM_03); source_type=SIMULATED. SIMULATED software scaffolding verification only — never report as real accuracy..

## Dataset Split Summary

- Train: **18** windows across **6** sessions
- Validation: **18** windows across **6** sessions
- Test (unseen): **18** windows across **6** sessions

## Model Comparison (Unseen Test Split)

| Model | Macro F1 | Balanced Acc | Raw Acc (95% Wilson CI) | Rejection Rate | Accepted Acc | Latency Mean / p95 (ms) | Throughput (win/s) | Model Size (bytes) |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `random_forest` | 1.0000 | 1.0000 | 1.0000 (0.8241-1.0000) | 0.1111 | 1.0000 | 4.882 / 6.128 | 1687.4 | N/A |
| `svm_rbf` | 1.0000 | 1.0000 | 1.0000 (0.8241-1.0000) | 0.1111 | 1.0000 | 4.622 / 6.094 | 2282.8 | N/A |

## Per-Class Metrics — `random_forest`

| Class | Status | Support | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `walking` | evaluated | 9 | 1.0 | 1.0 | 1.0 |
| `sitting` | evaluated | 9 | 1.0 | 1.0 | 1.0 |
| `standing` | no data | no data | no data | no data | no data |
| `lying_down` | no data | no data | no data | no data | no data |
| `other_normal` | no data | no data | no data | no data | no data |
| `fall_like` | no data | no data | no data | no data | no data |
| `unknown` | rejection_sink | 2 | no data | no data | no data |

### Confusion Matrix (`random_forest`, rows=true, cols=predicted)

Labels: `sitting`, `walking`, `unknown`

```
[7, 0, 2]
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
| `unknown` | rejection_sink | 2 | no data | no data | no data |

### Confusion Matrix (`svm_rbf`, rows=true, cols=predicted)

Labels: `sitting`, `walking`, `unknown`

```
[7, 0, 2]
[0, 9, 0]
[0, 0, 0]
```
