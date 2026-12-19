# Wi-FiSense Phase 5 Verification Ablation Report

> **PENDING STATEMENT:** Software behaviour verification on SIMULATED/replayed data. Real false-alarm reduction: PENDING.
>
> **METHODOLOGICAL LIMITATION:** Simulated fall-like streams are generated using the same physical assumptions (sharp amplitude transient followed by reduced movement) used to design the Stage 1 and Stage 2 detector. Therefore, simulated recall or false-alarm reduction is expected by construction and cannot be generalised as evidence of real-world performance.

- **Threshold-selection seeds (SIMULATED):** `[11, 12]`
- **Reporting seeds (SIMULATED, strictly disjoint):** `[101, 102, 103, 104, 105]`
- **Selected thresholds:** `{'min_peak_change_rate': 55.0, 'max_post_to_pre_ratio': 0.75, 'max_post_event_activity': 0.25, 'min_post_reduction_ratio': 0.35, 'min_consistent_windows': 2.0}`

## 1. Simulated Continuous Streams (With vs Without Stage 2)

| Configuration | Source Type | Hours | Events | Detected | Recall | False Alarms | False Alarms / Hr | Mean Delay (s) | Suppressed Duplicates | Active Rule |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Stage 1 only | SIMULATED | 0.250 | 10 | 6 | 0.6 | 10 | 40.00 | 1.288 | 163 | `signal_only` |
| Stage 1 + Stage 2 | SIMULATED | 0.250 | 10 | 9 | 0.9 | 5 | 20.00 | 3.722 | 5 | `signal_only` |

## 2. Public Dataset Continuous Replay (Zero Falls — Any Alert Is a False Alarm)

| Configuration | Source Type | Hours | False Alarms | False Alarms / Hr | Suppressed Duplicates | Active Rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Stage 1 only | PUBLIC DATASET | 0.140 | 14 | 100.36 | 484 | `signal_only` |
| Stage 1 + Stage 2 | PUBLIC DATASET | 0.140 | 2 | 14.34 | 0 | `signal_only` |

## 3. Threshold Sensitivity Sweep (Selection Streams Only)

| `min_peak_change_rate` | `max_post_event_activity` | Event Recall | False Alarms / Hr | Suppressed Duplicates |
| ---: | ---: | ---: | ---: | ---: |
| 35.0 | 0.25 | 0.5 | 30.00 | 1 |
| 35.0 | 0.4 | 0.5 | 30.00 | 1 |
| 35.0 | 0.6 | 0.5 | 30.00 | 1 |
| 55.0 | 0.25 | 0.75 | 20.00 | 2 |
| 55.0 | 0.4 | 0.75 | 20.00 | 2 |
| 55.0 | 0.6 | 0.75 | 20.00 | 2 |
| 75.0 | 0.25 | 0.75 | 20.00 | 0 |
| 75.0 | 0.4 | 0.75 | 20.00 | 0 |
| 75.0 | 0.6 | 0.75 | 20.00 | 0 |
