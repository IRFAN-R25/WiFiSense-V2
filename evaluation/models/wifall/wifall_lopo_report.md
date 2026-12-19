# Wi-FiSense Phase 9-Lite Evaluation Report — `PUBLIC DATASET` (`RS2002/WiFall`)

> **PROVENANCE & SCOPE:** **PUBLIC DATASET (`RS2002/WiFall`, single meeting room, 10 people `ID0`–`ID9`).** These results test pipeline behavior on a third-party ESP32-S3 dataset in one meeting room and are **NOT evidence of performance on the user's own ESP32-S3 boards, rooms, or unseen participants**.
>
> **REAL HARDWARE & CONTINUOUS FALL DETECTION STATUS:** **PENDING.** Zero `REAL` recordings or continuous unsegmented fall streams exist yet.

---

## 1. Pre-Training Dataset Inspection & Confound Audit

- **Source & Licence:** `https://huggingface.co/datasets/RS2002/WiFall` (*KNN-MMD: Cross Domain Wireless Sensing via Local Distribution Alignment*, Zhao et al., `arXiv:2412.04783`). Licence not stated on dataset card; used strictly for non-commercial academic evaluation with citation (not committed or redistributed).
- **Hardware & Signal Structure:**
  - `928` CSV files total across `ID0`–`ID9` (`232,941` packets), `len=104` (`52` complex subcarriers: `a[2i] + 1j * a[2i+1]` on Channel `12`, `sig_mode=0`, `first_word_invalid=0` on all packets). No structural null/guard subcarriers present (subcarrier #16 equaled `0` in only `0.008` of sampled packets from normal zero-crossings).
  - Author `process1.py` mixes `x[2i]` with `x[2i-1]` (wrapping `i=0` to `x[-1]`, higher phase step diff `0.2184 rad` vs `0.2018 rad` for paired `(2i, 2i+1)`); `FilePlaybackAdapter` parses clean consecutive `(a[2i], a[2i+1])` amplitude pairs.
  - File durations are **~3.0 s (`min=1.81 s`, `median=2.99 s`, `max=3.98 s`, `median=252 rows`)** — *not* 60 s continuous streams as suggested by the dataset card. Real packet timing has `median=84.1 Hz` (`min=61.7`, `max=147.43 Hz`), median dt `12.0 ms`, max gap `1,368.0 ms`.
  - `1` file (`ID5_walk_...`, `1.811 s`) was shorter than `window_seconds=2.0 s`; remaining `927` files produced `2,107` windows (`4` flagged `insufficient_quality` -> `2,103` valid windows).
  - **Fall Timing:** File-level labels only (`~3 s` per trial, `<= 1` transition per clip, no onset/offset timestamps); event timing cannot be deterministically recovered.
- **Confounds Detected Before Training:**
  1. **Severe Person Imbalance (`20×`):** `ID2` contributes `640 / 928` files (`69.0%`: `320` fall, `80` Jump, `80` sit, `78` stand, `82` walk; `1,430` windows), while each of the other 9 people contributes `32` files (`16` fall, `4` Jump, `4` sit, `4` stand, `4` walk; `72–77` windows).
  2. **Date / Signal-Level Confound in `ID2`:** On `2023-11-12`, `ID2` recorded all non-fall classes (`jump`, `sit`, `walk`, `26` `stand`) at RSSI `~ -32.2 to -32.7 dBm` (`amp_mean 12.49–13.22`). On `2023-11-13`, `ID2` recorded all `320` `fall` trials (plus `52` `stand`) at RSSI `~ -28.89 dBm` (`amp_mean 15.38–15.46`). `session_baseline` normalization was kept enabled to remove static session amplitude offsets rather than leaking raw Day 2 signal strength.
  3. **Recording Order Confound:** In `8 / 10` participants (`ID0, ID1, ID2, ID3, ID6, ID7, ID8, ID9`), all `fall` trials were recorded sequentially at the end of the session; only `ID4` and `ID5` interleaved 4-fall blocks with normal activities.

---

## 2. Class Mapping & Splits

- **Class Mapping:** `fall -> fall_like`, `sit -> sitting`, `stand -> standing`, `walk -> walking`, `Jump -> other_normal`. Missing classes: `lying_down` = `no data`, `unknown` = `no data` (rejection sink only).
- **Split Design:** Strict **10-fold Leave-One-Person-Out (`ID0`–`ID9`)**: each fold holds out 1 test participant, 2 disjoint validation participants (for threshold & rejection tuning only), and 7 training participants. No file/window ever crosses splits. **Leave-One-Environment-Out (LOEO): PENDING** (single meeting room).

---

## 3. 10-Fold LOPO Classifier Results (`PUBLIC DATASET` — WiFall)

### Fold Spread (`10` Unseen Participants, Mean ± SD)

| Model | Accuracy (Mean ± SD) | Balanced Acc (Mean ± SD) | Macro F1 (Mean ± SD) | `fall_like` Recall (Mean ± SD) | Non-Fall FPR (Mean ± SD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random_forest` **(Best Pooled F1)** | `0.5691 ± 0.0800` | `0.4462 ± 0.1348` | `0.3994 ± 0.1458` | `0.7845 ± 0.2551` | `0.3203 ± 0.2179` |
| `svm_rbf` | `0.5606 ± 0.0530` | `0.4015 ± 0.0960` | `0.3575 ± 0.0801` | `0.8524 ± 0.1740` | `0.4830 ± 0.2699` |

### Pooled Out-of-Fold Metrics (`2,103` Valid Windows Across All `10` Unseen People)

| Model | Raw Acc (95% Wilson CI) | Balanced Acc | Macro F1 | `fall_like` Recall | Non-Fall FPR | Rejection Rate | Accepted Acc | Mean / p95 Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `random_forest` | `0.5792` (`0.5579–0.6001`) | `0.4371` | `0.4494` | `0.8221` | `0.3866` | `0.4394` | `0.7048` | `13.0286 / 17.2874` |
| `svm_rbf` | `0.5730` (`0.5517–0.5940`) | `0.3775` | `0.3780` | `0.9067` | `0.5927` | `0.3628` | `0.6597` | `8.7132 / 12.1538` |

### Per-Class OOF Metrics (`random_forest` / `svm_rbf`)

| Class | Status | Support | `random_forest` (P / R / F1) | `svm_rbf` (P / R / F1) |
| --- | --- | ---: | --- | --- |
| `fall_like` | evaluated | `1040` | `0.6754 / 0.8221 / 0.7415` | `0.5995 / 0.9067 / 0.7218` |
| `other_normal` (`Jump`) | evaluated | `266` | `0.4280 / 0.3797 / 0.4024` | `0.3774 / 0.2256 / 0.2824` |
| `sitting` | evaluated | `263` | `0.1598 / 0.1027 / 0.1250` | `0.1429 / 0.0038 / 0.0074` |
| `standing` | evaluated | `265` | `0.4530 / 0.4906 / 0.4710` | `0.5000 / 0.2679 / 0.3489` |
| `walking` | evaluated | `269` | `0.7241 / 0.3903 / 0.5072` | `0.5856 / 0.4833 / 0.5295` |
| `lying_down` | `no data` | `no data` | `no data` | `no data` |
| `unknown` | `no data (rejection sink)` | `no data` (`924` / `763` routed) | `no data` | `no data` |

Confusion matrix (`random_forest` OOF, rows=true, cols=pred `[fall_like, other_normal, sitting, standing, walking]`):
`[[855, 10, 88, 76, 11], [99, 101, 25, 36, 5], [178, 37, 27, 12, 9], [56, 51, 13, 130, 15], [78, 37, 16, 33, 105]]`

Confusion matrix (`svm_rbf` OOF):
`[[943, 32, 4, 38, 23], [172, 60, 1, 13, 20], [233, 16, 1, 4, 9], [120, 33, 1, 71, 40], [105, 18, 0, 16, 130]]`

Notice why `sitting` and `other_normal` are heavily confused with `fall_like` across unseen participants: short `2–3 s` clips without long post-event stillness fail to distinguish rapid vertical lowering (`sitting`/`jump`) from `fall_like`, while the `ID4`/`ID5` interleaved sessions had substantially lower `fall_like` recall (`0.3333`/`0.3784` on RF) than the contiguous-end-block sessions.

---

## 4. Stage 1 & Stage 2 Evaluation (Validation-Tuned per LOPO Fold)

| Configuration | Window Fall Recall (Mean ± SD) | Window Non-Fall FPR (Mean) | File Fall Recall (Mean ± SD) | File Non-Fall FPR (Mean) | Detection Delay & False Alarms / Hr |
| --- | ---: | ---: | ---: | ---: | --- |
| Stage 1 (`signal_only`) | `0.4564 ± 0.2503` | `0.3986` | `0.6366 ± 0.2557` | `0.5793` | **PENDING (REAL continuous recordings)** |
| Stage 1 (`classifier_assisted`) | `0.8010 ± 0.2100` | `0.4053` | `0.8659 ± 0.1744` | `0.4841` | **PENDING (REAL continuous recordings)** |
| Stage 1+2 (`follow_window_count=5`, default) | — | — | `0` verified (`384`/`649` `UNCERTAIN`) | — | **PENDING (clips are ~3.0 s < 4.5 s horizon)** |
| Stage 1+2 (`short follow_window_count=1`, `signal_only`) | — | — | `0.2581` | `0.0504` | **PENDING (REAL continuous recordings)** |
| Stage 1+2 (`short follow_window_count=1`, `classifier_assisted`) | — | — | `0.3672` | `0.0622` | **PENDING (REAL continuous recordings)** |

**Why detection delay and false alarms per hour are PENDING:** Every WiFall CSV is an isolated ~3 s trial carrying a file-level label only; true fall onset timestamps and inter-trial background periods do not exist, making continuous hourly false-alarm rate and event delay undefined. Furthermore, default Stage 2 (`follow_window_count=5`) requires ~2.5 s after a candidate window (`~4.5 s` total), so isolated ~3 s files terminate with `stream_disconnected_or_incomplete_horizon -> UNCERTAIN`.
