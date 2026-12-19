# Wi-FiSense Two-Stage Verification, Decision & Alert Reference

> **Critical Safety & Medical Disclaimer:**
> Wi-FiSense is a research prototype, **not** a medical or emergency device, and must never be anyone's sole protection.
> Every alert reads strictly **"Suspected fall: human check required"**.
> **Wi-Fi CSI cannot determine injury, unconsciousness, breathing cessation, or any medical condition.**
> Two-stage verification reduces isolated single-window triggers in software tests, **but does not eliminate false alarms**.

---

## 1. Stage 1 — Single-Window Candidate Detection (`backend/verification/stage1.py`)

Stage 1 inspects each sliding window independently and outputs **`NONE`**, **`CANDIDATE`**, or **`UNCERTAIN`** with an explicit `reason_code`:

| Criterion / Parameter | Default | Purpose & Default Choice | Limitation / Failure Mode |
| --- | --- | --- | --- |
| `min_signal_quality` (`0.60`) & `insufficient_quality` | `0.60` | Prevents packet-loss or noisy windows from becoming fall candidates; forces `UNCERTAIN` (`insufficient signal quality`). | During heavy RF interference, genuine events may be marked `UNCERTAIN` rather than flagged. |
| `rule_mode` (`"auto"`) | `"auto"` | Uses `classifier_assisted` when `fall_like` is in trained classes; automatically falls back to `signal_only` when `fall_like` is absent (current baseline has no fall training data). | **Classifier-assisted rule is UNTESTED ON REAL FALLS.** |
| `min_fall_like_confidence` | `0.55` | Minimum calibrated `fall_like` probability for classifier-assisted candidate flagging. | Untuned on real falls until real/public fall datasets are collected. |
| `min_peak_change_rate` | `55.0` /s | Minimum normalized envelope derivative spike for `signal_only` transient candidates (tuned on separate selection streams only). | Dropping a heavy object, sitting fast, or another person entering can exceed this threshold. |
| `max_post_to_pre_ratio` / `min_peak_to_post_energy_ratio` | `0.75` / `6.0` | Requires transient peak followed by lower post-peak activity inside the same window. | If the peak occurs near the right boundary of a window, post-peak context is short; Stage 2 resolves this across following windows. |

---

## 2. Stage 2 — Multi-Window Temporal Verification (`backend/verification/stage2.py`)

Stage 2 tracks a Stage 1 `CANDIDATE` across `follow_window_count` (`5`) subsequent windows (`2.5 s` at `0.5 s` stride, extending past the `2.0 s` window overlap) and outputs **`REJECTED`**, **`UNCERTAIN`**, or **`VERIFIED_SUSPECTED`**:

| Criterion / Parameter | Default | How Default Was Chosen | Limitation / Failure Mode |
| --- | --- | --- | --- |
| `follow_window_count` | `5` | `5 × 0.5 s` stride (`2.5 s`) steps past the `2.0 s` candidate window overlap so trailing windows observe the settled post-event state. | Fast recovery (e.g., sitting and immediately standing back up) is rejected, while slow real recovery could still look suspicious. |
| `min_consistent_windows` | `2` | Requires at least 2 of 5 following windows to show low activity or consistent state, ensuring **one noisy window can never alert**. | Two consecutive bursts of unrelated movement followed by stillness can still pass. |
| `min_post_reduction_ratio` / `max_post_event_activity` | `0.35` / `0.25` | Requires `>= 35%` activity drop from the candidate window and bounded post-event normalized `mean_abs_diff`. | A person lying completely still immediately after sitting down quickly can resemble reduced post-event motion. |
| `max_poor_quality_fraction_during_event` | `0.34` | Allows at most 1 of 4 horizon windows to have degraded quality; higher loss forces `UNCERTAIN`. | RF dropouts during an actual event cause `UNCERTAIN` instead of a verified alert. |
| **Mid-event disconnection handling** | Mandatory | If the stream disconnects before `follow_window_count` completes, Stage 2 resolves `UNCERTAIN` and raises **no alert**. | Hardware unplugging mid-event will not raise a false alert, nor a true one. |
| `cooldown_seconds` | `15.0` s | Prevents back-to-back re-triggering on overlapping trailing windows of the same event. | A second distinct event within 15 s is suppressed by Stage 2 cooldown. |

---

## 3. Confidence & Decision Engine (`backend/verification/decision.py`)

* Categories: **`low`** (`< low_max`), **`moderate`** (`[low_max, moderate_max)`), **`high`** (`>= moderate_max`), and **`insufficient signal quality`** (`insufficient_quality=True` or `signal_quality < min_signal_quality`).
* `low_max` (`0.55` default) and `moderate_max` (`0.80` default) can be calibrated via `calibrate_confidence_bands()` **on validation data only**.
* Every decision output states explicitly: *"Model confidence is a calibrated classifier score and is NOT the probability that a fall occurred."*
* Poor signal quality, `unknown` class, `low` confidence, or `UNCERTAIN` Stage 2 status always produces an **`uncertain`** final decision.

---

## 4. Alert Manager (`backend/alerts/manager.py`)

* Fixed wording: **`"Suspected fall: human check required"`**.
* Duplicate suppression (`30.0 s` default) prevents repeated alerts for one incident.
* Review states: `not_reviewed` -> `confirmed` | `false_alarm` | `uncertain`, plus `acknowledge_alert()`.
* External notification hook is disabled by default (`external_notifications_enabled: false`, status **`PENDING`**) and only reports `DELIVERED` if a configured hook explicitly returns `True`.
