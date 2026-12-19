# Future Work: Cross-Environment Generalisation & Deep Learning

---

## 1. Current Environment-Robustness Scope (No Domain Adaptation)

* **Only implemented technique:** Per-subcarrier **per-session baseline normalisation** (`normalization_mode: "session_baseline"`, fitting per-subcarrier mean and standard deviation from the initial `baseline_seconds` of each session).
* **Current validation status:** **Untested across real physical rooms/environments.** Phase 4 trained and evaluated solely on Zenodo `7791532` (single-room/undocumented layout) and Phase 7 LOEO/LOPO runners were verified only on `SIMULATED` multi-room streams.
* **Domain adaptation:** **Not implemented and not claimed.** Adversarial domain adaptation, cross-room feature alignment, or XFall-style cross-modal supervision remain future work.

---

## 2. Conditions Before Testing CNN / LSTM / CNN-LSTM Models

PyTorch and deep neural networks are **intentionally deferred** (no PyTorch dependency or model scaffolding is included in Core). Testing a small CPU-friendly CNN, LSTM, or CNN-LSTM is worthwhile **only after** all of the following conditions are met:

1. **Real labelled fall-like and confusing-activity data** collected on the target `ESP32-S3-DevKitC-1` hardware (or a verified ESP32-S3 public dataset with clear licensing).
2. **Sufficient participant and environment diversity:** data from **at least 3–5 participants** and **at least 2 distinct indoor environments**, enabling genuine unseen-participant (LOPO) and unseen-environment (LOEO) validation.
3. **Verified baseline to beat:** the Phase 4 RF/SVM baseline (`v0.1.0`+ re-trained on real data) is already evaluated on those exact same LOPO/LOEO splits, establishing a concrete macro-F1, false-alarm/hour, and CPU-latency benchmark that any deep model must beat without overfitting to room signatures.
