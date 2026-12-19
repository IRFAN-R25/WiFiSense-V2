# Wi-FiSense

**Wi-FiSense** is a privacy-preserving indoor human activity and suspected-fall research prototype using Wi-Fi Channel State Information (CSI).

> **Safety & Research Disclaimer:** A detection is a **"suspected fall requiring human check"** — never infer injury or a medical condition. This software is **not** a medical or emergency device and must never be anyone's sole protection.
>
> **Provenance Rule:** Every data source is explicitly labelled **REAL**, **PUBLIC DATASET**, or **SIMULATED**. Simulated data tests software only and must never be used to claim detection accuracy.

---

## Current Status (Phase 1)

- **Environment:** Windows 11, Python 3.13 (`.venv`), CPU-only execution.
- **Hardware:** Target is 2 × ESP32-S3-DevKitC-1 (`espressif/esp-csi`). Live packet rate, subcarrier count, and phase stability are **PENDING** until physical boards are connected and tested. AoA is **not supported** on 1×1 SISO ESP32-S3 hardware.
- **Implemented:** Hardware adapter interface (`ESP32SerialAdapter`, `FilePlaybackAdapter`, `SimulatedCSIAdapter`), CSI acquisition & validation pipeline (UTC timestamps, packet loss, gaps, invalid samples, disconnection handling, JSONL/CSV export), `scripts/check_hardware.py`, and unit tests.

---

## Quick Start (Phase 1 Offline Mode)

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Check hardware capability status (`PENDING` when no boards are plugged in):
   ```powershell
   python scripts\check_hardware.py
   ```
3. Generate, store, and replay a **SIMULATED** test recording:
   ```powershell
   python run.py simulate --session-id sim_smoke_01 --frames 120 --activity fall_like
   python run.py replay datasets\recordings\sim_smoke_01.jsonl
   ```
4. Run tests:
   ```powershell
   pytest -v
   ```

For flashing your two ESP32-S3-DevKitC-1 boards when ready, follow [documentation/esp32_s3_esp_csi_setup.md](documentation/esp32_s3_esp_csi_setup.md).
