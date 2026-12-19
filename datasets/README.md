# Datasets Directory

Every dataset or recording stored here **must** carry an explicit source label in its metadata and UI representation:

- **`REAL`**: Captured directly from your physical ESP32-S3-DevKitC-1 hardware under supervised, consenting protocols.
- **`PUBLIC DATASET`**: Downloaded from an external verified research dataset (e.g., FallDeFi, UT-HAR, WiFi-Wild). Never report public dataset results as performance for your ESP32-S3 hardware.
- **`SIMULATED`**: Synthetic CSI generated for software/pipeline verification only. Never report simulated data as model accuracy.

## Directory Layout
- `datasets/recordings/` — Recorded or replayed Wi-FiSense sessions (`.jsonl`/`.csv` + `.meta.json`).
- `datasets/public/` — Downloaded public research datasets (gitignored).
- `datasets/raw/` — Raw ESP32 serial captures (gitignored).
