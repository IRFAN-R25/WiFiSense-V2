# Wi-FiSense Architecture Diagrams

## 1. Signal Processing & Verification Pipeline

```mermaid
flowchart LR
    HW["Hardware Adapters (ESP32 Serial / File Playback / Simulator)"] --> ACQ["Acquisition & Validator (Loss, Gaps, Source Label)"]
    ACQ --> PRE["Preprocessor (Hampel Outliers, Low-Pass, Resample, Windowing)"]
    PRE --> FEAT["32-Feature Extractor (Amplitude, Spectral, Subcarrier, Temporal)"]
    FEAT --> CLF["SHA-256 Verified Classifier (SVM-RBF / Random Forest + Unknown Rejection)"]
    CLF --> S1["Stage 1 Candidate Detector (signal_only or classifier_assisted)"]
    FEAT --> S1
    S1 --> S2["Stage 2 Multi-Window Verifier (Consistency, Cooldown, Disconnect -> UNCERTAIN)"]
    S2 --> DEC["Decision & Confidence Engine (Low / Moderate / High / Insufficient Quality)"]
    DEC --> ALT["Alert Manager (Suspected Fall Text, Duplicate Suppression, Review States)"]
```

---

## 2. API, Dashboard & Database Separation

```mermaid
flowchart TB
    subgraph UI["Local Browser & Streamlit Thin Client (127.0.0.1:8501)"]
        ST["Streamlit Pages: Overview, Live, Alerts, Analytics, Dataset, Models, Settings"]
        API_CLI["WiFiSenseAPIClient (httpx trust_env=False, Bearer Token)"]
        ST --> API_CLI
    end

    subgraph API["FastAPI Backend & Security Boundary (127.0.0.1:8000)"]
        SEC["Security Middleware (HMAC-SHA256 Token Auth, RBAC, Login Lockout, CORS, Headers, 20 MB Cap)"]
        SVC["PipelineService (Owns Inference, Replay, File Validation, Retention Purge, Audit Logging)"]
        WS["Authenticated Live Stream (WS /ws/live)"]
        SEC --> SVC
        SEC --> WS
    end

    subgraph STORE["Local Storage (Git-Ignored Runtime Assets)"]
        DB[("SQLite DB: datasets/wifisense.db (12 Tables, UTC Timestamps, Argon2id Hashes)")]
        FILES["Validated Uploads (datasets/uploads/) & Recordings (datasets/recordings/)"]
        MOD["SHA-256 Verified Model Bundles (trained_models/*/manifest.json + model.joblib)"]
        SVC --> DB
        SVC --> FILES
        SVC --> MOD
    end

    API_CLI -->|"HTTP JSON + Bearer Token (localhost)"| SEC
```
