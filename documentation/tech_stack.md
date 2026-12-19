# Wi-FiSense Technology Stack & Exclusions

Every core package below is pinned in [requirements.txt](../requirements.txt) and runs on Windows 11 CPU without GPU acceleration.

---

## 1. Chosen Technologies & Rejected Alternatives

| Component | Chosen Technology (Pinned Version) | Why Chosen (One Sentence) & Rejected Alternative |
| --- | --- | --- |
| **Runtime** | Python (`3.13.15`) | Chosen for first-class Windows compatibility across all required data, API, and UI libraries, rejecting an immediate downgrade to Python 3.11 because every pinned dependency installed cleanly and passed tests. |
| **Backend API** | FastAPI (`0.168.3`) + Uvicorn (`0.58.0`) | Chosen to own the pipeline, RBAC authentication, WebSocket streaming, and Pydantic input validation separately from the UI, rejecting Django (heavyweight ORM/session overhead unneeded for a single-machine local prototype) and Flask (lacks native async WebSockets and typed schema validation). |
| **Dashboard UI** | Streamlit (`1.68.0`) | Chosen for rapid pure-Python multi-page inspection, forms, and interactive Plotly rendering without frontend build tooling, rejecting React (adds Node.js/npm build complexity outside the prototype budget). |
| **Visualisation** | Plotly (`7.2.0`) | Chosen for interactive zoomable raw-vs-processed CSI amplitude plots and HTML diagnostic exports, rejecting Matplotlib-only PNG rendering (static and lacks built-in browser pan/zoom). |
| **Signal & Array Math** | NumPy (`2.5.5`) + SciPy (`1.18.1`) + pandas (`3.1.2`) | Chosen for vectorized sliding-window processing, Hampel/low-pass filtering, FFT spectral bands, and session-level tabular splits on CPU, rejecting hand-written pure-Python loops (too slow) or Spark/Polars (unnecessary distributed/columnar overhead). |
| **Baseline Machine Learning** | scikit-learn (`1.10.0`) + joblib (`1.6.0`) | Chosen for calibrated `SVC(probability=True)` / `CalibratedClassifierCV` and `RandomForestClassifier` CPU baselines with deterministic seeds, rejecting TensorFlow/PyTorch at the baseline stage because no real fall dataset exists yet and small CPU models match the current data budget. |
| **Database** | SQLite (`sqlite3`, Python stdlib) | Chosen as a zero-daemon, single-file ACID database supporting 12 normalized tables, UTC ISO-8601 strings, and online `.backup()`, rejecting PostgreSQL (adds external database server setup for a single-machine local prototype). |
| **Serial Hardware Interface** | pyserial (`3.5`) | Chosen for cross-platform USB COM port communication with `ESP32-S3-DevKitC-1` boards at `921600` baud, rejecting custom Windows Win32 serial wrappers or proprietary vendor SDKs. |
| **Authentication & Security** | argon2-cffi (`25.1.0`) + HMAC-SHA256 stdlib (`hmac`/`hashlib`) | Chosen for memory-hard password hashing and stateless expiring bearer tokens without database session coupling, rejecting plaintext/PBKDF2-weak configs or external OAuth identity providers. |
| **HTTP Client & Config / Validation** | httpx (`0.29.0`) + Pydantic (`2.14.4`) + PyYAML (`6.0.5`) | Chosen for typed API requests bypassing proxy env (`trust_env=False` for localhost), strict schema validation, and human-readable pipeline configs in `config/default_config.yaml`, rejecting hard-coded Python constants and `requests`-only clients lacking ASGI `TestClient` parity. |
| **Testing** | pytest (`9.2.0`) | Chosen for concise unit, leakage, security, and end-to-end FastAPI tests, rejecting heavier custom harnesses. |

---

## 2. Explicitly Excluded Technologies (Core Prototype Scope)

The following technologies were deliberately omitted to match the single-machine Windows 11 research prototype scope and 12-week / 10-hour-per-week budget:

- **Docker & Kubernetes:** Omitted because deployment is single-machine Windows 11 local execution (`run.py` + `.venv`), and container orchestration would block straightforward local USB COM serial passthrough on Windows.
- **Kafka & MQTT:** Omitted because CSI packet rates (~100 Hz single receiver) are handled directly via `pyserial` and an in-process queue / local WebSocket without multi-broker pub-sub infrastructure.
- **Cloud Services (AWS/GCP/Azure, external notification SaaS):** Omitted to enforce privacy-preserving local-only processing (no CSI or participant data leaves the laptop); external notifications remain **PENDING** behind an off-by-default hook.
- **React:** Omitted because Streamlit meets every dashboard requirement in pure Python within the approved stack.
- **TensorFlow:** Omitted permanently from the stack; scikit-learn handles Core models and any future deep learning would use PyTorch only after real multi-participant, multi-room fall data exists.
- **PyTorch:** Explicitly deferred (`documentation/future_work.md`); zero PyTorch code or dependencies exist in the Core prototype until labelled real fall datasets establish a baseline to beat.
- **PostgreSQL:** Deferred; SQLite handles single-machine concurrency with deterministic per-operation connection closing.
