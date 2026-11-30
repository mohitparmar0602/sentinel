# Deployment Guide — IoT Sentinel AI

IoT Sentinel AI ships with frozen inference artifacts (`models/random_forest/model.joblib`, `models/xgboost/model.json`, `models/isolation_forest/model.joblib`, `models/preprocessing/preprocessing_pipeline.joblib`, `models/hybrid/hybrid_config.json`) and test-split replay samples (`data/samples/`), so cloud deployments boot directly into the SOC dashboard without downloading raw CICIoT2023 datasets or retraining.

## Architecture Notes for Cloud Hosting

### A. Database Persistence (Demo SQLite vs External Database)
- **Default Demo SQLite (`sqlite:///.../iot_sentinel.db`):** Intended for local runs and college demonstrations. Streamlit Community Cloud uses ephemeral container storage — local SQLite data can reset on redeploy or after the platform's 12-hour inactivity hibernation. The sidebar and Overview page clearly label this mode as **Demo SQLite (Ephemeral)**.
- **External Persistent Database:** Set `DATABASE_URL` in `.streamlit/secrets.toml` / App Secrets (e.g., PostgreSQL from Supabase, Neon, or Render; install `psycopg2-binary` if using Postgres) so alerts, devices, investigations, and audit logs persist across restarts.

### B. Live Network Capture vs Dataset Replay
- A cloud-hosted dashboard runs in a remote container and **cannot sniff network interfaces on your personal laptop**.
- **Public Cloud Demo:** Use **Dataset Simulation Mode (CICIoT2023 Replay)** or **CSV Upload Analysis** on *Live Network Monitoring* (or click **Load Demo Replay Batch** on the *Overview Dashboard*).
- **Local Live Capture & Remote Collector (`scripts/local_collector.py`):** Run the collector locally on an authorised network host with Scapy + Npcap/libpcap:
  ```powershell
  # List active interfaces
  python -m scripts.local_collector --list-interfaces

  # Capture header-only metadata and push directly to a shared external DB URL
  python -m scripts.local_collector --interface "Wi-Fi" --packet-count 60 --database-url "$env:DATABASE_URL"

  # Or export a sanitized header-only CSV to upload in the Cloud UI
  python -m scripts.local_collector --interface "Wi-Fi" --packet-count 60 --export-csv exports/local_capture_flows.csv
  ```

### C. Memory Footprint & Hibernation
- The live Streamlit runtime caches `HybridDetectionEngine` (XGBoost, Random Forest, Isolation Forest, preprocessing pipeline) via `@st.cache_resource` and **never loads** raw CICIoT2023 CSVs or `*.parquet` splits into app memory (~355 MB RSS profiled locally with SHAP enabled, vs ~665 MB during offline batch training/evaluation).
- Free Streamlit Community Cloud apps hibernate after ~12 hours of inactivity; cold boot restores cleanly from the cached model artifacts in `models/`.

---

## Option 1: Streamlit Community Cloud (Free Hosting)

1. Push the verified repository to GitHub (`main` branch).
2. Open [share.streamlit.io](https://share.streamlit.io/) and create a new app:
   - **Repository:** `mohitparmar0602/sentinel`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Under **App Settings → Secrets**, configure unique production credentials (`APP_ENV = "production"` strictly rejects missing or known development secrets on startup; never reuse local development passwords in production):
   ```toml
   APP_ENV = "production"
   ADMIN_USERNAME = "admin"
   SECRET_KEY = "YOUR_PRIVATE_RANDOM_SECRET"
   ADMIN_DEFAULT_PASSWORD = "YOUR_UNIQUE_STRONG_PASSWORD"
   # Optional persistent database
   # DATABASE_URL = "YOUR_POSTGRESQL_CONNECTION_STRING"
   ```
   > **Security Requirement:** Generate a strong `SECRET_KEY` (16+ random characters) and unique `ADMIN_DEFAULT_PASSWORD` (12+ characters). Never commit `.env` or `.streamlit/secrets.toml` to Git.
4. Deploy and run through the post-deployment acceptance checks (verify SHA-256 checksums on *AI Model Insights*, visit all 9 pages, run a CICIoT2023 replay, test investigation & CSV/PDF downloads, verify authentication & audit logs).

## Option 2: Hugging Face Spaces (Docker) / Local Container

1. Create a **Docker** Space on Hugging Face Spaces and push this repository (including `Dockerfile`).
2. Set `PORT=7860`, `APP_ENV=production`, `ADMIN_DEFAULT_PASSWORD`, and `SECRET_KEY` in the Space's **Variables and Secrets**.
3. Local Docker verification:
   ```bash
   docker build -t iot-sentinel-ai .
   docker run -p 8501:8501 -e APP_ENV=production -e ADMIN_DEFAULT_PASSWORD=YourStrongPassword! iot-sentinel-ai
   ```
