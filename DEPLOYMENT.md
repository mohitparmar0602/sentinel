# Deployment Guide — IoT Sentinel AI

IoT Sentinel AI ships with pre-trained inference artifacts (`models/random_forest/model.joblib`, `models/xgboost/model.json`, `models/isolation_forest/model.joblib`, `models/preprocessing/preprocessing_pipeline.joblib`, `models/hybrid/hybrid_config.json`) and test-split replay samples (`data/samples/`), so cloud deployments boot directly into the SOC dashboard without downloading raw CICIoT2023 datasets or retraining.

## Option 1: Streamlit Community Cloud (Free Hosting)

1. Push the repository to GitHub (raw datasets and `.parquet` files remain excluded by `.gitignore`, while the ~12 MB production model artifacts and sample replay CSVs are included).
2. Open [share.streamlit.io](https://share.streamlit.io/) and create a new app:
   - **Repository:** `<your-github-username>/<your-repo>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Under **App Settings → Secrets**, configure production credentials (do not use development defaults in public deployments):
   ```toml
   APP_ENV = "production"
   SECRET_KEY = "replace-with-strong-random-secret"
   ADMIN_USERNAME = "admin"
   ADMIN_DEFAULT_PASSWORD = "replace-with-strong-password"
   ```
4. Deploy. All Simulation Mode replays, CSV upload analysis, SHAP explanations, SQLite incident triage, and PDF/CSV exports run out of the box.

> **Note on Live Packet Capture in Cloud Hosting:** Managed cloud containers restrict raw socket capture (`Npcap`/`libpcap`). In cloud deployments, use **Dataset Simulation Mode** or **Authorised CSV Upload** on the *Live Network Monitoring* page; run locally with administrator privileges when using *Authorised Live Interface Capture*.

## Option 2: Hugging Face Spaces (Docker) / Local Container

1. Create a new **Docker** Space on Hugging Face Spaces and push this repository (including `Dockerfile`).
2. Set `PORT=7860`, `APP_ENV=production`, `ADMIN_DEFAULT_PASSWORD`, and `SECRET_KEY` in the Space's **Variables and Secrets**.
3. Local Docker check:
   ```bash
   docker build -t iot-sentinel-ai .
   docker run -p 8501:8501 -e APP_ENV=production -e ADMIN_DEFAULT_PASSWORD=YourStrongPassword! iot-sentinel-ai
   ```
