# IoT Sentinel AI

**Intelligent IoT Network Intrusion Detection & Security Monitoring System**

IoT Sentinel AI is a modular Python cybersecurity platform that monitors IoT network traffic metadata, detects malicious activity across 7 attack categories plus Benign traffic using a hybrid AI engine (Random Forest / XGBoost + Isolation Forest + deterministic traffic rules), generates SHAP-explainable alerts, and supports administrator investigation and controlled simulated containment through a dark-themed Streamlit SOC dashboard.

## Supported Traffic Categories

- **Benign** (`BenignTraffic`)
- **DoS** (Denial of Service)
- **DDoS** (Distributed Denial of Service)
- **Reconnaissance** (Scanning & Discovery)
- **Web-based** (SQLi, XSS, Command Injection, Backdoor, Browser Hijacking)
- **Brute Force** (Dictionary Brute Force)
- **Spoofing** (ARP Spoofing / MITM, DNS Spoofing)
- **Mirai** (Mirai Botnet Activity)

## Project Architecture

```text
capstone/
├── app.py                  # Streamlit SOC dashboard entry point & admin auth gate
├── config/                 # Settings, constants, CICIoT2023 label mapping, UI theme
├── data/
│   ├── raw/CICIoT2023/CSV/ # Raw CICIoT2023 CSV capture files (recursive discovery)
│   ├── processed/          # Cleaned parquet, dev sample, Phase 2 JSON/TXT/CSV reports & visualizations/
│   └── samples/            # Test-split CSVs for Simulation Mode replay
├── models/
│   ├── preprocessing/      # Fitted scikit-learn ColumnTransformer pipeline
│   ├── random_forest/      # Trained Random Forest model
│   ├── xgboost/            # Trained XGBoost model
│   ├── isolation_forest/   # Benign-trained Isolation Forest + calibration bounds
│   └── evaluation_report.json
├── src/
│   ├── data/               # Phase 2: inspect_dataset, label_mapper, cleaner, feature_engineering, visualizations, prepare_dataset
│   ├── training/           # RF, XGBoost, Isolation Forest trainers & ablation evaluator
│   ├── detection/          # Classifiers, anomaly detector, rules engine, SHAP explainer, hybrid engine
│   ├── monitoring/         # CSV replay manager, Scapy packet capture & metadata flow extractor
│   ├── database/           # SQLite + SQLAlchemy ORM models & CRUD repository
│   ├── services/           # Alert ingestion pipeline, device topology/containment, CSV/PDF reports
│   └── security/           # PBKDF2 admin authentication & audit logger
├── dashboard/              # 8 modular Streamlit SOC pages
├── tests/                  # Pytest unit and integration test suite
└── exports/                # Generated CSV & PDF executive security reports
```

## Quick Start

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optionally copy `.env.example` to `.env` and customize `ADMIN_DEFAULT_PASSWORD` and `SECRET_KEY`.

### 2. Phase 2 — Inspect, Clean, Map Labels & Prepare Dataset

Place official CICIoT2023 CSV files under `data/raw/CICIoT2023/CSV/` (subfolders supported), then run:

```powershell
.\.venv\Scripts\python.exe -m src.data.prepare_dataset
```

This runs chunked inspection (`dataset_profile.json`, `class_distribution.csv`, `dataset_inspection_report.txt`), chunked cleaning & explicit 8-class label mapping (`cleaning_report.json`, `label_mapping_report.json`, `ciciot2023_cleaned.parquet`, `ciciot2023_dev_sample.parquet`, `ciciot2023_sample_preview.csv`), feature selection leakage audit (`feature_selection_report.json`), chronological split metadata (`split_summary.json`), and Matplotlib/Plotly exploratory visualizations under `data/processed/visualizations/`.

### 3. Phase 3+ — Train Models & Run Evaluation (When Ready for Phase 3)

```powershell
.\.venv\Scripts\python.exe -m src.training.evaluate
```

This downloads a multi-session CICIoT2023 CSV subset into `data/raw/ciciot2023/`, cleans and deduplicates records, performs a **chronological contiguous split** (70% train / 15% validation / 15% test per capture session and category to prevent burst-level row leakage), trains Random Forest, XGBoost, and Isolation Forest (on Benign training traffic only), runs the ablation study on the untouched test split, writes `models/evaluation_report.json`, exports test replay CSVs to `data/samples/`, and registers model versions in SQLite.

### 3. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 4. Launch the Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Default development login must be configured in your local `.env` (copy `.env.example` to `.env` and set `ADMIN_USERNAME`, `ADMIN_DEFAULT_PASSWORD`, and `SECRET_KEY`; local development also falls back to an isolated dev-only credential in memory if `.env` is omitted, while `APP_ENV=production` strictly rejects missing or known development secrets).

## Monitoring Modes

- **Dataset Simulation Mode:** Replays stored CICIoT2023 test-split CSVs or user-uploaded CSVs in controlled batches. Clearly labeled as simulated replay in the UI and database (`source_mode="simulation"`).
- **Authorised Live Capture Mode:** Uses Scapy + `psutil` to capture header metadata only (no packet payloads or credentials) from an explicitly selected local interface. Requires Npcap/libpcap and administrator capture privileges.
