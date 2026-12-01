# IoT Sentinel AI — Technical Architecture Documentation

## 1. End-to-End System Architecture

IoT Sentinel AI is organized into five decoupled layers: **Telemetry Ingestion**, **Feature & Hybrid AI Engine**, **Persistence & Security**, **Analytics & Audit Reporting**, and the **9-Page Streamlit SOC Console**.

```mermaid
flowchart LR
    subgraph Ingestion["1. Telemetry Sources"]
        Replay["CICIoT2023 Test Replay\n(data/samples/*.csv)"]
        Upload["Uploaded Flow CSV\n(CICFlowMeter / CICIoT2023)"]
        LiveNIC["Authorised Local NIC\n(Scapy Header Capture)"]
        Collector["Remote Collector\n(scripts/local_collector.py)"]
    end

    subgraph Pipeline["2. Preprocessing & Hybrid AI"]
        FE["Feature Alignment (40 Inputs)\n+ ColumnTransformer (46 Features)"]
        XGB["XGBoost Classifier\n(xgb-20261127-1520)"]
        RF["Random Forest\n(rf-20261127-1519)"]
        IF["Isolation Forest\n(Benign Baseline, p95=0.6536)"]
        Rules["Deterministic Rules Engine\n(6 Heuristic Signatures)"]
        SHAP["SHAP TreeExplainer\n+ Baseline Deviations"]
        Gate["Hybrid Decision Gate\n(gate>=0.85 | anom>=0.80 | rule)"]
    end

    subgraph Storage["3. Persistence & Governance"]
        DB[("SQLite / External DB\n(Devices, Flows, Alerts,\nInvestigations, AuditLog)")]
        Auth["PBKDF2 Admin Auth\n+ Fail-Closed Prod Secrets"]
        Hash["SHA-256 Integrity Check\n(Verified 4/4 Artifacts)"]
    end

    subgraph UI["4. SOC Console & Reporting"]
        Dash["9-Page Streamlit Console\n(app.py + dashboard/*.py)"]
        Exports["Portrait/Landscape PDF\n& Batch-Traceable CSV\n(UTC + Asia/Kolkata IST)"]
    end

    Replay --> FE
    Upload --> FE
    LiveNIC --> FE
    Collector --> FE

    FE --> XGB
    FE --> RF
    FE --> IF
    FE --> Rules

    XGB --> Gate
    IF --> Gate
    Rules --> Gate
    Gate --> SHAP
    SHAP --> DB

    Auth --> Dash
    Hash --> Dash
    DB --> Dash
    DB --> Exports
```

---

## 2. Hybrid Detection & Escalation Sequence

Every incoming flow vector undergoes simultaneous supervised probability estimation, Benign-profile anomaly scoring, and deterministic heuristic screening before persisting an alert or qualification status.

```mermaid
sequenceDiagram
    participant SRC as "Ingestion Pipeline"
    participant CLF as "XGBoost (46 Features)"
    participant ANOM as "Isolation Forest"
    participant RULE as "Rules Engine (6 Rules)"
    participant EXP as "SHAP Explainer & Qualifier"
    participant DB as "SQLAlchemy Repository"

    SRC->>CLF: Transform & predict_proba(X)
    CLF-->>SRC: top_class, P(top_class), P(Benign)
    SRC->>ANOM: score_from_matrix(X)
    ANOM-->>SRC: anomaly_score [0.0 .. 1.0]
    SRC->>RULE: evaluate_traffic_rules(flow_dict)
    RULE-->>SRC: rule_hits, score_boost

    Note over SRC,EXP: attack_probability = 1.0 - P(Benign)
    alt top_class == Benign and anomaly_score < 0.80
        SRC->>DB: Flow = Normal Traffic (No Alert)
    else top_class == Benign and anomaly_score >= 0.80
        SRC->>EXP: Compute anomaly deviations + importance
        SRC->>DB: Alert = Unclassified Anomaly — Requires Investigation
    else top_class != Benign and (attack_prob >= 0.85 or anomaly_score >= 0.80 or rule_hits)
        SRC->>EXP: Compute SHAP + qualify_detection_status(conf < 0.60)
        Note right of EXP: Qualifies display as "Attack likely — subtype uncertain" when cls_conf < 0.60
        SRC->>DB: Alert = Classified Attack (with Escalation Triggers)
    else top_class != Benign (below all escalation gates)
        SRC->>DB: Flow = Uncertain Prediction (No Alert)
    end
```

---

## 3. Relational Database Schema

Implemented via SQLAlchemy ORM in [`src/database/models.py`](../src/database/models.py) with idempotent schema migration checks (`connection.py`) and foreign-key safe telemetry clearing (`clear_telemetry_data`).

```mermaid
erDiagram
    ADMINISTRATORS {
        int id PK
        string username UK
        string password_hash
        string role
        datetime last_login
    }
    DEVICES {
        int id PK
        string device_name
        string ip_address UK
        string device_category
        string risk_state
        bool is_quarantined
        int total_flows
        int alert_count
    }
    TRAFFIC_FLOWS {
        int id PK
        int device_id FK
        datetime timestamp
        string source_ip
        string destination_ip
        float packet_rate
        string predicted_category
        string detection_status
        float confidence
        float attack_probability
        float anomaly_score
        bool is_malicious
    }
    ALERTS {
        int id PK
        string alert_uid UK
        int device_id FK
        int flow_id FK
        string predicted_category
        string detection_status
        float attack_probability
        float model_confidence
        float anomaly_score
        string severity
        string status
        text rule_hits_json
        text shap_explanation_json
    }
    INVESTIGATIONS {
        int id PK
        int alert_id FK
        string admin_username
        string previous_status
        string new_status
        string containment_action
        datetime created_at
    }
    SYSTEM_SETTINGS {
        int id PK
        string key UK
        text value
    }
    AUDIT_LOGS {
        int id PK
        string actor
        string action
        string target_type
        datetime timestamp
    }

    DEVICES ||--o{ TRAFFIC_FLOWS : "emits"
    DEVICES ||--o{ ALERTS : "associated_with"
    TRAFFIC_FLOWS ||--o| ALERTS : "triggers"
    ALERTS ||--o{ INVESTIGATIONS : "tracked_by"
```

---

## 4. Codebase & Module Inventory

| Layer | Module Path | Core Responsibility |
| :--- | :--- | :--- |
| **Entrypoint & Config** | `app.py` | Auth gate, sidebar router across 9 SOC pages, SQLite bootstrap |
| | `config/constants.py` | 8 canonical attack categories, colors, severity & lifecycle states |
| | `config/settings.py` | `.env` / Streamlit secrets loader, `APP_TIMEZONE` (`Asia/Kolkata`), fail-closed prod validation |
| **Phase 2 Data** | `src/data/inspect_dataset.py` | Chunked dataset profiling and inspection |
| | `src/data/label_mapper.py` | Deterministic mapping of 19 CICIoT2023 subtypes to 8 canonical classes |
| | `src/data/cleaner.py` | Duplicate removal, +/-inf -> NaN normalization, zero-duration analysis |
| | `src/data/feature_engineering.py` | 40-input selection, derived flow ratios, direction/protocol normalization |
| | `src/data/prepare_dataset.py` | End-to-end Phase 2 orchestrator & `StratifiedGroupKFold(Src IP)` splitting |
| **Phase 3 Training** | `src/training/pre_train_validation.py` | Leakage & fold-collision audit before model fit |
| | `src/training/train_random_forest.py` | Supervised Random Forest trainer |
| | `src/training/train_xgboost.py` | Supervised XGBoost trainer (`scale_pos_weight`/class balancing) |
| | `src/training/train_isolation_forest.py` | Benign-only Isolation Forest trainer & calibration |
| | `src/training/evaluate.py` | Validation sweep, untouched-test ablation study, SHA-256 registry |
| **Detection Engine** | `src/detection/classifier.py` | Shared model + `preprocessing_pipeline.joblib` wrapper |
| | `src/detection/anomaly_detector.py` | Isolation Forest scoring & calibrated Benign bounds |
| | `src/detection/rules_engine.py` | 6 deterministic flow heuristics (`VOLUMETRIC_FLOOD_RATE`, `SYN_FLOOD_IMBALANCE`, `MIRAI_BOTNET_PORT_OR_GRE`, `RECON_PROBE_SIGNATURE`, `AUTH_PORT_BRUTE_BURST`, `WEB_SERVICE_BURST`) |
| | `src/detection/explainer.py` | SHAP `TreeExplainer`, fallback importance, `qualify_detection_status`, human evidence |
| | `src/detection/hybrid_engine.py` | Orchestrates 4-outcome hybrid detection, composite severity index, and batch stats |
| **Monitoring & Services** | `src/monitoring/traffic_replay.py` | Test-split CSV discovery (`list_sample_csvs`), bounded replay slicing, CSV normalizer |
| | `src/monitoring/packet_capture.py` | Authorised interface Scapy capture (header metadata only, no payloads) |
| | `src/monitoring/flow_extractor.py` | Packet header -> CIC-compatible flow feature extractor |
| | `scripts/local_collector.py` | Standalone authorised collector pushing telemetry to external DB or CSV |
| | `src/services/alert_service.py` | Batch ingestion, DB persistence, UUID batch provenance, smart notifications |
| | `src/services/device_service.py` | 6-role endpoint classifier (`Local Endpoint`, `Registered IoT Device`, `Registered Gateway`, `Public DNS`, `External Peer`, `Unknown Endpoint`), NetworkX topology, simulated containment |
| | `src/services/report_service.py` | `ZoneInfo` UTC/IST conversion, arithmetic invariant checks, Portrait+Landscape PDF, CSV parity |
| **Security & DB** | `src/security/authentication.py` | PBKDF2-HMAC-SHA256 admin hashing & login verification |
| | `src/security/audit_logger.py` | Immutable security & analyst action logging |
| | `src/database/repository.py` | Aggregations (`get_dashboard_summary`), batch provenance, `clear_telemetry_data` |
| **9 Dashboard Pages** | `dashboard/overview.py` | KPI grid (3×2), bucketed timeline, all-8-class distribution + recent tables |
| | `dashboard/dataset_overview.py` | Phase 2 EDA stats, cleaning report, and split audit visuals |
| | `dashboard/network_monitor.py` | Dataset replay + optional DB reset, live capture tab, log-scale outlier flow chart |
| | `dashboard/devices.py` | NetworkX topology map, 6-role endpoint inventory, simulated quarantine controls |
| | `dashboard/threat_detection.py` | Multi-filter 10-col table, expandable Alert Detail Panel (triggers & SHAP chart) |
| | `dashboard/model_insights.py` | Validation/test comparison, confusion matrices, SHAP global importance, SHA-256 verification |
| | `dashboard/investigations.py` | Admin status transitions, evidence inspection, timeline & containment triggers |
| | `dashboard/reports.py` | Operational charts, CSV export, Landscape+Portrait Executive PDF export |
| | `dashboard/settings.py` | Live threshold configuration, runtime memory/storage telemetry, Audit Trail |

---

## 5. Frozen Artifact Integrity Manifest (`models/`)

Verified at runtime by `verify_model_integrity_status()` (`Verified (4/4 Match)`):

| Artifact | Path | Version | SHA-256 Digest |
| :--- | :--- | :--- | :--- |
| **Preprocessing Pipeline** | `models/preprocessing/preprocessing_pipeline.joblib` | Phase 2/3 Locked | `7edfa4c78c90d459945766452b38c6fca2ddf1ee8fbf345875fea98cd7202447` |
| **Random Forest** | `models/random_forest/model.joblib` | `rf-20261127-1519` | `72c02ccd69ea384bd8b4c67450427c69b66cf186aab72a9cd3347cc08c9d6114` |
| **XGBoost** | `models/xgboost/model.json` | `xgb-20261127-1520` | `c0ee5d2f018a924dc42b3acf069bcf7f10de69f8a3a916429f9e10655c63a8ee` |
| **Isolation Forest** | `models/isolation_forest/model.joblib` | `if-20261130-0750` | `27915376525e7d7a94916fb9eabe74bdd004f8314458090c8f3b70cf0e5a87b8` |
| **Hybrid Config** | `models/hybrid/hybrid_config.json` | `hybrid-xgboost+if+rules-v2` | `1757d46b775179b06f645b87a09a9ececfa515c6582f9a7cb30751670c6ac371` |
