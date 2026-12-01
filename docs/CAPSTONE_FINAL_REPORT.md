# IoT Sentinel AI — Final Capstone Report

**Project Title:** IoT Sentinel AI — Hybrid Machine Learning Intrusion Detection & Explainable Security Operations Platform  
**Repository:** [mohitparmar0602/sentinel](https://github.com/mohitparmar0602/sentinel)  
**Live Cloud Deployment:** [https://iotsentinel.streamlit.app](https://iotsentinel.streamlit.app)  
**Hybrid Engine Version:** `hybrid-xgboost+if+rules-v2`  
**Date:** December 2026

---

## 1. Executive Summary & Problem Statement

Consumer and industrial IoT networks expand the attack surface through heterogeneous, resource-constrained endpoints that rarely support host-based antivirus or EDR agents. Flow-level network monitoring inspects packet-header telemetry (`Flow Duration`, packet rates, TCP flags, inter-arrival timing, port/protocol context) without decrypting or storing sensitive packet payloads.

However, standalone supervised multi-class classifiers struggle under real-world network conditions:
1. **Source-host generalization:** When splits leak flows from the same capture host across train and test, apparent accuracy is artificially inflated. Evaluating on unseen `Src IP` groups reveals substantial cross-class confusion across rare attack families.
2. **Zero-day / anomalous Benign slips:** Supervised classifiers can assign a high `Benign` probability to an anomalous unseen flow unless paired with an unsupervised anomaly baseline.
3. **Operational explainability & auditability:** Security analysts require calibrated escalation triggers, transparent distinction between overall maliciousness (`attack_probability = 1 - P(Benign)`) and subtype certainty (`max_c P(c)`), SHAP feature attributions, administrator triage separation, and verifiable PDF/CSV incident reports.

**IoT Sentinel AI** addresses these gaps through a four-layer hybrid architecture:
1. **Supervised Multi-Class Classification:** XGBoost (`xgb-20261127-1520`) and Random Forest (`rf-20261127-1519`) trained over 40 leakage-audited inputs (46 transformed features) across 8 canonical CICIoT2023 categories.
2. **Benign-Only Unsupervised Anomaly Screening:** Isolation Forest (`if-20261130-0750`) fitted strictly on 21,421 Benign training flows (`if_calibrated_p95 = 0.6536`, escalation threshold `0.80`).
3. **Deterministic Security Rules (`rules_engine.py`):** 6 fast heuristic checks for volumetric floods, SYN flood imbalance, Mirai Telnet/GRE activity, reconnaissance probes, authentication bursts, and web bursts.
4. **Explainable SOC Console & Audit Reporting:** A 9-page Streamlit console backed by SQLAlchemy/SQLite (with optional external `DATABASE_URL`), PBKDF2 authentication, SHA-256 model integrity verification, and Portrait+Landscape ReportLab PDF & CSV exports.

---

## 2. Dataset Engineering & Leakage Audit (Phase 2)

### 2.1 Source Dataset & Canonical Label Mapping
- **Dataset:** CICIoT2023 flow CSV corpus (`21` files, `164,971` raw rows scanned, `19` original subtypes mapped to `8` canonical categories with `0` unmapped records).
- **Schema Harmonization:** Aligned `84` common columns (`86` union columns; missing `Attack Name` / `Category` columns normalized cleanly).

| Canonical Category | Original CICIoT2023 Labels Mapped | Cleaned Count | Train (73.77%) | Val (13.20%) | Test (13.03%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Benign** | `Benign` | 29,995 | 21,421 | 4,285 | 4,289 |
| **DoS** | `DoS-UDP_Flood` | 29,948 | 23,162 | 3,094 | 3,692 |
| **DDoS** | `DDoS-ICMP_Flood`, `DDoS-ICMP_Fragmentation`, `DDoS-UDP_Flood`, `DDoS-UDP_Fragmentation` | 28,989 | 20,706 | 4,141 | 4,142 |
| **Reconnaissance** | `Recon-OSScan`, `Recon-PingSweep` | 16,936 | 14,419 | 1,741 | 776 |
| **Web-based** | `Backdoor_Malware`, `BrowserHijacking`, `CommandInjection`, `SqlInjection`, `XSS` | 19,631 | 13,865 | 2,958 | 2,808 |
| **Brute Force** | `DictionaryBruteForce` | 8,488 | 5,956 | 1,156 | 1,376 |
| **Spoofing** | `DNS_Spoofing`, `MITM-ArpSpoofing` | 24,316 | 17,368 | 3,474 | 3,474 |
| **Mirai** | `Mirai-greeth_flood`, `Mirai-greip_flood`, `Mirai-udpplain` | 6,552 | 4,713 | 917 | 922 |
| **Total** | **19 subtypes (8 canonical classes)** | **164,855** | **121,610** | **21,766** | **21,479** |

### 2.2 Data Cleaning & Zero-Duration Flows
- **Duplicates Removed:** `116` exact duplicate rows (`99.93%` retention rate -> `164,855` final clean rows; `0` exact duplicate conflict groups; `10` feature-duplicate conflicting groups / `30` rows preserved intentionally).
- **Division-by-Zero Rate Artifacts:** `404` records have `Flow Duration == 0` (`317` missing and `87` infinite `Flow Bytes/s`; `404` infinite `Flow Packets/s`). In total, `491` infinite values were converted to `NaN` (`808` missing cells observed) and preserved for **train-only median imputation with missingness indicators**.

### 2.3 Anti-Leakage Feature Engineering & Group Splitting
- **Feature Governance:** From `98` candidate features, `40` model inputs (`33` numeric source + `5` engineered numeric + `2` categorical: `protocol_name` and `traffic_direction`) are passed into a `ColumnTransformer` producing **`46` transformed features**. Identifiers (`Flow ID`, `Src IP`, `Dst IP`, `Timestamp`, label metadata) are strictly excluded from `X`. `Protocol` is treated categorically rather than numerically.
- **Splitting Strategy:** `StratifiedGroupKFold(n_splits=7, group='Src IP', random_state=42)` (`5` train / `1` validation / `1` test folds), guaranteeing zero source-IP overlap across splits (`0` host identity leakage) while retaining all 8 classes in every split (`cross_split_collisions`: `4` distinct feature vectors, `2` pairs per split boundary).
- **Documented Split Limitation:** Because one source host (`192.168.137.178`) accounts for `12,313` of `16,936` `Reconnaissance` flows, `Src IP` grouping allocates `85.14%` of Reconnaissance to training (`14,419`) and `4.58%` (`776` flows) to testing.

---

## 3. Hybrid Detection Methodology & Locked Thresholds

All thresholds were selected strictly on the `validation.parquet` split (`21,766` rows) and frozen in [`models/hybrid/hybrid_config.json`](../models/hybrid/hybrid_config.json):

| Parameter | Locked Value | Purpose |
| :--- | :---: | :--- |
| `selected_classifier` | `xgboost` | Highest validation Macro-F1 (`0.2477` vs RF `0.2079`) |
| `attack_probability_gate` | `0.85` | Combined attack probability `1 - P(Benign)` threshold to escalate alerts |
| `anomaly_threshold` | `0.80` | Isolation Forest anomaly score cutoff (above calibrated Benign p95 `0.6536`) |
| `confidence_threshold` | `0.60` | Presentation qualification cutoff for *"Attack likely — subtype uncertain"* |
| `critical_threshold` | `0.80` | High-risk hybrid scoring threshold |

### Four Mutually Exclusive Flow Outcomes
1. **Normal Traffic:** Classifier predicts `Benign` and `anomaly_score < 0.80`.
2. **Unclassified Anomaly — Requires Investigation:** Classifier predicts `Benign`, but `anomaly_score >= 0.80` (escalated as an alert without forcing an unverified attack label).
3. **Classified Attack:** Classifier predicts a non-Benign attack category AND (`attack_probability >= 0.85` OR `anomaly_score >= 0.80` OR deterministic `rule_hits`).
   - *Presentation Qualification:* When `model_confidence < 0.60`, the analyst assessment qualifies the alert as **`Attack likely — subtype uncertain`** while keeping `Engine Detection Status = Classified Attack` and `Top Predicted Category` intact.
4. **Uncertain Prediction:** Classifier leans non-Benign, but fails all escalation gates (`attack_probability < 0.85`, `anomaly_score < 0.80`, no rule hits); held below alert escalation to limit false positives.

---

## 4. Measured Experimental Results (`test.parquet`, 21,479 Untouched Flows)

### 4.1 Model & Hybrid Ablation Comparison (Untouched Test Split)

| Model / Variant | Macro-F1 | Weighted-F1 | Accuracy | ROC-AUC (OvR) | Binary Precision | Attack Detection Rate (Recall) | Benign FPR | Avg Inference (ms/flow) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Only** (`rf-20261127-1519`) | 0.2184 | 0.2876 | 0.3192 | 0.6685 | 0.9444 | 0.6191 | 0.1462 | 0.00438 |
| **XGBoost Only** (`xgb-20261127-1520`) | **0.2232** | **0.3200** | **0.3723** | **0.6848** | 0.9263 | **0.7079** | 0.2257 | **0.00169** |
| **Isolation Forest Only** (`if-20261130-0750`) | N/A (unsupervised) | N/A | N/A | N/A | **0.9489** | 0.2800 | **0.0604** | 0.01222 |
| **RF Hybrid (`RF + IF + Rules`)** | 0.2184 | 0.2876 | 0.3192 | 0.6685 | 0.9485 | 0.6194 | 0.1348 | 0.01660 |
| **XGB Hybrid (`XGB + IF + Rules`)** | **0.2232** | **0.3200** | **0.3723** | **0.6848** | 0.9288 | 0.6627 | 0.2035 | 0.01391 |

> *Validation Selection Note:* On `validation.parquet`, `XGB Hybrid` (`gate=0.85`, `anom=0.80`) achieved `binary_precision = 0.9627`, `attack_detection_rate = 0.7908`, `FPR = 0.1249` across `14,135` Classified Attacks, `224` Unclassified Anomalies, `1,188` Uncertain Predictions, and `6,219` Normal Traffic flows. On `test.parquet`, `XGB Hybrid` produced `11,669` Classified Attacks, `595` Unclassified Anomalies, `1,467` Uncertain Predictions, and `7,748` Normal Traffic flows (`FPR = 0.2035` vs `0.2257` un-gated XGBoost, reducing benign false positives by `2.22` percentage points while screening `595` anomalous flows missed by supervised argmax).

### 4.2 Per-Class Test Performance (Selected Supervised Classifier: XGBoost)

| Category | Test Support | Precision | Recall | F1-Score | OvR FPR | IF Mean Anomaly Score |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **Benign** | 4,289 | 0.3981 | 0.7743 | 0.5258 | 0.2921 | 0.2436 |
| **DoS** | 3,692 | 0.3442 | 0.3150 | 0.3289 | 0.1246 | 0.5095 |
| **DDoS** | 4,142 | 0.4462 | 0.5799 | 0.5044 | 0.1719 | 0.7312 |
| **Reconnaissance** | 776 | 0.0068 | 0.0013 | 0.0022 | 0.0071 | 0.6936 |
| **Web-based** | 2,808 | 0.1833 | 0.0883 | 0.1192 | 0.0592 | 0.3729 |
| **Brute Force** | 1,376 | 0.0000 | 0.0000 | 0.0000 | 0.0039 | 0.6474 |
| **Spoofing** | 3,474 | 0.3106 | 0.2435 | 0.2730 | 0.1043 | 0.3436 |
| **Mirai** | 922 | 0.2222 | 0.0174 | 0.0322 | 0.0027 | 0.3967 |

### 4.3 Top Global Predictive Features (XGBoost & Random Forest)
- **XGBoost Top 5:** `syn_ack_ratio` (0.0515), `RST Flag Count` (0.0444), `FIN Flag Count` (0.0438), `protocol_name_TCP` (0.0402), `bytes_per_packet` (0.0348).
- **Random Forest Top 5:** `syn_ack_ratio` (0.0984), `Fwd Header Length` (0.0863), `Total Fwd Packet` (0.0639), `Flow IAT Min` (0.0587), `RST Flag Count` (0.0499).

---

## 5. Honest Assessment of Limitations

1. **Weak Rare-Class Discrimination Under `Src IP` Group Splitting:** Under strict unseen-host testing, XGBoost achieves high binary attack precision (`0.9263`), yet multiclass Macro-F1 is `0.2232` with near-zero recall on `Brute Force` (`0.00%`), `Reconnaissance` (`0.13%`), `Mirai` (`1.74%`), and `Web-based` (`8.83%`). Many Brute Force and Web-based flows are misclassified into DoS/DDoS or Benign when payload inspection is absent.
2. **80-Flow Balanced Replay Evidence:** Replaying `ciciot2023_test_replay_8class_balanced.csv` (`10` records × `8` source classes = `80` flows) confirms this empirically: the hybrid engine detects `29` Classified Attacks, `1` Unclassified Anomaly, `9` Uncertain Predictions, and `41` Normal Benign flows (`19` critical/high open alerts across `30` total alerts, predominantly mapped as `DDoS`, `DoS`, `Spoofing`, `Web-based`, and `Unclassified Anomaly`).
3. **Ephemeral Cloud Storage & Capture Scope:** Streamlit Community Cloud uses ephemeral SQLite unless an external `DATABASE_URL` (PostgreSQL) is configured, and cannot sniff a local laptop's NIC remotely; local packet metadata capture runs on authorized hosts via `scripts/local_collector.py` or local Scapy.

---

## 6. Security Hardening, Auditability & Verification

- **Fail-Closed Production Secret Validation (`config/settings.py`):** Production startup rejects missing secrets, short values, and template placeholders (`<REPLACE_WITH_LOCAL_RANDOM_SECRET>`, `<REPLACE_WITH_ADMIN_USERNAME>`, `<REPLACE_WITH_LOCAL_ADMIN_PASSWORD>`).
- **Six-Role Endpoint Classification (`device_service.py`):** Private IPs without verified inventory metadata are classified honestly as `Local Endpoint` rather than automatically assumed to be confirmed IoT hardware (`Registered IoT Device`, `Registered Gateway`, `Local Endpoint`, `Public DNS`, `External Peer`, `Unknown Endpoint`).
- **Audit-Grade Exports (`report_service.py`):**
  - Timezone-aware UTC → configured `Asia/Kolkata` (`IST`, `UTC+05:30`) conversion including midnight rollover.
  - Per-alert escalation trigger transparency (`Attack Probability Trigger`, `Anomaly Threshold Trigger`, `Deterministic Rule Trigger`) and separation of `Engine Detection Status`, `Top Predicted Category`, `Analyst Assessment`, and `Investigation Status`.
  - Landscape ReportLab alert tables displaying complete unclipped IPv4/IPv6 addresses, UUID `Batch ID` parity across PDF and CSV, and `validate_report_arithmetic(...)` invariants.
  - Cryptographic SHA-256 verification (`Verified (4/4 Match)`) against frozen artifacts (`models/`).
- **Automated Verification:** `45/45` `pytest` tests passing (`test_alerts`, `test_database`, `test_detection`, `test_phase2_pipeline`, `test_phase3_models`, `test_phase4_e2e`, `test_preprocessing`, `test_report_and_device_quality`, `test_security_hardening`) and `9/9` Streamlit `AppTest` pages verified with zero exceptions.
