# IoT Sentinel AI — Capstone Presentation Deck Guide (12 Slides)

*Designed for a 10–12 minute academic evaluation/defense followed by Q&A.*

---

## Slide 1 — Title & Scope
- **Title:** *IoT Sentinel AI: Hybrid Machine Learning & Explainable Security Operations for IoT Networks*
- **Subtitle:** Supervised Classification (XGBoost / Random Forest) + Unsupervised Benign Anomaly Screening (Isolation Forest) + Deterministic Rules + SHAP SOC Console
- **Speaker Note:** Introduce the goal: detecting multi-category IoT network threats from packet-header metadata (zero payloads) while communicating prediction uncertainty and escalation provenance honestly.

## Slide 2 — Problem & Operational Challenges
- IoT endpoints lack host-based agents; monitoring must occur at network flow level.
- Three classic academic IDS pitfalls we avoided:
  1. **Row/IP Leakage:** Random splits leak source-host signatures (`Src IP`) and inflate metrics artificially.
  2. **Overconfident Subtype Labels:** Low-confidence multiclass predictions look identical to high-confidence detections unless qualified.
  3. **Audit Gaps:** Ephemeral captures, truncated IPs, mixed UTC/local times, and unlabeled private endpoints break incident investigation.

## Slide 3 — CICIoT2023 Dataset Engineering & Leakage Audit
- **Raw → Clean:** `21` CSVs (`164,971` rows) → `116` exact duplicates removed → **`164,855` records** (`99.93%` retention), `19` subtypes mapped to `8` canonical classes (`0` unmapped).
- **Zero-Duration Anomaly Preservation:** All `491` infinite values occurred on `404` zero-duration flows (division by zero in packet/byte rates); converted to `NaN` for **train-only median imputation + missingness flags**.
- **Anti-Leakage Feature Selection:** `40` audited inputs (`33` numeric source + `5` engineered + `2` categorical) → **`46` transformed features**; `Src IP`, `Dst IP`, timestamps, and identifiers strictly excluded from `X`.
- **Group Splitting:** `StratifiedGroupKFold(n_splits=7, group='Src IP')` → Train `121,610` (`73.77%`), Validation `21,766` (`13.20%`), Test `21,479` (`13.03%`).

## Slide 4 — System & Deployment Architecture
- Visual diagram: Show Mermaid flowchart from `docs/ARCHITECTURE.md`.
- Highlight dual deployment model:
  - **Local Authorized Mode:** Scapy NIC header capture (`scripts/local_collector.py`).
  - **Cloud Deployment Mode (`iotsentinel.streamlit.app`):** Controlled CICIoT2023 test-split replay + fail-closed `APP_ENV=production` secrets enforcement + `st.cache_resource` memory management.

## Slide 5 — Four-Layer Hybrid AI Engine
- **Layer 1 — Supervised Classifier (XGBoost):** Produces 8-class probability vector; computes **Combined Attack Probability** (`1 - P(Benign)`) separately from **Predicted-Class Confidence** (`max P(c)`).
- **Layer 2 — Isolation Forest:** Trained strictly on `21,421` Benign training flows (`calibrated p95 = 0.6536`, escalation cutoff `0.80`).
- **Layer 3 — Deterministic Traffic Rules (`6` Rules):** `VOLUMETRIC_FLOOD_RATE`, `SYN_FLOOD_IMBALANCE`, `MIRAI_BOTNET_PORT_OR_GRE`, `RECON_PROBE_SIGNATURE`, `AUTH_PORT_BRUTE_BURST`, `WEB_SERVICE_BURST`.
- **Layer 4 — OR-Gate Decision Logic:** Produces `Normal Traffic`, `Unclassified Anomaly — Requires Investigation`, `Classified Attack`, or `Uncertain Prediction`.

## Slide 6 — Threshold Calibration & Empirical Model Results
- **Validation-Locked Thresholds (`validation.parquet`):** `attack_probability_gate = 0.85`, `anomaly_threshold = 0.80`, `confidence_threshold = 0.60`.
- **Test-Set Comparison (`21,479` unseen-`Src IP` flows):**
  - Random Forest Only: Macro-F1 `0.2184`, Attack Recall `61.91%`, Benign FPR `14.62%`
  - XGBoost Only: Macro-F1 `0.2232`, Attack Recall `70.79%`, Benign FPR `22.57%`
  - Isolation Forest Only: Attack Recall `28.00%`, Benign FPR `6.04%` (`Precision = 94.89%`)
  - **XGB Hybrid (`Selected`)**: Binary Precision `92.88%`, Attack Recall `66.27%`, Benign FPR `20.35%` (reduces Benign FPR by `2.22%` vs raw XGBoost while catching `595` Unclassified Anomalies missed by argmax).

## Slide 7 — Honest Evaluation of Class-Level Limitations
- Include per-class table from `models/performance_report.json`:
  - Strongest: `Benign` (F1 `0.5258`), `DDoS` (F1 `0.5044`), `DoS` (F1 `0.3289`), `Spoofing` (F1 `0.2730`).
  - Weak under `Src IP` holdout: `Brute Force` (recall `0%`), `Reconnaissance` (recall `0.13%`, `85.14%` of dataset concentrated in 1 host `192.168.137.178`), `Mirai` (`1.74%`), `Web-based` (`8.83%`).
- **Key Takeaway:** Rather than hiding low subtype recall behind fake confidence, the SOC console surfaces **`Attack likely — subtype uncertain`** whenever `attack_probability >= 0.85` (or anomaly/rule triggers) yet `class_confidence < 60%`.

## Slide 8 — Live SOC Console Walkthrough (Screenshots)
- Showcase Overview Dashboard (6 KPI cards, replay-bucketed timeline, 8-class bar chart showing zero-detection categories explicitly) and Live Network Monitoring (`log10` packet-rate scale preserving `2,000,000/s` outliers + optional batch telemetry reset).

## Slide 9 — Explainability, Triage & Endpoint Credibility
- Screenshot of **Threat Detection Centre** Alert Detail Panel:
  - Full metadata, **Escalation Trigger** breakdown (`Attack Prob >= 0.85`, `Anomaly >= 0.80`, `Rules`), **SHAP Feature Drivers**, and benign-profile baseline deviations.
- **6-Role Endpoint Inventory:** Distinguishes unregistered private IPs (`Local Endpoint`) from verified `Registered IoT Device`, `Registered Gateway`, `Public DNS`, `External Peer`, and `Unknown Endpoint`.

## Slide 10 — Audit-Ready Incident Reporting & Provenance
- Dual Portrait/Landscape PDF (`ReportLab`) + synchronized CSV exports:
  - UTC → configurable `Asia/Kolkata` (`IST`, `UTC+05:30`) conversion verified across midnight rollover (`30 Nov 23:38 UTC` → `01 Dec 05:08 IST`).
  - Unique UUID `Batch ID`, dataset filename, row range (`Rows 1-80`), and `Verified (4/4 Match)` SHA-256 model checksums across both PDF and CSV.
  - Landscape Section 5 alert table preserving complete unclipped IPv4/IPv6 addresses.

## Slide 11 — Security Hardening & Automated Testing
- Production secrets gate rejects known defaults/placeholders; PBKDF2 admin auth; full SQLite Audit Trail; admin-approved simulated quarantine separated from probabilistic AI scores.
- **Verification:** **`45/45` automated pytest tests passing**, **`9/9` Streamlit `AppTest` pages**, `4/4` SHA-256 artifact checksums matched, zero frozen model modifications (`git diff -- models/` empty).

## Slide 12 — Conclusion & Future Work
- **Summary:** End-to-end reproducible hybrid IoT IDS with honest scientific reporting and production SOC engineering.
- **Future Work:** Temporal sliding-window aggregation over TLS/DNS flow metadata to boost Brute Force & Web-based recall, multi-host captures for Reconnaissance, and persistent PostgreSQL + Kafka/MQTT collector streaming.

---

### Expected Defense Q&A Talking Points
- **Q: Why is XGBoost Macro-F1 `0.2232` instead of `0.99` seen in many CICIoT2023 papers?**
  - *A:* Random row-level splits leak source IP identity and burst duplicates across train and test. Using `StratifiedGroupKFold(group='Src IP')` evaluates true generalization to **unseen IoT hosts**. Binary malicious detection still achieves `92.88%` precision, and `Attack likely — subtype uncertain` protects analysts when subtype separation is weak.
- **Q: Why does an alert with `81.5%` attack probability trigger when the gate is `85%`?**
  - *A:* The hybrid OR-gate escalates on `attack_probability >= 0.85` **OR** `anomaly_score >= 0.80` **OR** deterministic rule hits — and now displays the exact **`Escalation Trigger`** (e.g., `Anomaly >= 0.80`) on both the UI panel and PDF/CSV reports.
- **Q: Why can't the cloud app sniff my laptop's Wi-Fi interface directly?**
  - *A:* Remote cloud containers run in an isolated data-center network; authorized local capture uses `scripts/local_collector.py` on the LAN host exporting sanitized flow headers or pushing to an external database.
