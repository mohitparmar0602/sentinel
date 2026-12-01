# IoT Sentinel AI — 6-Minute Capstone Demonstration Video Script

**Target Duration:** ~6 minutes (`06:00`, within 5–7 minute requirement)  
**Environment:** Live Streamlit deployment (`https://iotsentinel.streamlit.app`) or local `streamlit run app.py` (`1440×900` browser recording)  
**Pre-Recording Preparation Checklist:**
1. Open the browser cleanly at login (`Sign In to SOC Console`) or pre-sign in before starting Screen 2.
2. Have **Live Network Monitoring** ready with `ciciot2023_test_replay_8class_balanced.csv`, cursor at row `0`, batch size `80`, and **Replace existing stored telemetry** checked.
3. Have a PDF viewer / Excel or VS Code ready to show the freshly downloaded Landscape PDF and CSV side-by-side at `04:45`.

---

## `[00:00 – 00:40]` Scene 1 — Introduction & Architecture Framing
- **Screen:** Login screen (`https://iotsentinel.streamlit.app`) or Slide 1–2 title card → sign in as administrator.
- **Narration:**
  > "Hello, I am Mohit Parmar, and this is **IoT Sentinel AI**, a hybrid machine learning intrusion detection and explainable Security Operations Console built on the CICIoT2023 dataset.
  > Instead of relying on black-box multiclass predictions alone, IoT Sentinel AI combines three complementary engines: a supervised XGBoost classifier, an Isolation Forest fitted exclusively on Benign traffic, and deterministic packet-header heuristics—wrapped in an authenticated 9-page SOC dashboard with auditable PDF and CSV exports.
  > Notice first that in production mode, no default credentials or secrets are ever exposed on the login gate."

---

## `[00:40 – 01:30]` Scene 2 — Dataset Audit & Pre-Trained Model Transparency
- **Screen:** Click **Dataset Overview** → briefly scroll split table → click **AI Model Insights**.
- **Narration:**
  > "Starting in **Dataset Overview**, we cleaned 164,971 raw records across 21 CICIoT2023 CSV files down to 164,855 clean records across 8 canonical categories, preserving zero-duration division-by-zero flows for train-only median imputation and splitting by `Src IP` using 7-fold StratifiedGroupKFold so no source host leaks across train, validation, and test.
  > Moving to **AI Model Insights**, you can see our frozen SHA-256 verification status—all four pipeline and model artifacts match their recorded digests—alongside honest untouched-test metrics. Notice we report our true strengths on DoS, DDoS, and Benign traffic alongside our real limitations: under unseen source-IP testing, Brute Force and Reconnaissance have near-zero supervised recall, which directly shapes how our UI qualifies uncertain predictions."

---

## `[01:30 – 02:35]` Scene 3 — Live Network Monitoring (80-Flow 8-Class Replay & Outlier Plot)
- **Screen:** Click **Live Network Monitoring**. Show both tabs (**Dataset Simulation Mode** and **Authorised Live Interface Capture notice**). Select `ciciot2023_test_replay_8class_balanced.csv`, click **Reset Cursor**, set **Batch size** to `80`, check **Replace existing stored telemetry**, and click **Process Replay Batch**.
- **Narration:**
  > "In **Live Network Monitoring**, we explicitly separate Dataset Simulation Mode from local packet capture—noting cleanly that a remote cloud app cannot sniff a local laptop interface directly without `scripts/local_collector.py`.
  > Let's replay our balanced 80-flow test sample containing 10 flows from each of the 8 CICIoT2023 classes with a clean database window.
  > Immediately, all 80 flows process at roughly 1 to 2 milliseconds per flow: 29 Classified Attacks, 1 Unclassified Anomaly, 9 Uncertain Predictions held below gate, and 41 Normal Benign flows—accounting cleanly to 80.
  > Notice our **Packet Rate Across Analysed Flows** chart uses logarithmic scaling (`log10`) across the entire batch window instead of clipping to 50 rows, keeping both normal IoT baseline traffic and the 2,000,000 packets-per-second outlier spike clearly visible."

---

## `[02:35 – 03:25]` Scene 4 — Executive Overview Dashboard
- **Screen:** Click **Overview Dashboard**. Hover over **Traffic Activity Timeline** and scroll to **8-Class Traffic & Attack Categories** and **Recent Alerts**.
- **Narration:**
  > "Switching to **Overview Dashboard**, the 6 KPI cards summarize endpoints accurately: instead of claiming every private IP is an IoT device, unregistered subnet hosts are classified honestly as local endpoints alongside external network peers.
  > Below, the Traffic Activity Timeline aggregates replay flows into clean sequential buckets, and the 8-Class bar chart renders all 8 canonical classes—explicitly showing zero-detection classes at the bottom alongside `Unclassified Anomaly`, rather than hiding missing classes."

---

## `[03:25 – 04:30]` Scene 5 — Threat Detection Centre, Confidence Qualification & SHAP
- **Screen:** Click **Threat Detection Centre**. Select an alert in the **Alert Detail Panel** where `Class Confidence < 60%` (e.g., `Spoofing` or `DoS` at `< 60%` confidence), and optionally inspect an alert escalated with `< 85%` attack probability (`Escalation Trigger: Anomaly Score >= 0.80`). Scroll to inspect the **SHAP Feature Drivers** chart.
- **Narration:**
  > "Here in **Threat Detection Centre**, the 10-column table stays clean by separating **Combined Attack Probability** (`1 - P(Benign)`) from **Class Confidence** (`max_c P(c)`).
  > When I open the **Alert Detail Panel** for a flow where overall attack probability is high—or where Isolation Forest anomaly or deterministic flood rules escalate the flow—but single-class confidence sits below 60%, the console keeps the underlying model prediction intact while warning the analyst: **`Attack likely — subtype uncertain`**, and explicitly lists the exact **Escalation Trigger**.
  > Below, **SHAP Feature Drivers** and benign baseline profile deviations explain *which* network features pushed the risk score up or down."

---

## `[04:30 – 05:15]` Scene 6 — Investigation Lifecycle & Endpoint Inventory
- **Screen:** Open **IoT Device Inventory** (briefly show topology graph & 6-role table), then **Alert Investigation** → select an alert, change status to `Confirmed` with an analyst note, and update.
- **Narration:**
  > "Under **IoT Device Inventory**, unique endpoints (`Local Endpoint`, `Public DNS`, `External Peer`) avoid last-octet collisions and map into our NetworkX topology graph.
  > In **Alert Investigation**, an administrator must explicitly review AI evidence before marking an incident **Confirmed** or applying simulated quarantine—creating an immutable entry in both the Investigation Timeline and Settings Audit Trail."

---

## `[05:15 – 06:05]` Scene 7 — Audit-Ready PDF & CSV Reports + Closing Summary
- **Screen:** Open **Reports & Analytics** → click **Generate Alerts CSV Export** and **Generate Executive PDF Report** → download and show the Landscape alert table + Page 1 Provenance & IST timestamps side by side.
- **Narration:**
  > "Finally, in **Reports & Analytics**, both CSV and Executive PDF reports synchronize against exact database totals and share a unique **Batch ID** UUID, dataset filename, replay row range, UTC and converted IST (`UTC+05:30`) timestamps, per-gate escalation triggers, and a Landscape alert table preserving complete source and destination IP addresses without truncation.
  > With 45 out of 45 automated tests passing and all 9 dashboard pages verified, IoT Sentinel AI delivers a reproducible, transparent foundation for IoT network intrusion detection. Thank you."
