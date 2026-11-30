"""Security analytics aggregation, checksum verification, and CSV/PDF report generation."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session

from config.constants import INCIDENT_STATUSES, SEVERITY_LEVELS
from config.settings import get_settings
from src.database.repository import get_dashboard_summary, list_alerts, list_devices


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_integrity_status() -> Dict[str, Any]:
    """Verify live SHA-256 checksums of frozen ML artifacts against evaluation metadata."""
    settings = get_settings()
    hyb_path = settings.models_dir / "hybrid" / "hybrid_config.json"
    perf_path = settings.models_dir / "performance_report.json"

    hyb_cfg = json.loads(hyb_path.read_text(encoding="utf-8")) if hyb_path.exists() else {}
    perf_rep = json.loads(perf_path.read_text(encoding="utf-8")) if perf_path.exists() else {}
    expected = dict(perf_rep.get("artifact_sha256") or hyb_cfg.get("artifact_sha256") or {})
    versions = dict(perf_rep.get("model_versions") or hyb_cfg.get("model_versions") or {})

    artifact_paths = {
        "preprocessing": settings.preprocessing_dir / "preprocessing_pipeline.joblib",
        "random_forest": settings.rf_model_dir / "model.joblib",
        "xgboost": settings.xgb_model_dir / "model.json",
        "isolation_forest": settings.if_model_dir / "model.joblib",
    }
    matched = 0
    total = 0
    for name, path in artifact_paths.items():
        if name in expected and path.exists():
            total += 1
            if _sha256_file(path) == expected[name]:
                matched += 1

    status = f"Verified ({matched}/{total} Match)" if total > 0 and matched == total else f"Warning ({matched}/{total} Match)"
    return {
        "status": status,
        "matched": matched,
        "total": total,
        "versions": versions,
        "selected_classifier": hyb_cfg.get("selected_classifier", "xgboost"),
        "attack_probability_gate": hyb_cfg.get("attack_probability_gate", 0.85),
        "anomaly_threshold": hyb_cfg.get("anomaly_threshold", 0.80),
        "confidence_threshold": hyb_cfg.get("confidence_threshold", 0.60),
    }


def _describe_monitoring_provenance(source_modes: Dict[str, int]) -> tuple[str, str]:
    """Infer clean monitoring mode label and source description strictly from DB flow telemetry."""
    if not source_modes:
        return "Idle (No Flows Ingested)", "No dataset replay or capture batch recorded yet"
    modes = list(source_modes.keys())
    labels: List[str] = []
    if any(m == "simulation" for m in modes):
        labels.append("Dataset Simulation Replay")
    if any(m == "csv_upload" for m in modes):
        labels.append("Uploaded CSV Analysis")
    if any(m.startswith("live_capture") or m.startswith("remote_collector") for m in modes):
        labels.append("Authorised Packet Metadata Capture")
    mode_str = " + ".join(labels) if labels else ", ".join(modes)
    source_str = ", ".join(f"{k} ({v} flows)" for k, v in source_modes.items())
    return mode_str, source_str


def build_alerts_dataframe(session: Session, limit: int = 1000) -> pd.DataFrame:
    """Convert persisted alerts into a clean tabular DataFrame for analytics and CSV export."""
    alerts = list_alerts(session, limit=limit)
    devices = {d.id: d.device_name for d in list_devices(session)}
    rows: List[Dict[str, Any]] = []
    for a in alerts:
        rows.append(
            {
                "Alert ID": a.alert_uid,
                "Timestamp": a.timestamp.strftime("%Y-%m-%d %H:%M:%S") if a.timestamp else "",
                "Device": devices.get(a.device_id, a.source_ip),
                "Source IP": a.source_ip,
                "Destination IP": a.destination_ip,
                "Dst Port": a.destination_port,
                "Protocol": a.protocol,
                "Attack Category": a.predicted_category,
                "Detection Status": a.detection_status,
                "Attack Probability": round(float(getattr(a, "attack_probability", 0.0)), 4),
                "Class Confidence": round(float(a.model_confidence), 4),
                "Anomaly Score": round(float(a.anomaly_score), 4),
                "Hybrid Score": round(float(a.hybrid_score), 4),
                "Severity": a.severity,
                "Status": a.status,
                "Source Mode": a.source_mode,
                "Model Version": a.model_version,
                "Evidence": a.evidence_summary,
            }
        )
    return pd.DataFrame(rows)


def export_alerts_csv(session: Session, filename: str | None = None) -> Path:
    """Export alerts table to CSV in exports/ and return file path."""
    settings = get_settings()
    settings.ensure_directories()
    df = build_alerts_dataframe(session)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = settings.exports_dir / (filename or f"iot_sentinel_alerts_{stamp}.csv")
    df.to_csv(out_path, index=False)
    return out_path


def _render_report_charts_png(summary: Dict[str, Any]) -> io.BytesIO:
    """Render 4 executive summary charts (category, severity, detection status, asset roles) as PNG bytes."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.8), dpi=140)
    fig.patch.set_facecolor("white")

    # 1. Attack Category Distribution
    ax1 = axes[0, 0]
    cats = summary.get("category_counts") or {}
    if cats:
        items = sorted(cats.items(), key=lambda x: x[1], reverse=True)
        ax1.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color="#2563EB")
        ax1.set_title("Alert Attack Category Distribution", fontsize=9.5, fontweight="bold")
        ax1.set_xlabel("Alerts", fontsize=8)
    else:
        ax1.text(0.5, 0.5, "No Alerts Generated", ha="center", va="center", color="#64748B")
        ax1.set_title("Alert Attack Category Distribution", fontsize=9.5, fontweight="bold")
        ax1.set_xticks([])
        ax1.set_yticks([])

    # 2. Severity Distribution
    ax2 = axes[0, 1]
    sevs = summary.get("severity_counts") or {}
    sev_order = [s for s in SEVERITY_LEVELS if sevs.get(s, 0) > 0]
    sev_colors = {"Critical": "#DC2626", "High": "#EA580C", "Medium": "#D97706", "Low": "#2563EB", "Info": "#059669"}
    if sev_order:
        ax2.bar(sev_order, [sevs[s] for s in sev_order], color=[sev_colors.get(s, "#475569") for s in sev_order])
        ax2.set_title("Alert Severity Distribution", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("Alerts", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No Alerts Generated", ha="center", va="center", color="#64748B")
        ax2.set_title("Alert Severity Distribution", fontsize=9.5, fontweight="bold")
        ax2.set_xticks([])
        ax2.set_yticks([])

    # 3. Flow Detection Status Distribution
    ax3 = axes[1, 0]
    fstats = summary.get("flow_status_counts") or {}
    short_labels = {
        "Normal Traffic": "Normal",
        "Classified Attack": "Classified Attack",
        "Unclassified Anomaly — Requires Investigation": "Unclassified Anom.",
        "Uncertain Prediction": "Uncertain",
    }
    if fstats:
        keys = list(fstats.keys())
        vals = [fstats[k] for k in keys]
        lbls = [short_labels.get(k, k[:16]) for k in keys]
        col_map = {"Normal": "#10B981", "Classified Attack": "#EF4444", "Unclassified Anom.": "#F59E0B", "Uncertain": "#64748B"}
        ax3.bar(lbls, vals, color=[col_map.get(l, "#3B82F6") for l in lbls])
        ax3.set_title("Flow Detection Status Breakdown", fontsize=9.5, fontweight="bold")
        ax3.set_ylabel("Flows", fontsize=8)
        ax3.tick_params(axis="x", labelsize=7.5)
    else:
        ax3.text(0.5, 0.5, "No Flows Analysed", ha="center", va="center", color="#64748B")
        ax3.set_title("Flow Detection Status Breakdown", fontsize=9.5, fontweight="bold")
        ax3.set_xticks([])
        ax3.set_yticks([])

    # 4. Asset / Device Role Distribution
    ax4 = axes[1, 1]
    roles = summary.get("device_role_counts") or {}
    if roles:
        items = sorted(roles.items(), key=lambda x: x[1], reverse=True)
        r_colors = ["#0891B2" if "Local" in k else "#64748B" for k, _ in items][::-1]
        ax4.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color=r_colors)
        ax4.set_title("Network Asset Classification", fontsize=9.5, fontweight="bold")
        ax4.set_xlabel("Unique IPs", fontsize=8)
    else:
        ax4.text(0.5, 0.5, "No Assets Observed", ha="center", va="center", color="#64748B")
        ax4.set_title("Network Asset Classification", fontsize=9.5, fontweight="bold")
        ax4.set_xticks([])
        ax4.set_yticks([])

    for ax in axes.flat:
        ax.tick_params(axis="both", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.6)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    buf.seek(0)
    return buf


def _styled_table(data: List[List[str]], col_widths: List[int], header_hex: str = "#0F172A") -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_hex)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def export_security_pdf(
    session: Session,
    filename: str | None = None,
    monitoring_mode: str | None = None,
    capture_source: str | None = None,
    batch_identifier: str | None = None,
) -> Path:
    """Generate a structured, transparent PDF security incident & monitoring report."""
    settings = get_settings()
    settings.ensure_directories()
    stamp_utc = datetime.now(timezone.utc)
    stamp_local = datetime.now().astimezone()
    out_path = settings.exports_dir / (
        filename or f"iot_sentinel_report_{stamp_utc.strftime('%Y%m%d_%H%M%S')}.pdf"
    )

    summary = get_dashboard_summary(session)
    alerts = list_alerts(session, limit=25)
    devices = list_devices(session)
    integrity = verify_model_integrity_status()
    inferred_mode, inferred_src = _describe_monitoring_provenance(summary.get("source_modes", {}))

    mode_display = monitoring_mode or inferred_mode
    source_display = capture_source or inferred_src
    batch_display = batch_identifier or (
        f"Latest {summary['total_flows']} persisted flows" if summary["total_flows"] > 0 else "None"
    )

    doc = SimpleDocTemplate(
        str(out_path), pagesize=letter, leftMargin=32, rightMargin=32, topMargin=32, bottomMargin=32
    )
    styles = getSampleStyleSheet()
    small_note = ParagraphStyle("SmallNote", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#475569"))
    elements: List[Any] = []

    elements.append(Paragraph("IoT Sentinel AI — Security Incident & Monitoring Report", styles["Title"]))
    elements.append(
        Paragraph(
            f"<b>Generated (UTC):</b> {stamp_utc.strftime('%Y-%m-%d %H:%M:%S UTC')} &nbsp;|&nbsp; "
            f"<b>Local Time:</b> {stamp_local.strftime('%Y-%m-%d %H:%M:%S %Z')}",
            styles["Normal"],
        )
    )
    elements.append(Spacer(1, 8))

    # Provenance & Model Integrity Table
    vers = integrity["versions"]
    ver_str = (
        f"XGB={vers.get('xgboost', 'N/A')}, RF={vers.get('random_forest', 'N/A')}, "
        f"IF={vers.get('isolation_forest', 'N/A')}"
    )
    meta_rows = [
        ["Monitoring & Model Provenance", "Details"],
        ["Monitoring Mode", mode_display],
        ["Dataset / Capture Source", source_display[:120]],
        ["Batch Identifier", batch_display],
        ["Active Classifier & Gate", f"{integrity['selected_classifier']} (attack_prob_gate >= {integrity['attack_probability_gate']:.2f}, anom >= {integrity['anomaly_threshold']:.2f})"],
        ["Model Versions", ver_str],
        ["Artifact SHA-256 Checksums", integrity["status"]],
    ]
    elements.append(_styled_table(meta_rows, [165, 383], header_hex="#1E293B"))
    elements.append(Spacer(1, 10))

    # Executive Flow & Asset Breakdown Table
    elements.append(Paragraph("1. Executive Telemetry & Detection Summary", styles["Heading2"]))
    exec_rows = [
        ["Telemetry Metric", "Count", "Asset / Response Metric", "Count"],
        ["Total Flows Analysed", str(summary["total_flows"]), "Unique Tracked Endpoints", str(summary["total_devices"])],
        ["Benign Flows (Normal)", str(summary["benign_flows"]), "Local IoT Devices", str(summary["local_iot_devices"])],
        ["Classified Attacks", str(summary["classified_alerts"]), "Local Gateways", str(summary["local_gateways"])],
        ["Unclassified Anomalies", str(summary["unclassified_anomalies"]), "External / DNS / Peers", str(summary["external_peers"])],
        ["Uncertain Flows (Gated)", str(summary["uncertain_flows"]), "Open Critical / High Alerts", str(summary["critical_high_alerts"])],
        ["Total Alerts Emitted", str(summary["total_alerts"]), "Quarantined (Simulated)", str(summary["quarantined_devices"])],
    ]
    elements.append(_styled_table(exec_rows, [145, 70, 165, 70], header_hex="#0F172A"))
    elements.append(Spacer(1, 10))

    # Charts Section
    elements.append(Paragraph("2. Visual Analytics", styles["Heading2"]))
    chart_buf = _render_report_charts_png(summary)
    elements.append(Image(chart_buf, width=540, height=298))
    elements.append(Spacer(1, 8))

    # Investigation Lifecycle Summary
    elements.append(Paragraph("3. Analyst Investigation Lifecycle", styles["Heading2"]))
    sc = summary.get("status_counts", {})
    inv_rows = [
        ["Pending (New)", "Acknowledged", "Investigating", "Confirmed (Admin)", "False Positive", "Resolved"],
        [str(sc.get(st_name, 0)) for st_name in INCIDENT_STATUSES],
    ]
    elements.append(_styled_table(inv_rows, [90, 90, 90, 98, 90, 90], header_hex="#334155"))
    elements.append(
        Paragraph(
            "Note: AI classifications are probabilistic indicators; only administrator-triaged 'Confirmed' "
            "alerts represent verified security incidents. Device containment is simulated unless externally integrated.",
            small_note,
        )
    )
    elements.append(Spacer(1, 10))

    # Asset Classification Table (Unique Assets: Local IoT vs Gateways vs External/DNS)
    elements.append(Paragraph("4. Network Asset & Peer Classification (Top 15 Unique IPs)", styles["Heading2"]))
    if devices:
        dev_rows = [["Unique Device Name", "IP Address", "Asset Role", "Scope", "Flows", "Alerts", "Risk State"]]
        for d in devices[:15]:
            scope = "Local" if d.device_category in {"Local IoT Devices", "Local Gateways"} else "External"
            dev_rows.append(
                [
                    d.device_name[:26],
                    d.ip_address,
                    d.device_category[:22],
                    scope,
                    str(d.total_flows),
                    str(d.alert_count),
                    d.risk_state[:22],
                ]
            )
        elements.append(_styled_table(dev_rows, [120, 88, 108, 46, 38, 38, 110], header_hex="#0F172A"))
    else:
        elements.append(Paragraph("No network assets recorded in database.", small_note))
    elements.append(Spacer(1, 10))

    # Security Incident Table (Distinguishing Attack Probability vs Class Confidence)
    elements.append(Paragraph("5. Recent Security Alerts (Top 25 — Attack Probability vs Class Confidence)", styles["Heading2"]))
    if alerts:
        alert_rows = [
            ["Alert ID", "Time (UTC)", "Src -> Dst IP", "Category", "Atk Prob", "Cls Conf", "Anom", "Severity", "Inv. Status"]
        ]
        for a in alerts:
            atk_p = float(getattr(a, "attack_probability", 0.0) or 0.0)
            ts_str = a.timestamp.strftime("%m-%d %H:%M") if a.timestamp else ""
            alert_rows.append(
                [
                    a.alert_uid,
                    ts_str,
                    f"{a.source_ip} -> {a.destination_ip}"[:28],
                    a.predicted_category[:18],
                    f"{atk_p:.0%}" if atk_p > 0 else "—",
                    f"{a.model_confidence:.0%}",
                    f"{a.anomaly_score:.2f}",
                    a.severity,
                    a.status,
                ]
            )
        elements.append(
            _styled_table(alert_rows, [56, 54, 114, 74, 42, 42, 34, 48, 64], header_hex="#1E3A8A")
        )
    else:
        elements.append(Paragraph("Zero security alerts generated in the current monitoring window.", small_note))

    doc.build(elements)
    return out_path
