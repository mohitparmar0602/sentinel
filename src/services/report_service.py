"""Security analytics aggregation and CSV/PDF report generation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session

from config.settings import get_settings
from src.database.repository import get_dashboard_summary, list_alerts, list_devices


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
                "Confidence": round(a.model_confidence, 4),
                "Anomaly Score": round(a.anomaly_score, 4),
                "Hybrid Score": round(a.hybrid_score, 4),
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


def export_security_pdf(session: Session, filename: str | None = None) -> Path:
    """Generate a structured PDF executive security report using ReportLab."""
    settings = get_settings()
    settings.ensure_directories()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = settings.exports_dir / (filename or f"iot_sentinel_report_{stamp}.pdf")

    summary = get_dashboard_summary(session)
    alerts = list_alerts(session, limit=250)
    devices = list_devices(session)

    doc = SimpleDocTemplate(str(out_path), pagesize=letter)
    styles = getSampleStyleSheet()
    elements: List[Any] = []

    elements.append(Paragraph("IoT Sentinel AI — Security Incident & Monitoring Report", styles["Title"]))
    elements.append(
        Paragraph(
            f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"],
        )
    )
    elements.append(Spacer(1, 14))

    # Summary KPI table
    kpi_data = [
        ["Metric", "Value"],
        ["Monitored IoT Devices", str(summary["total_devices"])],
        ["Analysed Traffic Flows", str(summary["total_flows"])],
        ["Total Generated Alerts", str(summary["total_alerts"])],
        ["Confirmed Attack Classifications", str(summary.get("classified_alerts", 0))],
        ["Unclassified Anomalies (Review)", str(summary.get("unclassified_anomalies", 0))],
        ["Open Critical / High Alerts", str(summary["critical_high_alerts"])],
        ["Marked False Positives", str(summary["false_positives"])],
        ["Quarantined Devices (Simulated)", str(summary["quarantined_devices"])],
    ]
    kpi_table = Table(kpi_data, colWidths=[260, 180])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(Paragraph("Executive Summary", styles["Heading2"]))
    elements.append(kpi_table)
    elements.append(Spacer(1, 14))

    # Top attacked devices
    elements.append(Paragraph("Top Targeted / Suspicious Devices", styles["Heading2"]))
    dev_rows = [["Device Name", "IP Address", "Category", "Risk State", "Alerts"]]
    for d in devices[:10]:
        dev_rows.append([d.device_name, d.ip_address, d.device_category, d.risk_state, str(d.alert_count)])
    dev_table = Table(dev_rows, colWidths=[115, 100, 105, 110, 50])
    dev_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(dev_table)
    elements.append(Spacer(1, 14))

    # Recent alerts
    elements.append(Paragraph("Recent Security Alerts (Top 15)", styles["Heading2"]))
    alert_rows = [["ID", "Category", "Source IP", "Severity", "Conf.", "Anom.", "Status"]]
    for a in alerts[:15]:
        alert_rows.append(
            [
                a.alert_uid,
                a.predicted_category,
                a.source_ip,
                a.severity,
                f"{a.model_confidence:.2f}",
                f"{a.anomaly_score:.2f}",
                a.status,
            ]
        )
    alert_table = Table(alert_rows, colWidths=[72, 85, 95, 60, 45, 45, 78])
    alert_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(alert_table)
    doc.build(elements)
    return out_path
