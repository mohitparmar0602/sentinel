"""Security analytics aggregation, checksum verification, and CSV/PDF report generation."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session

from config.constants import INCIDENT_STATUSES, SEVERITY_LEVELS
from config.settings import get_settings
from src.database.repository import (
    get_batch_provenance,
    get_dashboard_summary,
    get_setting,
    list_alerts,
    list_devices,
)
from src.detection.explainer import qualify_detection_status
from src.services.device_service import LOCAL_ASSET_ROLES


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_tzinfo(timezone_name: str) -> Any:
    """Resolve IANA timezone via ZoneInfo with safe IST fallback when system tzdata is unavailable."""
    tz_clean = (timezone_name or "Asia/Kolkata").strip() or "Asia/Kolkata"
    try:
        return ZoneInfo(tz_clean), tz_clean
    except ZoneInfoNotFoundError:
        if tz_clean == "Asia/Kolkata":
            return timezone(timedelta(hours=5, minutes=30), "IST"), "Asia/Kolkata"
        return timezone.utc, "UTC"


def format_report_timestamps(
    utc_dt: Optional[datetime] = None,
    timezone_name: str = "Asia/Kolkata",
) -> Dict[str, str]:
    """Convert UTC timestamp accurately into configured local timezone with abbreviation and UTC offset."""
    base_utc = utc_dt or datetime.now(timezone.utc)
    if base_utc.tzinfo is None:
        base_utc = base_utc.replace(tzinfo=timezone.utc)
    else:
        base_utc = base_utc.astimezone(timezone.utc)

    tz_obj, resolved_name = _resolve_tzinfo(timezone_name)
    local_dt = base_utc.astimezone(tz_obj)
    raw_offset = local_dt.strftime("%z") or "+0000"
    offset_label = f"UTC{raw_offset[:3]}:{raw_offset[3:]}"
    tz_abbr = local_dt.tzname() or offset_label

    return {
        "utc_iso": base_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "utc_human": base_utc.strftime("%d %b %Y, %H:%M:%S UTC"),
        "local_iso": f"{local_dt.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr}",
        "local_human": f"{local_dt.strftime('%d %b %Y, %H:%M:%S')} {tz_abbr} ({offset_label})",
        "local_full": f"{local_dt.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr} ({offset_label} · {resolved_name})",
        "timezone_name": resolved_name,
        "tz_abbr": tz_abbr,
        "utc_offset": offset_label,
    }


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
        "hybrid_version": hyb_cfg.get("hybrid_version", "hybrid-xgboost+if+rules-v2"),
        "selected_classifier": hyb_cfg.get("selected_classifier", "xgboost"),
        "attack_probability_gate": float(hyb_cfg.get("attack_probability_gate", 0.85)),
        "anomaly_threshold": float(hyb_cfg.get("anomaly_threshold", 0.80)),
        "confidence_threshold": float(hyb_cfg.get("confidence_threshold", 0.60)),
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


def derive_alert_report_fields(
    alert: Any,
    attack_gate: float = 0.85,
    anomaly_threshold: float = 0.80,
    confidence_threshold: float = 0.60,
) -> Dict[str, Any]:
    """Derive reconciled engine decision, escalation triggers, and analyst assessment for an alert."""
    atk_prob = float(getattr(alert, "attack_probability", 0.0) or 0.0)
    cls_conf = float(getattr(alert, "model_confidence", 0.0) or 0.0)
    anom_score = float(getattr(alert, "anomaly_score", 0.0) or 0.0)
    engine_decision = str(getattr(alert, "detection_status", "Classified Attack") or "Classified Attack")

    try:
        rule_hits = json.loads(getattr(alert, "rule_hits_json", "[]") or "[]")
        if not isinstance(rule_hits, list):
            rule_hits = []
    except json.JSONDecodeError:
        rule_hits = []

    atk_triggered = engine_decision != "Unclassified Anomaly — Requires Investigation" and atk_prob >= attack_gate
    anom_triggered = anom_score >= anomaly_threshold
    rule_triggered = bool(rule_hits)

    active_triggers: List[str] = []
    if engine_decision == "Unclassified Anomaly — Requires Investigation":
        if anom_triggered:
            active_triggers.append(f"Anomaly >= {anomaly_threshold:.2f}")
        else:
            active_triggers.append("Isolation Forest Anomaly Screening")
        if rule_triggered:
            active_triggers.append(f"Rules: {', '.join(rule_hits)}")
    else:
        if atk_triggered:
            active_triggers.append(f"Attack Prob >= {attack_gate:.2f}")
        if anom_triggered:
            active_triggers.append(f"Anomaly >= {anomaly_threshold:.2f}")
        if rule_triggered:
            active_triggers.append(f"Rules: {', '.join(rule_hits)}")
        if not active_triggers:
            active_triggers.append(f"Hybrid Escalation ({atk_prob:.1%})")

    analyst_assessment = qualify_detection_status(engine_decision, cls_conf, confidence_threshold)
    return {
        "engine_decision": engine_decision,
        "top_predicted_category": str(getattr(alert, "predicted_category", "Unknown")),
        "attack_probability": atk_prob,
        "class_confidence": cls_conf,
        "anomaly_score": anom_score,
        "hybrid_score": float(getattr(alert, "hybrid_score", 0.0) or 0.0),
        "analyst_assessment": analyst_assessment,
        "attack_prob_trigger": f"Yes (>= {attack_gate:.2f})" if atk_triggered else f"No (< {attack_gate:.2f})",
        "anomaly_trigger": f"Yes (>= {anomaly_threshold:.2f})" if anom_triggered else f"No (< {anomaly_threshold:.2f})",
        "rule_trigger": ", ".join(rule_hits) if rule_hits else "None",
        "escalation_trigger": " + ".join(active_triggers),
        "investigation_status": str(getattr(alert, "status", "New")),
    }


def validate_report_arithmetic(summary: Dict[str, Any]) -> None:
    """Assert exact reconciliation invariants across telemetry, alerts, severities, statuses, and endpoints."""
    total_flows = int(summary["total_flows"])
    flow_sum = (
        int(summary["benign_flows"])
        + int(summary["classified_alerts"])
        + int(summary["unclassified_anomalies"])
        + int(summary["uncertain_flows"])
    )
    if flow_sum != total_flows:
        raise ValueError(f"Flow arithmetic mismatch: {flow_sum} != {total_flows}")

    total_alerts = int(summary["total_alerts"])
    alert_sum = int(summary["classified_alerts"]) + int(summary["unclassified_anomalies"])
    if alert_sum != total_alerts:
        raise ValueError(f"Alert arithmetic mismatch: {alert_sum} != {total_alerts}")

    sev_sum = sum(int(v) for v in (summary.get("severity_counts") or {}).values())
    if sev_sum != total_alerts:
        raise ValueError(f"Severity total mismatch: {sev_sum} != {total_alerts}")

    status_sum = sum(int(v) for v in (summary.get("status_counts") or {}).values())
    if status_sum != total_alerts:
        raise ValueError(f"Status total mismatch: {status_sum} != {total_alerts}")

    total_devices = int(summary["total_devices"])
    endpoint_sum = (
        int(summary.get("registered_iot_devices", 0))
        + int(summary.get("registered_gateways", 0))
        + int(summary.get("local_endpoints", 0))
        + int(summary.get("public_dns_services", 0))
        + int(summary.get("external_peers", 0))
        + int(summary.get("unknown_endpoints", 0))
    )
    if endpoint_sum != total_devices:
        raise ValueError(f"Endpoint inventory arithmetic mismatch: {endpoint_sum} != {total_devices}")


def _resolve_thresholds(session: Session) -> tuple[float, float, float]:
    settings = get_settings()
    atk_gate = float(get_setting(session, "attack_probability_gate", str(settings.attack_probability_gate)))
    anom_th = float(get_setting(session, "anomaly_score_threshold", str(settings.anomaly_score_threshold)))
    conf_th = float(get_setting(session, "classifier_confidence_threshold", str(settings.classifier_confidence_threshold)))
    return atk_gate, anom_th, conf_th


def build_alerts_dataframe(
    session: Session,
    limit: int = 1000,
    timezone_name: Optional[str] = None,
) -> pd.DataFrame:
    """Convert persisted alerts into a reconciled tabular DataFrame for analytics and CSV export."""
    settings = get_settings()
    tz_name = timezone_name or getattr(settings, "app_timezone", "Asia/Kolkata")
    atk_gate, anom_th, conf_th = _resolve_thresholds(session)

    alerts = list_alerts(session, limit=limit)
    devices = {d.id: d for d in list_devices(session)}
    prov = get_batch_provenance(session) or {}
    batch_id_val = str(prov.get("batch_id") or "N/A")
    dataset_val = str(prov.get("dataset") or "")
    source_file_val = str(prov.get("source_file") or "")
    rows: List[Dict[str, Any]] = []
    for a in alerts:
        dev = devices.get(a.device_id)
        ts_info = format_report_timestamps(a.timestamp, tz_name) if a.timestamp else {
            "utc_iso": "",
            "local_iso": "",
            "timezone_name": tz_name,
        }
        derived = derive_alert_report_fields(a, atk_gate, anom_th, conf_th)
        rows.append(
            {
                "Alert ID": a.alert_uid,
                "Batch ID": batch_id_val,
                "Dataset": dataset_val,
                "Source File": source_file_val,
                "Timestamp (UTC)": ts_info["utc_iso"],
                "Local Timestamp": ts_info["local_iso"],
                "Timezone": ts_info["timezone_name"],
                "Endpoint / Asset": dev.device_name if dev else a.source_ip,
                "Asset Role": dev.device_category if dev else "Unknown Endpoint",
                "Source IP": a.source_ip,
                "Destination IP": a.destination_ip,
                "Dst Port": a.destination_port,
                "Protocol": a.protocol,
                "Engine Detection Status": derived["engine_decision"],
                "Top Predicted Category": derived["top_predicted_category"],
                "Attack Probability": round(derived["attack_probability"], 4),
                "Class Confidence": round(derived["class_confidence"], 4),
                "Anomaly Score": round(derived["anomaly_score"], 4),
                "Hybrid Score": round(derived["hybrid_score"], 4),
                "Analyst Assessment": derived["analyst_assessment"],
                "Escalation Trigger": derived["escalation_trigger"],
                "Attack Probability Trigger": derived["attack_prob_trigger"],
                "Anomaly Threshold Trigger": derived["anomaly_trigger"],
                "Deterministic Rule Trigger": derived["rule_trigger"],
                "Severity": a.severity,
                "Investigation Status": derived["investigation_status"],
                "Source Mode": a.source_mode,
                "Model Version": a.model_version,
                "Evidence": a.evidence_summary,
            }
        )
    return pd.DataFrame(rows)


def export_alerts_csv(
    session: Session,
    filename: str | None = None,
    timezone_name: Optional[str] = None,
) -> Path:
    """Export alerts table to CSV in exports/ and return file path."""
    settings = get_settings()
    settings.ensure_directories()
    df = build_alerts_dataframe(session, timezone_name=timezone_name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = settings.exports_dir / (filename or f"iot_sentinel_alerts_{stamp}.csv")
    df.to_csv(out_path, index=False)
    return out_path


def _render_report_charts_png(summary: Dict[str, Any]) -> io.BytesIO:
    """Render 4 executive summary charts (category, severity, detection status, endpoint classification)."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.8), dpi=140)
    fig.patch.set_facecolor("white")

    # 1. Top Predicted Category Distribution
    ax1 = axes[0, 0]
    cats = summary.get("category_counts") or {}
    if cats:
        items = sorted(cats.items(), key=lambda x: x[1], reverse=True)
        ax1.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color="#2563EB")
        ax1.set_title("Alert Top Predicted Category Distribution", fontsize=9.5, fontweight="bold")
        ax1.set_xlabel("Alerts", fontsize=8)
    else:
        ax1.text(0.5, 0.5, "No Alerts Generated", ha="center", va="center", color="#64748B")
        ax1.set_title("Alert Top Predicted Category Distribution", fontsize=9.5, fontweight="bold")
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

    # 4. Mutually Exclusive Endpoint / Asset Role Distribution
    ax4 = axes[1, 1]
    endpoint_buckets = [
        ("Registered IoT Devices", int(summary.get("registered_iot_devices", 0))),
        ("Registered Gateways", int(summary.get("registered_gateways", 0))),
        ("Local Endpoints", int(summary.get("local_endpoints", 0))),
        ("Public DNS", int(summary.get("public_dns_services", 0))),
        ("External Peers", int(summary.get("external_peers", 0))),
        ("Unknown Endpoints", int(summary.get("unknown_endpoints", 0))),
    ]
    active_roles = [(k, v) for k, v in endpoint_buckets if v > 0]
    if active_roles:
        active_roles.sort(key=lambda x: x[1], reverse=True)
        r_colors = [
            "#0891B2" if k in {"Local Endpoints", "Registered IoT Devices", "Registered Gateways"} else "#64748B"
            for k, _ in active_roles
        ][::-1]
        ax4.barh([k for k, _ in active_roles][::-1], [v for _, v in active_roles][::-1], color=r_colors)
        ax4.set_title("Endpoint & Asset Classification", fontsize=9.5, fontweight="bold")
        ax4.set_xlabel("Unique Endpoints", fontsize=8)
    else:
        ax4.text(0.5, 0.5, "No Endpoints Observed", ha="center", va="center", color="#64748B")
        ax4.set_title("Endpoint & Asset Classification", fontsize=9.5, fontweight="bold")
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


def _styled_table(
    data: List[List[Any]],
    col_widths: List[int],
    header_hex: str = "#0F172A",
    font_size: float = 7.5,
    padding: float = 4,
) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_hex)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), padding),
            ]
        )
    )
    return tbl


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text)), style)


def export_security_pdf(
    session: Session,
    filename: str | None = None,
    monitoring_mode: str | None = None,
    capture_source: str | None = None,
    batch_identifier: str | None = None,
    timezone_name: str | None = None,
    now_utc: datetime | None = None,
) -> Path:
    """Generate an audit-ready PDF security report with accurate local timezone, triggers, provenance, and landscape alert table."""
    settings = get_settings()
    settings.ensure_directories()

    tz_name = timezone_name or getattr(settings, "app_timezone", "Asia/Kolkata")
    ts_now = format_report_timestamps(now_utc, tz_name)
    stamp_file = (now_utc or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")
    out_path = settings.exports_dir / (filename or f"iot_sentinel_report_{stamp_file}.pdf")

    summary = get_dashboard_summary(session)
    validate_report_arithmetic(summary)
    atk_gate, anom_th, conf_th = _resolve_thresholds(session)
    alerts = list_alerts(session, limit=25)
    devices = list_devices(session)
    integrity = verify_model_integrity_status()
    prov = get_batch_provenance(session) or {}
    inferred_mode, inferred_src = _describe_monitoring_provenance(summary.get("source_modes", {}))

    mode_display = monitoring_mode or inferred_mode
    dataset_display = prov.get("dataset") or ("CICIoT2023" if "simulation" in (summary.get("source_modes") or {}) else "N/A")
    source_file_display = capture_source or prov.get("source_file") or inferred_src
    batch_id_display = batch_identifier or prov.get("batch_id") or "N/A (No Recorded Batch UUID)"
    row_range_display = prov.get("row_range") or f"Latest {summary['total_flows']} persisted flows"
    batch_size_display = str(prov.get("batch_size", summary["total_flows"]))

    # Dual Portrait / Landscape PageTemplates so wide alert tables preserve full IPs cleanly
    margin = 28
    p_w, p_h = letter
    l_w, l_h = landscape(letter)
    doc = BaseDocTemplate(str(out_path), pagesize=letter, leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin)
    portrait_frame = Frame(margin, margin, p_w - 2 * margin, p_h - 2 * margin, id="portrait_frame")
    landscape_frame = Frame(margin, margin, l_w - 2 * margin, l_h - 2 * margin, id="landscape_frame")
    doc.addPageTemplates(
        [
            PageTemplate(id="Portrait", frames=[portrait_frame], pagesize=letter),
            PageTemplate(id="Landscape", frames=[landscape_frame], pagesize=landscape(letter)),
        ]
    )

    styles = getSampleStyleSheet()
    small_note = ParagraphStyle("SmallNote", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#475569"))
    cell_style = ParagraphStyle("CellText", parent=styles["Normal"], fontSize=6.8, leading=8.5, textColor=colors.HexColor("#0F172A"))
    head_cell_style = ParagraphStyle("HeadCellText", parent=styles["Normal"], fontSize=6.8, leading=8.5, textColor=colors.white, fontName="Helvetica-Bold")
    mono_cell_style = ParagraphStyle("MonoCell", parent=styles["Normal"], fontSize=6.8, leading=8.5, fontName="Courier", textColor=colors.HexColor("#0F172A"))
    alert_cell_style = ParagraphStyle("AlertCell", parent=styles["Normal"], fontSize=6.2, leading=7.6, textColor=colors.HexColor("#0F172A"))
    alert_head_style = ParagraphStyle("AlertHead", parent=styles["Normal"], fontSize=6.2, leading=7.6, textColor=colors.white, fontName="Helvetica-Bold")
    alert_mono_style = ParagraphStyle("AlertMono", parent=styles["Normal"], fontSize=6.2, leading=7.6, fontName="Courier", textColor=colors.HexColor("#0F172A"))
    trig_cell_style = ParagraphStyle("TrigCell", parent=styles["Normal"], fontSize=6.0, leading=7.4, textColor=colors.HexColor("#0F172A"))

    elements: List[Any] = []
    elements.append(Paragraph("IoT Sentinel AI — Security Incident & Monitoring Report", styles["Title"]))
    elements.append(
        Paragraph(
            f"<b>Generated (UTC):</b> {escape(ts_now['utc_human'])} &nbsp;|&nbsp; "
            f"<b>Local Time ({escape(ts_now['tz_abbr'])}):</b> {escape(ts_now['local_human'])} &nbsp;|&nbsp; "
            f"<b>Timezone:</b> {escape(ts_now['timezone_name'])}",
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
        ["Monitoring, Batch Provenance & Model Integrity", "Details"],
        ["Monitoring Mode", _p(mode_display, cell_style)],
        ["Dataset & Source File", _p(f"{dataset_display} | {source_file_display}", cell_style)],
        ["Batch ID", _p(batch_id_display, mono_cell_style)],
        ["Batch Size & Replay Row Range", _p(f"{batch_size_display} flows | {row_range_display}", cell_style)],
        ["Active Model & Hybrid Version", _p(f"{integrity['selected_classifier']} | {integrity['hybrid_version']}", cell_style)],
        ["Locked Detection Gates", _p(f"attack_prob >= {atk_gate:.2f} OR anomaly >= {anom_th:.2f} OR rule_hit | class_conf_qual < {conf_th:.2f}", cell_style)],
        ["Model Versions", _p(ver_str, cell_style)],
        ["Artifact SHA-256 Checksums", _p(integrity["status"], cell_style)],
    ]
    elements.append(_styled_table(meta_rows, [175, 381], header_hex="#1E293B"))
    elements.append(Spacer(1, 10))

    # Executive Flow & Mutually Exclusive Endpoint Breakdown Table
    elements.append(Paragraph("1. Executive Telemetry, Detection & Endpoint Summary", styles["Heading2"]))
    exec_rows = [
        ["Telemetry / Detection Metric", "Count", "Endpoint / Response Inventory", "Count"],
        ["Total Flows Analysed", str(summary["total_flows"]), "Total Tracked Endpoints (Sum Below)", str(summary["total_devices"])],
        ["Benign Flows (Normal)", str(summary["benign_flows"]), "Registered IoT Devices (Verified)", str(summary["registered_iot_devices"])],
        ["Classified Attack Alerts (Engine)", str(summary["classified_alerts"]), "Registered Gateways (Verified)", str(summary["registered_gateways"])],
        ["Unclassified Anomaly Alerts", str(summary["unclassified_anomalies"]), "Local Endpoints (Unverified Private IPs)", str(summary["local_endpoints"])],
        ["Uncertain Flows (Held Below Gate)", str(summary["uncertain_flows"]), "Public DNS Resolvers", str(summary["public_dns_services"])],
        ["Total Alerts Emitted", str(summary["total_alerts"]), "External Network Peers", str(summary["external_peers"])],
        ["Open Critical / High Alerts", str(summary["critical_high_alerts"]), "Unknown Endpoints", str(summary["unknown_endpoints"])],
        ["Quarantined Endpoints (Simulated)", str(summary["quarantined_devices"]), "Confirmed Incidents (Admin)", str(summary["status_counts"].get("Confirmed", 0))],
    ]
    elements.append(_styled_table(exec_rows, [160, 58, 220, 118], header_hex="#0F172A"))
    elements.append(Spacer(1, 10))

    # Charts Section (KeepTogether prevents orphaned section heading at page bottom)
    chart_buf = _render_report_charts_png(summary)
    elements.append(
        KeepTogether(
            [
                Paragraph("2. Visual Analytics", styles["Heading2"]),
                Spacer(1, 4),
                Image(chart_buf, width=548, height=302),
                Spacer(1, 8),
            ]
        )
    )

    # Investigation Lifecycle Summary
    sc = summary.get("status_counts", {})
    inv_rows = [
        ["Pending (New)", "Acknowledged", "Investigating", "Confirmed (Admin)", "False Positive", "Resolved"],
        [str(sc.get(st_name, 0)) for st_name in INCIDENT_STATUSES],
    ]
    elements.append(
        KeepTogether(
            [
                Paragraph("3. Analyst Investigation Lifecycle", styles["Heading2"]),
                _styled_table(inv_rows, [92, 92, 92, 96, 92, 92], header_hex="#334155"),
                Paragraph(
                    "Note: Engine decisions (Classified Attack / Unclassified Anomaly) are probabilistic screening outputs; "
                    f"predictions with top single-class confidence < {conf_th:.0%} carry the analyst assessment 'Attack likely — subtype uncertain'. "
                    "Only administrator-triaged 'Confirmed' records represent verified incidents.",
                    small_note,
                ),
                Spacer(1, 10),
            ]
        )
    )

    # Asset Classification Table (Top 15 Unique IPs with Full Unclipped Wrapping)
    sec4_flow: List[Any] = [Paragraph("4. Endpoint & Peer Inventory Classification (Top 15 Unique IPs)", styles["Heading2"])]
    if devices:
        dev_rows: List[List[Any]] = [
            [_p(h, head_cell_style) for h in ["Endpoint / Asset Identifier", "IP Address", "Classification Role", "Scope", "Flows", "Alerts", "Risk State"]]
        ]
        for d in devices[:15]:
            scope = "Local" if d.device_category in LOCAL_ASSET_ROLES else "External"
            dev_rows.append(
                [
                    _p(d.device_name, cell_style),
                    _p(d.ip_address, mono_cell_style),
                    _p(d.device_category, cell_style),
                    _p(scope, cell_style),
                    _p(str(d.total_flows), cell_style),
                    _p(str(d.alert_count), cell_style),
                    _p(d.risk_state, cell_style),
                ]
            )
        sec4_flow.append(_styled_table(dev_rows, [126, 96, 114, 44, 38, 38, 100], header_hex="#0F172A", font_size=6.8, padding=3))
    else:
        sec4_flow.append(Paragraph("No network endpoints recorded in database.", small_note))
    elements.append(KeepTogether(sec4_flow))

    # Section 5 on Landscape Page for Full IPs, Triggers, Separation, & Wrapping
    elements.append(NextPageTemplate("Landscape"))
    elements.append(PageBreak())
    elements.append(
        Paragraph(
            "5. Detailed Security Alerts (Top 25 — Full IPs, Engine Decision, Escalation Trigger & Analyst Assessment)",
            styles["Heading2"],
        )
    )
    elements.append(
        Paragraph(
            f"Thresholds applied: Attack Probability Gate >= {atk_gate:.2f} | Anomaly Score >= {anom_th:.2f} | "
            f"Subtype Confidence Qualification < {conf_th:.2f}. Local timestamps displayed in {escape(ts_now['tz_abbr'])} ({escape(ts_now['utc_offset'])}).",
            small_note,
        )
    )
    elements.append(Spacer(1, 6))

    if alerts:
        headers = [
            "Alert ID",
            f"Time ({ts_now['tz_abbr']})",
            "Source IP",
            "Destination IP",
            "Engine Detection Status",
            "Top Category",
            "Atk Prob",
            "Cls Conf",
            "Anom",
            "Escalation Trigger",
            "Analyst Assessment",
            "Severity",
            "Inv. Status",
        ]
        alert_rows: List[List[Any]] = [[_p(h, alert_head_style) for h in headers]]
        for a in alerts:
            derived = derive_alert_report_fields(a, atk_gate, anom_th, conf_th)
            ts_local = format_report_timestamps(a.timestamp, tz_name)["local_iso"] if a.timestamp else ""
            alert_rows.append(
                [
                    _p(a.alert_uid, alert_mono_style),
                    _p(ts_local, alert_cell_style),
                    _p(a.source_ip, alert_mono_style),
                    _p(a.destination_ip, alert_mono_style),
                    _p(derived["engine_decision"], alert_cell_style),
                    _p(derived["top_predicted_category"], alert_cell_style),
                    _p(f"{derived['attack_probability']:.1%}", alert_cell_style),
                    _p(f"{derived['class_confidence']:.1%}", alert_cell_style),
                    _p(f"{derived['anomaly_score']:.2f}", alert_cell_style),
                    _p(derived["escalation_trigger"], trig_cell_style),
                    _p(derived["analyst_assessment"], alert_cell_style),
                    _p(a.severity, alert_cell_style),
                    _p(derived["investigation_status"], alert_cell_style),
                ]
            )
        # Sum of column widths = 736pt exact fit inside Landscape Letter (792 - 56), sized to avoid mid-word wraps
        elements.append(
            _styled_table(
                alert_rows,
                [56, 76, 66, 66, 56, 56, 34, 34, 28, 94, 82, 42, 46],
                header_hex="#1E3A8A",
                font_size=6.2,
                padding=2.5,
            )
        )
    else:
        elements.append(Paragraph("Zero security alerts generated in the current monitoring window.", small_note))

    doc.build(elements)
    return out_path
