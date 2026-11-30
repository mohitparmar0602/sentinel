"""SQLAlchemy ORM models for IoT Sentinel AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.connection import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Administrator(Base):
    """System administrator account."""

    __tablename__ = "administrators"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(128), nullable=False)
    email: Mapped[str] = mapped_column(String(128), nullable=False, default="admin@iotsentinel.local")
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="Security Admin")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_login: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class Device(Base):
    """Monitored IoT device inventory entry."""

    __tablename__ = "devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_name: Mapped[str] = mapped_column(String(128), nullable=False)
    ip_address: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    mac_address: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    device_category: Mapped[str] = mapped_column(String(64), nullable=False, default="IoT Sensor")
    protocol: Mapped[str] = mapped_column(String(32), nullable=False, default="TCP/IP")
    observed_services: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    location: Mapped[str] = mapped_column(String(128), nullable=False, default="Smart Lab Network")
    risk_state: Mapped[str] = mapped_column(String(32), nullable=False, default="Normal")
    is_quarantined: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    total_flows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    alert_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    flows: Mapped[List["TrafficFlow"]] = relationship(
        back_populates="device", cascade="all, delete-orphan"
    )
    alerts: Mapped[List["Alert"]] = relationship(
        back_populates="device", cascade="all, delete-orphan"
    )


class TrafficFlow(Base):
    """Analysed network traffic flow metadata (no raw packet payloads stored)."""

    __tablename__ = "traffic_flows"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    device_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("devices.id", ondelete="SET NULL"), nullable=True, index=True
    )
    source_ip: Mapped[str] = mapped_column(String(64), nullable=False)
    destination_ip: Mapped[str] = mapped_column(String(64), nullable=False)
    source_port: Mapped[int] = mapped_column(Integer, default=0)
    destination_port: Mapped[int] = mapped_column(Integer, default=0)
    protocol: Mapped[str] = mapped_column(String(24), nullable=False, default="TCP")
    flow_duration: Mapped[float] = mapped_column(Float, default=0.0)
    packet_count: Mapped[int] = mapped_column(Integer, default=1)
    packet_rate: Mapped[float] = mapped_column(Float, default=0.0)
    byte_count: Mapped[int] = mapped_column(Integer, default=0)
    direction: Mapped[str] = mapped_column(String(16), default="Outbound")
    raw_features_json: Mapped[str] = mapped_column(Text, default="{}")
    source_mode: Mapped[str] = mapped_column(String(32), default="simulation", index=True)
    predicted_category: Mapped[str] = mapped_column(String(32), default="Benign", index=True)
    detection_status: Mapped[str] = mapped_column(String(64), default="Normal Traffic", index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    attack_probability: Mapped[float] = mapped_column(Float, default=0.0)
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0)
    is_malicious: Mapped[bool] = mapped_column(Boolean, default=False, index=True)

    device: Mapped[Optional["Device"]] = relationship(back_populates="flows")


class Alert(Base):
    """Explainable security alert produced by the hybrid detection engine."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_uid: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    device_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("devices.id", ondelete="SET NULL"), nullable=True, index=True
    )
    flow_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("traffic_flows.id", ondelete="SET NULL"), nullable=True
    )
    source_ip: Mapped[str] = mapped_column(String(64), nullable=False)
    destination_ip: Mapped[str] = mapped_column(String(64), nullable=False)
    source_port: Mapped[int] = mapped_column(Integer, default=0)
    destination_port: Mapped[int] = mapped_column(Integer, default=0)
    protocol: Mapped[str] = mapped_column(String(24), default="TCP")
    predicted_category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    detection_status: Mapped[str] = mapped_column(
        String(64), nullable=False, default="Classified Attack", index=True
    )
    raw_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    model_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    attack_probability: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    hybrid_score: Mapped[float] = mapped_column(Float, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    evidence_summary: Mapped[str] = mapped_column(Text, nullable=False)
    shap_explanation_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    rule_hits_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="hybrid-v1")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="New", index=True)
    source_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="simulation")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    device: Mapped[Optional["Device"]] = relationship(back_populates="alerts")
    investigations: Mapped[List["Investigation"]] = relationship(
        back_populates="alert", cascade="all, delete-orphan", order_by="Investigation.created_at"
    )


class Investigation(Base):
    """Administrator investigation action, note, or controlled response record."""

    __tablename__ = "investigations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("alerts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    admin_username: Mapped[str] = mapped_column(String(64), nullable=False)
    action_type: Mapped[str] = mapped_column(String(48), nullable=False)
    previous_status: Mapped[str] = mapped_column(String(32), nullable=False)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    containment_action: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    alert: Mapped["Alert"] = relationship(back_populates="investigations")


class ModelVersion(Base):
    """Trained ML model artifact metadata and real evaluation metrics."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False, default="CICIoT2023")
    train_samples: Mapped[int] = mapped_column(Integer, default=0)
    test_samples: Mapped[int] = mapped_column(Integer, default=0)
    accuracy: Mapped[float] = mapped_column(Float, default=0.0)
    macro_precision: Mapped[float] = mapped_column(Float, default=0.0)
    macro_recall: Mapped[float] = mapped_column(Float, default=0.0)
    macro_f1: Mapped[float] = mapped_column(Float, default=0.0)
    weighted_f1: Mapped[float] = mapped_column(Float, default=0.0)
    false_positive_rate: Mapped[float] = mapped_column(Float, default=0.0)
    training_time_sec: Mapped[float] = mapped_column(Float, default=0.0)
    avg_inference_ms: Mapped[float] = mapped_column(Float, default=0.0)
    artifact_path: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class SystemSetting(Base):
    """Key-value persisted configuration settings."""

    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )
    updated_by: Mapped[str] = mapped_column(String(64), nullable=False, default="system")


class AuditLog(Base):
    """Immutable audit log of security and administrative actions."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_type: Mapped[str] = mapped_column(String(48), nullable=False, default="system")
    target_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    details: Mapped[str] = mapped_column(Text, nullable=False, default="")
    ip_context: Mapped[str] = mapped_column(String(64), nullable=False, default="local")
