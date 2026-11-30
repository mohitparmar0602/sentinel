"""Audit logging service for recording security and administrative decisions."""

from __future__ import annotations

from typing import List

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from src.database.models import AuditLog


def log_audit_event(
    session: Session,
    actor: str,
    action: str,
    target_type: str = "system",
    target_id: str = "",
    details: str = "",
    ip_context: str = "localhost",
) -> AuditLog:
    """Persist a structured audit log entry."""
    entry = AuditLog(
        actor=actor,
        action=action,
        target_type=target_type,
        target_id=str(target_id),
        details=details,
        ip_context=ip_context,
    )
    session.add(entry)
    session.flush()
    return entry


def get_recent_audit_logs(session: Session, limit: int = 100) -> List[AuditLog]:
    """Return most recent audit logs."""
    stmt = select(AuditLog).order_by(desc(AuditLog.timestamp), desc(AuditLog.id)).limit(limit)
    return list(session.scalars(stmt).all())
