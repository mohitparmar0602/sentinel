"""Password hashing and administrator authentication helpers."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from config.settings import get_settings
from src.database.models import Administrator


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random salt."""
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        120_000,
    ).hex()
    return f"pbkdf2_sha256${salt_hex}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash."""
    try:
        algorithm, salt_hex, expected_digest = stored_hash.split("$", 2)
    except ValueError:
        return False
    if algorithm != "pbkdf2_sha256":
        return False
    candidate_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        120_000,
    ).hex()
    return hmac.compare_digest(candidate_digest, expected_digest)


def ensure_default_admin(session: Session) -> Administrator:
    """Create the default administrator account if none exists yet."""
    settings = get_settings()
    existing = session.scalar(
        select(Administrator).where(Administrator.username == settings.admin_username)
    )
    if existing is not None:
        return existing
    admin = Administrator(
        username=settings.admin_username,
        full_name="Security Operations Admin",
        email="soc-admin@iotsentinel.local",
        password_hash=hash_password(settings.admin_default_password),
        role="Lead Security Administrator",
        is_active=True,
    )
    session.add(admin)
    session.flush()
    return admin


def authenticate_admin(session: Session, username: str, password: str) -> Administrator | None:
    """Validate credentials and update last_login on success."""
    admin = session.scalar(
        select(Administrator).where(
            Administrator.username == username.strip(),
            Administrator.is_active.is_(True),
        )
    )
    if admin is None or not verify_password(password, admin.password_hash):
        return None
    admin.last_login = datetime.now(timezone.utc)
    session.flush()
    return admin
