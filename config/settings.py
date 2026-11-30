"""Application settings loader backed by environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


DEV_DEFAULT_SECRET_KEY = "dev-local-only-secret-not-for-production"
DEV_DEFAULT_ADMIN_PASSWORD = "dev-local-ephemeral-password"

KNOWN_INSECURE_DEFAULTS = {
    "",
    DEV_DEFAULT_SECRET_KEY,
    DEV_DEFAULT_ADMIN_PASSWORD,
    "dev-only-secret-change-in-prod",
    "change-this-in-production-use-strong-random-key",
    "Sentinel@2026!",
    "Sentinel@2026!ChangeMe",
    "<REPLACE_WITH_LOCAL_RANDOM_SECRET>",
    "<REPLACE_WITH_ADMIN_USERNAME>",
    "<REPLACE_WITH_LOCAL_ADMIN_PASSWORD>",
    "<REPLACE_WITH_STRONG_RANDOM_SECRET>",
    "<REPLACE_WITH_UNIQUE_STRONG_PASSWORD>",
    "YOUR_PRIVATE_RANDOM_SECRET",
    "YOUR_UNIQUE_STRONG_PASSWORD",
    "admin",
    "password",
    "changeme",
}


class ProductionConfigurationError(RuntimeError):
    """Raised when production startup lacks explicitly configured non-default secrets."""


def _cfg(key: str, default: str = "") -> str:
    """Read configuration from environment variables first, falling back to Streamlit secrets."""
    val = os.getenv(key)
    if val is not None and val != "":
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def _detect_cloud_hosted() -> bool:
    """Detect managed cloud container environments (Streamlit Community Cloud, HF Spaces, etc.)."""
    return bool(
        os.getenv("STREAMLIT_SHARING_MODE")
        or os.getenv("SPACE_ID")
        or os.getenv("IOT_SENTINEL_CLOUD")
        or Path("/mount/src").exists()
    )


def _resolve_runtime_env() -> str:
    return _cfg("APP_ENV", "development").strip().lower()


def _resolve_secret_key() -> str:
    env = _resolve_runtime_env()
    raw = _cfg("SECRET_KEY", "").strip()
    if env in {"production", "prod"}:
        return raw
    return raw or DEV_DEFAULT_SECRET_KEY


def _resolve_admin_password() -> str:
    env = _resolve_runtime_env()
    raw = _cfg("ADMIN_DEFAULT_PASSWORD", "").strip()
    if env in {"production", "prod"}:
        return raw
    return raw or DEV_DEFAULT_ADMIN_PASSWORD


@dataclass(frozen=True)
class Settings:
    """Central configuration for paths, database, detection thresholds, and security."""

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    sample_data_dir: Path = BASE_DIR / "data" / "samples"
    models_dir: Path = BASE_DIR / "models"
    rf_model_dir: Path = BASE_DIR / "models" / "random_forest"
    xgb_model_dir: Path = BASE_DIR / "models" / "xgboost"
    if_model_dir: Path = BASE_DIR / "models" / "isolation_forest"
    preprocessing_dir: Path = BASE_DIR / "models" / "preprocessing"
    exports_dir: Path = BASE_DIR / "exports"

    app_name: str = field(default_factory=lambda: _cfg("APP_NAME", "IoT Sentinel AI"))
    app_env: str = field(default_factory=_resolve_runtime_env)
    database_url: str = field(
        default_factory=lambda: _cfg(
            "DATABASE_URL", f"sqlite:///{(BASE_DIR / 'data' / 'iot_sentinel.db').as_posix()}"
        )
    )
    secret_key: str = field(default_factory=_resolve_secret_key)
    admin_username: str = field(default_factory=lambda: _cfg("ADMIN_USERNAME", "admin").strip() or "admin")
    admin_default_password: str = field(default_factory=_resolve_admin_password)
    log_level: str = field(default_factory=lambda: _cfg("LOG_LEVEL", "INFO"))
    app_timezone: str = field(default_factory=lambda: _cfg("APP_TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata")
    is_cloud_hosted: bool = field(default_factory=_detect_cloud_hosted)

    def __post_init__(self) -> None:
        self.validate_security_config()

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() in {"production", "prod"}

    @property
    def is_ephemeral_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    def validate_security_config(self) -> None:
        """Reject missing or known development secrets whenever APP_ENV is production."""
        if not self.is_production:
            return
        if not self.secret_key or self.secret_key in KNOWN_INSECURE_DEFAULTS or len(self.secret_key) < 16:
            raise ProductionConfigurationError(
                "Production startup aborted: SECRET_KEY must be explicitly configured with a "
                "strong random secret (at least 16 characters) and cannot use a development/placeholder default."
            )
        if (
            not self.admin_username
            or self.admin_username in {"<REPLACE_WITH_ADMIN_USERNAME>"}
        ):
            raise ProductionConfigurationError(
                "Production startup aborted: ADMIN_USERNAME cannot use the template placeholder."
            )
        if (
            not self.admin_default_password
            or self.admin_default_password in KNOWN_INSECURE_DEFAULTS
            or len(self.admin_default_password) < 12
        ):
            raise ProductionConfigurationError(
                "Production startup aborted: ADMIN_DEFAULT_PASSWORD must be explicitly configured "
                "(at least 12 characters) and cannot use a known development/placeholder default."
            )

    classifier_confidence_threshold: float = float(
        _cfg("CLASSIFIER_CONFIDENCE_THRESHOLD", "0.60")
    )
    attack_probability_gate: float = float(
        _cfg("ATTACK_PROBABILITY_GATE", "0.85")
    )
    anomaly_score_threshold: float = float(
        _cfg("ANOMALY_SCORE_THRESHOLD", "0.80")
    )
    hybrid_critical_threshold: float = float(
        _cfg("HYBRID_CRITICAL_THRESHOLD", "0.80")
    )
    default_capture_interface: str = _cfg("DEFAULT_CAPTURE_INTERFACE", "")
    simulation_batch_size: int = int(_cfg("SIMULATION_BATCH_SIZE", "25"))

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.sample_data_dir,
            self.rf_model_dir,
            self.xgb_model_dir,
            self.if_model_dir,
            self.preprocessing_dir,
            self.exports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance with directories initialized."""
    settings = Settings()
    settings.ensure_directories()
    return settings
