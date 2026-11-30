"""Application settings loader backed by environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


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

    app_name: str = os.getenv("APP_NAME", "IoT Sentinel AI")
    app_env: str = os.getenv("APP_ENV", "development")
    database_url: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{(BASE_DIR / 'data' / 'iot_sentinel.db').as_posix()}"
    )
    secret_key: str = os.getenv("SECRET_KEY", "dev-only-secret-change-in-prod")
    admin_username: str = os.getenv("ADMIN_USERNAME", "admin")
    admin_default_password: str = os.getenv("ADMIN_DEFAULT_PASSWORD", "Sentinel@2026!")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    classifier_confidence_threshold: float = float(
        os.getenv("CLASSIFIER_CONFIDENCE_THRESHOLD", "0.60")
    )
    attack_probability_gate: float = float(
        os.getenv("ATTACK_PROBABILITY_GATE", "0.85")
    )
    anomaly_score_threshold: float = float(
        os.getenv("ANOMALY_SCORE_THRESHOLD", "0.80")
    )
    hybrid_critical_threshold: float = float(
        os.getenv("HYBRID_CRITICAL_THRESHOLD", "0.80")
    )
    default_capture_interface: str = os.getenv("DEFAULT_CAPTURE_INTERFACE", "")
    simulation_batch_size: int = int(os.getenv("SIMULATION_BATCH_SIZE", "25"))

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
