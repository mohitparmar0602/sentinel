"""Security hardening tests for production secrets validation and admin bootstrap."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from config.settings import (
    DEV_DEFAULT_ADMIN_PASSWORD,
    DEV_DEFAULT_SECRET_KEY,
    ProductionConfigurationError,
    Settings,
    get_settings,
)
from src.database.connection import get_db_session, init_db
from src.security.authentication import authenticate_admin, ensure_default_admin, hash_password


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("APP_ENV", "SECRET_KEY", "ADMIN_DEFAULT_PASSWORD", "ADMIN_USERNAME", "DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()


def test_production_startup_fails_without_secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("ADMIN_DEFAULT_PASSWORD", "UniqueProdAdmin!2026#Sec")

    with pytest.raises(ProductionConfigurationError, match="SECRET_KEY"):
        Settings()
    get_settings.cache_clear()


def test_production_startup_fails_without_admin_password(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", "x9K!mQ7pL2vR8zT4wN6yB1cD3fG5hJ0s")

    with pytest.raises(ProductionConfigurationError, match="ADMIN_DEFAULT_PASSWORD"):
        Settings()
    get_settings.cache_clear()


@pytest.mark.parametrize(
    "bad_secret,bad_pwd",
    [
        (DEV_DEFAULT_SECRET_KEY, "UniqueProdAdmin!2026#Sec"),
        ("dev-only-secret-change-in-prod", "UniqueProdAdmin!2026#Sec"),
        ("x9K!mQ7pL2vR8zT4wN6yB1cD3fG5hJ0s", DEV_DEFAULT_ADMIN_PASSWORD),
        ("x9K!mQ7pL2vR8zT4wN6yB1cD3fG5hJ0s", "Sentinel@2026!"),
        ("x9K!mQ7pL2vR8zT4wN6yB1cD3fG5hJ0s", "<REPLACE_WITH_LOCAL_ADMIN_PASSWORD>"),
        ("<REPLACE_WITH_LOCAL_RANDOM_SECRET>", "UniqueProdAdmin!2026#Sec"),
        ("short", "UniqueProdAdmin!2026#Sec"),
    ],
)
def test_known_dev_defaults_rejected_in_production(
    monkeypatch: pytest.MonkeyPatch, bad_secret: str, bad_pwd: str
) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", bad_secret)
    monkeypatch.setenv("ADMIN_DEFAULT_PASSWORD", bad_pwd)

    with pytest.raises(ProductionConfigurationError):
        Settings()
    get_settings.cache_clear()


def test_development_configuration_continues_to_work(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "development")
    settings = get_settings()
    assert not settings.is_production
    assert settings.secret_key == DEV_DEFAULT_SECRET_KEY
    assert settings.admin_default_password == DEV_DEFAULT_ADMIN_PASSWORD

    db_url = f"sqlite:///{(tmp_path / 'dev_ok.db').as_posix()}"
    init_db(db_url)
    with get_db_session(db_url) as session:
        admin = ensure_default_admin(session)
        assert authenticate_admin(session, admin.username, DEV_DEFAULT_ADMIN_PASSWORD) is not None
    get_settings.cache_clear()


def test_existing_admin_preserved_in_production(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_env(monkeypatch)
    db_url = f"sqlite:///{(tmp_path / 'prod_preserve.db').as_posix()}"
    init_db(db_url)

    # First create an administrator with a pre-existing hash
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", "x9K!mQ7pL2vR8zT4wN6yB1cD3fG5hJ0s")
    monkeypatch.setenv("ADMIN_DEFAULT_PASSWORD", "InitialProdSecret!9988")
    get_settings.cache_clear()

    with get_db_session(db_url) as session:
        adm1 = ensure_default_admin(session)
        original_hash = adm1.password_hash

    # Even if ADMIN_DEFAULT_PASSWORD rotates later, existing admin password hash is preserved
    monkeypatch.setenv("ADMIN_DEFAULT_PASSWORD", "RotatedDifferentSecret!7766")
    get_settings.cache_clear()
    with get_db_session(db_url) as session:
        adm2 = ensure_default_admin(session)
        assert adm2.password_hash == original_hash
        assert authenticate_admin(session, "admin", "InitialProdSecret!9988") is not None
        assert authenticate_admin(session, "admin", "RotatedDifferentSecret!7766") is None
    get_settings.cache_clear()


def test_no_credentials_rendered_in_production_login_screen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_env(monkeypatch)
    prod_secret = "x9K!mQ7pL2vR8zT4wN6yB1cD3fG5hJ0s"
    prod_pass = "SuperSecretProdAuth!2026"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", prod_secret)
    monkeypatch.setenv("ADMIN_DEFAULT_PASSWORD", prod_pass)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'prod_ui.db').as_posix()}")
    get_settings.cache_clear()

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    rendered_text = " ".join(
        [getattr(el, "value", "") for el in list(at.caption) + list(at.markdown) + list(at.text_input)]
    )
    assert prod_pass not in rendered_text
    assert prod_secret not in rendered_text
    assert DEV_DEFAULT_ADMIN_PASSWORD not in rendered_text
    assert "Sentinel@2026" not in rendered_text
    get_settings.cache_clear()


def test_placeholder_admin_username_rejected_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", "x9K!mQ7pL2vR8zT4wN6yB1cD3fG5hJ0s")
    monkeypatch.setenv("ADMIN_USERNAME", "<REPLACE_WITH_ADMIN_USERNAME>")
    monkeypatch.setenv("ADMIN_DEFAULT_PASSWORD", "UniqueProdAdmin!2026#Sec")

    with pytest.raises(ProductionConfigurationError, match="ADMIN_USERNAME"):
        Settings()
    get_settings.cache_clear()
