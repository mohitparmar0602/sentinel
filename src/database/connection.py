"""SQLAlchemy engine and session management for SQLite persistence."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config.settings import get_settings


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


_engines: dict[str, Engine] = {}
_session_factories: dict[str, sessionmaker] = {}


def get_engine(database_url: str | None = None) -> Engine:
    """Create or return a cached SQLAlchemy engine for the given URL."""
    url = database_url or get_settings().database_url
    if url not in _engines:
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        engine = create_engine(url, echo=False, future=True, connect_args=connect_args)
        if url.startswith("sqlite"):
            @event.listens_for(engine, "connect")
            def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.close()
        _engines[url] = engine
        _session_factories[url] = sessionmaker(
            bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
    return _engines[url]


def get_session_factory(database_url: str | None = None) -> sessionmaker:
    """Return a sessionmaker bound to the target database URL."""
    url = database_url or get_settings().database_url
    get_engine(url)
    return _session_factories[url]


def _ensure_sqlite_migrations(engine: Engine) -> None:
    """Safely add Phase 4 columns when upgrading an existing SQLite database file."""
    with engine.begin() as conn:
        for tbl, col, ddl in (
            ("traffic_flows", "detection_status", "VARCHAR(64) NOT NULL DEFAULT 'Normal Traffic'"),
            ("traffic_flows", "attack_probability", "FLOAT NOT NULL DEFAULT 0.0"),
            ("alerts", "detection_status", "VARCHAR(64) NOT NULL DEFAULT 'Classified Attack'"),
            ("alerts", "attack_probability", "FLOAT NOT NULL DEFAULT 0.0"),
        ):
            cols = {
                row[1]
                for row in conn.exec_driver_sql(f"PRAGMA table_info({tbl});").fetchall()
            }
            if cols and col not in cols:
                conn.exec_driver_sql(f"ALTER TABLE {tbl} ADD COLUMN {col} {ddl};")


def init_db(database_url: str | None = None) -> Engine:
    """Create all database tables if they do not yet exist and apply lightweight migrations."""
    import src.database.models  # noqa: F401 - ensures models are registered

    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)
    if engine.dialect.name == "sqlite":
        _ensure_sqlite_migrations(engine)
    return engine


@contextmanager
def get_db_session(database_url: str | None = None) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session scope."""
    factory = get_session_factory(database_url)
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
