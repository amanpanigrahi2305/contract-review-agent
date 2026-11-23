"""Shared fixtures. Tests use the fake model and fake embedder only (no tokens).

Tests marked `pg` need Postgres with pgvector. They use TEST_DATABASE_URL (CI sets it) or
the local docker-compose database (`make up`), and are skipped when neither is reachable.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url

LOCAL_TEST_URL = "postgresql+psycopg://cra:cra@localhost:5433/cra_test"


def _pg_url() -> str | None:
    url = os.environ.get("TEST_DATABASE_URL", LOCAL_TEST_URL)
    u = make_url(url)
    try:
        admin = create_engine(
            u.set(database="postgres"),
            isolation_level="AUTOCOMMIT",
            connect_args={"connect_timeout": 2},
        )
        with admin.connect() as c:
            exists = c.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": u.database}
            ).first()
            if not exists:
                c.execute(text(f'CREATE DATABASE "{u.database}"'))
        admin.dispose()
        return url
    except Exception:
        return None


@pytest.fixture(scope="session")
def pg_url() -> str:
    url = _pg_url()
    if url is None:
        pytest.skip("Postgres not reachable (set TEST_DATABASE_URL or run `make up`)")
    return url


@pytest.fixture
def pg_engine(pg_url: str) -> Iterator[Engine]:
    """A clean, migrated test database (runs the real Alembic migrations)."""
    from alembic import command
    from alembic.config import Config

    engine = create_engine(pg_url)
    with engine.begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE"))
        c.execute(text("CREATE SCHEMA public"))
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", pg_url)
    cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, "head")
    yield engine
    engine.dispose()
