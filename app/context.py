"""Everything one process needs (API or worker): DB, models, checkpointer, graph."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from app import runlog
from app.config import Settings
from app.graph.deps import GraphDeps, Variant
from app.graph.workflow import build_graph
from app.llm.factory import Models, build_models
from app.store.db import make_engine, make_session_factory, psycopg_conninfo
from app.store.models import Base
from app.store.repo import DbSink, DbSource
from app.tracing import setup_tracing

log = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    engine: Engine
    sf: sessionmaker[Session]
    models: Models
    source: DbSource
    sink: DbSink
    deps: GraphDeps
    graph: Any
    _pool: Any = None
    _locks: dict[str, threading.Lock] = field(default_factory=dict)
    _locks_guard: threading.Lock = field(default_factory=threading.Lock)

    @property
    def is_postgres(self) -> bool:
        return self.engine.dialect.name == "postgresql"

    @classmethod
    def create(cls, settings: Settings, models: Models | None = None) -> AppContext:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        runlog.configure(settings.runlog_path)
        setup_tracing(settings.phoenix_collector_endpoint, settings.service_name)
        engine = make_engine(settings.database_url)
        if engine.dialect.name != "postgresql":
            Base.metadata.create_all(engine)  # tests; Postgres uses Alembic migrations
        sf = make_session_factory(engine)
        models = models or build_models(settings)
        source = DbSource(sf, models.embedder, settings)
        sink = DbSink(sf)
        deps = GraphDeps(
            settings=settings,
            chat=models.chat_small,
            chat_large=models.chat_large,
            source=source,
            sink=sink,
            variant=Variant(
                name="C" if settings.verifier() else "B", verify_with=settings.verifier()
            ),
        )
        pool = None
        if engine.dialect.name == "postgresql":
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            pool = ConnectionPool(
                psycopg_conninfo(settings.database_url),
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                max_size=10,
                open=True,
            )
            saver: Any = PostgresSaver(pool)  # type: ignore[arg-type]
            saver.setup()
        else:
            saver = InMemorySaver()
        graph = build_graph(deps, saver)
        log.info("context ready: db=%s models=%s", engine.dialect.name, models.mode)
        return cls(settings, engine, sf, models, source, sink, deps, graph, pool)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
        self.engine.dispose()

    @contextmanager
    def contract_lock(self, contract_id: str) -> Iterator[None]:
        """Serialize review decisions per contract: a thread lock in-process plus a Postgres
        advisory lock across processes."""
        with self._locks_guard:
            lock = self._locks.setdefault(contract_id, threading.Lock())
        with lock:
            if not self.is_postgres:
                yield
                return
            with self.engine.connect() as conn:
                conn.execute(text("SELECT pg_advisory_lock(hashtext(:k))"), {"k": contract_id})
                try:
                    yield
                finally:
                    conn.execute(
                        text("SELECT pg_advisory_unlock(hashtext(:k))"), {"k": contract_id}
                    )
                    conn.commit()
