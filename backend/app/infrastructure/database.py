"""Async SQLAlchemy engine, session factory, and idempotent schema initialization."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.infrastructure.models import Base

logger = logging.getLogger(__name__)


def _build_engine(database_url: str) -> AsyncEngine:
    """Create an async SQLAlchemy engine tuned for PostgreSQL or SQLite."""
    kwargs: dict[str, object] = {"pool_pre_ping": True}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in database_url:
            kwargs["poolclass"] = StaticPool

    engine = create_async_engine(database_url, **kwargs)

    if database_url.startswith("sqlite"):

        @event.listens_for(engine.sync_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: object, _connection_record: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    """Return the singleton async engine configured via settings."""
    return _build_engine(get_settings().DATABASE_URL)


@lru_cache(maxsize=1)
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Return the singleton async session factory."""
    return async_sessionmaker(
        bind=get_engine(),
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding a scoped async database session."""
    session_factory = get_sessionmaker()
    async with session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def init_db(engine: AsyncEngine | None = None) -> None:
    """Create tables and PostgreSQL pgvector/GIN/HNSW indexes idempotently."""
    target_engine = engine or get_engine()
    dialect_name = target_engine.dialect.name

    async with target_engine.begin() as conn:
        if dialect_name == "postgresql":
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        await conn.run_sync(Base.metadata.create_all)

        if dialect_name == "postgresql":
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_document_chunks_content_fts "
                    "ON document_chunks USING GIN (to_tsvector('simple', content))"
                )
            )
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_document_chunks_content_tsv "
                    "ON document_chunks USING GIN (content_tsv)"
                )
            )
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )

    logger.info("Database schema initialized (dialect=%s)", dialect_name)


async def check_db_health(engine: AsyncEngine | None = None) -> tuple[bool, str]:
    """Verify database connectivity and return (connected, dialect_name)."""
    target_engine = engine or get_engine()
    dialect_name = target_engine.dialect.name
    try:
        async with target_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True, dialect_name
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return False, dialect_name


async def dispose_engine() -> None:
    """Dispose the cached engine cleanly during app shutdown."""
    if get_engine.cache_info().currsize > 0:
        await get_engine().dispose()
        get_engine.cache_clear()
        get_sessionmaker.cache_clear()
