"""Shared pytest fixtures for fast, deterministic async SQLite tests."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import fitz  # pymupdf
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

# Ensure mock providers and in-memory SQLite are configured before app imports.
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("JUDGE_PROVIDER", "mock")
os.environ.setdefault("EMBEDDING_PROVIDER", "mock")
os.environ.setdefault("DEFAULT_MODEL", "mock-rag-pro")
os.environ.setdefault("JUDGE_MODEL", "mock-rag-judge")
os.environ.setdefault("EMBEDDING_MODEL", "mock-embed-384")
os.environ.setdefault("EMBEDDING_DIM", "384")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("OPENAI_API_KEY", "")

from app.core.config import Settings, get_settings  # noqa: E402
from app.infrastructure import database as db_module  # noqa: E402
from app.infrastructure.database import _build_engine, get_db, init_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture
def sample_data_dir() -> Path:
    """Path to the bundled sample PDF and golden dataset directory."""
    return Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture
def sample_pdf_path(sample_data_dir: Path) -> Path:
    """Path to the generated 5-page AtlasPay sample architecture PDF."""
    return sample_data_dir / "sample_architecture.pdf"


@pytest.fixture
def sample_pdf_bytes(sample_pdf_path: Path) -> bytes:
    """Raw bytes of the generated sample architecture PDF."""
    assert sample_pdf_path.exists(), f"Missing sample PDF at {sample_pdf_path}"
    return sample_pdf_path.read_bytes()


@pytest.fixture
def test_settings(sample_data_dir: Path) -> Settings:
    """Deterministic Settings instance locked to mock providers and SQLite."""
    return Settings(
        DATABASE_URL="sqlite+aiosqlite:///:memory:",
        LLM_PROVIDER="mock",
        DEFAULT_MODEL="mock-rag-pro",
        JUDGE_PROVIDER="mock",
        JUDGE_MODEL="mock-rag-judge",
        EMBEDDING_PROVIDER="mock",
        EMBEDDING_MODEL="mock-embed-384",
        EMBEDDING_DIM=384,
        OPENAI_API_KEY="",
        SAMPLE_DATA_DIR=sample_data_dir,
    )


@pytest_asyncio.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    """Isolated async SQLite in-memory engine with StaticPool and FK enforcement."""
    engine = _build_engine("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def session_factory(db_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Async session factory bound to the isolated test engine."""
    return async_sessionmaker(
        bind=db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


@pytest_asyncio.fixture
async def db_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Scoped async database session for unit/integration tests."""
    async with session_factory() as session:
        yield session


@pytest_asyncio.fixture
async def client(
    db_engine: AsyncEngine,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[AsyncClient]:
    """HTTPX AsyncClient wired to the FastAPI app with isolated SQLite DB and mock providers."""
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("DEFAULT_MODEL", "mock-rag-pro")
    monkeypatch.setenv("JUDGE_MODEL", "mock-rag-judge")
    monkeypatch.setenv("EMBEDDING_MODEL", "mock-embed-384")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setenv("OPENAI_API_KEY", "")

    get_settings.cache_clear()
    monkeypatch.setattr(db_module, "get_engine", lambda: db_engine)

    async def _override_get_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            try:
                yield session
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_db] = _override_get_db
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as async_client:
            yield async_client
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()


@pytest.fixture
def make_pdf_bytes() -> Callable[[list[str]], bytes]:
    """Factory creating valid in-memory PDF bytes with one paragraph per page."""

    def _build(pages: list[str]) -> bytes:
        doc = fitz.open()
        try:
            for page_text in pages:
                page = doc.new_page(width=595, height=842)
                if page_text:
                    page.insert_textbox(
                        fitz.Rect(40, 40, 555, 800),
                        page_text,
                        fontsize=11,
                        fontname="helv",
                    )
            return doc.tobytes(deflate=True)
        finally:
            doc.close()

    return _build
