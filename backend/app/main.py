"""FastAPI application entrypoint for rag-eval-bench."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select

from app.api.v1.endpoints.documents import _ensure_sample_pdf, _ingest_pdf_bytes
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.infrastructure.database import dispose_engine, get_sessionmaker, init_db
from app.infrastructure.models import Document

logger = logging.getLogger(__name__)


async def _auto_seed_sample_documents() -> None:
    """Seed both corporate sample PDFs on startup when the documents table is empty."""
    settings = get_settings()
    if not settings.AUTO_SEED_SAMPLES:
        return
    try:
        session_factory = get_sessionmaker()
        async with session_factory() as session:
            count = (await session.execute(select(func.count(Document.id)))).scalar_one()
            if count > 0:
                return
            for sample_key in ("architecture", "convenio"):
                pdf_path = _ensure_sample_pdf(settings.SAMPLE_DATA_DIR, sample=sample_key)
                await _ingest_pdf_bytes(
                    session=session,
                    data=pdf_path.read_bytes(),
                    filename=pdf_path.name,
                    settings=settings,
                    reuse_existing=True,
                )
            logger.info("Auto-seeded sample corporate PDFs into empty database.")
    except Exception as exc:
        logger.warning("Skipping sample auto-seed on startup: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize database schema on startup and dispose pools on shutdown."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    logger.info("Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)
    await init_db()
    await _auto_seed_sample_documents()
    yield
    await dispose_engine()
    logger.info("Shutdown complete for %s", settings.APP_NAME)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Production-grade hybrid RAG workbench with pgvector + FTS RRF retrieval, "
            "LLM-as-a-Judge evaluation, citation verification, and FinOps cost tracking."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled application error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )

    app.include_router(api_router, prefix="/api/v1")

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "app": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    return app


app = create_app()
