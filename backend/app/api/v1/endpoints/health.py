"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.config import get_settings
from app.domain.schemas import HealthResponse
from app.infrastructure.database import check_db_health

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Return service liveness, database connectivity, and active provider config."""
    settings = get_settings()
    connected, dialect_name = await check_db_health()
    return HealthResponse(
        status="ok" if connected else "degraded",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        database_dialect=dialect_name,
        database_connected=connected,
        llm_provider=settings.LLM_PROVIDER,
        default_model=settings.DEFAULT_MODEL,
        embedding_provider=settings.EMBEDDING_PROVIDER,
        embedding_model=settings.EMBEDDING_MODEL,
    )
