"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.config import (
    MODEL_CATALOG,
    get_settings,
    is_real_api_key,
    resolve_openai_compatible_credentials,
)
from app.domain.llm.providers import check_ollama_available
from app.domain.schemas import HealthResponse
from app.infrastructure.database import check_db_health

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Return service liveness, database connectivity, and active provider config."""
    settings = get_settings()
    connected, dialect_name = await check_db_health()
    ollama_online, _tags = await check_ollama_available(settings.OLLAMA_BASE_URL, timeout=0.6)

    active_real_models = 0
    for entry in MODEL_CATALOG.values():
        if entry.provider == "ollama" and ollama_online:
            active_real_models += 1
        elif entry.provider == "openai_compatible":
            _base, api_key, _env = resolve_openai_compatible_credentials(settings, entry.model_id)
            if is_real_api_key(api_key):
                active_real_models += 1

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
        active_real_models=active_real_models,
    )
