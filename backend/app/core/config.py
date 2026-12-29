"""Application settings and model pricing catalog."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ProviderLiteral = Literal["mock", "ollama", "openai_compatible"]


@dataclass(frozen=True, slots=True)
class ModelCatalogEntry:
    """Metadata and pricing (USD per 1M tokens) for a supported LLM."""

    model_id: str
    display_name: str
    provider: ProviderLiteral
    input_price_per_1m: float
    output_price_per_1m: float
    is_local: bool
    description: str
    context_window: int = 128_000
    required_env: str | None = None
    api_base: str | None = None
    vendor: str = "custom"


MODEL_CATALOG: dict[str, ModelCatalogEntry] = {
    "mock-rag-pro": ModelCatalogEntry(
        model_id="mock-rag-pro",
        display_name="Mock RAG Pro",
        provider="mock",
        input_price_per_1m=0.25,
        output_price_per_1m=1.00,
        is_local=False,
        description="Baseline empresarial determinista con citas estrictas y abstención fiable.",
        context_window=128_000,
        required_env=None,
        vendor="demo",
    ),
    "mock-rag-fast": ModelCatalogEntry(
        model_id="mock-rag-fast",
        display_name="Mock RAG Fast",
        provider="mock",
        input_price_per_1m=0.05,
        output_price_per_1m=0.15,
        is_local=False,
        description="Modelo económico de baja latencia con síntesis concisa (1–2 chunks).",
        context_window=64_000,
        required_env=None,
        vendor="demo",
    ),
    "mock-local-llama": ModelCatalogEntry(
        model_id="mock-local-llama",
        display_name="Mock Local Llama",
        provider="mock",
        input_price_per_1m=0.00,
        output_price_per_1m=0.00,
        is_local=True,
        description="Despliegue local Ollama simulado con coste API de $0.00/1M.",
        context_window=32_768,
        required_env=None,
        vendor="demo",
    ),
    "llama3.2:3b": ModelCatalogEntry(
        model_id="llama3.2:3b",
        display_name="Llama 3.2 3B (Ollama)",
        provider="ollama",
        input_price_per_1m=0.00,
        output_price_per_1m=0.00,
        is_local=True,
        description="Modelo local Llama 3.2 3B servido por Ollama (OLLAMA_BASE_URL).",
        context_window=128_000,
        required_env="OLLAMA_BASE_URL",
        vendor="ollama",
    ),
    "qwen2.5:7b": ModelCatalogEntry(
        model_id="qwen2.5:7b",
        display_name="Qwen 2.5 7B (Ollama)",
        provider="ollama",
        input_price_per_1m=0.00,
        output_price_per_1m=0.00,
        is_local=True,
        description="Modelo local Qwen 2.5 7B servido por Ollama (OLLAMA_BASE_URL).",
        context_window=32_768,
        required_env="OLLAMA_BASE_URL",
        vendor="ollama",
    ),
    "gpt-4o-mini": ModelCatalogEntry(
        model_id="gpt-4o-mini",
        display_name="GPT-4o mini (OpenAI)",
        provider="openai_compatible",
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
        is_local=False,
        description="Modelo económico de OpenAI (requiere OPENAI_API_KEY).",
        context_window=128_000,
        required_env="OPENAI_API_KEY",
        vendor="openai",
    ),
    "gpt-4o": ModelCatalogEntry(
        model_id="gpt-4o",
        display_name="GPT-4o (OpenAI)",
        provider="openai_compatible",
        input_price_per_1m=2.50,
        output_price_per_1m=10.00,
        is_local=False,
        description="Modelo insignia de razonamiento de OpenAI (requiere OPENAI_API_KEY).",
        context_window=128_000,
        required_env="OPENAI_API_KEY",
        vendor="openai",
    ),
    "gemini-3.5-flash-lite": ModelCatalogEntry(
        model_id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite (Google)",
        provider="openai_compatible",
        input_price_per_1m=0.10,
        output_price_per_1m=0.40,
        is_local=False,
        description=("Gemini 3.5 Flash-Lite vía Google AI Studio (requiere GEMINI_API_KEY)."),
        context_window=1_000_000,
        required_env="GEMINI_API_KEY",
        api_base="https://generativelanguage.googleapis.com/v1beta/openai",
        vendor="gemini",
    ),
    "gemini-flash-lite-latest": ModelCatalogEntry(
        model_id="gemini-flash-lite-latest",
        display_name="Gemini Flash-Lite Latest (Google)",
        provider="openai_compatible",
        input_price_per_1m=0.10,
        output_price_per_1m=0.40,
        is_local=False,
        description=(
            "Alias estable Gemini Flash-Lite vía Google AI Studio (requiere GEMINI_API_KEY)."
        ),
        context_window=1_000_000,
        required_env="GEMINI_API_KEY",
        api_base="https://generativelanguage.googleapis.com/v1beta/openai",
        vendor="gemini",
    ),
    "qwen/qwen3.8-27b": ModelCatalogEntry(
        model_id="qwen/qwen3.8-27b",
        display_name="Qwen 3.8 27B (Groq)",
        provider="openai_compatible",
        input_price_per_1m=0.20,
        output_price_per_1m=0.60,
        is_local=False,
        description="Inferencia ultrarrápida Qwen 3.8 27B en Groq (requiere GROQ_API_KEY).",
        context_window=131_072,
        required_env="GROQ_API_KEY",
        api_base="https://api.groq.com/openai/v1",
        vendor="groq",
    ),
    "openai/gpt-oss-120b": ModelCatalogEntry(
        model_id="openai/gpt-oss-120b",
        display_name="GPT-OSS 120B (Groq)",
        provider="openai_compatible",
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
        is_local=False,
        description="Modelo abierto flagship GPT-OSS 120B en Groq (requiere GROQ_API_KEY).",
        context_window=131_072,
        required_env="GROQ_API_KEY",
        api_base="https://api.groq.com/openai/v1",
        vendor="groq",
    ),
}


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "rag-eval-bench"
    APP_VERSION: str = "1.1.0"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_eval_bench"

    LLM_PROVIDER: ProviderLiteral = "mock"
    DEFAULT_MODEL: str = "mock-rag-pro"
    JUDGE_MODEL: str = "mock-rag-judge"
    JUDGE_PROVIDER: ProviderLiteral = "mock"

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODELS: Annotated[list[str], NoDecode] = ["llama3.2:3b", "qwen2.5:7b"]

    OPENAI_API_BASE: str = "https://api.openai.com/v1"
    OPENAI_API_KEY: str = ""

    GEMINI_API_BASE: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    GEMINI_API_KEY: str = ""

    GROQ_API_BASE: str = "https://api.groq.com/openai/v1"
    GROQ_API_KEY: str = ""

    EMBEDDING_PROVIDER: ProviderLiteral = "mock"
    EMBEDDING_MODEL: str = "mock-embed-384"
    EMBEDDING_DIM: int = 384

    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 120
    RRF_K: int = 60
    MAX_UPLOAD_MB: int = 25
    AUTO_SEED_SAMPLES: bool = True

    CORS_ORIGINS: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://localhost",
        "http://127.0.0.1:5173",
    ]

    SAMPLE_DATA_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "sample"

    @field_validator("CORS_ORIGINS", "OLLAMA_MODELS", mode="before")
    @classmethod
    def parse_string_list(cls, value: str | list[str]) -> list[str]:
        """Accept JSON array strings, comma-separated strings, or Python lists."""
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in raw.split(",") if item.strip()]
        return []


_PLACEHOLDER_PREFIXES = (
    "your_",
    "your-",
    "replace_me",
    "replace-me",
    "changeme",
    "placeholder",
    "example",
    "sk-...",
    "gsk-...",
    "sk-your",
    "gsk-your",
    "aq.your",
    "<",
    "xxx",
)


def is_real_api_key(value: str | None) -> bool:
    """Return True only when value looks like a configured secret, not a template placeholder."""
    if not value:
        return False
    stripped = value.strip()
    if len(stripped) < 12:
        return False
    lower = stripped.lower()
    if lower in {"none", "null", "todo", "tbd", "changeme", "replace_me"}:
        return False
    return not lower.startswith(_PLACEHOLDER_PREFIXES)


def resolve_openai_compatible_credentials(
    settings: Settings,
    model_id: str | None = None,
) -> tuple[str, str, str]:
    """Return `(api_base, api_key, required_env)` for an OpenAI-compatible model."""
    entry = MODEL_CATALOG.get(model_id or "")
    vendor = entry.vendor if entry is not None else ""
    lower = (model_id or "").lower()

    if vendor == "gemini" or lower.startswith("gemini-"):
        return settings.GEMINI_API_BASE, settings.GEMINI_API_KEY, "GEMINI_API_KEY"
    if (
        vendor == "groq"
        or lower.startswith("openai/gpt-oss-")
        or lower.startswith("qwen/qwen3")
        or lower.startswith("llama-3.1-8b-instant")
        or "70b-versatile" in lower
    ):
        return settings.GROQ_API_BASE, settings.GROQ_API_KEY, "GROQ_API_KEY"
    return settings.OPENAI_API_BASE, settings.OPENAI_API_KEY, "OPENAI_API_KEY"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
