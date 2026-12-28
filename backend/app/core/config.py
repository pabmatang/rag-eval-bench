"""Application settings and model pricing catalog."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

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


MODEL_CATALOG: dict[str, ModelCatalogEntry] = {
    "mock-rag-pro": ModelCatalogEntry(
        model_id="mock-rag-pro",
        display_name="Mock RAG Pro",
        provider="mock",
        input_price_per_1m=0.25,
        output_price_per_1m=1.00,
        is_local=False,
        description="Simulated enterprise baseline with strict citations and abstention.",
        context_window=128_000,
    ),
    "mock-rag-fast": ModelCatalogEntry(
        model_id="mock-rag-fast",
        display_name="Mock RAG Fast",
        provider="mock",
        input_price_per_1m=0.05,
        output_price_per_1m=0.15,
        is_local=False,
        description="Simulated budget low-latency model with concise single-chunk synthesis.",
        context_window=64_000,
    ),
    "mock-local-llama": ModelCatalogEntry(
        model_id="mock-local-llama",
        display_name="Mock Local Llama",
        provider="mock",
        input_price_per_1m=0.00,
        output_price_per_1m=0.00,
        is_local=True,
        description="Simulated local Ollama deployment with zero API cost.",
        context_window=32_768,
    ),
    "llama3.2": ModelCatalogEntry(
        model_id="llama3.2",
        display_name="Llama 3.2 (Ollama)",
        provider="ollama",
        input_price_per_1m=0.00,
        output_price_per_1m=0.00,
        is_local=True,
        description="Local Llama 3.2 served through Ollama.",
        context_window=128_000,
    ),
    "qwen2.5:7b": ModelCatalogEntry(
        model_id="qwen2.5:7b",
        display_name="Qwen 2.5 7B (Ollama)",
        provider="ollama",
        input_price_per_1m=0.00,
        output_price_per_1m=0.00,
        is_local=True,
        description="Local Qwen 2.5 7B model served through Ollama.",
        context_window=32_768,
    ),
    "gpt-4o-mini": ModelCatalogEntry(
        model_id="gpt-4o-mini",
        display_name="GPT-4o mini",
        provider="openai_compatible",
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
        is_local=False,
        description="Cost-efficient OpenAI-compatible general model.",
        context_window=128_000,
    ),
    "gpt-4o": ModelCatalogEntry(
        model_id="gpt-4o",
        display_name="GPT-4o",
        provider="openai_compatible",
        input_price_per_1m=2.50,
        output_price_per_1m=10.00,
        is_local=False,
        description="Flagship OpenAI-compatible reasoning and synthesis model.",
        context_window=128_000,
    ),
    "gemini-2.0-flash": ModelCatalogEntry(
        model_id="gemini-2.0-flash",
        display_name="Gemini 2.0 Flash",
        provider="openai_compatible",
        input_price_per_1m=0.10,
        output_price_per_1m=0.40,
        is_local=False,
        description="Fast low-cost Gemini model via OpenAI-compatible endpoint.",
        context_window=1_000_000,
    ),
    "llama-3.3-70b-versatile": ModelCatalogEntry(
        model_id="llama-3.3-70b-versatile",
        display_name="Llama 3.3 70B Versatile (Groq)",
        provider="openai_compatible",
        input_price_per_1m=0.59,
        output_price_per_1m=0.79,
        is_local=False,
        description="High-throughput Llama 3.3 70B via Groq OpenAI-compatible API.",
        context_window=128_000,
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
    APP_VERSION: str = "1.0.0"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_eval_bench"

    LLM_PROVIDER: ProviderLiteral = "mock"
    DEFAULT_MODEL: str = "mock-rag-pro"
    JUDGE_MODEL: str = "mock-rag-judge"
    JUDGE_PROVIDER: ProviderLiteral = "mock"

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OPENAI_API_BASE: str = "https://api.openai.com/v1"
    OPENAI_API_KEY: str = ""

    EMBEDDING_PROVIDER: ProviderLiteral = "mock"
    EMBEDDING_MODEL: str = "mock-embed-384"
    EMBEDDING_DIM: int = 384

    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 120
    RRF_K: int = 60
    MAX_UPLOAD_MB: int = 25

    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://localhost",
        "http://127.0.0.1:5173",
    ]

    SAMPLE_DATA_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "sample"

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
