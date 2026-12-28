"""Base LLM provider interface and response model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized output returned by any LLM provider."""

    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    model_id: str
    provider: str


class LLMProvider(ABC):
    """Abstract async interface for chat/completion providers."""

    provider_name: str

    @abstractmethod
    async def generate(
        self,
        *,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate a completion given system and user prompts."""
