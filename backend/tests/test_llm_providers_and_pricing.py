"""Tests for FinOps pricing math, MockProvider profiles, and HTTP-backed providers."""

from __future__ import annotations

import json
import math

import httpx
import pytest

from app.core.config import MODEL_CATALOG, Settings
from app.domain.evaluation.deterministic import detect_abstention
from app.domain.evaluation.judge import JUDGE_SYSTEM_PROMPT, JudgeScore
from app.domain.llm.pricing import compute_query_cost, get_model_entry, project_monthly_cost
from app.domain.llm.providers import (
    MockProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    get_llm_provider,
)
from app.domain.rag.embeddings import OllamaEmbeddingProvider, OpenAICompatibleEmbeddingProvider


def test_pricing_exact_math_and_monthly_projection() -> None:
    """Cost per query and 10k monthly projections match MODEL_CATALOG exactly."""
    # mock-rag-pro: $0.25/1M in, $1.00/1M out
    cost_pro = compute_query_cost("mock-rag-pro", tokens_in=2_000, tokens_out=500)
    expected_pro = round((2_000 / 1_000_000) * 0.25 + (500 / 1_000_000) * 1.00, 8)
    assert cost_pro == expected_pro
    assert project_monthly_cost(cost_pro, 10_000) == round(expected_pro * 10_000, 4)

    # gpt-4o: $2.50/1M in, $10.00/1M out
    cost_4o = compute_query_cost("gpt-4o", tokens_in=1_000, tokens_out=1_000)
    assert math.isclose(cost_4o, 0.0125, rel_tol=1e-9)
    assert project_monthly_cost(cost_4o, 10_000) == 125.0

    # Local/free models cost exactly 0.0
    for local_id in ("mock-local-llama", "llama3.2", "qwen2.5:7b"):
        assert compute_query_cost(local_id, tokens_in=50_000, tokens_out=20_000) == 0.0
        assert project_monthly_cost(0.0, 10_000) == 0.0

    # Unknown model safely returns 0.0
    assert get_model_entry("does-not-exist") is None
    assert compute_query_cost("does-not-exist", tokens_in=10_000, tokens_out=5_000) == 0.0

    # Negative values clamp cleanly to 0.0
    assert compute_query_cost("gpt-4o", tokens_in=-100, tokens_out=-50) == 0.0
    assert project_monthly_cost(-1.0, 10_000) == 0.0
    assert project_monthly_cost(1.0, -10) == 0.0
    assert get_model_entry("gpt-4o-mini") == MODEL_CATALOG["gpt-4o-mini"]


@pytest.mark.asyncio
async def test_mock_provider_distinct_profiles_and_citations() -> None:
    """MockProvider emits distinct reproducible profiles and grounded inline citations."""
    provider = MockProvider()
    system_prompt = "Answer strictly from context."
    user_prompt = (
        "CONTEXT:\n"
        "[1] (sample_architecture.pdf | p.2)\n"
        "El SLA contractual mensual del plan Enterprise es del 99.95%. "
        "La latencia objetivo p95 para autorizaciones es de 120 ms y p99 es de 240 ms. "
        "La capacidad sostenida certificada del clúster es de 8,500 TPS.\n\n"
        "QUESTION:\n"
        "¿Cuál es el SLA contractual del plan Enterprise, la latencia p95 y los TPS?"
    )

    pro = await provider.generate(
        model_id="mock-rag-pro", system_prompt=system_prompt, user_prompt=user_prompt
    )
    fast = await provider.generate(
        model_id="mock-rag-fast", system_prompt=system_prompt, user_prompt=user_prompt
    )
    local = await provider.generate(
        model_id="mock-local-llama", system_prompt=system_prompt, user_prompt=user_prompt
    )

    # Distinct latency bands per profile
    assert fast.latency_ms < pro.latency_ms < local.latency_ms
    assert pro.tokens_in > 0 and pro.tokens_out > 0
    assert fast.provider == "mock"
    assert "[sample_architecture.pdf, pág. 2]" in pro.text
    assert "[sample_architecture.pdf, pág. 2]" in fast.text
    assert "99.95%" in pro.text

    # Deterministic repeatability
    pro_repeat = await provider.generate(
        model_id="mock-rag-pro", system_prompt=system_prompt, user_prompt=user_prompt
    )
    assert pro == pro_repeat


@pytest.mark.asyncio
async def test_mock_provider_abstention_es_en_and_empty_context() -> None:
    """MockProvider abstains when queried facts are missing or context is empty."""
    provider = MockProvider()
    es_prompt = (
        "CONTEXT:\n"
        "[1] (sample.pdf | p.1)\n"
        "AtlasPay v3.2 despliega 14 microservicios sobre Kubernetes 1.31.\n\n"
        "QUESTION:\n"
        "¿Cuál es el salario anual del CEO y la fecha de lanzamiento en blockchain?"
    )
    es_resp = await provider.generate(
        model_id="mock-rag-pro", system_prompt="RAG", user_prompt=es_prompt
    )
    assert detect_abstention(es_resp.text) is True

    en_prompt = (
        "CONTEXT:\n"
        "[1] (sample.pdf | p.1)\n"
        "AtlasPay v3.2 deploys 14 microservices on Kubernetes 1.31.\n\n"
        "QUESTION:\n"
        "What is the annual salary of the CEO?"
    )
    en_resp = await provider.generate(
        model_id="mock-rag-pro", system_prompt="RAG", user_prompt=en_prompt
    )
    assert detect_abstention(en_resp.text) is True

    empty_resp = await provider.generate(
        model_id="mock-rag-pro", system_prompt="RAG", user_prompt="QUESTION:\nWhat is the SLA?"
    )
    assert detect_abstention(empty_resp.text) is True


@pytest.mark.asyncio
async def test_mock_provider_judge_returns_strict_json() -> None:
    """When invoked as judge, MockProvider outputs strict schema-valid JSON."""
    provider = MockProvider()
    user_prompt = (
        "QUESTION:\n¿Cuál es el SLA?\n\n"
        "EXPECTED_ANSWER:\nEl SLA mensual es 99.95%.\n\n"
        "CONTEXT:\n[1] (doc.pdf | p.2)\nEl SLA contractual mensual es del 99.95%.\n\n"
        "MODEL_ANSWER:\nEl SLA contractual mensual es del 99.95% [1].\n\n"
        "IS_UNANSWERABLE:\nfalse"
    )
    resp = await provider.generate(
        model_id="mock-rag-judge",
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        json_mode=True,
    )
    score = JudgeScore.model_validate(json.loads(resp.text))
    assert score.faithfulness >= 0.8
    assert score.hallucination_detected is False
    assert score.reasoning


@pytest.mark.asyncio
async def test_ollama_provider_with_mock_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """OllamaProvider sends expected /api/chat payload and extracts token counts."""
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "message": {"content": "SLA is 99.95% [1]."},
                "prompt_eval_count": 111,
                "eval_count": 22,
            },
        )

    real_client = httpx.AsyncClient

    def fake_client(*args, **kwargs) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", fake_client)

    provider = OllamaProvider(base_url="http://ollama.local:11434/")
    resp = await provider.generate(
        model_id="llama3.2",
        system_prompt="Be concise.",
        user_prompt="What is the SLA?",
        temperature=0.2,
        json_mode=True,
    )

    assert len(captured) == 1
    assert str(captured[0].url) == "http://ollama.local:11434/api/chat"
    body = json.loads(captured[0].content.decode("utf-8"))
    assert body["model"] == "llama3.2"
    assert body["stream"] is False
    assert body["format"] == "json"
    assert body["options"] == {"temperature": 0.2, "num_predict": 768}
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["content"] == "What is the SLA?"

    assert resp.text == "SLA is 99.95% [1]."
    assert resp.tokens_in == 111
    assert resp.tokens_out == 22
    assert resp.provider == "ollama"
    assert resp.latency_ms >= 0.0


@pytest.mark.asyncio
async def test_ollama_provider_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    """OllamaProvider propagates HTTP errors loudly."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model not loaded"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_client(
            *args, transport=httpx.MockTransport(handler), **kwargs
        ),
    )

    provider = OllamaProvider(base_url="http://ollama.local:11434")
    with pytest.raises(httpx.HTTPStatusError):
        await provider.generate(
            model_id="llama3.2",
            system_prompt="sys",
            user_prompt="usr",
        )


@pytest.mark.asyncio
async def test_openai_compatible_provider_with_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAICompatibleProvider sends auth header, JSON mode, and parses usage."""
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 250, "completion_tokens": 45},
            },
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_client(
            *args, transport=httpx.MockTransport(handler), **kwargs
        ),
    )

    provider = OpenAICompatibleProvider(
        api_base="https://api.example.com/v1/",
        api_key="sk-test-secret",
    )
    resp = await provider.generate(
        model_id="gpt-4o-mini",
        system_prompt="Return JSON.",
        user_prompt="Score this.",
        temperature=0.0,
        json_mode=True,
    )

    assert len(captured) == 1
    assert str(captured[0].url) == "https://api.example.com/v1/chat/completions"
    assert captured[0].headers["authorization"] == "Bearer sk-test-secret"
    body = json.loads(captured[0].content.decode("utf-8"))
    assert body["model"] == "gpt-4o-mini"
    assert body["temperature"] == 0.0
    assert body["response_format"] == {"type": "json_object"}

    assert resp.text == '{"ok": true}'
    assert resp.tokens_in == 250
    assert resp.tokens_out == 45
    assert resp.provider == "openai_compatible"


@pytest.mark.asyncio
async def test_openai_compatible_provider_no_key_and_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omits Authorization header when api_key is empty and raises on HTTP 401."""
    captured_headers: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(request.headers)
        return httpx.Response(401, json={"error": "unauthorized"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_client(
            *args, transport=httpx.MockTransport(handler), **kwargs
        ),
    )

    provider = OpenAICompatibleProvider(api_base="https://api.example.com/v1", api_key="")
    with pytest.raises(httpx.HTTPStatusError):
        await provider.generate(model_id="gpt-4o-mini", system_prompt="sys", user_prompt="usr")

    assert "authorization" not in {k.lower() for k in captured_headers[0].keys()}


@pytest.mark.asyncio
async def test_http_embedding_providers_with_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ollama legacy 404 fallback and OpenAI index sorting work cleanly."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path == "/api/embed":
            return httpx.Response(404)
        if request.url.path == "/api/embeddings":
            return httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3]})
        if request.url.path == "/v1/embeddings":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                },
            )
        return httpx.Response(404)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_client(
            *args, transport=httpx.MockTransport(handler), **kwargs
        ),
    )

    ollama_emb = OllamaEmbeddingProvider(base_url="http://ollama:11434", model="nomic-embed-text")
    assert await ollama_emb.embed_texts(["a"]) == [[0.1, 0.2, 0.3]]
    assert "/api/embed" in calls[0]
    assert "/api/embeddings" in calls[1]

    openai_emb = OpenAICompatibleEmbeddingProvider(
        api_base="https://api.example.com/v1", api_key="sk-key", model="text-embedding-3-small"
    )
    assert await openai_emb.embed_texts(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]


def test_get_llm_provider_factory_and_invalid(test_settings: Settings) -> None:
    """Factory creates valid providers, routes OpenAI/Gemini/Groq, and rejects unknown names."""
    assert isinstance(get_llm_provider("mock", test_settings), MockProvider)
    assert isinstance(get_llm_provider("ollama", test_settings), OllamaProvider)
    assert isinstance(
        get_llm_provider("openai_compatible", test_settings), OpenAICompatibleProvider
    )

    cfg = Settings(
        OPENAI_API_KEY="sk-openai",
        OPENAI_API_BASE="https://api.openai.com/v1",
        GEMINI_API_KEY="AIza-gemini",
        GEMINI_API_BASE="https://generativelanguage.googleapis.com/v1beta/openai",
        GROQ_API_KEY="gsk-groq",
        GROQ_API_BASE="https://api.groq.com/openai/v1",
    )
    openai_p = get_llm_provider("openai_compatible", cfg, model_id="gpt-4o-mini")
    assert isinstance(openai_p, OpenAICompatibleProvider)
    assert openai_p.api_key == "sk-openai"

    gemini_p = get_llm_provider("openai_compatible", cfg, model_id="gemini-3.5-flash-lite")
    assert isinstance(gemini_p, OpenAICompatibleProvider)
    assert gemini_p.api_key == "AIza-gemini"
    assert "generativelanguage.googleapis.com" in gemini_p.api_base

    groq_p = get_llm_provider("openai_compatible", cfg, model_id="qwen/qwen3.8-27b")
    assert isinstance(groq_p, OpenAICompatibleProvider)
    assert groq_p.api_key == "gsk-groq"
    assert "api.groq.com" in groq_p.api_base

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        get_llm_provider("unknown_provider", test_settings)


def test_mock_provider_does_not_split_abbreviations_or_emit_numbering_fragments() -> None:
    """Sentence splitter keeps `Art.`, `pág.`, and `S.L.` intact without `1–3)` fragments."""
    from app.domain.llm.providers import _split_clean_sentences

    sample = (
        "Objeto y Teletrabajo (Art. 1–3)\n"
        "Convenio de Grupo NovaTech España S.L., vigente desde 2026.\n"
        "Art. 1 — Modalidad híbrida: El personal trabaja 3 días en remoto y 2 en oficina.\n"
        "Ver resumen en pág. 2 del documento oficial.\n"
        "Página 1 de 6"
    )
    sentences = _split_clean_sentences(sample)
    assert all(not s.startswith("1–3)") and not s.startswith("7 —") for s in sentences)
    assert all("Página 1 de 6" not in s for s in sentences)
    assert any("S.L." in s for s in sentences)
    assert any("pág. 2" in s for s in sentences)
