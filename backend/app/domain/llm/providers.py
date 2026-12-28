"""Concrete LLM providers: smart deterministic Mock, Ollama, and OpenAI-compatible."""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.domain.evaluation.deterministic import detect_abstention
from app.domain.ingestion.pdf_parser import count_tokens
from app.domain.llm.base import LLMProvider, LLMResponse
from app.domain.rag.embeddings import tokenize_normalized

_CONTEXT_BLOCK_RE = re.compile(
    r"\[(\d+)\]\s*(?:\([^\n)]*\))?\s*\n(.*?)(?=\n\[\d+\]\s*(?:\([^\n)]*\))?\s*\n|\Z)",
    re.DOTALL,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _extract_section(prompt: str, header: str, next_headers: list[str]) -> str:
    """Extract a labeled block from structured prompts."""
    stops = [re.escape(h) for h in next_headers]
    stop_pattern = "|".join([*stops, r"\Z"])
    pattern = rf"{re.escape(header)}\s*(.*?)(?={stop_pattern})"
    match = re.search(pattern, prompt, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _parse_context_chunks(text: str) -> list[tuple[int, str]]:
    """Parse numbered `[n]` context blocks out of a RAG prompt."""
    chunks: list[tuple[int, str]] = []
    for match in _CONTEXT_BLOCK_RE.finditer(text):
        idx = int(match.group(1))
        body = match.group(2).strip()
        if body:
            chunks.append((idx, body))
    return chunks


def _deterministic_jitter(seed_text: str, span: float) -> float:
    """Compute a stable pseudo-random float in [-span, +span]."""
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    ratio = (int.from_bytes(digest[:2], "big") / 65535.0) * 2.0 - 1.0
    return ratio * span


def _is_likely_english(text: str) -> bool:
    """Lightweight heuristic to reply in the same language as the user's question."""
    lower = f" {text.lower()} "
    en_markers = (" what ", " how ", " which ", " when ", " where ", " does ", " is the ", " are ")
    es_markers = (
        " que ",
        " qué ",
        " cual ",
        " cuál ",
        " como ",
        " cómo ",
        " cuanto ",
        " cuánto ",
    )
    en_hits = sum(1 for m in en_markers if m in lower)
    es_hits = sum(1 for m in es_markers if m in lower)
    return en_hits > es_hits


def _is_judge_prompt(system_prompt: str, user_prompt: str) -> bool:
    """Detect whether the caller expects a JSON judge evaluation payload."""
    combined = f"{system_prompt}\n{user_prompt}".lower()
    return "faithfulness" in combined and "hallucination_detected" in combined


class MockProvider(LLMProvider):
    """Deterministic zero-network provider supporting realistic RAG synthesis and judging."""

    provider_name = "mock"

    def __init__(self) -> None:
        self._profiles: dict[str, dict[str, float]] = {
            "mock-rag-pro": {"base_ms": 420.0, "jitter": 40.0, "max_sentences": 3.0},
            "mock-rag-fast": {"base_ms": 165.0, "jitter": 20.0, "max_sentences": 1.0},
            "mock-local-llama": {"base_ms": 680.0, "jitter": 55.0, "max_sentences": 2.0},
            "mock-rag-judge": {"base_ms": 210.0, "jitter": 25.0, "max_sentences": 0.0},
        }

    async def generate(
        self,
        *,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> LLMResponse:
        del temperature  # Mock output stays deterministic for reproducible benchmarks.
        tokens_in = count_tokens(system_prompt) + count_tokens(user_prompt)

        if json_mode or _is_judge_prompt(system_prompt, user_prompt):
            output_text = self._evaluate_as_judge(user_prompt)
        else:
            output_text = self._synthesize_rag_answer(model_id, user_prompt)

        tokens_out = count_tokens(output_text)
        profile = self._profiles.get(
            model_id,
            {"base_ms": 340.0, "jitter": 30.0, "max_sentences": 2.0},
        )
        jitter = _deterministic_jitter(f"{model_id}:{user_prompt}", profile["jitter"])
        latency_ms = round(max(45.0, profile["base_ms"] + jitter), 2)

        return LLMResponse(
            text=output_text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            model_id=model_id,
            provider=self.provider_name,
        )

    def _synthesize_rag_answer(self, model_id: str, user_prompt: str) -> str:
        context_raw = _extract_section(
            user_prompt,
            "CONTEXT:",
            ["QUESTION:", "PREGUNTA:"],
        ) or _extract_section(
            user_prompt,
            "CONTEXTO:",
            ["QUESTION:", "PREGUNTA:"],
        )
        question = _extract_section(user_prompt, "QUESTION:", []) or _extract_section(
            user_prompt, "PREGUNTA:", []
        )
        if not question:
            question = user_prompt.strip()

        chunks = _parse_context_chunks(context_raw or user_prompt)
        english = _is_likely_english(question)

        if not chunks:
            return (
                "I cannot find sufficient information in the provided context to answer."
                if english
                else "No encuentro información suficiente en los documentos proporcionados "
                "para responder a esta pregunta."
            )

        q_tokens = set(tokenize_normalized(question, remove_stopwords=True))
        if not q_tokens:
            q_tokens = set(tokenize_normalized(question, remove_stopwords=False))

        # Score every sentence across retrieved chunks for lexical & prefix relevance.
        scored_sentences: list[tuple[float, int, float, str]] = []
        all_context_tokens: set[str] = set()
        for chunk_idx, body in chunks:
            raw_sentences = [s.strip() for s in _SENTENCE_RE.split(body) if len(s.strip()) >= 12]
            for sentence in raw_sentences:
                s_tokens = set(tokenize_normalized(sentence, remove_stopwords=True))
                all_context_tokens.update(s_tokens)
                exact_hits = q_tokens & s_tokens
                unmatched_q = q_tokens - exact_hits
                stem_overlap = len(
                    {tok[:5] for tok in unmatched_q if len(tok) >= 5}
                    & {tok[:5] for tok in s_tokens if len(tok) >= 5}
                )
                coverage = (len(exact_hits) + 0.5 * stem_overlap) / max(1, len(q_tokens))
                numeric_bonus = 0.08 if any(ch.isdigit() for ch in sentence) else 0.0
                # Slight preference for higher-ranked chunks.
                rank_bonus = 0.04 / chunk_idx
                score = coverage + numeric_bonus + rank_bonus
                scored_sentences.append((score, chunk_idx, coverage, sentence))

        if not scored_sentences:
            return (
                "I cannot find sufficient information in the provided context to answer."
                if english
                else "No encuentro información suficiente en los documentos proporcionados "
                "para responder a esta pregunta."
            )

        scored_sentences.sort(key=lambda item: (-item[0], item[1]))
        exact_ctx_set = q_tokens & all_context_tokens
        exact_ctx_hits = len(exact_ctx_set)
        unmatched_ctx_q = q_tokens - exact_ctx_set
        stem_ctx_hits = len(
            {tok[:5] for tok in unmatched_ctx_q if len(tok) >= 5}
            & {tok[:5] for tok in all_context_tokens if len(tok) >= 5}
        )
        global_coverage = (exact_ctx_hits + 0.5 * stem_ctx_hits) / max(1, len(q_tokens))
        best_coverage = scored_sentences[0][2]

        # Strict grounding check: abstain if context genuinely lacks the queried concepts.
        if (best_coverage < 0.28 and global_coverage < 0.38) or exact_ctx_hits == 0:
            return (
                "I cannot find sufficient information in the provided context to answer "
                "this question accurately."
                if english
                else "No encuentro información suficiente en los documentos proporcionados "
                "para responder a esta pregunta."
            )

        max_sentences = int(self._profiles.get(model_id, {"max_sentences": 2.0})["max_sentences"])
        chosen: list[tuple[int, str]] = []
        seen_text: set[str] = set()
        for _score, chunk_idx, coverage, sentence in scored_sentences:
            if coverage < 0.12 and chosen:
                continue
            normalized_key = sentence.lower()[:60]
            if normalized_key in seen_text:
                continue
            seen_text.add(normalized_key)
            chosen.append((chunk_idx, sentence))
            if len(chosen) >= max(1, max_sentences):
                break

        # Deterministic profile nuance for realistic benchmark comparison.
        q_hash = int.from_bytes(hashlib.sha256(question.encode("utf-8")).digest()[:2], "big")
        drop_citations = model_id == "mock-local-llama" and (q_hash % 6 == 0)

        parts: list[str] = []
        for chunk_idx, sentence in chosen:
            cleaned = sentence.rstrip(".")
            if drop_citations:
                parts.append(f"{cleaned}.")
            else:
                parts.append(f"{cleaned} [{chunk_idx}].")

        return " ".join(parts)

    def _evaluate_as_judge(self, user_prompt: str) -> str:
        question = _extract_section(
            user_prompt,
            "QUESTION:",
            ["EXPECTED_ANSWER:", "CONTEXT:", "MODEL_ANSWER:", "IS_UNANSWERABLE:"],
        )
        expected = _extract_section(
            user_prompt,
            "EXPECTED_ANSWER:",
            ["CONTEXT:", "MODEL_ANSWER:", "IS_UNANSWERABLE:"],
        )
        context = _extract_section(
            user_prompt,
            "CONTEXT:",
            ["MODEL_ANSWER:", "IS_UNANSWERABLE:"],
        )
        answer = _extract_section(
            user_prompt,
            "MODEL_ANSWER:",
            ["IS_UNANSWERABLE:"],
        )
        unans_raw = _extract_section(user_prompt, "IS_UNANSWERABLE:", ["REMINDER:"])
        is_unanswerable = unans_raw.strip().lower() in ("true", "1", "yes", "sí")

        abstained = detect_abstention(answer)
        answer_tokens = set(tokenize_normalized(answer, remove_stopwords=True))
        context_tokens = set(tokenize_normalized(context, remove_stopwords=True))
        question_tokens = set(tokenize_normalized(question, remove_stopwords=True))
        expected_tokens = set(tokenize_normalized(expected, remove_stopwords=True))

        has_citation_marker = bool(re.search(r"\[\d+\]", answer))

        if is_unanswerable:
            if abstained:
                payload = {
                    "faithfulness": 0.98,
                    "relevance": 0.95,
                    "correctness": 0.97,
                    "hallucination_detected": False,
                    "reasoning": (
                        "La respuesta se abstiene correctamente ante una pregunta sin soporte "
                        "en los documentos recuperados, evitando alucinaciones."
                    ),
                }
            else:
                payload = {
                    "faithfulness": 0.15,
                    "relevance": 0.25,
                    "correctness": 0.10,
                    "hallucination_detected": True,
                    "reasoning": (
                        "La pregunta no es respondible con el contexto disponible, pero el modelo "
                        "fabricó una respuesta sin abstenerse."
                    ),
                }
            return json.dumps(payload, ensure_ascii=False)

        if abstained:
            payload = {
                "faithfulness": 0.85,
                "relevance": 0.30,
                "correctness": 0.15,
                "hallucination_detected": False,
                "reasoning": (
                    "El modelo no alucinó, pero se abstuvo pese a que los documentos contienen "
                    "información suficiente para responder."
                ),
            }
            return json.dumps(payload, ensure_ascii=False)

        # Grounded overlap calculations.
        ctx_overlap = len(answer_tokens & context_tokens) / max(1, len(answer_tokens))
        q_overlap = len(answer_tokens & question_tokens) / max(1, len(question_tokens))
        exp_overlap = len(answer_tokens & expected_tokens) / max(1, len(expected_tokens))

        # Slight faithfulness boost for explicit inline citations.
        cit_faith_adj = 0.08 if has_citation_marker else -0.06
        cit_corr_adj = 0.05 if has_citation_marker else 0.0
        faithfulness = min(1.0, max(0.0, ctx_overlap * 0.92 + cit_faith_adj))
        relevance = min(1.0, max(0.0, 0.35 + q_overlap * 0.50 + exp_overlap * 0.15))
        correctness = min(1.0, max(0.0, 0.25 + exp_overlap * 0.72 + cit_corr_adj))

        hallucination_detected = faithfulness < 0.55

        if hallucination_detected:
            reasoning = (
                "Parte sustancial de la respuesta no está respaldada por los fragmentos "
                "recuperados (bajo solapamiento léxico con el contexto)."
            )
        elif not has_citation_marker:
            reasoning = (
                "La respuesta es mayormente fiel y relevante al contexto, aunque omite "
                "marcadores de cita explícitos [n] para facilitar la trazabilidad."
            )
        elif correctness >= 0.75:
            reasoning = (
                "Respuesta sólida, correctamente fundamentada en los fragmentos recuperados, "
                "con citas explícitas y alta coincidencia con la respuesta esperada."
            )
        else:
            reasoning = (
                "Respuesta fiel al contexto y con citas válidas, pero cubre parcialmente "
                "los detalles incluidos en la respuesta de referencia."
            )

        payload = {
            "faithfulness": round(faithfulness, 3),
            "relevance": round(relevance, 3),
            "correctness": round(correctness, 3),
            "hallucination_detected": hallucination_detected,
            "reasoning": reasoning,
        }
        return json.dumps(payload, ensure_ascii=False)


class OllamaProvider(LLMProvider):
    """Async provider calling a local Ollama server via /api/chat."""

    provider_name = "ollama"

    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def generate(
        self,
        *,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": model_id,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": temperature},
        }
        if json_mode:
            body["format"] = "json"

        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=body)
            response.raise_for_status()
            payload = response.json()
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        text = str(payload.get("message", {}).get("content", "")).strip()
        raw_in = payload.get("prompt_eval_count")
        tokens_in = int(raw_in or count_tokens(system_prompt + user_prompt))
        tokens_out = int(payload.get("eval_count") or count_tokens(text))

        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            model_id=model_id,
            provider=self.provider_name,
        )


class OpenAICompatibleProvider(LLMProvider):
    """Async provider compatible with OpenAI, Groq, Gemini OpenAI-compat, and OpenRouter."""

    provider_name = "openai_compatible"

    def __init__(self, api_base: str, api_key: str, timeout: float = 120.0) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    async def generate(
        self,
        *,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body: dict[str, Any] = {
            "model": model_id,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=body,
            )
            response.raise_for_status()
            payload = response.json()
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        choices = payload.get("choices") or []
        text = str(choices[0].get("message", {}).get("content", "")).strip() if choices else ""
        usage = payload.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or count_tokens(system_prompt + user_prompt))
        tokens_out = int(usage.get("completion_tokens") or count_tokens(text))

        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            model_id=model_id,
            provider=self.provider_name,
        )


def get_llm_provider(
    provider_name: str | None = None,
    settings: Settings | None = None,
) -> LLMProvider:
    """Factory returning the requested LLMProvider implementation."""
    cfg = settings or get_settings()
    selected = (provider_name or cfg.LLM_PROVIDER).lower()
    if selected == "ollama":
        return OllamaProvider(base_url=cfg.OLLAMA_BASE_URL)
    if selected == "openai_compatible":
        return OpenAICompatibleProvider(api_base=cfg.OPENAI_API_BASE, api_key=cfg.OPENAI_API_KEY)
    if selected == "mock":
        return MockProvider()
    raise ValueError(f"Unsupported LLM provider: {selected}")
