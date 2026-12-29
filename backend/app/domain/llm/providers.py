"""Concrete LLM providers: smart deterministic Mock, Ollama, and OpenAI-compatible."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import (
    Settings,
    get_settings,
    is_real_api_key,
    resolve_openai_compatible_credentials,
)
from app.domain.evaluation.deterministic import detect_abstention
from app.domain.ingestion.pdf_parser import count_tokens
from app.domain.llm.base import LLMProvider, LLMResponse
from app.domain.rag.embeddings import strip_accents, tokenize_normalized

_CONTEXT_BLOCK_RE = re.compile(
    r"\[(\d+)\]\s*(?:\(([^|\n)]+?)(?:\s*\|\s*p\.?\s*(\d+))?\))?\s*\n(.*?)"
    r"(?=\n\[\d+\]\s*(?:\([^\n)]*\))?\s*\n|\Z)",
    re.DOTALL,
)
_ABBREV_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(Art|Arts|pág|pag|p|pp|ej|Dr|Dra|Sr|Sra|etc|núm|num|N\.º)\.", re.I),
        r"\1<DOT>",
    ),
    (re.compile(r"\b(S)\.(L)\.", re.I), r"\1<DOT>\2<DOT>"),
    (re.compile(r"(\d+)\.(º|ª)"), r"\1<DOT>\2"),
    (re.compile(r"(\d+)\.(\d+)"), r"\1<DOT>\2"),
    (re.compile(r"(v\d+)\.(\d+)", re.I), r"\1<DOT>\2"),
)


def _split_clean_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on Spanish/English abbreviations."""
    masked = text.replace("\r\n", "\n")
    for pattern, replacement in _ABBREV_PATTERNS:
        masked = pattern.sub(replacement, masked)
    raw_parts = re.split(r"(?<=[.!?])\s+|\n{2,}|\n(?=[A-ZÁÉÍÓÚÑ•])", masked)
    cleaned: list[str] = []
    for part in raw_parts:
        s = part.replace("<DOT>", ".").replace("\n", " ").strip()
        s = re.sub(r"\s{2,}", " ", s)
        # Drop pure section-numbering fragments or PDF footer lines.
        if len(s) < 22:
            continue
        if re.match(r"^\d+[\-–—]\d+\)", s) or re.match(r"^Página \d+ de \d+", s, re.I):
            continue
        # Remove orphan trailing dash headers like "7 — ..." prefixes cleanly.
        s = re.sub(r"^(?:Art\.\s*\d+(?:[–\-]\d+)?\s*[—\-:]\s*)", "", s)
        s = re.sub(r"^\d+(?:[–\-]\d+)?\s*[).—\-]\s*", "", s)
        if len(s) >= 20:
            cleaned.append(s)
    return cleaned


class ProviderUnavailableError(RuntimeError):
    """Raised when a requested real LLM provider lacks credentials or is unreachable."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


async def validate_provider_available(
    provider_name: str,
    model_id: str,
    settings: Settings | None = None,
) -> None:
    """Fail fast instead of silently falling back to MockProvider for real models."""
    cfg = settings or get_settings()
    selected = (provider_name or cfg.LLM_PROVIDER).lower()
    if selected == "mock":
        return
    if selected == "openai_compatible":
        _api_base, api_key, required_env = resolve_openai_compatible_credentials(cfg, model_id)
        if not is_real_api_key(api_key):
            raise ProviderUnavailableError(
                f"El modelo real '{model_id}' no está disponible porque falta la variable "
                f"de entorno {required_env}. Configúrala o elige un modelo Mock.",
                status_code=400,
            )
        return
    if selected == "ollama":
        online, _tags = await check_ollama_available(cfg.OLLAMA_BASE_URL, timeout=1.0)
        if not online:
            raise ProviderUnavailableError(
                f"Ollama no responde en {cfg.OLLAMA_BASE_URL} (variable OLLAMA_BASE_URL) "
                f"para el modelo '{model_id}'. Arranca Ollama o elige un modelo Mock.",
                status_code=503,
            )
        return
    raise ProviderUnavailableError(f"Proveedor LLM no soportado: '{selected}'.", status_code=400)


_OPEN_ENDED_PATTERNS: tuple[str, ...] = (
    "resume",
    "resumen",
    "resumir",
    "sintetiza",
    "puntos clave",
    "ideas principales",
    "objetivos principales",
    "vision general",
    "aspectos clave",
    "aspectos principales",
    "metricas",
    "cifras",
    "fechas",
    "indicadores",
    "importes",
    "valores",
    "riesgos",
    "limitaciones",
    "requisitos",
    "cumplimiento",
    "normativa",
    "obligaciones",
    "politicas",
    "conclusiones",
    "hallazgos",
    "que incluye",
    "que establece",
    "que describe",
    "de que trata",
    "explica",
    "describe",
    "enumera",
    "lista",
    "summary",
    "summarize",
    "key points",
    "main objectives",
    "overview",
    "metrics",
    "figures",
    "dates",
    "risks",
    "limitations",
    "requirements",
    "compliance",
)

_METRICS_INTENT_TOKENS: frozenset[str] = frozenset(
    {"metricas", "cifras", "fechas", "numeros", "valores", "importes", "porcentaje", "plazo", "sla"}
)
_RISK_INTENT_TOKENS: frozenset[str] = frozenset(
    {
        "riesgos",
        "limitaciones",
        "requisitos",
        "cumplimiento",
        "seguridad",
        "normativa",
        "cifrado",
        "certificaciones",
        "prohibido",
        "incidente",
        "auditoria",
        "compliance",
        "security",
        "risks",
        "dpa",
    }
)
_GENERIC_QUERY_TOKENS: frozenset[str] = frozenset(
    {
        "documento",
        "documentos",
        "archivo",
        "archivos",
        "texto",
        "informacion",
        "mencionadas",
        "mencionados",
        "relevantes",
        "principales",
        "clave",
        "general",
        "generales",
        "indica",
        "explica",
        "resume",
        "resumen",
        "describe",
        "describen",
        "corresponden",
        "corresponde",
        "establece",
        "incluye",
        "dice",
        "cual",
        "cuales",
        "cuanto",
        "cuantos",
        "fecha",
        "prevista",
        "datos",
        "puntos",
        "objetivos",
        "segun",
        "lenguajes",
        "lenguaje",
        "escritos",
        "escrito",
        "componen",
        "compone",
        "uno",
        "dos",
        "tres",
        "cuatro",
    }
)


@dataclass(frozen=True, slots=True)
class _ParsedChunk:
    index: int
    filename: str | None
    page_number: int | None
    body: str

    def format_citation(self) -> str:
        if self.filename and self.page_number is not None:
            return f"[{self.filename}, pág. {self.page_number}]"
        return f"[{self.index}]"


def _extract_section(prompt: str, header: str, next_headers: list[str]) -> str:
    """Extract a labeled block from structured prompts."""
    stops = [re.escape(h) for h in next_headers]
    stop_pattern = "|".join([*stops, r"\Z"])
    pattern = rf"{re.escape(header)}\s*(.*?)(?={stop_pattern})"
    match = re.search(pattern, prompt, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _parse_context_chunks(text: str) -> list[_ParsedChunk]:
    """Parse numbered `[n] (file.pdf | p.X)` context blocks out of a RAG prompt."""
    chunks: list[_ParsedChunk] = []
    for match in _CONTEXT_BLOCK_RE.finditer(text):
        idx = int(match.group(1))
        filename = match.group(2).strip() if match.group(2) else None
        page_number = int(match.group(3)) if match.group(3) else None
        body = match.group(4).strip()
        if body:
            chunks.append(
                _ParsedChunk(
                    index=idx,
                    filename=filename,
                    page_number=page_number,
                    body=body,
                )
            )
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
        "resume",
        "cuales",
        "cuántos",
    )
    en_hits = sum(1 for m in en_markers if m in lower)
    es_hits = sum(1 for m in es_markers if m in lower)
    return en_hits > es_hits


def _is_judge_prompt(system_prompt: str, user_prompt: str) -> bool:
    """Detect whether the caller expects a JSON judge evaluation payload."""
    combined = f"{system_prompt}\n{user_prompt}".lower()
    return "faithfulness" in combined and "hallucination_detected" in combined


def _is_open_ended_query(question: str) -> bool:
    """Detect summary, metrics, risk/compliance, or exploratory questions."""
    normalized = strip_accents(question.lower())
    return any(pattern in normalized for pattern in _OPEN_ENDED_PATTERNS)


def _has_citation_marker(answer: str) -> bool:
    """Return True if answer contains `[n]`, `[archivo.pdf, pág. X]`, or `(archivo.pdf, p. X)`."""
    return bool(
        re.search(r"\[\d+(?:\s*,\s*\d+)*\]", answer)
        or re.search(
            r"[\[(]\s*[^\]\[\(\),\n]+\.pdf\s*[,|]\s*(?:p[aá]gina|p[aá]g\.?|pag\.?|p\.?)\s*\d+\s*[\])]",
            answer,
            re.I,
        )
    )


async def check_ollama_available(base_url: str, timeout: float = 0.8) -> tuple[bool, set[str]]:
    """Fast non-blocking check against Ollama `/api/tags`. Returns `(online, model_names)`."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url)
            if response.status_code != 200:
                return False, set()
            payload = response.json()
            models = payload.get("models") or []
            names = {str(m.get("name", "")).strip() for m in models if m.get("name")}
            return True, names
    except Exception:
        return False, set()


class MockProvider(LLMProvider):
    """Deterministic zero-network provider supporting realistic RAG synthesis and judging."""

    provider_name = "mock"

    def __init__(self) -> None:
        self._profiles: dict[str, dict[str, float]] = {
            "mock-rag-pro": {"base_ms": 420.0, "jitter": 38.0, "max_chunks": 3.0},
            "mock-rag-fast": {"base_ms": 165.0, "jitter": 18.0, "max_chunks": 1.0},
            "mock-local-llama": {"base_ms": 680.0, "jitter": 50.0, "max_chunks": 2.0},
            "mock-rag-judge": {"base_ms": 210.0, "jitter": 25.0, "max_chunks": 0.0},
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
            {"base_ms": 340.0, "jitter": 30.0, "max_chunks": 2.0},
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

        q_tokens_all = set(tokenize_normalized(question, remove_stopwords=True))
        if not q_tokens_all:
            q_tokens_all = set(tokenize_normalized(question, remove_stopwords=False))
        q_tokens_specific = q_tokens_all - _GENERIC_QUERY_TOKENS
        q_eval = q_tokens_specific if q_tokens_specific else q_tokens_all

        open_ended = _is_open_ended_query(question)
        norm_q = set(tokenize_normalized(question, remove_stopwords=True))
        wants_metrics = bool(norm_q & _METRICS_INTENT_TOKENS)
        wants_risks = bool(norm_q & _RISK_INTENT_TOKENS)

        scored_sentences: list[tuple[float, _ParsedChunk, float, str]] = []
        all_context_tokens: set[str] = set()
        for chunk in chunks:
            raw_sentences = _split_clean_sentences(chunk.body)
            for sentence in raw_sentences:
                s_tokens = set(tokenize_normalized(sentence, remove_stopwords=True))
                all_context_tokens.update(s_tokens)
                exact_hits = q_eval & s_tokens
                unmatched_q = q_eval - exact_hits
                stem_overlap = len(
                    {tok[:5] for tok in unmatched_q if len(tok) >= 5}
                    & {tok[:5] for tok in s_tokens if len(tok) >= 5}
                )
                coverage = (len(exact_hits) + 0.5 * stem_overlap) / max(1, len(q_eval))

                intent_bonus = 0.0
                if wants_metrics and (
                    any(ch.isdigit() for ch in sentence) or "%" in sentence or "eur" in s_tokens
                ):
                    intent_bonus += 0.35
                if wants_risks and (s_tokens & _RISK_INTENT_TOKENS):
                    intent_bonus += 0.35
                if open_ended and len(sentence) >= 40:
                    intent_bonus += 0.12

                numeric_bonus = 0.08 if any(ch.isdigit() for ch in sentence) else 0.0
                rank_bonus = 0.06 / max(1, chunk.index)
                score = coverage + intent_bonus + numeric_bonus + rank_bonus
                scored_sentences.append((score, chunk, coverage, sentence))

        if not scored_sentences:
            return (
                "I cannot find sufficient information in the provided context to answer."
                if english
                else "No encuentro información suficiente en los documentos proporcionados "
                "para responder a esta pregunta."
            )

        scored_sentences.sort(key=lambda item: (-item[0], item[1].index))
        exact_ctx_set = q_eval & all_context_tokens
        exact_ctx_hits = len(exact_ctx_set)
        unmatched_ctx_q = q_eval - exact_ctx_set
        stem_ctx_hits = len(
            {tok[:5] for tok in unmatched_ctx_q if len(tok) >= 5}
            & {tok[:5] for tok in all_context_tokens if len(tok) >= 5}
        )
        global_coverage = (exact_ctx_hits + 0.5 * stem_ctx_hits) / max(1, len(q_eval))
        best_coverage = scored_sentences[0][2]
        ctx_stems = {tok[:5] for tok in all_context_tokens if len(tok) >= 5}
        completely_missing = {
            tok for tok in unmatched_ctx_q if not (len(tok) >= 5 and tok[:5] in ctx_stems)
        }
        missing_ratio = len(completely_missing) / max(1, len(q_eval))

        # Open-ended queries (summary/metrics/risks/requirements) synthesize directly from
        # top retrieved chunks instead of falsely abstaining. Only abstain on specific
        # queries whose core concepts are genuinely absent from the retrieved evidence.
        if not open_ended and (
            exact_ctx_hits == 0
            or (best_coverage < 0.25 and global_coverage < 0.36)
            or (len(q_eval) <= 7 and len(completely_missing) >= 2 and missing_ratio >= 0.35)
            or (len(completely_missing) >= 3 and missing_ratio >= 0.40)
        ):
            return (
                "I cannot find sufficient information in the provided context to answer "
                "this question accurately."
                if english
                else "No encuentro información suficiente en los documentos proporcionados "
                "para responder a esta pregunta."
            )

        # Spread selection across distinct top chunks (pro: 3, local: 2, fast: 1).
        max_chunks = int(self._profiles.get(model_id, {"max_chunks": 2.0})["max_chunks"])
        max_sentences = max(1, max_chunks)

        chosen: list[tuple[_ParsedChunk, str]] = []
        seen_text: set[str] = set()
        used_chunk_ids: set[int] = set()

        # Pass 1: best sentence from distinct chunks for multi-source grounding.
        for _score, chunk, coverage, sentence in scored_sentences:
            if chunk.index in used_chunk_ids:
                continue
            if not open_ended and coverage < 0.08 and chosen:
                continue
            key = sentence.lower()[:60]
            if key in seen_text:
                continue
            seen_text.add(key)
            used_chunk_ids.add(chunk.index)
            chosen.append((chunk, sentence))
            if len(chosen) >= max_sentences:
                break

        # Pass 2: if fewer than target sentences, allow additional strong sentences.
        if len(chosen) < max_sentences:
            for _score, chunk, coverage, sentence in scored_sentences:
                if not open_ended and coverage < 0.12:
                    continue
                key = sentence.lower()[:60]
                if key in seen_text:
                    continue
                seen_text.add(key)
                chosen.append((chunk, sentence))
                if len(chosen) >= max_sentences:
                    break

        if not chosen:
            top_chunk = chunks[0]
            fallback_sentence = scored_sentences[0][3]
            chosen = [(top_chunk, fallback_sentence)]

        parts: list[str] = []
        for chunk, sentence in chosen:
            cleaned = sentence.rstrip(". ")
            cite = chunk.format_citation()
            parts.append(f"{cleaned} {cite}.")

        if open_ended and not english:
            if wants_metrics:
                lead = "Principales métricas, cifras y fechas identificadas en los documentos:"
            elif wants_risks:
                lead = "Riesgos, controles y requisitos de cumplimiento identificados:"
            else:
                lead = "Resumen de los puntos clave encontrados en los documentos:"
            bullets = "\n".join(f"• {part}" for part in parts)
            return f"{lead}\n{bullets}"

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

        has_citation = _has_citation_marker(answer)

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
                    "El modelo se abstuvo innecesariamente pese a existir evidencia en los "
                    "chunks recuperados."
                ),
            }
            return json.dumps(payload, ensure_ascii=False)

        ctx_overlap = len(answer_tokens & context_tokens) / max(1, len(answer_tokens))
        q_overlap = len(answer_tokens & question_tokens) / max(1, len(question_tokens))
        exp_overlap = len(answer_tokens & expected_tokens) / max(1, len(expected_tokens))

        cit_faith_adj = 0.08 if has_citation else -0.06
        cit_corr_adj = 0.05 if has_citation else 0.0
        faithfulness = min(1.0, max(0.0, ctx_overlap * 0.92 + cit_faith_adj))
        relevance = min(1.0, max(0.0, 0.38 + q_overlap * 0.45 + exp_overlap * 0.17))
        correctness = min(1.0, max(0.0, 0.28 + exp_overlap * 0.70 + cit_corr_adj))

        hallucination_detected = faithfulness < 0.55

        if hallucination_detected:
            reasoning = (
                "Parte sustancial de la respuesta no está respaldada por los fragmentos "
                "recuperados (bajo solapamiento léxico con el contexto)."
            )
        elif not has_citation:
            reasoning = (
                "La respuesta es mayormente fiel y relevante al contexto, aunque omite "
                "marcadores de cita explícitos para facilitar la trazabilidad."
            )
        elif correctness >= 0.75:
            reasoning = (
                "Respuesta sólida, correctamente fundamentada en los fragmentos recuperados, "
                "con citas válidas y alta coincidencia con la respuesta esperada."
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
            "options": {"temperature": temperature, "num_predict": 768},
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
            "max_tokens": 768,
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
    model_id: str | None = None,
) -> LLMProvider:
    """Factory returning the requested LLMProvider configured for the target vendor."""
    cfg = settings or get_settings()
    selected = (provider_name or cfg.LLM_PROVIDER).lower()
    if selected == "ollama":
        return OllamaProvider(base_url=cfg.OLLAMA_BASE_URL)
    if selected == "openai_compatible":
        api_base, api_key, _req_env = resolve_openai_compatible_credentials(cfg, model_id)
        return OpenAICompatibleProvider(api_base=api_base, api_key=api_key)
    if selected == "mock":
        return MockProvider()
    raise ValueError(f"Unsupported LLM provider: {selected}")
