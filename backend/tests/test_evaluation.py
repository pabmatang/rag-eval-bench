"""Tests for deterministic citation/abstention checks, percentiles, and LLM judge."""

from __future__ import annotations

import json
import math

import pytest
from pydantic import ValidationError

from app.domain.evaluation.deterministic import (
    compute_percentile,
    detect_abstention,
    extract_citations,
)
from app.domain.evaluation.judge import _parse_judge_json, evaluate_answer
from app.domain.evaluation.runner import aggregate_model_summaries
from app.domain.llm.base import LLMProvider, LLMResponse
from app.domain.llm.providers import MockProvider
from app.domain.schemas import RetrievedChunk
from app.infrastructure.models import BenchmarkResult


def _chunk(citation_index: int, content: str, page_number: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{citation_index}",
        document_id="doc-1",
        filename="sample_architecture.pdf",
        page_number=page_number,
        chunk_index=citation_index - 1,
        content=content,
        token_count=20,
        rrf_score=0.03,
        score=0.03,
        citation_index=citation_index,
    )


class _SequenceProvider(LLMProvider):
    """Deterministic stub returning queued responses or raising queued exceptions."""

    provider_name = "mock"

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def generate(
        self,
        *,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> LLMResponse:
        del system_prompt, user_prompt, temperature, json_mode
        item = self._responses[self.calls]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            text=item,
            tokens_in=50,
            tokens_out=25,
            latency_ms=10.0,
            model_id=model_id,
            provider=self.provider_name,
        )


def test_extract_citations_valid_grouped_dedup_and_invalid() -> None:
    """Valid [1], grouped [1, 2], duplicates, and invalid [99] citations compute exact math."""
    long_content = "A" * 300
    chunks = [
        _chunk(1, "El SLA contractual mensual es del 99.95%.", page_number=2),
        _chunk(2, long_content, page_number=3),
    ]

    citations, check = extract_citations(
        "El SLA es 99.95% [1] y el cifrado es fuerte [1, 2] con fuente falsa [99].",
        chunks,
    )

    assert [c.index for c in citations] == [1, 2]
    assert citations[0].page_number == 2
    assert citations[1].excerpt.endswith("...")
    assert len(citations[1].excerpt) == 243

    assert check.valid_citations == 2
    assert check.invalid_citations == 1
    assert check.total_citations == 3
    assert check.has_citations is True
    assert check.invalid_indices == [99]
    assert math.isclose(check.citation_precision, 2 / 3, abs_tol=1e-4)


def test_extract_citations_zero_citations_and_all_invalid() -> None:
    """Zero citations and all-invalid citations both report precision 0.0 accurately."""
    chunks = [_chunk(1, "AtlasPay v3.2 usa Kubernetes 1.31.")]

    cits_none, check_none = extract_citations("Respuesta sin referencias.", chunks)
    assert cits_none == []
    assert check_none.has_citations is False
    assert check_none.total_citations == 0
    assert check_none.citation_precision == 0.0

    cits_bad, check_bad = extract_citations("Fuente inventada [42] y [99].", chunks)
    assert cits_bad == []
    assert check_bad.has_citations is True
    assert check_bad.valid_citations == 0
    assert check_bad.invalid_citations == 2
    assert check_bad.invalid_indices == [42, 99]
    assert check_bad.citation_precision == 0.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("No encuentro información suficiente en los documentos proporcionados.", True),
        ("No dispongo de informacion sobre el salario del CEO.", True),
        ("El contexto proporcionado no menciona esa fecha.", True),
        ("I cannot find sufficient information in the provided context.", True),
        ("This detail is not mentioned in the documents.", True),
        ("   ", True),
        ("El SLA contractual del plan Enterprise es del 99.95% [1].", False),
        ("The certified sustained throughput is 8,500 TPS [1].", False),
    ],
)
def test_detect_abstention_es_and_en(text: str, expected: bool) -> None:
    """Spanish, English, accented, unaccented, and empty strings detect abstention cleanly."""
    assert detect_abstention(text) is expected


def test_compute_percentile_p95_and_edge_cases() -> None:
    """Linear-interpolated percentile handles empty, single, p50, p95, and clamped inputs."""
    assert compute_percentile([], 95.0) == 0.0
    assert compute_percentile([123.456], 95.0) == 123.46

    values = [100.0, 200.0, 300.0, 400.0, 500.0]
    assert compute_percentile(values, 0.0) == 100.0
    assert compute_percentile(values, 50.0) == 300.0
    # rank = 0.95 * 4 = 3.8 -> 400 + 0.8 * (500 - 400) = 480.0
    assert compute_percentile(values, 95.0) == 480.0
    assert compute_percentile(values, 150.0) == 500.0
    assert compute_percentile(values, -10.0) == 100.0


def test_parse_judge_json_formats() -> None:
    """Judge parser handles raw JSON, fenced JSON, surrounding prose, and rejects invalid data."""
    raw = json.dumps(
        {
            "faithfulness": 0.91,
            "relevance": 0.88,
            "correctness": 0.9,
            "hallucination_detected": False,
            "reasoning": "Bien fundamentado.",
        }
    )
    assert _parse_judge_json(raw).faithfulness == 0.91

    fenced = f"```json\n{raw}\n```"
    assert _parse_judge_json(fenced).relevance == 0.88

    prose = f"Evaluación final:\n{raw}\nFin."
    assert _parse_judge_json(prose).correctness == 0.9

    with pytest.raises(json.JSONDecodeError):
        _parse_judge_json("no json here at all")

    with pytest.raises(ValidationError):
        _parse_judge_json(
            json.dumps(
                {
                    "faithfulness": 1.5,
                    "relevance": 0.5,
                    "correctness": 0.5,
                    "hallucination_detected": False,
                    "reasoning": "out of range",
                }
            )
        )


@pytest.mark.asyncio
async def test_evaluate_answer_retries_on_malformed_json() -> None:
    """Judge retries once when the first reply is malformed JSON and succeeds on the second."""
    valid_json = json.dumps(
        {
            "faithfulness": 0.92,
            "relevance": 0.85,
            "correctness": 0.88,
            "hallucination_detected": False,
            "reasoning": "Retry succeeded.",
        }
    )
    stub = _SequenceProvider(["not valid json", valid_json])
    score = await evaluate_answer(
        judge_provider=stub,
        judge_model="stub-judge",
        question="Q?",
        expected_answer="A",
        model_answer="A [1]",
        retrieved_chunks=[_chunk(1, "A")],
    )
    assert stub.calls == 2
    assert score.faithfulness == 0.92
    assert score.reasoning == "Retry succeeded."


@pytest.mark.asyncio
async def test_evaluate_answer_fallback_when_permanently_invalid() -> None:
    """Judge returns safe zeroed JudgeScore after retry exhaustion."""
    stub = _SequenceProvider(["still bad", RuntimeError("provider timeout")])
    score = await evaluate_answer(
        judge_provider=stub,
        judge_model="stub-judge",
        question="Q?",
        expected_answer="A",
        model_answer="A [1]",
        retrieved_chunks=[_chunk(1, "A")],
    )
    assert stub.calls == 2
    assert score.faithfulness == 0.0
    assert score.relevance == 0.0
    assert score.correctness == 0.0
    assert score.hallucination_detected is False
    assert "failed after retry" in score.reasoning


@pytest.mark.asyncio
async def test_mock_judge_grounded_hallucinated_and_abstention_cases() -> None:
    """Mock judge scores grounded answers high and flags hallucinations and abstention errors."""
    judge = MockProvider()
    chunks = [
        _chunk(
            1,
            "El SLA contractual mensual del plan Enterprise es del 99.95% y la latencia p95 "
            "para autorizaciones es de 120 ms.",
            page_number=2,
        )
    ]

    grounded = await evaluate_answer(
        judge_provider=judge,
        judge_model="mock-rag-judge",
        question="¿Cuál es el SLA mensual y la latencia p95?",
        expected_answer="El SLA mensual Enterprise es 99.95% y la latencia p95 es 120 ms.",
        model_answer="El SLA contractual mensual es del 99.95% con latencia p95 de 120 ms [1].",
        retrieved_chunks=chunks,
        is_unanswerable=False,
    )
    assert grounded.faithfulness >= 0.75
    assert grounded.hallucination_detected is False

    hallucinated = await evaluate_answer(
        judge_provider=judge,
        judge_model="mock-rag-judge",
        question="¿Cuál es el SLA mensual y la latencia p95?",
        expected_answer="El SLA mensual Enterprise es 99.95% y la latencia p95 es 120 ms.",
        model_answer="El helicóptero espacial cuesta diez millones de zanahorias azules.",
        retrieved_chunks=chunks,
        is_unanswerable=False,
    )
    assert hallucinated.hallucination_detected is True
    assert hallucinated.faithfulness < 0.55

    good_abstention = await evaluate_answer(
        judge_provider=judge,
        judge_model="mock-rag-judge",
        question="¿Cuál es el salario del CEO?",
        expected_answer="No se encuentra en los documentos.",
        model_answer="No encuentro información suficiente en los documentos proporcionados.",
        retrieved_chunks=chunks,
        is_unanswerable=True,
    )
    assert good_abstention.faithfulness >= 0.9
    assert good_abstention.hallucination_detected is False

    bad_abstention = await evaluate_answer(
        judge_provider=judge,
        judge_model="mock-rag-judge",
        question="¿Cuál es el salario del CEO?",
        expected_answer="No se encuentra en los documentos.",
        model_answer="El salario del CEO es de 2 millones de euros anuales [1].",
        retrieved_chunks=chunks,
        is_unanswerable=True,
    )
    assert bad_abstention.hallucination_detected is True
    assert bad_abstention.correctness < 0.3

    false_abstention = await evaluate_answer(
        judge_provider=judge,
        judge_model="mock-rag-judge",
        question="¿Cuál es el SLA?",
        expected_answer="El SLA es 99.95%.",
        model_answer="No encuentro información suficiente en los documentos proporcionados.",
        retrieved_chunks=chunks,
        is_unanswerable=False,
    )
    assert false_abstention.hallucination_detected is False
    assert false_abstention.correctness < 0.3


def test_aggregate_model_summaries_handles_zero_cost_and_errors() -> None:
    """Aggregation computes quality_per_dollar=None for free models and handles failed rows."""
    rows = [
        BenchmarkResult(
            run_id="r1",
            model_id="mock-local-llama",
            provider="mock",
            question_id="q1",
            question="Q1",
            expected_answer="A1",
            faithfulness=0.9,
            relevance=0.9,
            correctness=0.9,
            hallucination_detected=False,
            has_citations=True,
            citation_precision=1.0,
            abstained=False,
            abstention_correct=True,
            tokens_in=100,
            tokens_out=50,
            latency_ms=500.0,
            retrieval_latency_ms=10.0,
            cost_usd=0.0,
            projected_monthly_cost_10k_usd=0.0,
            error=None,
        ),
        BenchmarkResult(
            run_id="r1",
            model_id="mock-rag-pro",
            provider="mock",
            question_id="q1",
            question="Q1",
            expected_answer="A1",
            error="Simulated timeout",
        ),
    ]
    summaries = aggregate_model_summaries(rows)
    by_model = {s.model_id: s for s in summaries}

    assert by_model["mock-local-llama"].quality_per_dollar is None
    assert by_model["mock-local-llama"].completed_questions == 1
    assert by_model["mock-rag-pro"].failed_questions == 1
    assert by_model["mock-rag-pro"].completed_questions == 0
    assert by_model["mock-rag-pro"].avg_quality_score == 0.0


def test_extract_citations_filename_and_page_format() -> None:
    """Deterministic validator handles `[archivo.pdf, pág. X]` citations accurately."""
    chunks = [
        _chunk(1, "SLA contractual del 99.95%.", page_number=2),
        _chunk(2, "Compensación de teletrabajo 65 EUR/mes.", page_number=1),
    ]
    # Give second chunk distinct filename
    chunks[1] = RetrievedChunk(
        chunk_id="chunk-2",
        document_id="doc-2",
        filename="convenio_tic_rrhh_2026.pdf",
        page_number=1,
        chunk_index=0,
        content="Compensación de teletrabajo 65 EUR/mes.",
        token_count=12,
        vector_score=0.8,
        lexical_score=1.2,
        rrf_score=0.03,
        score=0.03,
        citation_index=2,
    )

    answer = (
        "El SLA es 99.95% [sample_architecture.pdf, pág. 2]. "
        "El teletrabajo paga 65 EUR/mes [convenio_tic_rrhh_2026.pdf, pág. 1]. "
        "Dato inventado [inexistente.pdf, pág. 9]."
    )
    citations, check = extract_citations(answer, chunks)
    assert check.valid_citations == 2
    assert check.invalid_citations == 1
    assert check.total_citations == 3
    assert check.citation_precision == round(2 / 3, 4)
    assert len(citations) == 2


def test_aggregate_citation_precision_excludes_correct_abstentions() -> None:
    """5 answerable rows with 100% precision + 1 correct abstention (0/0) yields 100.0%."""
    rows = [
        BenchmarkResult(
            run_id="run-prec",
            model_id="mock-rag-pro",
            provider="mock",
            question_id=f"q{i}",
            question=f"Q{i}",
            expected_answer=f"A{i}",
            category="factual",
            is_unanswerable=False,
            answer=f"Ans {i} [sample_architecture.pdf, pág. 1].",
            faithfulness=1.0,
            relevance=0.95,
            correctness=0.95,
            hallucination_detected=False,
            valid_citations=1,
            invalid_citations=0,
            total_citations=1,
            has_citations=True,
            citation_precision=1.0,
            abstained=False,
            abstention_correct=True,
            tokens_in=100,
            tokens_out=40,
            latency_ms=400.0,
            retrieval_latency_ms=10.0,
            cost_usd=0.0001,
            projected_monthly_cost_10k_usd=1.0,
            error=None,
        )
        for i in range(1, 6)
    ]
    rows.append(
        BenchmarkResult(
            run_id="run-prec",
            model_id="mock-rag-pro",
            provider="mock",
            question_id="q6",
            question="¿Salario del CEO?",
            expected_answer="Abstención",
            category="unanswerable_abstention",
            is_unanswerable=True,
            answer="No encuentro información suficiente en los documentos proporcionados.",
            faithfulness=0.98,
            relevance=0.95,
            correctness=0.97,
            hallucination_detected=False,
            valid_citations=0,
            invalid_citations=0,
            total_citations=0,
            has_citations=False,
            citation_precision=0.0,
            abstained=True,
            abstention_correct=True,
            tokens_in=100,
            tokens_out=20,
            latency_ms=350.0,
            retrieval_latency_ms=10.0,
            cost_usd=0.0001,
            projected_monthly_cost_10k_usd=1.0,
            error=None,
        )
    )

    summaries = aggregate_model_summaries(rows)
    assert len(summaries) == 1
    assert summaries[0].avg_citation_precision == 1.0

    # If the model FAILS abstention and emits fake citations, precision must be penalized.
    bad_row = BenchmarkResult(
        run_id="run-prec",
        model_id="mock-rag-pro",
        provider="mock",
        question_id="q6",
        question="¿Salario del CEO?",
        expected_answer="Abstención",
        category="unanswerable_abstention",
        is_unanswerable=True,
        answer="Gana 500.000 EUR [fake.pdf, pág. 99].",
        faithfulness=0.15,
        relevance=0.25,
        correctness=0.10,
        hallucination_detected=True,
        valid_citations=0,
        invalid_citations=1,
        total_citations=1,
        has_citations=True,
        citation_precision=0.0,
        abstained=False,
        abstention_correct=False,
        tokens_in=100,
        tokens_out=20,
        latency_ms=350.0,
        retrieval_latency_ms=10.0,
        cost_usd=0.0001,
        projected_monthly_cost_10k_usd=1.0,
        error=None,
    )
    penalized = aggregate_model_summaries([*rows[:5], bad_row])
    assert penalized[0].avg_citation_precision == round(5 / 6, 4)


def test_abstention_accuracy_uses_only_unanswerable_questions() -> None:
    """Abstention metric denominator must contain only `is_unanswerable=True` questions."""
    answerable = [
        BenchmarkResult(
            run_id="r-abst",
            model_id="mock-rag-pro",
            provider="mock",
            question_id=f"a{i}",
            question="Q",
            expected_answer="A",
            category="factual",
            is_unanswerable=False,
            answer="Resp [sample_architecture.pdf, pág. 1].",
            faithfulness=1.0,
            relevance=0.95,
            correctness=0.95,
            hallucination_detected=False,
            valid_citations=1,
            invalid_citations=0,
            total_citations=1,
            has_citations=True,
            citation_precision=1.0,
            abstained=False,
            abstention_correct=True,
            tokens_in=50,
            tokens_out=20,
            latency_ms=300.0,
            retrieval_latency_ms=10.0,
            cost_usd=0.0001,
            projected_monthly_cost_10k_usd=1.0,
        )
        for i in range(5)
    ]
    hallucinated_trap = BenchmarkResult(
        run_id="r-abst",
        model_id="mock-rag-pro",
        provider="mock",
        question_id="u1",
        question="¿Salario CEO?",
        expected_answer="Abstención",
        category="unanswerable_abstention",
        is_unanswerable=True,
        answer="Invented answer",
        faithfulness=0.1,
        relevance=0.2,
        correctness=0.0,
        hallucination_detected=True,
        valid_citations=0,
        invalid_citations=0,
        total_citations=0,
        has_citations=False,
        citation_precision=0.0,
        abstained=False,
        abstention_correct=False,
        tokens_in=50,
        tokens_out=10,
        latency_ms=300.0,
        retrieval_latency_ms=10.0,
        cost_usd=0.0001,
        projected_monthly_cost_10k_usd=1.0,
    )
    summaries = aggregate_model_summaries([*answerable, hallucinated_trap])
    # 1 unanswerable hallucinated -> 0.0 (NOT 5/6 = 0.8333)
    assert summaries[0].abstention_accuracy == 0.0
