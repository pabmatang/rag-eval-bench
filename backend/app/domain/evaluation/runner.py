"""Benchmark orchestration, KPI aggregation, and JSON/CSV export builders."""

from __future__ import annotations

import csv
import io
import json
import logging
import time
from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.domain.evaluation.deterministic import (
    compute_percentile,
    detect_abstention,
    extract_citations,
)
from app.domain.evaluation.judge import evaluate_answer
from app.domain.llm.pricing import compute_query_cost, project_monthly_cost
from app.domain.llm.providers import (
    get_llm_provider,
    validate_provider_available,
)
from app.domain.rag.retriever import retrieve_chunks
from app.domain.schemas import (
    BenchmarkResultItem,
    BenchmarkRunDetail,
    BenchmarkRunRequest,
    BenchmarkRunSummary,
    Citation,
    DatasetPresetInfo,
    GoldenDatasetResponse,
    GoldenItem,
    ModelBenchmarkSummary,
    ProviderType,
    RetrievedChunk,
    SearchMode,
)
from app.infrastructure.models import BenchmarkResult, BenchmarkRun

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = """\
You are a precise enterprise RAG assistant.
Answer the user's QUESTION using ONLY the facts contained in the provided CONTEXT.
Rules:
1. Cite every factual claim inline using the exact source filename and page number.
   Example: El SLA del plan Enterprise es del 99.95% [sample_architecture.pdf, pág. 2].
2. Never invent numbers, dates, or policies not explicitly stated in CONTEXT.
3. If CONTEXT does not contain enough information to answer, clearly abstain in the same language
   as the question (e.g. "No encuentro información suficiente en los documentos proporcionados
   para responder a esta pregunta." or "I cannot find sufficient information in the provided
   context to answer.").
4. Keep the answer concise, direct, and grounded.
"""


def build_rag_prompts(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    """Build the standardized system and user prompts for RAG generation."""
    if chunks:
        context_blocks = [
            f"[{chunk.citation_index}] ({chunk.filename} | p.{chunk.page_number})\n{chunk.content}"
            for chunk in chunks
        ]
        context_text = "\n\n".join(context_blocks)
    else:
        context_text = "(Sin fragmentos recuperados / No context retrieved)"

    user_prompt = f"CONTEXT:\n{context_text}\n\nQUESTION:\n{question}"
    return RAG_SYSTEM_PROMPT, user_prompt


def _load_json_dataset(path_name: str, settings: Settings | None = None) -> GoldenDatasetResponse:
    cfg = settings or get_settings()
    dataset_path = cfg.SAMPLE_DATA_DIR / path_name
    if not dataset_path.exists():
        raise FileNotFoundError(f"Sample dataset not found at {dataset_path}")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    items = [GoldenItem.model_validate(item) for item in raw["items"]]
    return GoldenDatasetResponse(
        name=raw["name"],
        description=raw["description"],
        version=raw["version"],
        total_items=len(items),
        items=items,
    )


def load_sample_dataset(
    settings: Settings | None = None,
    preset: str = "atlaspay",
) -> GoldenDatasetResponse:
    """Load a bundled golden evaluation dataset preset (`atlaspay`, `convenio`, `combined`)."""
    cfg = settings or get_settings()
    normalized = (preset or "atlaspay").strip().lower()
    if normalized in ("convenio", "novatech", "novatech-convenio-2026"):
        return _load_json_dataset("golden_convenio_2026.json", cfg)
    if normalized in ("combined", "multi", "suite-multi-documento"):
        atlas = _load_json_dataset("golden_dataset.json", cfg)
        convenio = _load_json_dataset("golden_convenio_2026.json", cfg)
        items = [*atlas.items, *convenio.items]
        return GoldenDatasetResponse(
            name="suite-multi-documento-v1",
            description=(
                "Suite combinada multi-documento: AtlasPay Arquitectura v3.2 (6 preguntas) + "
                "Convenio TIC & Políticas RRHH 2026 (8 preguntas, incluyendo 2 trampas)."
            ),
            version="1.0.0",
            total_items=len(items),
            items=items,
        )
    return _load_json_dataset("golden_dataset.json", cfg)


def list_dataset_presets(settings: Settings | None = None) -> list[DatasetPresetInfo]:
    """Return metadata for all available golden dataset presets."""
    cfg = settings or get_settings()
    atlas = load_sample_dataset(cfg, "atlaspay")
    convenio = load_sample_dataset(cfg, "convenio")
    combined = load_sample_dataset(cfg, "combined")
    return [
        DatasetPresetInfo(
            preset_id="atlaspay",
            name=atlas.name,
            label=f"AtlasPay Arquitectura v3.2 ({atlas.total_items} preguntas)",
            description=atlas.description,
            total_items=atlas.total_items,
            document_filenames=["sample_architecture.pdf"],
        ),
        DatasetPresetInfo(
            preset_id="convenio",
            name=convenio.name,
            label=f"Convenio TIC & Políticas RRHH 2026 ({convenio.total_items} preguntas)",
            description=convenio.description,
            total_items=convenio.total_items,
            document_filenames=["convenio_tic_rrhh_2026.pdf"],
        ),
        DatasetPresetInfo(
            preset_id="combined",
            name=combined.name,
            label=f"Suite Multi-Documento Combinada ({combined.total_items} preguntas)",
            description=combined.description,
            total_items=combined.total_items,
            document_filenames=["sample_architecture.pdf", "convenio_tic_rrhh_2026.pdf"],
        ),
    ]


def aggregate_model_summaries(
    results: list[BenchmarkResult],
) -> list[ModelBenchmarkSummary]:
    """Aggregate per-question BenchmarkResult rows into per-model KPI summaries."""
    grouped: dict[tuple[str, str], list[BenchmarkResult]] = defaultdict(list)
    for row in results:
        grouped[(row.model_id, row.provider)].append(row)

    summaries: list[ModelBenchmarkSummary] = []
    for (model_id, provider), rows in grouped.items():
        completed = [r for r in rows if r.error is None]
        failed_count = len(rows) - len(completed)
        denom = max(1, len(completed))

        if completed:
            avg_faith = sum(r.faithfulness for r in completed) / denom
            avg_rel = sum(r.relevance for r in completed) / denom
            avg_corr = sum(r.correctness for r in completed) / denom
            avg_quality = (avg_faith + avg_rel + avg_corr) / 3.0
            hallucination_rate = sum(1 for r in completed if r.hallucination_detected) / denom
            citation_rate = sum(1 for r in completed if r.has_citations) / denom
            # Exclude correctly abstained unanswerable rows with zero citations from precision.
            citation_eligible = [
                r
                for r in completed
                if not (r.is_unanswerable and r.abstained and not r.has_citations)
            ]
            if citation_eligible:
                avg_cit_prec = sum(r.citation_precision for r in citation_eligible) / len(
                    citation_eligible
                )
            else:
                avg_cit_prec = 0.0

            unanswerable_rows = [r for r in completed if r.is_unanswerable]
            if unanswerable_rows:
                abstention_acc = sum(1 for r in unanswerable_rows if r.abstained) / len(
                    unanswerable_rows
                )
            else:
                abstention_acc = 1.0

            latencies = [r.latency_ms for r in completed]
            avg_latency = sum(latencies) / denom
            p95_latency = compute_percentile(latencies, 95.0)
            avg_ret_latency = sum(r.retrieval_latency_ms for r in completed) / denom
            total_in = sum(r.tokens_in for r in completed)
            total_out = sum(r.tokens_out for r in completed)
            total_cost = sum(r.cost_usd for r in completed)
            avg_cost = total_cost / denom
            monthly_10k = project_monthly_cost(avg_cost, 10_000)
            quality_per_dollar = round(avg_quality / monthly_10k, 4) if monthly_10k > 0.0 else None
        else:
            avg_faith = avg_rel = avg_corr = avg_quality = 0.0
            hallucination_rate = citation_rate = avg_cit_prec = abstention_acc = 0.0
            avg_latency = p95_latency = avg_ret_latency = 0.0
            total_in = total_out = 0
            total_cost = avg_cost = monthly_10k = 0.0
            quality_per_dollar = None

        summaries.append(
            ModelBenchmarkSummary(
                model_id=model_id,
                provider=provider,  # type: ignore[arg-type]
                total_questions=len(rows),
                completed_questions=len(completed),
                failed_questions=failed_count,
                avg_faithfulness=round(avg_faith, 4),
                avg_relevance=round(avg_rel, 4),
                avg_correctness=round(avg_corr, 4),
                avg_quality_score=round(avg_quality, 4),
                hallucination_rate=round(hallucination_rate, 4),
                citation_rate=round(citation_rate, 4),
                avg_citation_precision=round(avg_cit_prec, 4),
                abstention_accuracy=round(abstention_acc, 4),
                avg_latency_ms=round(avg_latency, 2),
                p95_latency_ms=round(p95_latency, 2),
                avg_retrieval_latency_ms=round(avg_ret_latency, 2),
                total_tokens_in=total_in,
                total_tokens_out=total_out,
                total_cost_usd=round(total_cost, 8),
                avg_cost_per_query_usd=round(avg_cost, 8),
                projected_monthly_cost_10k_usd=round(monthly_10k, 4),
                quality_per_dollar=quality_per_dollar,
            )
        )

    summaries.sort(key=lambda item: (-item.avg_quality_score, item.avg_cost_per_query_usd))
    return summaries


def orm_result_to_schema(row: BenchmarkResult) -> BenchmarkResultItem:
    """Convert a BenchmarkResult ORM row into its Pydantic API representation."""
    citations = [Citation.model_validate(item) for item in (row.citations_json or [])]
    return BenchmarkResultItem(
        id=row.id,
        run_id=row.run_id,
        model_id=row.model_id,
        provider=row.provider,  # type: ignore[arg-type]
        question_id=row.question_id,
        question=row.question,
        expected_answer=row.expected_answer,
        category=row.category,
        is_unanswerable=row.is_unanswerable,
        answer=row.answer,
        citations=citations,
        faithfulness=row.faithfulness,
        relevance=row.relevance,
        correctness=row.correctness,
        hallucination_detected=row.hallucination_detected,
        reasoning=row.reasoning,
        valid_citations=row.valid_citations,
        invalid_citations=row.invalid_citations,
        total_citations=row.total_citations,
        has_citations=row.has_citations,
        citation_precision=row.citation_precision,
        abstained=row.abstained,
        abstention_correct=row.abstention_correct,
        tokens_in=row.tokens_in,
        tokens_out=row.tokens_out,
        latency_ms=row.latency_ms,
        retrieval_latency_ms=row.retrieval_latency_ms,
        cost_usd=row.cost_usd,
        projected_monthly_cost_10k_usd=row.projected_monthly_cost_10k_usd,
        error=row.error,
        created_at=row.created_at,
    )


def orm_run_to_summary(
    run: BenchmarkRun,
    results: list[BenchmarkResult],
) -> BenchmarkRunSummary:
    """Convert a BenchmarkRun and its results into a BenchmarkRunSummary."""
    return BenchmarkRunSummary(
        id=run.id,
        name=run.name,
        status=run.status,
        search_mode=run.search_mode,  # type: ignore[arg-type]
        top_k=run.top_k,
        judge_model=run.judge_model,
        judge_provider=run.judge_provider,  # type: ignore[arg-type]
        dataset_name=run.dataset_name,
        total_questions=run.total_questions,
        total_models=run.total_models,
        duration_ms=run.duration_ms,
        config=run.config_json or {},
        created_at=run.created_at,
        completed_at=run.completed_at,
        model_summaries=aggregate_model_summaries(results),
    )


def orm_run_to_detail(
    run: BenchmarkRun,
    results: list[BenchmarkResult],
) -> BenchmarkRunDetail:
    """Convert a BenchmarkRun and its results into a full BenchmarkRunDetail."""
    summary = orm_run_to_summary(run, results)
    return BenchmarkRunDetail(
        **summary.model_dump(),
        results=[orm_result_to_schema(row) for row in results],
    )


async def execute_benchmark_run(
    session: AsyncSession,
    request: BenchmarkRunRequest,
    settings: Settings | None = None,
) -> BenchmarkRunDetail:
    """Execute a complete multi-model RAG benchmark and persist every result."""
    cfg = settings or get_settings()
    questions = request.questions
    dataset_name = request.dataset_name
    if not questions:
        sample = load_sample_dataset(cfg, preset=dataset_name)
        questions = sample.items
        dataset_name = sample.name

    judge_model = request.judge_model or cfg.JUDGE_MODEL
    judge_provider_name: ProviderType = request.judge_provider or cfg.JUDGE_PROVIDER
    await validate_provider_available(judge_provider_name, judge_model, cfg)
    judge_provider = get_llm_provider(judge_provider_name, cfg, model_id=judge_model)

    # Validate every requested model upfront so missing API keys/Ollama fail cleanly
    # instead of silently falling back to MockProvider.
    for selection in request.models:
        await validate_provider_available(selection.provider, selection.model_id, cfg)

    search_mode: SearchMode = request.search_mode
    run = BenchmarkRun(
        name=request.name,
        status="running",
        search_mode=search_mode,
        top_k=request.top_k,
        judge_model=judge_model,
        judge_provider=judge_provider_name,
        dataset_name=dataset_name,
        total_questions=len(questions),
        total_models=len(request.models),
        duration_ms=0.0,
        config_json={
            "document_ids": request.document_ids,
            "temperature": request.temperature,
            "models": [m.model_dump() for m in request.models],
        },
    )
    session.add(run)
    await session.flush()

    run_start = time.perf_counter()

    # Retrieve once per question so every model receives identical evidence chunks.
    retrieved_by_question: dict[str, tuple[list[RetrievedChunk], float]] = {}
    for item in questions:
        retrieved_by_question[item.question_id] = await retrieve_chunks(
            session=session,
            query=item.question,
            search_mode=search_mode,
            top_k=request.top_k,
            document_ids=request.document_ids,
            settings=cfg,
        )

    result_rows: list[BenchmarkResult] = []
    any_success = False

    for selection in request.models:
        try:
            llm_provider = get_llm_provider(selection.provider, cfg, model_id=selection.model_id)
        except Exception as exc:
            error_msg = f"Failed to initialize provider '{selection.provider}': {exc}"
            for item in questions:
                row = BenchmarkResult(
                    run_id=run.id,
                    model_id=selection.model_id,
                    provider=selection.provider,
                    question_id=item.question_id,
                    question=item.question,
                    expected_answer=item.expected_answer,
                    category=item.category,
                    is_unanswerable=item.is_unanswerable,
                    error=error_msg,
                )
                session.add(row)
                result_rows.append(row)
            continue

        for item in questions:
            chunks, retrieval_latency_ms = retrieved_by_question[item.question_id]
            try:
                system_prompt, user_prompt = build_rag_prompts(item.question, chunks)
                llm_response = await llm_provider.generate(
                    model_id=selection.model_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=request.temperature,
                )
                citations, citation_check = extract_citations(llm_response.text, chunks)
                abstained = detect_abstention(llm_response.text)
                abstention_correct = abstained == item.is_unanswerable

                judge_score = await evaluate_answer(
                    judge_provider=judge_provider,
                    judge_model=judge_model,
                    question=item.question,
                    expected_answer=item.expected_answer,
                    model_answer=llm_response.text,
                    retrieved_chunks=chunks,
                    is_unanswerable=item.is_unanswerable,
                )

                cost_usd = compute_query_cost(
                    selection.model_id,
                    llm_response.tokens_in,
                    llm_response.tokens_out,
                )
                monthly_cost = project_monthly_cost(cost_usd, 10_000)

                hallucination_flag = (
                    False
                    if (abstained and not item.is_unanswerable)
                    else judge_score.hallucination_detected
                )
                reasoning_text = (
                    "El modelo se abstuvo innecesariamente pese a existir evidencia en los "
                    "chunks recuperados."
                    if (abstained and not item.is_unanswerable)
                    else judge_score.reasoning
                )

                row = BenchmarkResult(
                    run_id=run.id,
                    model_id=selection.model_id,
                    provider=selection.provider,
                    question_id=item.question_id,
                    question=item.question,
                    expected_answer=item.expected_answer,
                    category=item.category,
                    is_unanswerable=item.is_unanswerable,
                    answer=llm_response.text,
                    citations_json=[c.model_dump() for c in citations],
                    faithfulness=judge_score.faithfulness,
                    relevance=judge_score.relevance,
                    correctness=judge_score.correctness,
                    hallucination_detected=hallucination_flag,
                    reasoning=reasoning_text,
                    valid_citations=citation_check.valid_citations,
                    invalid_citations=citation_check.invalid_citations,
                    total_citations=citation_check.total_citations,
                    has_citations=citation_check.has_citations,
                    citation_precision=citation_check.citation_precision,
                    abstained=abstained,
                    abstention_correct=abstention_correct,
                    tokens_in=llm_response.tokens_in,
                    tokens_out=llm_response.tokens_out,
                    latency_ms=llm_response.latency_ms,
                    retrieval_latency_ms=retrieval_latency_ms,
                    cost_usd=cost_usd,
                    projected_monthly_cost_10k_usd=monthly_cost,
                    error=None,
                )
                any_success = True
            except Exception as exc:
                logger.warning(
                    "Benchmark item failed (run=%s model=%s q=%s): %s",
                    run.id,
                    selection.model_id,
                    item.question_id,
                    exc,
                )
                row = BenchmarkResult(
                    run_id=run.id,
                    model_id=selection.model_id,
                    provider=selection.provider,
                    question_id=item.question_id,
                    question=item.question,
                    expected_answer=item.expected_answer,
                    category=item.category,
                    is_unanswerable=item.is_unanswerable,
                    retrieval_latency_ms=retrieval_latency_ms,
                    error=f"{type(exc).__name__}: {exc}",
                )

            session.add(row)
            result_rows.append(row)

    run.duration_ms = round((time.perf_counter() - run_start) * 1000.0, 2)
    run.completed_at = datetime.now(UTC)
    run.status = "completed" if any_success else "failed"

    await session.commit()
    await session.refresh(run)
    for row in result_rows:
        await session.refresh(row)

    return orm_run_to_detail(run, result_rows)


def export_run_json(detail: BenchmarkRunDetail) -> str:
    """Serialize a full benchmark run to pretty JSON."""
    return detail.model_dump_json(indent=2)


def export_run_csv(detail: BenchmarkRunDetail) -> str:
    """Serialize per-question benchmark results to RFC-4180 CSV."""
    buffer = io.StringIO()
    fieldnames = [
        "run_id",
        "model_id",
        "provider",
        "question_id",
        "category",
        "is_unanswerable",
        "faithfulness",
        "relevance",
        "correctness",
        "eval_status",
        "hallucination_detected",
        "valid_citations",
        "invalid_citations",
        "total_citations",
        "citation_precision",
        "abstained",
        "abstention_correct",
        "tokens_in",
        "tokens_out",
        "latency_ms",
        "retrieval_latency_ms",
        "cost_usd",
        "projected_monthly_cost_10k_usd",
        "question",
        "expected_answer",
        "answer",
        "reasoning",
        "error",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for item in detail.results:
        eval_status = (
            "Alucinación"
            if item.hallucination_detected
            else "Falsa abstención"
            if (item.abstained and not item.is_unanswerable)
            else "Grounded"
        )
        writer.writerow(
            {
                "run_id": item.run_id,
                "model_id": item.model_id,
                "provider": item.provider,
                "question_id": item.question_id,
                "category": item.category,
                "is_unanswerable": item.is_unanswerable,
                "faithfulness": item.faithfulness,
                "relevance": item.relevance,
                "correctness": item.correctness,
                "eval_status": eval_status,
                "hallucination_detected": item.hallucination_detected,
                "valid_citations": item.valid_citations,
                "invalid_citations": item.invalid_citations,
                "total_citations": item.total_citations,
                "citation_precision": item.citation_precision,
                "abstained": item.abstained,
                "abstention_correct": item.abstention_correct,
                "tokens_in": item.tokens_in,
                "tokens_out": item.tokens_out,
                "latency_ms": item.latency_ms,
                "retrieval_latency_ms": item.retrieval_latency_ms,
                "cost_usd": item.cost_usd,
                "projected_monthly_cost_10k_usd": item.projected_monthly_cost_10k_usd,
                "question": item.question,
                "expected_answer": item.expected_answer,
                "answer": item.answer,
                "reasoning": item.reasoning,
                "error": item.error or "",
            }
        )
    return buffer.getvalue()
