"""Benchmark execution, history, model catalog, dataset, and export endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import MODEL_CATALOG, get_settings
from app.domain.evaluation.runner import (
    execute_benchmark_run,
    export_run_csv,
    export_run_json,
    load_sample_dataset,
    orm_run_to_detail,
    orm_run_to_summary,
)
from app.domain.schemas import (
    BenchmarkListResponse,
    BenchmarkRunDetail,
    BenchmarkRunRequest,
    DeleteResponse,
    GoldenDatasetResponse,
    ModelCatalogResponse,
    ModelInfo,
)
from app.infrastructure.database import get_db
from app.infrastructure.models import BenchmarkResult, BenchmarkRun

router = APIRouter()


@router.get("/models", response_model=ModelCatalogResponse)
async def list_models() -> ModelCatalogResponse:
    """Return pricing catalog and availability for supported LLM providers."""
    settings = get_settings()
    models: list[ModelInfo] = []
    for entry in MODEL_CATALOG.values():
        available = True
        if entry.provider == "openai_compatible" and not settings.OPENAI_API_KEY:
            available = False
        models.append(
            ModelInfo(
                model_id=entry.model_id,
                display_name=entry.display_name,
                provider=entry.provider,
                input_price_per_1m=entry.input_price_per_1m,
                output_price_per_1m=entry.output_price_per_1m,
                is_local=entry.is_local,
                description=entry.description,
                context_window=entry.context_window,
                available=available,
            )
        )
    return ModelCatalogResponse(
        models=models,
        default_model=settings.DEFAULT_MODEL,
        judge_model=settings.JUDGE_MODEL,
        judge_provider=settings.JUDGE_PROVIDER,
    )


@router.get("/dataset/sample", response_model=GoldenDatasetResponse)
async def get_sample_dataset() -> GoldenDatasetResponse:
    """Return the bundled AtlasPay golden Q&A evaluation dataset."""
    settings = get_settings()
    try:
        return load_sample_dataset(settings)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post("/run", response_model=BenchmarkRunDetail, status_code=status.HTTP_201_CREATED)
async def run_benchmark(
    payload: BenchmarkRunRequest,
    session: AsyncSession = Depends(get_db),
) -> BenchmarkRunDetail:
    """Execute a multi-model RAG evaluation benchmark and store all results."""
    settings = get_settings()
    try:
        return await execute_benchmark_run(session=session, request=payload, settings=settings)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.get("", response_model=BenchmarkListResponse)
async def list_benchmarks(
    session: AsyncSession = Depends(get_db),
) -> BenchmarkListResponse:
    """List historical benchmark runs with aggregated model summaries."""
    runs = list(
        (await session.execute(select(BenchmarkRun).order_by(BenchmarkRun.created_at.desc())))
        .scalars()
        .all()
    )
    if not runs:
        return BenchmarkListResponse(runs=[], total=0)

    run_ids = [run.id for run in runs]
    all_results = list(
        (
            await session.execute(
                select(BenchmarkResult)
                .where(BenchmarkResult.run_id.in_(run_ids))
                .order_by(BenchmarkResult.created_at.asc())
            )
        )
        .scalars()
        .all()
    )
    by_run: dict[str, list[BenchmarkResult]] = {run.id: [] for run in runs}
    for row in all_results:
        by_run.setdefault(row.run_id, []).append(row)

    summaries = [orm_run_to_summary(run, by_run.get(run.id, [])) for run in runs]
    return BenchmarkListResponse(runs=summaries, total=len(summaries))


async def _load_run_detail(session: AsyncSession, run_id: str) -> BenchmarkRunDetail:
    run = await session.get(BenchmarkRun, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run '{run_id}' not found.",
        )
    results = list(
        (
            await session.execute(
                select(BenchmarkResult)
                .where(BenchmarkResult.run_id == run_id)
                .order_by(BenchmarkResult.model_id.asc(), BenchmarkResult.question_id.asc())
            )
        )
        .scalars()
        .all()
    )
    return orm_run_to_detail(run, results)


@router.get("/{run_id}", response_model=BenchmarkRunDetail)
async def get_benchmark(
    run_id: str,
    session: AsyncSession = Depends(get_db),
) -> BenchmarkRunDetail:
    """Retrieve complete details and per-question scores for a benchmark run."""
    return await _load_run_detail(session, run_id)


@router.get("/{run_id}/export")
async def export_benchmark(
    run_id: str,
    format: Literal["json", "csv"] = Query(default="json"),
    session: AsyncSession = Depends(get_db),
) -> Response:
    """Export benchmark run results as a downloadable JSON or CSV file."""
    detail = await _load_run_detail(session, run_id)
    safe_id = run_id[:8]
    if format == "csv":
        body = export_run_csv(detail)
        return Response(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="benchmark-{safe_id}.csv"',
            },
        )
    body = export_run_json(detail)
    return Response(
        content=body,
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="benchmark-{safe_id}.json"',
        },
    )


@router.delete("/{run_id}", response_model=DeleteResponse)
async def delete_benchmark(
    run_id: str,
    session: AsyncSession = Depends(get_db),
) -> DeleteResponse:
    """Delete a benchmark run and all associated result rows."""
    run = await session.get(BenchmarkRun, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run '{run_id}' not found.",
        )
    run_name = run.name
    await session.delete(run)
    await session.commit()
    return DeleteResponse(
        deleted=True,
        id=run_id,
        message=f"Deleted benchmark run '{run_name}'.",
    )
