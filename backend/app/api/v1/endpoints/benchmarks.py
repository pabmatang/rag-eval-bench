"""Benchmark execution, history, model catalog, dataset, and export endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import (
    MODEL_CATALOG,
    get_settings,
    is_real_api_key,
    resolve_openai_compatible_credentials,
)
from app.domain.evaluation.runner import (
    execute_benchmark_run,
    export_run_csv,
    export_run_json,
    list_dataset_presets,
    load_sample_dataset,
    orm_run_to_detail,
    orm_run_to_summary,
)
from app.domain.llm.providers import ProviderUnavailableError, check_ollama_available
from app.domain.schemas import (
    BenchmarkListResponse,
    BenchmarkRunDetail,
    BenchmarkRunRequest,
    DatasetPresetListResponse,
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
    """Return pricing catalog and live availability for supported LLM providers."""
    settings = get_settings()
    ollama_online, ollama_tags = await check_ollama_available(settings.OLLAMA_BASE_URL, timeout=0.8)

    models: list[ModelInfo] = []
    seen_ollama: set[str] = set()

    for entry in MODEL_CATALOG.values():
        if entry.provider == "ollama":
            seen_ollama.add(entry.model_id)
            available = ollama_online and (
                not ollama_tags
                or entry.model_id in ollama_tags
                or any(tag.startswith(entry.model_id.split(":")[0]) for tag in ollama_tags)
            )
            models.append(
                ModelInfo(
                    model_id=entry.model_id,
                    display_name=entry.display_name,
                    provider=entry.provider,
                    input_price_per_1m=entry.input_price_per_1m,
                    output_price_per_1m=entry.output_price_per_1m,
                    is_local=True,
                    description=entry.description,
                    context_window=entry.context_window,
                    available=available,
                    required_env="OLLAMA_BASE_URL",
                    vendor="ollama",
                )
            )
            continue

        if entry.provider == "openai_compatible":
            _api_base, api_key, required_env = resolve_openai_compatible_credentials(
                settings,
                entry.model_id,
            )
            available = is_real_api_key(api_key)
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
                    required_env=required_env,
                    vendor=entry.vendor,
                )
            )
            continue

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
                available=True,
                required_env=entry.required_env,
                vendor=entry.vendor,
            )
        )

    # Append any extra models explicitly configured via OLLAMA_MODELS.
    for extra_model in settings.OLLAMA_MODELS:
        if extra_model in seen_ollama:
            continue
        available = ollama_online and (not ollama_tags or extra_model in ollama_tags)
        models.append(
            ModelInfo(
                model_id=extra_model,
                display_name=f"{extra_model} (Ollama)",
                provider="ollama",
                input_price_per_1m=0.0,
                output_price_per_1m=0.0,
                is_local=True,
                description=(
                    f"Modelo local configurado en OLLAMA_MODELS ({settings.OLLAMA_BASE_URL})."
                ),
                context_window=32_768,
                available=available,
                required_env="OLLAMA_BASE_URL",
                vendor="ollama",
            )
        )

    return ModelCatalogResponse(
        models=models,
        default_model=settings.DEFAULT_MODEL,
        judge_model=settings.JUDGE_MODEL,
        judge_provider=settings.JUDGE_PROVIDER,
        ollama_available=ollama_online,
    )


@router.get("/datasets", response_model=DatasetPresetListResponse)
async def get_dataset_presets() -> DatasetPresetListResponse:
    """List all bundled golden dataset presets."""
    settings = get_settings()
    return DatasetPresetListResponse(presets=list_dataset_presets(settings))


@router.get("/dataset/sample", response_model=GoldenDatasetResponse)
async def get_sample_dataset(
    preset: Literal["atlaspay", "convenio", "combined"] = Query(default="atlaspay"),
) -> GoldenDatasetResponse:
    """Return a bundled golden Q&A evaluation dataset preset."""
    settings = get_settings()
    try:
        return load_sample_dataset(settings, preset=preset)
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
    except ProviderUnavailableError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc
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
