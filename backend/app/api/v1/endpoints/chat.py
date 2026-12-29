"""Interactive RAG query endpoint with deterministic citation verification."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.domain.evaluation.deterministic import detect_abstention, extract_citations
from app.domain.evaluation.runner import build_rag_prompts
from app.domain.llm.pricing import compute_query_cost, project_monthly_cost
from app.domain.llm.providers import (
    ProviderUnavailableError,
    get_llm_provider,
    validate_provider_available,
)
from app.domain.rag.retriever import retrieve_chunks
from app.domain.schemas import ProviderType, QueryRequest, QueryResponse
from app.infrastructure.database import get_db

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query_rag(
    payload: QueryRequest,
    session: AsyncSession = Depends(get_db),
) -> QueryResponse:
    """Retrieve grounded evidence chunks, generate a cited answer, and report cost/latency."""
    settings = get_settings()
    model_id = payload.model_id or settings.DEFAULT_MODEL
    provider_name: ProviderType = payload.provider or settings.LLM_PROVIDER

    chunks, retrieval_latency_ms = await retrieve_chunks(
        session=session,
        query=payload.question,
        search_mode=payload.search_mode,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
        settings=settings,
    )

    # Never fall back silently to MockProvider if a real model lacks credentials/connectivity.
    try:
        await validate_provider_available(provider_name, model_id, settings)
        llm_provider = get_llm_provider(provider_name, settings, model_id=model_id)
    except ProviderUnavailableError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    system_prompt, user_prompt = build_rag_prompts(payload.question, chunks)

    try:
        llm_response = await llm_provider.generate(
            model_id=model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=payload.temperature,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM provider '{provider_name}' error: {exc}",
        ) from exc

    citations, citation_check = extract_citations(llm_response.text, chunks)
    abstained = detect_abstention(llm_response.text)
    cost_usd = compute_query_cost(model_id, llm_response.tokens_in, llm_response.tokens_out)
    monthly_cost = project_monthly_cost(cost_usd, 10_000)

    return QueryResponse(
        question=payload.question,
        answer=llm_response.text,
        model_id=model_id,
        provider=provider_name,
        search_mode=payload.search_mode,
        citations=citations,
        citation_check=citation_check,
        retrieved_chunks=chunks,
        abstained=abstained,
        tokens_in=llm_response.tokens_in,
        tokens_out=llm_response.tokens_out,
        latency_ms=llm_response.latency_ms,
        retrieval_latency_ms=retrieval_latency_ms,
        cost_usd=cost_usd,
        projected_monthly_cost_10k_usd=monthly_cost,
    )
