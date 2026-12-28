"""Tests for MockEmbeddingProvider, exact RRF fusion, and hybrid DB retrieval."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.domain.ingestion.pdf_parser import parse_pdf_bytes
from app.domain.rag.embeddings import (
    MockEmbeddingProvider,
    OllamaEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    cosine_similarity,
    get_embedding_provider,
)
from app.domain.rag.retriever import (
    CandidateRecord,
    _build_or_tsquery,
    reciprocal_rank_fusion,
    retrieve_chunks,
)
from app.infrastructure.models import Document, DocumentChunk


def _candidate(chunk_id: str, score: float, page: int = 1, idx: int = 0) -> CandidateRecord:
    return CandidateRecord(
        chunk_id=chunk_id,
        document_id="doc-1",
        filename="sample.pdf",
        page_number=page,
        chunk_index=idx,
        content=f"content for {chunk_id}",
        token_count=10,
        score=score,
    )


async def _ingest_document(
    session: AsyncSession,
    pdf_bytes: bytes,
    filename: str,
    settings: Settings,
) -> Document:
    parsed = parse_pdf_bytes(
        data=pdf_bytes,
        filename=filename,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    embedder = MockEmbeddingProvider(dim=settings.EMBEDDING_DIM)
    vectors = await embedder.embed_texts([c.content for c in parsed.chunks])

    doc = Document(
        filename=parsed.filename,
        page_count=parsed.page_count,
        chunk_count=len(parsed.chunks),
        file_size_bytes=parsed.file_size_bytes,
        content_hash=parsed.content_hash,
        status="ready",
    )
    session.add(doc)
    await session.flush()

    for chunk, vec in zip(parsed.chunks, vectors, strict=True):
        session.add(
            DocumentChunk(
                document_id=doc.id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                metadata_json=chunk.metadata,
                embedding=vec,
            )
        )
    await session.commit()
    await session.refresh(doc)
    return doc


@pytest.mark.asyncio
async def test_mock_embedding_determinism_dimension_and_unit_norm() -> None:
    """MockEmbeddingProvider produces deterministic 384-dim unit L2 vectors."""
    provider_a = MockEmbeddingProvider(dim=384)
    provider_b = MockEmbeddingProvider(dim=384)

    text = "Latencia p95 de 120 ms y SLA contractual del 99.95% en AtlasPay v3.2."
    vec_a = await provider_a.embed_query(text)
    vec_b = await provider_b.embed_query(text)

    assert len(vec_a) == 384
    assert vec_a == vec_b

    norm = math.sqrt(sum(x * x for x in vec_a))
    assert math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6)

    empty_vec = await provider_a.embed_query("   ")
    assert len(empty_vec) == 384
    assert all(x == 0.0 for x in empty_vec)


@pytest.mark.asyncio
async def test_mock_embedding_similarity_prefers_related_text() -> None:
    """Related technical queries score higher cosine similarity than unrelated text."""
    embedder = MockEmbeddingProvider(dim=384)
    query_vec, related_vec, unrelated_vec = await embedder.embed_texts(
        [
            "¿Cuál es la latencia objetivo p95 y el SLA mensual Enterprise?",
            "El SLA contractual garantiza 99.95% y latencia objetivo p95 de 120 ms.",
            "Receta tradicional de paella valenciana con arroz, azafrán y aceite de oliva.",
        ]
    )

    sim_related = cosine_similarity(query_vec, related_vec)
    sim_unrelated = cosine_similarity(query_vec, unrelated_vec)
    assert sim_related > sim_unrelated
    assert sim_related > 0.25


def test_cosine_similarity_edge_cases() -> None:
    """cosine_similarity safely returns 0.0 for empty, mismatched, or zero vectors."""
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert math.isclose(cosine_similarity([3.0, 4.0], [3.0, 4.0]), 1.0, abs_tol=1e-9)


def test_get_embedding_provider_factory(sample_data_dir) -> None:
    """Factory instantiates Mock, Ollama, and OpenAI-compatible embedding providers."""
    assert isinstance(
        get_embedding_provider(
            Settings(EMBEDDING_PROVIDER="mock", SAMPLE_DATA_DIR=sample_data_dir)
        ),
        MockEmbeddingProvider,
    )
    assert isinstance(
        get_embedding_provider(
            Settings(EMBEDDING_PROVIDER="ollama", SAMPLE_DATA_DIR=sample_data_dir)
        ),
        OllamaEmbeddingProvider,
    )
    assert isinstance(
        get_embedding_provider(
            Settings(EMBEDDING_PROVIDER="openai_compatible", SAMPLE_DATA_DIR=sample_data_dir)
        ),
        OpenAICompatibleEmbeddingProvider,
    )


def test_reciprocal_rank_fusion_exact_math() -> None:
    """RRF matches sum(1 / (k + rank)) exactly for overlapping and disjoint lists."""
    k = 60
    vector_ranked = [
        _candidate("c_a", score=0.95),  # rank 1
        _candidate("c_b", score=0.80),  # rank 2
        _candidate("c_c", score=0.60),  # rank 3
    ]
    lexical_ranked = [
        _candidate("c_b", score=4.20),  # rank 1
        _candidate("c_d", score=3.10),  # rank 2
        _candidate("c_a", score=1.50),  # rank 3
    ]

    merged = reciprocal_rank_fusion(vector_ranked, lexical_ranked, k=k, top_k=10)
    assert [m.chunk_id for m in merged] == ["c_b", "c_a", "c_d", "c_c"]

    by_id = {m.chunk_id: m for m in merged}
    expected_b = round(1.0 / (k + 2) + 1.0 / (k + 1), 6)
    expected_a = round(1.0 / (k + 1) + 1.0 / (k + 3), 6)
    expected_c = round(1.0 / (k + 3), 6)
    expected_d = round(1.0 / (k + 2), 6)

    assert by_id["c_b"].rrf_score == expected_b
    assert by_id["c_b"].score == expected_b
    assert by_id["c_b"].vector_score == 0.8
    assert by_id["c_b"].lexical_score == 4.2
    assert by_id["c_a"].rrf_score == expected_a
    assert by_id["c_c"].rrf_score == expected_c
    assert by_id["c_c"].lexical_score is None
    assert by_id["c_d"].rrf_score == expected_d
    assert by_id["c_d"].vector_score is None
    assert [m.citation_index for m in merged] == [1, 2, 3, 4]


def test_reciprocal_rank_fusion_truncation_and_empty_inputs() -> None:
    """RRF handles top_k truncation, top_k<=0, and empty candidate lists."""
    vec = [_candidate("c1", 0.9), _candidate("c2", 0.8), _candidate("c3", 0.7)]
    lex = [_candidate("c2", 3.0), _candidate("c4", 2.0)]

    assert len(reciprocal_rank_fusion(vec, lex, k=60, top_k=2)) == 2
    assert reciprocal_rank_fusion(vec, lex, k=60, top_k=0) == []
    assert reciprocal_rank_fusion([], [], k=60, top_k=5) == []

    only_lex = reciprocal_rank_fusion([], lex, k=10, top_k=5)
    assert [c.chunk_id for c in only_lex] == ["c2", "c4"]
    assert only_lex[0].rrf_score == round(1.0 / 11, 6)
    assert all(c.vector_score is None for c in only_lex)


def test_build_or_tsquery_sanitizes_input() -> None:
    """Sanitizer strips punctuation/operators and preserves unique alphanumeric tokens."""
    tsq = _build_or_tsquery("¿Cuál es el SLA (99.95%) y RPO/RTO; DROP TABLE chunks --?")
    assert "drop" in tsq or "sla" in tsq
    assert ";" not in tsq
    assert "(" not in tsq
    assert ")" not in tsq
    assert "--" not in tsq


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["hybrid", "vector", "lexical"])
async def test_end_to_end_retrieval_modes_on_sample_pdf(
    db_session: AsyncSession,
    sample_pdf_bytes: bytes,
    test_settings: Settings,
    mode: str,
) -> None:
    """All retrieval modes find page 2 for SLA/latency and page 5 for DR/RTO."""
    await _ingest_document(db_session, sample_pdf_bytes, "sample_architecture.pdf", test_settings)

    sla_chunks, sla_ms = await retrieve_chunks(
        session=db_session,
        query="¿Cuál es el SLA contractual del plan Enterprise y la latencia objetivo p95?",
        search_mode=mode,  # type: ignore[arg-type]
        top_k=3,
        settings=test_settings,
    )
    assert sla_chunks
    assert sla_ms >= 0.0
    assert sla_chunks[0].page_number == 2

    dr_chunks, dr_ms = await retrieve_chunks(
        session=db_session,
        query="¿Cuáles son los valores máximos de RPO y RTO ante caída de la región primaria?",
        search_mode=mode,  # type: ignore[arg-type]
        top_k=3,
        settings=test_settings,
    )
    assert dr_chunks
    assert dr_ms >= 0.0
    assert dr_chunks[0].page_number == 5

    if mode == "hybrid":
        assert sla_chunks[0].rrf_score is not None
    elif mode == "vector":
        assert sla_chunks[0].rrf_score is None
        assert sla_chunks[0].vector_score is not None
        assert sla_chunks[0].lexical_score is None
    else:
        assert sla_chunks[0].rrf_score is None
        assert sla_chunks[0].lexical_score is not None
        assert sla_chunks[0].vector_score is None


@pytest.mark.asyncio
async def test_retrieval_document_id_filtering(
    db_session: AsyncSession,
    sample_pdf_bytes: bytes,
    make_pdf_bytes: Callable[[list[str]], bytes],
    test_settings: Settings,
) -> None:
    """document_ids filter restricts retrieved chunks strictly to requested documents."""
    atlas_doc = await _ingest_document(
        db_session, sample_pdf_bytes, "sample_architecture.pdf", test_settings
    )
    other_pdf = make_pdf_bytes(
        [
            "Telemetría de un rover marciano con paneles solares, antenas UHF y batería térmica "
            "para sobrevivir noches polares de menos noventa grados Celsius."
        ]
    )
    rover_doc = await _ingest_document(db_session, other_pdf, "mars_rover.pdf", test_settings)

    only_rover, _ = await retrieve_chunks(
        session=db_session,
        query="batería térmica rover marciano SLA",
        search_mode="hybrid",
        top_k=5,
        document_ids=[rover_doc.id],
        settings=test_settings,
    )
    assert only_rover
    assert all(c.document_id == rover_doc.id for c in only_rover)

    only_atlas, _ = await retrieve_chunks(
        session=db_session,
        query="SLA 99.95% rover marciano",
        search_mode="hybrid",
        top_k=5,
        document_ids=[atlas_doc.id],
        settings=test_settings,
    )
    assert only_atlas
    assert all(c.document_id == atlas_doc.id for c in only_atlas)

    none_found, _ = await retrieve_chunks(
        session=db_session,
        query="SLA 99.95%",
        search_mode="hybrid",
        top_k=5,
        document_ids=["non-existent-doc-id"],
        settings=test_settings,
    )
    assert none_found == []
