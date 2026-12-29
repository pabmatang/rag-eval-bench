"""Hybrid retriever combining pgvector cosine search, PostgreSQL FTS, and exact RRF."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import Float, bindparam, cast, func, literal_column, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.domain.rag.embeddings import (
    EmbeddingProvider,
    cosine_similarity,
    get_embedding_provider,
    tokenize_normalized,
)
from app.domain.schemas import RetrievedChunk, SearchMode
from app.infrastructure.models import Document, DocumentChunk

_SAFE_TS_TOKEN_RE = re.compile(r"[^a-z0-9]+")


@dataclass(slots=True)
class CandidateRecord:
    """Internal chunk candidate with source scores."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    content: str
    token_count: int
    score: float


def reciprocal_rank_fusion(
    vector_ranked: list[CandidateRecord],
    lexical_ranked: list[CandidateRecord],
    k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Merge ranked vector and lexical lists using exact RRF: sum(1 / (k + rank))."""
    if top_k <= 0:
        return []

    records: dict[str, CandidateRecord] = {}
    vector_scores: dict[str, float] = {}
    lexical_scores: dict[str, float] = {}
    rrf_scores: dict[str, float] = {}

    for rank, item in enumerate(vector_ranked, start=1):
        records.setdefault(item.chunk_id, item)
        vector_scores[item.chunk_id] = item.score
        rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + (1.0 / (k + rank))

    for rank, item in enumerate(lexical_ranked, start=1):
        records.setdefault(item.chunk_id, item)
        lexical_scores[item.chunk_id] = item.score
        rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + (1.0 / (k + rank))

    ordered = sorted(
        rrf_scores.items(),
        key=lambda pair: (
            -pair[1],
            -vector_scores.get(pair[0], 0.0),
            -lexical_scores.get(pair[0], 0.0),
            pair[0],
        ),
    )[:top_k]

    results: list[RetrievedChunk] = []
    for idx, (chunk_id, rrf_score) in enumerate(ordered, start=1):
        rec = records[chunk_id]
        results.append(
            RetrievedChunk(
                chunk_id=rec.chunk_id,
                document_id=rec.document_id,
                filename=rec.filename,
                page_number=rec.page_number,
                chunk_index=rec.chunk_index,
                content=rec.content,
                token_count=rec.token_count,
                vector_score=round(vector_scores[chunk_id], 6)
                if chunk_id in vector_scores
                else None,
                lexical_score=round(lexical_scores[chunk_id], 6)
                if chunk_id in lexical_scores
                else None,
                rrf_score=round(rrf_score, 6),
                score=round(rrf_score, 6),
                citation_index=idx,
            )
        )
    return results


def _single_mode_chunks(
    ranked: list[CandidateRecord],
    mode: SearchMode,
    top_k: int,
) -> list[RetrievedChunk]:
    """Convert single-retriever ranked records into RetrievedChunk objects."""
    results: list[RetrievedChunk] = []
    for idx, rec in enumerate(ranked[:top_k], start=1):
        vec_score = round(rec.score, 6) if mode == "vector" else None
        lex_score = round(rec.score, 6) if mode == "lexical" else None
        results.append(
            RetrievedChunk(
                chunk_id=rec.chunk_id,
                document_id=rec.document_id,
                filename=rec.filename,
                page_number=rec.page_number,
                chunk_index=rec.chunk_index,
                content=rec.content,
                token_count=rec.token_count,
                vector_score=vec_score,
                lexical_score=lex_score,
                rrf_score=None,
                score=round(rec.score, 6),
                citation_index=idx,
            )
        )
    return results


def _build_or_tsquery(query: str) -> str:
    """Build a strictly sanitized OR-joined PostgreSQL tsquery string."""
    tokens = tokenize_normalized(query, remove_stopwords=True)
    safe_tokens: list[str] = []
    for token in tokens:
        cleaned = _SAFE_TS_TOKEN_RE.sub("", token)
        if cleaned:
            safe_tokens.append(cleaned)
    unique = list(dict.fromkeys(safe_tokens))
    return " | ".join(unique)


def _compute_bm25_scores(
    query: str,
    rows: list[tuple[DocumentChunk, str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[CandidateRecord]:
    """Pure-Python BM25 lexical scoring used on SQLite fallback."""
    query_tokens = tokenize_normalized(query, remove_stopwords=True)
    if not query_tokens or not rows:
        return []

    doc_tokens_list = [
        tokenize_normalized(chunk.content, remove_stopwords=True) for chunk, _ in rows
    ]
    total_docs = len(doc_tokens_list)
    avg_dl = sum(len(toks) for toks in doc_tokens_list) / max(1, total_docs)

    doc_freq: dict[str, int] = {}
    for qtok in set(query_tokens):
        doc_freq[qtok] = sum(1 for toks in doc_tokens_list if qtok in toks)

    scored: list[CandidateRecord] = []
    for (chunk, filename), doc_tokens in zip(rows, doc_tokens_list, strict=True):
        tf_counts = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        for qtok in set(query_tokens):
            tf = tf_counts.get(qtok, 0)
            if tf == 0:
                continue
            df = doc_freq.get(qtok, 0)
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * ((tf * (k1 + 1.0)) / denom)

        if score > 0.0:
            scored.append(
                CandidateRecord(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    score=score,
                )
            )

    scored.sort(key=lambda rec: (-rec.score, rec.page_number, rec.chunk_index))
    return scored


async def _pg_vector_search(
    session: AsyncSession,
    query_vec: list[float],
    document_ids: list[str] | None,
    limit: int,
) -> list[CandidateRecord]:
    """PostgreSQL pgvector cosine similarity search."""
    qvec_literal = "[" + ",".join(f"{float(v):.8f}" for v in query_vec) + "]"
    from pgvector.sqlalchemy import Vector

    qvec_param = cast(bindparam("qvec", value=qvec_literal), Vector(len(query_vec)))
    distance = DocumentChunk.embedding.op("<=>", return_type=Float())(qvec_param)
    stmt = (
        select(DocumentChunk, Document.filename, distance.label("distance"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .order_by(literal_column("distance").asc())
        .limit(limit)
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

    rows = (await session.execute(stmt)).all()
    results: list[CandidateRecord] = []
    for chunk, filename, dist in rows:
        similarity = max(0.0, 1.0 - float(dist))
        results.append(
            CandidateRecord(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                score=similarity,
            )
        )
    return results


async def _pg_lexical_search(
    session: AsyncSession,
    query: str,
    document_ids: list[str] | None,
    limit: int,
) -> list[CandidateRecord]:
    """PostgreSQL FTS search using plainto_tsquery with sanitized OR fallback."""
    tsv = func.to_tsvector(text("'simple'"), DocumentChunk.content)
    tsq = func.plainto_tsquery(text("'simple'"), query)
    rank = func.ts_rank_cd(tsv, tsq)

    stmt = (
        select(DocumentChunk, Document.filename, rank.label("rank"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(tsv.op("@@")(tsq))
        .order_by(rank.desc())
        .limit(limit)
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

    rows = (await session.execute(stmt)).all()

    if not rows:
        or_expr = _build_or_tsquery(query)
        if or_expr:
            or_tsq = func.to_tsquery(text("'simple'"), or_expr)
            or_rank = func.ts_rank_cd(tsv, or_tsq)
            or_stmt = (
                select(DocumentChunk, Document.filename, or_rank.label("rank"))
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(tsv.op("@@")(or_tsq))
                .order_by(or_rank.desc())
                .limit(limit)
            )
            if document_ids:
                or_stmt = or_stmt.where(DocumentChunk.document_id.in_(document_ids))
            rows = (await session.execute(or_stmt)).all()

    return [
        CandidateRecord(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            filename=filename,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            token_count=chunk.token_count,
            score=float(score),
        )
        for chunk, filename, score in rows
    ]


async def _sqlite_load_candidates(
    session: AsyncSession,
    document_ids: list[str] | None,
) -> list[tuple[DocumentChunk, str]]:
    """Fetch candidate chunks for SQLite fallback scoring."""
    stmt = select(DocumentChunk, Document.filename).join(
        Document, Document.id == DocumentChunk.document_id
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
    return [(row[0], row[1]) for row in (await session.execute(stmt)).all()]


async def retrieve_chunks(
    session: AsyncSession,
    query: str,
    search_mode: SearchMode = "hybrid",
    top_k: int = 5,
    document_ids: list[str] | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    settings: Settings | None = None,
) -> tuple[list[RetrievedChunk], float]:
    """Retrieve top-k chunks using vector, lexical, or RRF hybrid search."""
    cfg = settings or get_settings()
    embedder = embedding_provider or get_embedding_provider(cfg)
    candidate_limit = max(top_k * 4, 20)
    dialect_name = session.bind.dialect.name if session.bind is not None else "sqlite"

    start = time.perf_counter()

    vector_ranked: list[CandidateRecord] = []
    lexical_ranked: list[CandidateRecord] = []

    if dialect_name == "postgresql":
        if search_mode in ("hybrid", "vector"):
            query_vec = await embedder.embed_query(query)
            vector_ranked = await _pg_vector_search(
                session, query_vec, document_ids, candidate_limit
            )
        if search_mode in ("hybrid", "lexical"):
            lexical_ranked = await _pg_lexical_search(session, query, document_ids, candidate_limit)
    else:
        rows = await _sqlite_load_candidates(session, document_ids)
        if search_mode in ("hybrid", "vector"):
            query_vec = await embedder.embed_query(query)
            for chunk, filename in rows:
                sim = cosine_similarity(query_vec, chunk.embedding)
                vector_ranked.append(
                    CandidateRecord(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        filename=filename,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        token_count=chunk.token_count,
                        score=sim,
                    )
                )
            vector_ranked.sort(key=lambda rec: (-rec.score, rec.page_number, rec.chunk_index))
            vector_ranked = vector_ranked[:candidate_limit]

        if search_mode in ("hybrid", "lexical"):
            lexical_ranked = _compute_bm25_scores(query, rows)[:candidate_limit]

    if search_mode == "hybrid":
        chunks = reciprocal_rank_fusion(
            vector_ranked=vector_ranked,
            lexical_ranked=lexical_ranked,
            k=cfg.RRF_K,
            top_k=top_k,
        )
    elif search_mode == "vector":
        chunks = _single_mode_chunks(vector_ranked, "vector", top_k)
    else:
        chunks = _single_mode_chunks(lexical_ranked, "lexical", top_k)

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return chunks, elapsed_ms
