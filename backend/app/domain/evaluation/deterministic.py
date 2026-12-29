"""Deterministic citation verification, abstention detection, and summary math."""

from __future__ import annotations

import math
import re

from app.domain.rag.embeddings import strip_accents
from app.domain.schemas import Citation, CitationCheck, RetrievedChunk

_CITATION_GROUP_RE = re.compile(r"\[(\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*)\]")
_FILE_PAGE_CITATION_RE = re.compile(
    r"[\[(]\s*([^\]\[\(\),\n]+\.pdf)\s*[,|]\s*(?:p[aá]gina|p[aá]g\.?|pag\.?|p\.?)\s*(\d{1,4})\s*[\])]",
    re.IGNORECASE,
)

_ABSTENTION_PHRASES: tuple[str, ...] = (
    # Spanish
    "no encuentro informacion",
    "no dispongo de suficiente",
    "no dispongo de informacion",
    "no se menciona en los documentos",
    "no se menciona en el contexto",
    "no aparece en los documentos",
    "no hay evidencia",
    "no hay informacion suficiente",
    "no contiene informacion suficiente",
    "no es posible responder",
    "no puedo responder",
    "los documentos proporcionados no",
    "el contexto proporcionado no",
    "informacion insuficiente",
    # English
    "cannot find",
    "can't find",
    "not mentioned in the provided context",
    "not mentioned in the context",
    "not mentioned in the documents",
    "insufficient information",
    "do not have enough information",
    "don't have enough information",
    "no information available",
    "not enough context",
    "cannot answer based on",
    "the provided context does not",
    "the provided documents do not",
    "not supported by the provided",
)


def _make_citation(chunk: RetrievedChunk) -> Citation:
    excerpt = chunk.content[:240].strip()
    if len(chunk.content) > 240:
        excerpt = f"{excerpt}..."
    return Citation(
        index=chunk.citation_index,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        filename=chunk.filename,
        page_number=chunk.page_number,
        excerpt=excerpt,
        valid=True,
    )


def extract_citations(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[list[Citation], CitationCheck]:
    """Parse `[n]` / `[1, 2]` and `[file.pdf, pág. X]` citations against retrieved chunks."""
    chunk_by_index: dict[int, RetrievedChunk] = {
        chunk.citation_index: chunk for chunk in retrieved_chunks
    }
    chunk_by_file_page: dict[tuple[str, int], RetrievedChunk] = {}
    for chunk in retrieved_chunks:
        key = (chunk.filename.lower().strip(), chunk.page_number)
        chunk_by_file_page.setdefault(key, chunk)

    seen_indices: set[int] = set()
    seen_invalid_file_pages: set[tuple[str, int]] = set()
    citations: list[Citation] = []
    invalid_indices: list[int] = []
    valid_count = 0
    invalid_count = 0

    # 1. Parse `[nombre_archivo.pdf, pág. X]` / `[archivo.pdf | p. X]` citations.
    for match in _FILE_PAGE_CITATION_RE.finditer(answer):
        fname = match.group(1).strip()
        page_num = int(match.group(2))
        key = (fname.lower(), page_num)
        chunk = chunk_by_file_page.get(key)
        if chunk is not None:
            if chunk.citation_index not in seen_indices:
                seen_indices.add(chunk.citation_index)
                valid_count += 1
                citations.append(_make_citation(chunk))
        elif key not in seen_invalid_file_pages:
            seen_invalid_file_pages.add(key)
            invalid_count += 1
            invalid_indices.append(page_num)

    # 2. Parse numeric `[1]` / `[1, 2]` citations.
    for match in _CITATION_GROUP_RE.finditer(answer):
        group_str = match.group(1)
        for raw_num in group_str.split(","):
            idx = int(raw_num.strip())
            if idx in seen_indices:
                continue
            seen_indices.add(idx)

            chunk = chunk_by_index.get(idx)
            if chunk is not None:
                valid_count += 1
                citations.append(_make_citation(chunk))
            else:
                invalid_count += 1
                invalid_indices.append(idx)

    citations.sort(key=lambda c: c.index)
    total = valid_count + invalid_count
    precision = round(valid_count / total, 4) if total > 0 else 0.0

    check = CitationCheck(
        valid_citations=valid_count,
        invalid_citations=invalid_count,
        total_citations=total,
        has_citations=total > 0,
        citation_precision=precision,
        invalid_indices=invalid_indices,
    )
    return citations, check


def detect_abstention(answer: str) -> bool:
    """Detect whether an answer honestly abstains due to insufficient context."""
    if not answer or not answer.strip():
        return True
    normalized = strip_accents(answer.lower())
    return any(phrase in normalized for phrase in _ABSTENTION_PHRASES)


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (max(0.0, min(100.0, percentile)) / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(ordered[lower], 2)
    fraction = rank - lower
    interpolated = ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    return round(interpolated, 2)
