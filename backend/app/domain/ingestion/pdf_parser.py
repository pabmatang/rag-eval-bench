"""PDF parser with page-aware chunking and safe tiktoken counting."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import fitz  # pymupdf

logger = logging.getLogger(__name__)

_MULTISPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class ParsedChunk:
    """Single extracted chunk carrying provenance metadata."""

    page_number: int
    chunk_index: int
    content: str
    token_count: int
    char_start: int
    char_end: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Full parsed PDF document output."""

    filename: str
    page_count: int
    file_size_bytes: int
    content_hash: str
    chunks: list[ParsedChunk]


@lru_cache(maxsize=1)
def _get_tiktoken_encoder() -> Any | None:
    """Load cl100k_base tokenizer if available locally; never crash offline."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        logger.debug("tiktoken encoding unavailable (%s); using char heuristic.", exc)
        return None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base with offline heuristic fallback."""
    if not text:
        return 0
    encoder = _get_tiktoken_encoder()
    if encoder is not None:
        try:
            return len(encoder.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


def compute_content_hash(data: bytes) -> str:
    """Compute SHA-256 hex digest for deduplication."""
    return hashlib.sha256(data).hexdigest()


def _normalize_page_text(raw_text: str) -> str:
    """Normalize PDF page text while preserving logical paragraph boundaries."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin hyphenated words broken across lines.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [_MULTISPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized).strip()
    return normalized


def _split_long_segment(segment: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries, then word boundaries."""
    if len(segment) <= max_chars:
        return [segment]

    sentences = _SENTENCE_SPLIT_RE.split(segment)
    parts: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                parts.append(current)
                current = ""
            words = sentence.split()
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip()
                if len(candidate) <= max_chars:
                    word_buf = candidate
                else:
                    if word_buf:
                        parts.append(word_buf)
                    word_buf = word
            if word_buf:
                parts.append(word_buf)
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = sentence

    if current:
        parts.append(current)
    return parts


def _overlap_tail(text: str, overlap: int) -> str:
    """Extract a clean word-aligned tail of up to `overlap` characters."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    snippet = text[-overlap:]
    space_idx = snippet.find(" ")
    if space_idx != -1 and space_idx < len(snippet) - 1:
        return snippet[space_idx + 1 :].strip()
    return snippet.strip()


def chunk_page_text(
    text: str,
    page_number: int,
    filename: str,
    start_chunk_index: int = 0,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[ParsedChunk]:
    """Chunk a single page's normalized text preserving clean boundaries."""
    if not text.strip():
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        units.extend(_split_long_segment(paragraph, chunk_size))

    chunks: list[ParsedChunk] = []
    current = ""
    cursor = 0
    chunk_idx = start_chunk_index

    def _emit(chunk_text: str) -> None:
        nonlocal chunk_idx, cursor
        cleaned = chunk_text.strip()
        if not cleaned:
            return
        search_from = max(0, cursor - chunk_overlap - 50)
        found = text.find(cleaned[:40], search_from)
        char_start = found if found != -1 else cursor
        char_end = min(len(text), char_start + len(cleaned))
        cursor = max(cursor, char_end)
        chunks.append(
            ParsedChunk(
                page_number=page_number,
                chunk_index=chunk_idx,
                content=cleaned,
                token_count=count_tokens(cleaned),
                char_start=char_start,
                char_end=char_end,
                metadata={
                    "filename": filename,
                    "page_number": page_number,
                    "char_start": char_start,
                    "char_end": char_end,
                },
            )
        )
        chunk_idx += 1

    for unit in units:
        if not current:
            current = unit
            continue
        candidate = f"{current}\n\n{unit}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            _emit(current)
            tail = _overlap_tail(current, chunk_overlap)
            combined = f"{tail}\n\n{unit}".strip() if tail else unit
            if len(combined) <= chunk_size:
                current = combined
            else:
                current = unit

    if current:
        _emit(current)

    return chunks


def parse_pdf_bytes(
    data: bytes,
    filename: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> ParsedDocument:
    """Extract text page-by-page from PDF bytes and produce chunked provenance output."""
    if not data:
        raise ValueError("Uploaded PDF file is empty.")
    if not data.lstrip().startswith(b"%PDF"):
        raise ValueError("Invalid file format: missing PDF header signature.")

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Unable to open PDF '{filename}': {exc}") from exc

    try:
        if doc.needs_pass:
            raise ValueError(f"PDF '{filename}' is encrypted and cannot be processed.")
        page_count = doc.page_count
        if page_count == 0:
            raise ValueError(f"PDF '{filename}' contains no pages.")

        all_chunks: list[ParsedChunk] = []
        next_index = 0
        for page_idx in range(page_count):
            page = doc.load_page(page_idx)
            raw_text = page.get_text("text") or ""
            normalized = _normalize_page_text(raw_text)
            if not normalized:
                continue
            page_chunks = chunk_page_text(
                text=normalized,
                page_number=page_idx + 1,
                filename=filename,
                start_chunk_index=next_index,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_chunks.extend(page_chunks)
            next_index += len(page_chunks)
    finally:
        doc.close()

    if not all_chunks:
        raise ValueError(f"PDF '{filename}' contains no extractable text.")

    return ParsedDocument(
        filename=filename,
        page_count=page_count,
        file_size_bytes=len(data),
        content_hash=compute_content_hash(data),
        chunks=all_chunks,
    )
