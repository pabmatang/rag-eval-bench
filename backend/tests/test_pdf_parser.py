"""Tests for PDF extraction, validation, normalization, and page-aware chunking."""

from __future__ import annotations

from collections.abc import Callable

import fitz
import pytest

from app.domain.ingestion.pdf_parser import (
    _normalize_page_text,
    chunk_page_text,
    compute_content_hash,
    count_tokens,
    parse_pdf_bytes,
)


def test_parse_sample_architecture_pdf(sample_pdf_bytes: bytes) -> None:
    """Sample PDF parses into 5 pages with valid chunks, metadata, and token counts."""
    parsed = parse_pdf_bytes(
        data=sample_pdf_bytes,
        filename="sample_architecture.pdf",
        chunk_size=700,
        chunk_overlap=120,
    )

    assert parsed.filename == "sample_architecture.pdf"
    assert parsed.page_count == 5
    assert parsed.file_size_bytes == len(sample_pdf_bytes)
    assert parsed.content_hash == compute_content_hash(sample_pdf_bytes)
    assert len(parsed.chunks) >= 5

    pages_seen = {chunk.page_number for chunk in parsed.chunks}
    assert pages_seen == {1, 2, 3, 4, 5}

    for expected_idx, chunk in enumerate(parsed.chunks):
        assert chunk.chunk_index == expected_idx
        assert 1 <= chunk.page_number <= 5
        assert chunk.content.strip() != ""
        assert chunk.token_count > 0
        assert chunk.metadata["filename"] == "sample_architecture.pdf"
        assert chunk.metadata["page_number"] == chunk.page_number
        assert "char_start" in chunk.metadata
        assert "char_end" in chunk.metadata
        assert chunk.metadata["char_end"] >= chunk.metadata["char_start"]

    full_text = "\n".join(chunk.content for chunk in parsed.chunks)
    assert "99.95%" in full_text
    assert "14 microservicios" in full_text
    assert "RTO" in full_text


def test_parse_sample_pdf_with_small_chunks_produces_overlap(sample_pdf_bytes: bytes) -> None:
    """Smaller chunk_size creates multiple chunks per page with overlapping text."""
    parsed = parse_pdf_bytes(
        data=sample_pdf_bytes,
        filename="sample_architecture.pdf",
        chunk_size=350,
        chunk_overlap=80,
    )

    assert len(parsed.chunks) > parsed.page_count
    page_one_chunks = [c for c in parsed.chunks if c.page_number == 1]
    assert len(page_one_chunks) >= 2

    prev_tail_words = set(page_one_chunks[0].content.split()[-8:])
    next_head_words = set(page_one_chunks[1].content.split()[:20])
    assert prev_tail_words & next_head_words, "Expected word overlap between consecutive chunks."


@pytest.mark.parametrize(
    ("raw_bytes", "error_fragment"),
    [
        (b"", "empty"),
        (b"not a pdf at all", "missing PDF header"),
        (b"%PDF-1.4\nthis is corrupted binary garbage %%EOF", "Unable to open PDF"),
    ],
)
def test_parse_pdf_rejects_invalid_bytes(raw_bytes: bytes, error_fragment: str) -> None:
    """Empty, non-PDF, and corrupted byte payloads raise ValueError."""
    with pytest.raises(ValueError, match=error_fragment):
        parse_pdf_bytes(raw_bytes, "bad.pdf")


def test_parse_pdf_rejects_blank_pdf_without_text(
    make_pdf_bytes: Callable[[list[str]], bytes],
) -> None:
    """PDF containing only blank pages raises ValueError for no extractable text."""
    blank_pdf = make_pdf_bytes([""])
    with pytest.raises(ValueError, match="no extractable text"):
        parse_pdf_bytes(blank_pdf, "blank.pdf")


def test_parse_pdf_rejects_encrypted_pdf() -> None:
    """Encrypted PDF raises ValueError instead of crashing."""
    doc = fitz.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), "Secret content")
        encrypted_bytes = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw="owner-secret",
            user_pw="user-secret",
        )
    finally:
        doc.close()

    with pytest.raises(ValueError, match="encrypted"):
        parse_pdf_bytes(encrypted_bytes, "encrypted.pdf")


def test_chunk_page_text_boundaries_and_overlap() -> None:
    """Synthetic multi-paragraph text splits cleanly with word-aligned overlap."""
    paragraphs = [
        "Paragraph one describes Kubernetes clusters and Istio service mesh routing rules.",
        "Paragraph two defines PostgreSQL replication with WAL archiving every sixty seconds.",
        "Paragraph three specifies FinOps budget alerts at seventy-five and ninety percent.",
        "Paragraph four documents post-mortem reviews completed within forty-eight business hours.",
    ]
    text = "\n\n".join(paragraphs)

    chunks = chunk_page_text(
        text=text,
        page_number=2,
        filename="synthetic.pdf",
        start_chunk_index=5,
        chunk_size=140,
        chunk_overlap=35,
    )

    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(5, 5 + len(chunks)))
    assert all(c.page_number == 2 for c in chunks)
    assert all(c.token_count > 0 for c in chunks)
    assert all(len(c.content) <= 140 for c in chunks)

    # At least one pair of adjacent chunks carries an overlapping tail snippet.
    overlaps = 0
    for first, second in zip(chunks, chunks[1:], strict=False):
        tail_words = {w.strip(".,") for w in first.content.split()[-5:]}
        head_words = {w.strip(".,") for w in second.content.split()[:10]}
        if tail_words & head_words:
            overlaps += 1
    assert overlaps >= 1


def test_chunk_page_text_splits_oversized_single_sentence() -> None:
    """Oversized sentence without paragraph breaks splits cleanly on word boundaries."""
    long_sentence = " ".join(f"token{i}" for i in range(60))
    chunks = chunk_page_text(
        text=long_sentence,
        page_number=1,
        filename="long.pdf",
        chunk_size=80,
        chunk_overlap=15,
    )
    assert len(chunks) >= 4
    assert all(len(c.content) <= 80 for c in chunks)


def test_chunk_page_text_validation_and_empty_input() -> None:
    """Invalid chunk parameters raise ValueError; blank text yields empty list."""
    assert chunk_page_text("   \n\n  ", page_number=1, filename="empty.pdf") == []

    with pytest.raises(ValueError, match="positive"):
        chunk_page_text("hello", page_number=1, filename="a.pdf", chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_page_text("hello", page_number=1, filename="a.pdf", chunk_size=50, chunk_overlap=50)

    with pytest.raises(ValueError, match=">= 0"):
        chunk_page_text("hello", page_number=1, filename="a.pdf", chunk_size=50, chunk_overlap=-5)


def test_normalize_and_count_tokens() -> None:
    """Normalization rejoins hyphenated breaks; count_tokens handles empty and regular text."""
    raw = "arquitec-\ntura   distribuida\r\n\r\n\r\n\r\ncon\tlatencia  baja"
    assert _normalize_page_text(raw) == "arquitectura distribuida\n\ncon latencia baja"
    assert count_tokens("") == 0
    assert count_tokens("AtlasPay v3.2 SLA 99.95%") > 0
