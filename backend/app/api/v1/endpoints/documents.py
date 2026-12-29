"""Document ingestion, listing, chunk preview, and deletion endpoints."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.domain.ingestion.pdf_parser import compute_content_hash, parse_pdf_bytes
from app.domain.rag.embeddings import get_embedding_provider
from app.domain.schemas import (
    ChunkPreview,
    DeleteResponse,
    DocumentListResponse,
    DocumentResponse,
)
from app.infrastructure.database import get_db
from app.infrastructure.models import Document, DocumentChunk

logger = logging.getLogger(__name__)
router = APIRouter()


async def _ingest_pdf_bytes(
    *,
    session: AsyncSession,
    data: bytes,
    filename: str,
    settings: Settings,
    reuse_existing: bool = False,
) -> Document:
    """Parse, embed, and persist a PDF document and all of its chunks."""
    content_hash = compute_content_hash(data)
    existing_stmt = select(Document).where(Document.content_hash == content_hash)
    existing = (await session.execute(existing_stmt)).scalar_one_or_none()
    if existing is not None:
        if reuse_existing:
            return existing
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document '{existing.filename}' with identical content is already indexed.",
        )

    try:
        parsed = parse_pdf_bytes(
            data=data,
            filename=filename,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    embedder = get_embedding_provider(settings)
    chunk_texts = [chunk.content for chunk in parsed.chunks]
    embeddings = await embedder.embed_texts(chunk_texts)

    document = Document(
        filename=parsed.filename,
        page_count=parsed.page_count,
        chunk_count=len(parsed.chunks),
        file_size_bytes=parsed.file_size_bytes,
        content_hash=parsed.content_hash,
        status="ready",
    )
    session.add(document)
    await session.flush()

    for chunk, vector in zip(parsed.chunks, embeddings, strict=True):
        session.add(
            DocumentChunk(
                document_id=document.id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                metadata_json=chunk.metadata,
                embedding=vector,
            )
        )

    await session.flush()

    dialect_name = session.bind.dialect.name if session.bind is not None else "sqlite"
    if dialect_name == "postgresql":
        await session.execute(
            update(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .values(content_tsv=func.to_tsvector(text("'simple'"), DocumentChunk.content))
        )

    await session.commit()
    await session.refresh(document)
    logger.info(
        "Indexed document '%s' (%d pages, %d chunks)",
        document.filename,
        document.page_count,
        document.chunk_count,
        extra={"document_id": document.id},
    )
    return document


def _ensure_sample_pdf(sample_dir: Path, sample: str = "architecture") -> Path:
    """Locate a bundled sample PDF, generating it on demand if absent."""
    if sample == "convenio":
        pdf_name = "convenio_tic_rrhh_2026.pdf"
        script_name = "generate_convenio_pdf.py"
        builder_name = "build_convenio_pdf"
    else:
        pdf_name = "sample_architecture.pdf"
        script_name = "generate_sample_pdf.py"
        builder_name = "build_sample_pdf"

    pdf_path = sample_dir / pdf_name
    if pdf_path.exists():
        return pdf_path

    script_path = sample_dir / script_name
    if not script_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample PDF '{pdf_name}' and generator script '{script_name}' were not found.",
        )

    spec = importlib.util.spec_from_file_location(script_name[:-3], script_path)
    if spec is None or spec.loader is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not load sample PDF generator script.",
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    getattr(module, builder_name)(pdf_path)
    return pdf_path


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    """Upload, validate, parse, embed, and index a PDF document."""
    settings = get_settings()
    filename = Path(file.filename or "uploaded.pdf").name
    content_type = (file.content_type or "").lower()

    if not filename.lower().endswith(".pdf") and content_type not in (
        "application/pdf",
        "application/octet-stream",
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted.",
        )

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB.",
        )
    if not data.lstrip().startswith(b"%PDF"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file: missing %PDF signature.",
        )

    document = await _ingest_pdf_bytes(
        session=session,
        data=data,
        filename=filename,
        settings=settings,
        reuse_existing=False,
    )
    return DocumentResponse.model_validate(document)


@router.post("/load-sample", response_model=DocumentResponse)
async def load_sample_document(
    sample: Literal["architecture", "convenio"] = Query(default="architecture"),
    session: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    """Idempotently load a bundled corporate sample PDF."""
    settings = get_settings()
    pdf_path = _ensure_sample_pdf(settings.SAMPLE_DATA_DIR, sample=sample)
    data = pdf_path.read_bytes()
    document = await _ingest_pdf_bytes(
        session=session,
        data=data,
        filename=pdf_path.name,
        settings=settings,
        reuse_existing=True,
    )
    return DocumentResponse.model_validate(document)


@router.post("/load-samples", response_model=DocumentListResponse)
async def load_all_sample_documents(
    session: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    """Idempotently load both bundled sample PDFs for multi-document RAG demos."""
    settings = get_settings()
    loaded: list[DocumentResponse] = []
    for sample_key in ("architecture", "convenio"):
        pdf_path = _ensure_sample_pdf(settings.SAMPLE_DATA_DIR, sample=sample_key)
        document = await _ingest_pdf_bytes(
            session=session,
            data=pdf_path.read_bytes(),
            filename=pdf_path.name,
            settings=settings,
            reuse_existing=True,
        )
        loaded.append(DocumentResponse.model_validate(document))
    return DocumentListResponse(documents=loaded, total=len(loaded))


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    session: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    """List all indexed documents ordered newest first."""
    stmt = select(Document).order_by(Document.created_at.desc())
    docs = list((await session.execute(stmt)).scalars().all())
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(doc) for doc in docs],
        total=len(docs),
    )


@router.get("/{document_id}/chunks", response_model=list[ChunkPreview])
async def get_document_chunks(
    document_id: str,
    session: AsyncSession = Depends(get_db),
) -> list[ChunkPreview]:
    """Return all chunks stored for a document in page/chunk order."""
    doc_exists = await session.get(Document, document_id)
    if doc_exists is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.page_number.asc(), DocumentChunk.chunk_index.asc())
    )
    chunks = list((await session.execute(stmt)).scalars().all())
    return [
        ChunkPreview(
            id=chunk.id,
            document_id=chunk.document_id,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            token_count=chunk.token_count,
            metadata=chunk.metadata_json or {},
        )
        for chunk in chunks
    ]


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(
    document_id: str,
    session: AsyncSession = Depends(get_db),
) -> DeleteResponse:
    """Delete an indexed document and all of its chunks."""
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    filename = document.filename
    await session.delete(document)
    await session.commit()
    return DeleteResponse(
        deleted=True,
        id=document_id,
        message=f"Deleted document '{filename}' and its indexed chunks.",
    )
