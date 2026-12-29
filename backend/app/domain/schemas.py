"""Pydantic v2 API and domain contracts for rag-eval-bench."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SearchMode = Literal["hybrid", "vector", "lexical"]
ProviderType = Literal["mock", "ollama", "openai_compatible"]


class HealthResponse(BaseModel):
    """Service health status response."""

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    database_dialect: str
    database_connected: bool
    llm_provider: ProviderType
    default_model: str
    embedding_provider: ProviderType
    embedding_model: str
    active_real_models: int = 0


class DocumentResponse(BaseModel):
    """Metadata for an ingested PDF document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    page_count: int
    chunk_count: int
    file_size_bytes: int
    content_hash: str
    status: str
    created_at: datetime


class DocumentListResponse(BaseModel):
    """List of ingested documents."""

    documents: list[DocumentResponse]
    total: int


class ChunkPreview(BaseModel):
    """Preview representation of a stored document chunk."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    document_id: str
    page_number: int
    chunk_index: int
    content: str
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class DeleteResponse(BaseModel):
    """Standard deletion confirmation response."""

    deleted: bool
    id: str
    message: str


class QueryRequest(BaseModel):
    """Request payload for a RAG query."""

    question: str = Field(..., min_length=2, max_length=2000)
    document_ids: list[str] | None = None
    search_mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    model_id: str | None = None
    provider: ProviderType | None = None
    temperature: float = Field(default=0.1, ge=0.0, le=1.5)


class RetrievedChunk(BaseModel):
    """Chunk returned by the hybrid, vector, or lexical retriever."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    content: str
    token_count: int
    vector_score: float | None = None
    lexical_score: float | None = None
    rrf_score: float | None = None
    score: float
    citation_index: int


class Citation(BaseModel):
    """Validated inline citation mapped to a retrieved chunk."""

    index: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    excerpt: str
    valid: bool = True


class CitationCheck(BaseModel):
    """Deterministic citation verification metrics."""

    valid_citations: int
    invalid_citations: int
    total_citations: int
    has_citations: bool
    citation_precision: float = Field(ge=0.0, le=1.0)
    invalid_indices: list[int] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Full RAG answer with retrieved chunks, citations, cost, and latency."""

    question: str
    answer: str
    model_id: str
    provider: ProviderType
    search_mode: SearchMode
    citations: list[Citation]
    citation_check: CitationCheck
    retrieved_chunks: list[RetrievedChunk]
    abstained: bool
    tokens_in: int
    tokens_out: int
    latency_ms: float
    retrieval_latency_ms: float
    cost_usd: float
    projected_monthly_cost_10k_usd: float


class ModelInfo(BaseModel):
    """Pricing and availability metadata for an LLM."""

    model_id: str
    display_name: str
    provider: ProviderType
    input_price_per_1m: float
    output_price_per_1m: float
    is_local: bool
    description: str
    context_window: int
    available: bool = True
    required_env: str | None = None
    vendor: str = "custom"


class ModelCatalogResponse(BaseModel):
    """Catalog of models available for querying and benchmarking."""

    models: list[ModelInfo]
    default_model: str
    judge_model: str
    judge_provider: ProviderType
    ollama_available: bool = False


class DatasetPresetInfo(BaseModel):
    """Metadata for a bundled golden dataset preset."""

    preset_id: str
    name: str
    label: str
    description: str
    total_items: int
    document_filenames: list[str] = Field(default_factory=list)


class DatasetPresetListResponse(BaseModel):
    """List of available golden dataset presets."""

    presets: list[DatasetPresetInfo]


class GoldenItem(BaseModel):
    """Single evaluation item from a golden Q&A dataset."""

    question_id: str
    question: str = Field(..., min_length=2)
    expected_answer: str
    category: str = "factual"
    expected_pages: list[int] = Field(default_factory=list)
    is_unanswerable: bool = False


class GoldenDatasetResponse(BaseModel):
    """Golden evaluation dataset payload."""

    name: str
    description: str
    version: str
    total_items: int
    items: list[GoldenItem]


class ModelSelection(BaseModel):
    """Model and provider pair selected for a benchmark run."""

    model_id: str = Field(..., min_length=1)
    provider: ProviderType


class BenchmarkRunRequest(BaseModel):
    """Configuration payload to launch a multi-model benchmark run."""

    name: str = Field(default="Benchmark Run", min_length=1, max_length=160)
    models: list[ModelSelection] = Field(..., min_length=1, max_length=10)
    document_ids: list[str] | None = None
    search_mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    judge_model: str | None = None
    judge_provider: ProviderType | None = None
    dataset_name: str = "atlaspay-golden-v1"
    questions: list[GoldenItem] | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


class ModelBenchmarkSummary(BaseModel):
    """Aggregated quality, grounding, latency, and cost KPIs for one model."""

    model_id: str
    provider: ProviderType
    total_questions: int
    completed_questions: int
    failed_questions: int
    avg_faithfulness: float
    avg_relevance: float
    avg_correctness: float
    avg_quality_score: float
    hallucination_rate: float
    citation_rate: float
    avg_citation_precision: float
    abstention_accuracy: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_retrieval_latency_ms: float
    total_tokens_in: int
    total_tokens_out: int
    total_cost_usd: float
    avg_cost_per_query_usd: float
    projected_monthly_cost_10k_usd: float
    quality_per_dollar: float | None = None


class BenchmarkResultItem(BaseModel):
    """Individual per-model, per-question benchmark evaluation record."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    run_id: str
    model_id: str
    provider: ProviderType
    question_id: str
    question: str
    expected_answer: str
    category: str
    is_unanswerable: bool
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    faithfulness: float
    relevance: float
    correctness: float
    hallucination_detected: bool
    reasoning: str
    valid_citations: int
    invalid_citations: int
    total_citations: int
    has_citations: bool
    citation_precision: float
    abstained: bool
    abstention_correct: bool | None = None
    tokens_in: int
    tokens_out: int
    latency_ms: float
    retrieval_latency_ms: float
    cost_usd: float
    projected_monthly_cost_10k_usd: float
    error: str | None = None
    created_at: datetime


class BenchmarkRunSummary(BaseModel):
    """Compact summary card for a benchmark run."""

    id: str
    name: str
    status: str
    search_mode: SearchMode
    top_k: int
    judge_model: str
    judge_provider: ProviderType
    dataset_name: str
    total_questions: int
    total_models: int
    duration_ms: float
    config: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    completed_at: datetime | None = None
    model_summaries: list[ModelBenchmarkSummary] = Field(default_factory=list)


class BenchmarkRunDetail(BenchmarkRunSummary):
    """Full benchmark run payload including every per-question result."""

    results: list[BenchmarkResultItem] = Field(default_factory=list)


class BenchmarkListResponse(BaseModel):
    """List of historical benchmark runs."""

    runs: list[BenchmarkRunSummary]
    total: int
