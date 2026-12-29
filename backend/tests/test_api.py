"""End-to-end API tests using HTTPX AsyncClient and ASGITransport."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.models import DocumentChunk


@pytest.mark.asyncio
async def test_health_and_root_endpoints(client: AsyncClient) -> None:
    """Health reports ok/connected SQLite mock config and root returns app metadata."""
    root_resp = await client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["health"] == "/api/v1/health"

    resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database_connected"] is True
    assert data["database_dialect"] == "sqlite"
    assert data["llm_provider"] == "mock"
    assert data["embedding_provider"] == "mock"


@pytest.mark.asyncio
async def test_load_sample_idempotent_and_chunks_and_delete_cascade(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    """Loading sample PDF is idempotent; deleting it cascades chunks and returns 404 after."""
    first = await client.post("/api/v1/documents/load-sample")
    assert first.status_code == 200
    doc = first.json()
    assert doc["filename"] == "sample_architecture.pdf"
    assert doc["page_count"] == 5
    assert doc["chunk_count"] > 0
    assert doc["status"] == "ready"

    second = await client.post("/api/v1/documents/load-sample")
    assert second.status_code == 200
    assert second.json()["id"] == doc["id"]

    listing = await client.get("/api/v1/documents")
    assert listing.status_code == 200
    assert listing.json()["total"] == 1

    chunks_resp = await client.get(f"/api/v1/documents/{doc['id']}/chunks")
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()
    assert len(chunks) == doc["chunk_count"]
    assert all(c["token_count"] > 0 for c in chunks)
    assert [c["page_number"] for c in chunks] == sorted(c["page_number"] for c in chunks)

    # Delete document and confirm cascade on document_chunks table.
    del_resp = await client.delete(f"/api/v1/documents/{doc['id']}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    remaining = (
        (
            await db_session.execute(
                select(DocumentChunk).where(DocumentChunk.document_id == doc["id"])
            )
        )
        .scalars()
        .all()
    )
    assert remaining == []

    assert (await client.get(f"/api/v1/documents/{doc['id']}/chunks")).status_code == 404
    assert (await client.delete(f"/api/v1/documents/{doc['id']}")).status_code == 404


@pytest.mark.asyncio
async def test_document_upload_validation_and_duplicate_conflict(
    client: AsyncClient,
    make_pdf_bytes: Callable[[list[str]], bytes],
) -> None:
    """Upload accepts valid PDFs, rejects non-PDF/corrupt files (400), and rejects duplicates."""
    valid_pdf = make_pdf_bytes(["AtlasPay custom uploaded document about payment retries."])

    ok_resp = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("custom.pdf", valid_pdf, "application/pdf")},
    )
    assert ok_resp.status_code == 201
    assert ok_resp.json()["filename"] == "custom.pdf"
    assert ok_resp.json()["page_count"] == 1

    dup_resp = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("custom_copy.pdf", valid_pdf, "application/pdf")},
    )
    assert dup_resp.status_code == 409

    txt_resp = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert txt_resp.status_code == 400

    fake_pdf = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("fake.pdf", b"not actually a pdf", "application/pdf")},
    )
    assert fake_pdf.status_code == 400

    corrupt_pdf = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("corrupt.pdf", b"%PDF-1.4 broken data", "application/pdf")},
    )
    assert corrupt_pdf.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("search_mode", ["hybrid", "vector", "lexical"])
async def test_chat_query_modes_citations_cost_and_latency(
    client: AsyncClient,
    search_mode: str,
) -> None:
    """Query endpoint returns verified citations, token counts, cost, and 10k projection."""
    await client.post("/api/v1/documents/load-sample")

    resp = await client.post(
        "/api/v1/chat/query",
        json={
            "question": (
                "¿Cuál es el SLA contractual del plan Enterprise y la latencia objetivo p95?"
            ),
            "search_mode": search_mode,
            "top_k": 3,
            "model_id": "mock-rag-pro",
            "provider": "mock",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["search_mode"] == search_mode
    assert data["model_id"] == "mock-rag-pro"
    assert data["provider"] == "mock"
    assert data["abstained"] is False
    assert data["citations"]
    assert data["citations"][0]["page_number"] == 2
    assert data["citation_check"]["valid_citations"] >= 1
    assert data["citation_check"]["citation_precision"] == 1.0
    assert data["tokens_in"] > 0
    assert data["tokens_out"] > 0
    assert data["latency_ms"] > 0
    assert data["retrieval_latency_ms"] >= 0
    assert data["cost_usd"] > 0
    assert data["projected_monthly_cost_10k_usd"] == round(data["cost_usd"] * 10_000, 4)


@pytest.mark.asyncio
async def test_chat_query_abstention_and_local_zero_cost(client: AsyncClient) -> None:
    """Unanswerable query triggers abstention; local mock model has zero cost."""
    await client.post("/api/v1/documents/load-sample")

    resp = await client.post(
        "/api/v1/chat/query",
        json={
            "question": (
                "¿Cuál es el salario anual del CEO de AtlasPay y la fecha de soporte blockchain?"
            ),
            "search_mode": "hybrid",
            "model_id": "mock-local-llama",
            "provider": "mock",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is True
    assert data["cost_usd"] == 0.0
    assert data["projected_monthly_cost_10k_usd"] == 0.0


@pytest.mark.asyncio
async def test_benchmarks_models_and_sample_dataset(client: AsyncClient) -> None:
    """Models catalog lists mock models as available and sample dataset has 6 items."""
    models_resp = await client.get("/api/v1/benchmarks/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    by_id = {m["model_id"]: m for m in models_data["models"]}
    assert by_id["mock-rag-pro"]["available"] is True
    assert by_id["mock-rag-fast"]["available"] is True
    assert by_id["mock-local-llama"]["available"] is True
    assert by_id["gpt-4o-mini"]["available"] is False

    ds_resp = await client.get("/api/v1/benchmarks/dataset/sample")
    assert ds_resp.status_code == 200
    ds = ds_resp.json()
    assert ds["name"] == "atlaspay-golden-v1"
    assert ds["total_items"] == 6
    assert len(ds["items"]) == 6
    assert sum(1 for item in ds["items"] if item["is_unanswerable"]) == 1


@pytest.mark.asyncio
async def test_benchmark_run_list_get_export_and_delete(client: AsyncClient) -> None:
    """Full benchmark lifecycle: run 3 models x 6 questions, list, inspect, export, delete."""
    await client.post("/api/v1/documents/load-sample")

    run_resp = await client.post(
        "/api/v1/benchmarks/run",
        json={
            "name": "CI Verification Run",
            "models": [
                {"model_id": "mock-rag-pro", "provider": "mock"},
                {"model_id": "mock-rag-fast", "provider": "mock"},
                {"model_id": "mock-local-llama", "provider": "mock"},
            ],
            "search_mode": "hybrid",
            "top_k": 5,
            "judge_model": "mock-rag-judge",
            "judge_provider": "mock",
        },
    )
    assert run_resp.status_code == 201
    detail = run_resp.json()
    run_id = detail["id"]

    assert detail["status"] == "completed"
    assert detail["total_questions"] == 6
    assert detail["total_models"] == 3
    assert detail["duration_ms"] > 0
    assert len(detail["model_summaries"]) == 3
    assert len(detail["results"]) == 18

    summaries_by_id = {s["model_id"]: s for s in detail["model_summaries"]}
    assert summaries_by_id["mock-local-llama"]["projected_monthly_cost_10k_usd"] == 0.0
    assert summaries_by_id["mock-local-llama"]["quality_per_dollar"] is None
    assert summaries_by_id["mock-rag-pro"]["projected_monthly_cost_10k_usd"] > 0.0
    assert summaries_by_id["mock-rag-pro"]["quality_per_dollar"] > 0.0
    assert summaries_by_id["mock-rag-fast"]["completed_questions"] == 6

    pro_q6 = next(
        r
        for r in detail["results"]
        if r["model_id"] == "mock-rag-pro" and r["question_id"] == "q6_unanswerable_ceo_salary"
    )
    assert pro_q6["abstained"] is True
    assert pro_q6["abstention_correct"] is True
    assert pro_q6["hallucination_detected"] is False

    # List benchmarks
    list_resp = await client.get("/api/v1/benchmarks")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["runs"][0]["id"] == run_id

    # Fetch single benchmark detail
    get_resp = await client.get(f"/api/v1/benchmarks/{run_id}")
    assert get_resp.status_code == 200
    assert len(get_resp.json()["results"]) == 18

    # Export JSON
    json_resp = await client.get(f"/api/v1/benchmarks/{run_id}/export?format=json")
    assert json_resp.status_code == 200
    assert "application/json" in json_resp.headers["content-type"]
    assert "attachment;" in json_resp.headers["content-disposition"]
    exported_json = json.loads(json_resp.text)
    assert exported_json["id"] == run_id
    assert len(exported_json["results"]) == 18

    # Export CSV
    csv_resp = await client.get(f"/api/v1/benchmarks/{run_id}/export?format=csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "attachment;" in csv_resp.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) == 18
    for col in (
        "run_id",
        "model_id",
        "provider",
        "question_id",
        "faithfulness",
        "citation_precision",
        "cost_usd",
        "projected_monthly_cost_10k_usd",
    ):
        assert col in rows[0]

    # Delete benchmark and verify 404 afterward
    del_resp = await client.delete(f"/api/v1/benchmarks/{run_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert (await client.get(f"/api/v1/benchmarks/{run_id}")).status_code == 404
    assert (await client.delete(f"/api/v1/benchmarks/{run_id}")).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("search_mode", ["hybrid", "vector", "lexical"])
async def test_ui_suggested_questions_never_abstain_and_cite_validly(
    client: AsyncClient,
    search_mode: str,
) -> None:
    """All 3 UI quick prompts return grounded answers with 100% valid citations."""
    await client.post("/api/v1/documents/load-sample?sample=architecture")
    suggested = [
        "Resume los puntos clave y objetivos principales del documento.",
        "¿Cuáles son las métricas, cifras o fechas más relevantes mencionadas?",
        "¿Qué riesgos, limitaciones o requisitos de cumplimiento se describen?",
    ]
    for prompt in suggested:
        resp = await client.post(
            "/api/v1/chat/query",
            json={
                "question": prompt,
                "search_mode": search_mode,
                "top_k": 5,
                "model_id": "mock-rag-pro",
                "provider": "mock",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["abstained"] is False, f"Unexpected abstention on: {prompt} ({search_mode})"
        assert data["citation_check"]["valid_citations"] >= 1
        assert data["citation_check"]["citation_precision"] == 1.0
        assert "sample_architecture.pdf, pág." in data["answer"]


@pytest.mark.asyncio
async def test_convenio_2026_multidoc_presets_and_benchmark(client: AsyncClient) -> None:
    """Load both PDFs, check 3 dataset presets, and verify Convenio 2026 benchmark metrics."""
    load_resp = await client.post("/api/v1/documents/load-samples")
    assert load_resp.status_code == 200
    assert load_resp.json()["total"] == 2

    presets_resp = await client.get("/api/v1/benchmarks/datasets")
    assert presets_resp.status_code == 200
    presets = {p["preset_id"]: p for p in presets_resp.json()["presets"]}
    assert presets["atlaspay"]["total_items"] == 6
    assert presets["convenio"]["total_items"] == 8
    assert presets["combined"]["total_items"] == 14

    ds_resp = await client.get("/api/v1/benchmarks/dataset/sample?preset=convenio")
    assert ds_resp.status_code == 200
    convenio_ds = ds_resp.json()
    assert sum(1 for item in convenio_ds["items"] if item["is_unanswerable"]) == 2

    docs = (await client.get("/api/v1/documents")).json()["documents"]
    convenio_doc_id = next(d["id"] for d in docs if d["filename"] == "convenio_tic_rrhh_2026.pdf")

    run_resp = await client.post(
        "/api/v1/benchmarks/run",
        json={
            "name": "Convenio TIC & RRHH 2026 Eval",
            "models": [{"model_id": "mock-rag-pro", "provider": "mock"}],
            "document_ids": [convenio_doc_id],
            "search_mode": "hybrid",
            "top_k": 5,
            "dataset_name": "convenio",
            "judge_model": "mock-rag-judge",
            "judge_provider": "mock",
        },
    )
    assert run_resp.status_code == 201
    detail = run_resp.json()
    summary = detail["model_summaries"][0]
    assert summary["avg_citation_precision"] == 1.0
    assert summary["abstention_accuracy"] == 1.0

    traps = [r for r in detail["results"] if r["is_unanswerable"]]
    assert len(traps) == 2
    assert all(r["abstained"] is True and r["abstention_correct"] is True for r in traps)


@pytest.mark.asyncio
async def test_real_models_never_silently_fallback_to_mock(client: AsyncClient) -> None:
    """Missing API keys or offline Ollama return controlled 400/503 instead of mock fallback."""
    await client.post("/api/v1/documents/load-sample?sample=architecture")

    for model_id, expected_env in (
        ("gpt-4o-mini", "OPENAI_API_KEY"),
        ("gemini-2.5-flash", "GEMINI_API_KEY"),
        ("llama-3.3-70b-versatile", "GROQ_API_KEY"),
    ):
        chat_resp = await client.post(
            "/api/v1/chat/query",
            json={
                "question": "¿Cuál es el SLA?",
                "model_id": model_id,
                "provider": "openai_compatible",
            },
        )
        assert chat_resp.status_code == 400
        assert expected_env in chat_resp.json()["detail"]

        bench_resp = await client.post(
            "/api/v1/benchmarks/run",
            json={
                "name": "Must Fail Without Key",
                "models": [{"model_id": model_id, "provider": "openai_compatible"}],
                "search_mode": "hybrid",
                "top_k": 5,
            },
        )
        assert bench_resp.status_code == 400
        assert expected_env in bench_resp.json()["detail"]

    ollama_resp = await client.post(
        "/api/v1/chat/query",
        json={
            "question": "¿Cuál es el SLA?",
            "model_id": "llama3.2:3b",
            "provider": "ollama",
        },
    )
    assert ollama_resp.status_code == 503
    assert "OLLAMA_BASE_URL" in ollama_resp.json()["detail"]
