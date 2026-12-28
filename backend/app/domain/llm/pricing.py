"""Model pricing computation and FinOps monthly cost projections."""

from __future__ import annotations

from app.core.config import MODEL_CATALOG, ModelCatalogEntry


def get_model_entry(model_id: str) -> ModelCatalogEntry | None:
    """Look up pricing metadata for a model identifier."""
    return MODEL_CATALOG.get(model_id)


def compute_query_cost(model_id: str, tokens_in: int, tokens_out: int) -> float:
    """Calculate exact USD cost for a single query. Unknown models return 0.0."""
    entry = get_model_entry(model_id)
    if entry is None:
        return 0.0
    in_cost = (max(0, tokens_in) / 1_000_000.0) * entry.input_price_per_1m
    out_cost = (max(0, tokens_out) / 1_000_000.0) * entry.output_price_per_1m
    return round(in_cost + out_cost, 8)


def project_monthly_cost(cost_per_query: float, queries: int = 10_000) -> float:
    """Project monthly spend in USD for a given query volume."""
    return round(max(0.0, cost_per_query) * max(0, queries), 4)
