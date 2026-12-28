"""Embedding providers supporting Mock feature hashing, Ollama, and OpenAI-compatible APIs."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter

import httpx

from app.core.config import Settings, get_settings

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)?")

STOPWORDS: frozenset[str] = frozenset(
    {
        # Spanish
        "el",
        "la",
        "los",
        "las",
        "un",
        "una",
        "unos",
        "unas",
        "de",
        "del",
        "al",
        "en",
        "y",
        "o",
        "u",
        "a",
        "por",
        "para",
        "con",
        "sin",
        "sobre",
        "entre",
        "que",
        "cual",
        "cuales",
        "quien",
        "como",
        "cuando",
        "donde",
        "es",
        "son",
        "fue",
        "ser",
        "esta",
        "estan",
        "este",
        "estos",
        "estas",
        "se",
        "su",
        "sus",
        "lo",
        "le",
        "les",
        "mas",
        "muy",
        "pero",
        "si",
        "no",
        "ya",
        "hay",
        "tiene",
        "tienen",
        "puede",
        "pueden",
        "cada",
        "todo",
        "todos",
        "toda",
        "todas",
        # English
        "the",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "as",
        "not",
        "but",
        "if",
        "what",
        "which",
        "who",
        "when",
        "where",
        "how",
        "can",
        "has",
        "have",
        "will",
        "would",
        "do",
        "does",
    }
)


def strip_accents(text: str) -> str:
    """Fold Unicode accented characters into plain ASCII equivalents."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize_normalized(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase, strip accents/punctuation, and tokenize bilingual text."""
    folded = strip_accents(text.lower())
    tokens = TOKEN_RE.findall(folded)
    if remove_stopwords:
        filtered = [tok for tok in tokens if len(tok) > 1 and tok not in STOPWORDS]
        return filtered if filtered else tokens
    return tokens


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Map a feature string to (bucket_index, sign) deterministically via SHA-256."""
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % dim
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return bucket, sign


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingProvider(ABC):
    """Abstract async interface for text embeddings."""

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into float vectors."""

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        vectors = await self.embed_texts([text])
        return vectors[0]


class MockEmbeddingProvider(EmbeddingProvider):
    """Deterministic SHA-256 feature-hashed embeddings with bilingual unigram/bigram weights."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed_single(self, text: str) -> list[float]:
        tokens = tokenize_normalized(text, remove_stopwords=True)
        vec = [0.0] * self.dim
        if not tokens:
            return vec

        counts = Counter(tokens)
        for token, count in counts.items():
            # Sublinear TF with slight emphasis on technical identifiers and numbers.
            weight = (1.0 + math.log(count)) * (1.3 if any(ch.isdigit() for ch in token) else 1.0)
            bucket, sign = _hash_feature(f"uni:{token}", self.dim)
            vec[bucket] += sign * weight
            # Light character prefix stem helps Spanish singular/plural/conjugation overlap.
            if len(token) >= 5 and token.isalpha():
                stem_bucket, stem_sign = _hash_feature(f"stem:{token[:5]}", self.dim)
                vec[stem_bucket] += stem_sign * (0.55 * weight)

        # Bigrams reward exact multi-word technical phrases (e.g. "zero trust", "rto rpo").
        for left, right in zip(tokens, tokens[1:], strict=False):
            bucket, sign = _hash_feature(f"bi:{left}_{right}", self.dim)
            vec[bucket] += sign * 0.75

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(text) for text in texts]


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embedding provider backed by a local Ollama server."""

    def __init__(self, base_url: str, model: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": texts},
            )
            if response.status_code == 404:
                # Legacy Ollama fallback endpoint.
                vectors: list[list[float]] = []
                for text in texts:
                    single = await client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": text},
                    )
                    single.raise_for_status()
                    vectors.append([float(x) for x in single.json()["embedding"]])
                return vectors

            response.raise_for_status()
            payload = response.json()
            return [[float(x) for x in emb] for emb in payload["embeddings"]]


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Embedding provider backed by any OpenAI-compatible /embeddings endpoint."""

    def __init__(self, api_base: str, api_key: str, model: str, timeout: float = 60.0) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.api_base}/embeddings",
                headers=headers,
                json={"model": self.model, "input": texts},
            )
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            return [[float(x) for x in item["embedding"]] for item in data]


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    cfg = settings or get_settings()
    if cfg.EMBEDDING_PROVIDER == "ollama":
        return OllamaEmbeddingProvider(cfg.OLLAMA_BASE_URL, cfg.EMBEDDING_MODEL)
    if cfg.EMBEDDING_PROVIDER == "openai_compatible":
        return OpenAICompatibleEmbeddingProvider(
            api_base=cfg.OPENAI_API_BASE,
            api_key=cfg.OPENAI_API_KEY,
            model=cfg.EMBEDDING_MODEL,
        )
    return MockEmbeddingProvider(dim=cfg.EMBEDDING_DIM)
