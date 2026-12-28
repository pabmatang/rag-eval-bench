"""LLM-as-a-Judge evaluator returning strict validated JudgeScore objects."""

from __future__ import annotations

import json
import logging
import re

from pydantic import BaseModel, Field

from app.domain.llm.base import LLMProvider
from app.domain.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

JUDGE_SYSTEM_PROMPT = """\
You are an impartial, strict RAG evaluation judge.
Score the MODEL_ANSWER against QUESTION, EXPECTED_ANSWER, and retrieved CONTEXT.
Return ONLY valid JSON with these exact keys:
{
  "faithfulness": float between 0.0 and 1.0,
  "relevance": float between 0.0 and 1.0,
  "correctness": float between 0.0 and 1.0,
  "hallucination_detected": boolean,
  "reasoning": "concise explanation in the language of the question"
}
Rules:
- If IS_UNANSWERABLE is true and the model cleanly abstains, score high and set
  hallucination_detected=false.
- If IS_UNANSWERABLE is true and the model invents an answer, score low and set
  hallucination_detected=true.
- Penalize unsupported claims not present in CONTEXT.
"""


class JudgeScore(BaseModel):
    """Structured rubric emitted by the LLM judge."""

    faithfulness: float = Field(ge=0.0, le=1.0)
    relevance: float = Field(ge=0.0, le=1.0)
    correctness: float = Field(ge=0.0, le=1.0)
    hallucination_detected: bool
    reasoning: str


def _parse_judge_json(raw_text: str) -> JudgeScore:
    """Parse strict JSON, stripping markdown code fences or surrounding prose if present."""
    candidate = raw_text.strip()
    fence_match = _FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]

    data = json.loads(candidate)
    return JudgeScore.model_validate(data)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(no context retrieved)"
    blocks = [
        f"[{chunk.citation_index}] ({chunk.filename} | p.{chunk.page_number})\n{chunk.content}"
        for chunk in chunks
    ]
    return "\n\n".join(blocks)


async def evaluate_answer(
    *,
    judge_provider: LLMProvider,
    judge_model: str,
    question: str,
    expected_answer: str,
    model_answer: str,
    retrieved_chunks: list[RetrievedChunk],
    is_unanswerable: bool = False,
) -> JudgeScore:
    """Score a RAG answer using the configured LLM judge with one retry on parse errors."""
    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"EXPECTED_ANSWER:\n{expected_answer}\n\n"
        f"CONTEXT:\n{_format_context(retrieved_chunks)}\n\n"
        f"MODEL_ANSWER:\n{model_answer}\n\n"
        f"IS_UNANSWERABLE:\n{str(is_unanswerable).lower()}"
    )

    last_error: str | None = None
    for attempt in range(2):
        prompt = user_prompt
        if attempt == 1:
            prompt = (
                f"{user_prompt}\n\n"
                "REMINDER: Reply with ONLY a raw JSON object matching the required schema."
            )
        try:
            response = await judge_provider.generate(
                model_id=judge_model,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.0,
                json_mode=True,
            )
            return _parse_judge_json(response.text)
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Judge parse/call failed on attempt %d for model '%s': %s",
                attempt + 1,
                judge_model,
                last_error,
            )

    return JudgeScore(
        faithfulness=0.0,
        relevance=0.0,
        correctness=0.0,
        hallucination_detected=False,
        reasoning=f"Judge evaluation failed after retry: {last_error}",
    )
