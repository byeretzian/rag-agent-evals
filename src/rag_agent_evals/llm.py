"""LLM-backed grade / answer / rewrite functions for the graph.

Models are created with langchain's ``init_chat_model`` from "provider:model" strings, so
switching provider is an env-var change: RAG_ANSWER_MODEL=openai:gpt-5.4-mini, etc. Install
the matching integration (``uv sync --extra openai``) for non-Anthropic providers.
"""

from __future__ import annotations

from functools import cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from rag_agent_evals.config import Settings
from rag_agent_evals.documents import Chunk
from rag_agent_evals.graph import INSUFFICIENT, AnswerFn, GradeFn, RewriteFn


@cache
def chat_model(spec: str) -> BaseChatModel:
    # No temperature: current Claude models reject sampling parameters.
    return init_chat_model(spec)


def message_text(msg: AIMessage) -> str:
    """Text of a reply, skipping thinking/tool blocks some providers return."""
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
        if not isinstance(block, dict) or block.get("type") == "text"
    )


def format_passages(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{i}] {c.title}{' > ' + c.heading if c.heading else ''} ({c.url})\n{c.text}"
        for i, c in enumerate(chunks, start=1)
    )


class GradeDecision(BaseModel):
    relevant: list[int] = Field(
        description="Numbers of the passages that contain information needed to answer the "
        "question. Empty if none do."
    )


GRADE_PROMPT = """\
You are filtering search results for a question about MusicBrainz.

Question: {question}

Passages:
{passages}

Which passages contain information that helps answer the question? A passage counts only
if it is about the specific thing asked, not merely the same general topic."""

ANSWER_SYSTEM = f"""\
You answer questions about MusicBrainz using only the numbered documentation passages
provided. Rules:
- Every factual sentence ends with the passage numbers that support it, like [1] or [2, 3].
- Use nothing beyond the passages. If they do not contain the answer, reply with exactly
  {INSUFFICIENT} and nothing else.
- Be concise: a few sentences, or a short list if the question asks for several items."""

REWRITE_PROMPT = """\
A search over the MusicBrainz documentation for this question found nothing relevant.

Question: {question}
Last search query: {query}

Write one better search query using the terms the MusicBrainz docs would likely use
(entity names such as release group, recording, artist credit, MBID). Reply with only the
query."""


def make_llm_fns(settings: Settings) -> tuple[GradeFn, AnswerFn, RewriteFn]:
    grader = chat_model(settings.grader_model).with_structured_output(
        GradeDecision, method="json_schema"
    )
    answerer = chat_model(settings.answer_model)
    rewriter = chat_model(settings.grader_model)

    def grade(question: str, chunks: list[Chunk]) -> list[int]:
        if not chunks:
            return []
        decision = grader.invoke(
            GRADE_PROMPT.format(question=question, passages=format_passages(chunks))
        )
        return [n - 1 for n in decision.relevant]

    def answer(question: str, chunks: list[Chunk]) -> str:
        reply = answerer.invoke(
            [
                ("system", ANSWER_SYSTEM),
                ("user", f"Passages:\n{format_passages(chunks)}\n\nQuestion: {question}"),
            ]
        )
        return message_text(reply)

    def rewrite(question: str, query: str) -> str:
        reply = rewriter.invoke(REWRITE_PROMPT.format(question=question, query=query))
        return message_text(reply).strip().strip('"') or question

    return grade, answer, rewrite
