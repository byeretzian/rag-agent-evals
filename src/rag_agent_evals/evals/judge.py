"""LLM-as-judge for answer faithfulness.

The judge splits the answer into atomic claims and checks each against the passages the
agent was given. Faithfulness = supported claims / total claims. This measures whether
the agent made things up, not whether it picked the right passages; retrieval metrics
cover that.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from rag_agent_evals.documents import Chunk
from rag_agent_evals.llm import chat_model, format_passages


class ClaimCheck(BaseModel):
    claim: str = Field(description="One atomic factual claim made by the answer.")
    supported: bool = Field(description="True only if the passages state or directly imply it.")


class FaithfulnessVerdict(BaseModel):
    claims: list[ClaimCheck]


JUDGE_PROMPT = """\
You are grading an answer for faithfulness to its source passages.

1. Break the answer into atomic factual claims. Ignore citation markers like [1] and
   ignore hedges or pleasantries that make no factual claim.
2. For each claim, decide whether the passages below state it or directly imply it.
   Background knowledge does not count: if the passages don't support it, it is
   unsupported even if it happens to be true.

Passages:
{passages}

Question: {question}

Answer to grade:
{answer}"""


def faithfulness_score(verdict: FaithfulnessVerdict) -> float | None:
    if not verdict.claims:
        return None
    return sum(c.supported for c in verdict.claims) / len(verdict.claims)


class FaithfulnessJudge:
    def __init__(self, model_spec: str) -> None:
        self._llm = chat_model(model_spec).with_structured_output(
            FaithfulnessVerdict, method="json_schema"
        )

    def __call__(self, question: str, answer: str, chunks: list[Chunk]) -> FaithfulnessVerdict:
        return self._llm.invoke(
            JUDGE_PROMPT.format(passages=format_passages(chunks), question=question, answer=answer)
        )
