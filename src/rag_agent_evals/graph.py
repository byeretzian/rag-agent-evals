"""The agent: a LangGraph state machine.

    retrieve -> grade --(some relevant)--> answer -> END
                  |
                  +--(none relevant, rewrites left)--> rewrite -> retrieve
                  |
                  +--(none relevant, no rewrites left)--> fallback -> END

LLM calls are injected as plain functions (see ``llm.py`` for the real ones), so the
graph's routing and citation handling are unit-tested with no model or API key.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from rag_agent_evals.documents import Chunk
from rag_agent_evals.store import RetrievedChunk, Retriever

# grade(question, chunks) -> indices (0-based) of the chunks that help answer the question
GradeFn = Callable[[str, list[Chunk]], list[int]]
# answer(question, chunks) -> answer text citing chunks as [1], [2], ... (1-based)
AnswerFn = Callable[[str, list[Chunk]], str]
# rewrite(question, last_query) -> a new search query
RewriteFn = Callable[[str, str], str]

INSUFFICIENT = "INSUFFICIENT_CONTEXT"
FALLBACK_MESSAGE = (
    "I couldn't find an answer to that in the MusicBrainz documentation I have indexed."
)


class Citation(TypedDict):
    n: int
    title: str
    heading: str | None
    url: str


class AgentState(TypedDict, total=False):
    question: str
    query: str
    rewrites: int
    retrieved: list[RetrievedChunk]
    relevant: list[Chunk]
    answer: str
    citations: list[Citation]
    suggestions: list[str]
    fallback: bool


def extract_citations(answer: str, chunks: list[Chunk]) -> list[Citation]:
    """Map [n] markers in the answer back to the passages they cite, in order of first use."""
    seen: dict[int, Citation] = {}
    for match in re.finditer(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        for num in (int(n) for n in match.group(1).split(",")):
            if 1 <= num <= len(chunks) and num not in seen:
                c = chunks[num - 1]
                seen[num] = Citation(n=num, title=c.title, heading=c.heading, url=c.url)
    return list(seen.values())


def build_graph(
    retriever: Retriever,
    *,
    grade: GradeFn,
    answer: AnswerFn,
    rewrite: RewriteFn,
    top_k: int = 5,
    max_rewrites: int = 1,
):
    def retrieve_node(state: AgentState) -> AgentState:
        query = state.get("query") or state["question"]
        return {"query": query, "retrieved": retriever.search(query, top_k)}

    def grade_node(state: AgentState) -> AgentState:
        chunks = [r.chunk for r in state["retrieved"]]
        keep = sorted({i for i in grade(state["question"], chunks) if 0 <= i < len(chunks)})
        return {"relevant": [chunks[i] for i in keep]}

    def route_after_grade(state: AgentState) -> str:
        if state["relevant"]:
            return "answer"
        if state.get("rewrites", 0) < max_rewrites:
            return "rewrite"
        return "fallback"

    def rewrite_node(state: AgentState) -> AgentState:
        return {
            "query": rewrite(state["question"], state["query"]),
            "rewrites": state.get("rewrites", 0) + 1,
        }

    def answer_node(state: AgentState) -> AgentState:
        text = answer(state["question"], state["relevant"]).strip()
        if text.startswith(INSUFFICIENT):
            return fallback_node(state)
        return {
            "answer": text,
            "citations": extract_citations(text, state["relevant"]),
            "fallback": False,
        }

    def fallback_node(state: AgentState) -> AgentState:
        # Point at the closest pages anyway, clearly labelled as unverified leads.
        pages = list(dict.fromkeys(r.chunk.url.split("#")[0] for r in state["retrieved"]))
        return {
            "answer": FALLBACK_MESSAGE,
            "citations": [],
            "suggestions": pages[:3],
            "fallback": True,
        }

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("answer", answer_node)
    graph.add_node("fallback", fallback_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {"answer": "answer", "rewrite": "rewrite", "fallback": "fallback"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("answer", END)
    graph.add_edge("fallback", END)
    return graph.compile()
