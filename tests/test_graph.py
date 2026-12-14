"""Graph routing and citation handling, with fake retriever and fake LLM functions."""

from rag_agent_evals.documents import Chunk
from rag_agent_evals.graph import (
    FALLBACK_MESSAGE,
    INSUFFICIENT,
    build_graph,
    extract_citations,
)
from rag_agent_evals.store import RetrievedChunk


def chunk(page: str, heading: str | None = None) -> Chunk:
    url = f"https://musicbrainz.org/doc/{page}" + (f"#{heading}" if heading else "")
    return Chunk(id=page, page=page, title=page, heading=heading, url=url, text=f"about {page}")


class FakeRetriever:
    def __init__(self, results_by_query: dict[str, list[Chunk]]):
        self.results = results_by_query
        self.queries: list[str] = []

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [RetrievedChunk(c, 0.1) for c in self.results.get(query, [])[:k]]


def no_rewrite(question, query):
    raise AssertionError("rewrite should not be called")


def test_relevant_chunks_are_answered_with_citations():
    retriever = FakeRetriever({"q": [chunk("Release"), chunk("Release_Group", "Type")]})
    agent = build_graph(
        retriever,
        grade=lambda q, chunks: [1],  # only the second chunk is relevant
        answer=lambda q, chunks: "Release groups have a type [1].",
        rewrite=no_rewrite,
    )
    state = agent.invoke({"question": "q"})
    assert state["fallback"] is False
    assert [c.page for c in state["relevant"]] == ["Release_Group"]
    assert state["citations"] == [
        {
            "n": 1,
            "title": "Release_Group",
            "heading": "Type",
            "url": "https://musicbrainz.org/doc/Release_Group#Type",
        }
    ]


def test_nothing_relevant_rewrites_once_then_answers():
    retriever = FakeRetriever({"q": [chunk("Area")], "better q": [chunk("Label")]})
    agent = build_graph(
        retriever,
        grade=lambda q, chunks: [0] if chunks[0].page == "Label" else [],
        answer=lambda q, chunks: "Labels exist [1].",
        rewrite=lambda question, query: "better q",
        max_rewrites=1,
    )
    state = agent.invoke({"question": "q"})
    assert retriever.queries == ["q", "better q"]
    assert state["rewrites"] == 1
    assert state["fallback"] is False


def test_nothing_relevant_after_rewrites_falls_back_with_suggestions():
    retriever = FakeRetriever({"q": [chunk("Area"), chunk("Area", "Type")], "q2": []})
    agent = build_graph(
        retriever,
        grade=lambda q, chunks: [],
        answer=lambda q, chunks: "should not be called",
        rewrite=lambda question, query: "q2" if query == "q" else "q",
        max_rewrites=1,
    )
    state = agent.invoke({"question": "q"})
    assert state["fallback"] is True
    assert state["answer"] == FALLBACK_MESSAGE
    assert state["citations"] == []


def test_zero_rewrites_goes_straight_to_fallback():
    retriever = FakeRetriever({"q": [chunk("Area"), chunk("Area", "Type")]})
    agent = build_graph(
        retriever,
        grade=lambda q, chunks: [],
        answer=lambda q, chunks: "unused",
        rewrite=no_rewrite,
        max_rewrites=0,
    )
    state = agent.invoke({"question": "q"})
    assert state["fallback"] is True
    # Duplicate pages are collapsed and anchors dropped.
    assert state["suggestions"] == ["https://musicbrainz.org/doc/Area"]


def test_answer_model_declining_triggers_fallback():
    retriever = FakeRetriever({"q": [chunk("Work")]})
    agent = build_graph(
        retriever,
        grade=lambda q, chunks: [0],
        answer=lambda q, chunks: INSUFFICIENT,
        rewrite=no_rewrite,
    )
    assert agent.invoke({"question": "q"})["fallback"] is True


def test_out_of_range_grades_are_ignored():
    retriever = FakeRetriever({"q": [chunk("Work")]})
    agent = build_graph(
        retriever,
        grade=lambda q, chunks: [0, 5, -1],
        answer=lambda q, chunks: "ok [1]",
        rewrite=no_rewrite,
    )
    assert [c.page for c in agent.invoke({"question": "q"})["relevant"]] == ["Work"]


def test_extract_citations_handles_lists_duplicates_and_bad_numbers():
    chunks = [chunk("A"), chunk("B"), chunk("C")]
    cites = extract_citations("x [2]. y [1, 2]. z [9]. w [3]", chunks)
    assert [c["n"] for c in cites] == [2, 1, 3]
