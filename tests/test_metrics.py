from pathlib import Path

import pytest

from rag_agent_evals.documents import Chunk
from rag_agent_evals.evals.judge import ClaimCheck, FaithfulnessVerdict, faithfulness_score
from rag_agent_evals.evals.metrics import (
    citation_precision,
    first_relevant_rank,
    hit_rate,
    mrr,
    page_of,
)
from rag_agent_evals.evals.run import (
    Question,
    QuestionResult,
    evaluate_retrieval,
    format_table,
    load_configs,
    load_questions,
    summarize,
)
from rag_agent_evals.store import RetrievedChunk


def test_page_of():
    assert page_of("https://musicbrainz.org/doc/Release_Group#Type") == "Release_Group"
    assert page_of("https://musicbrainz.org/doc/Label/Label_Code") == "Label/Label_Code"


def test_first_relevant_rank():
    assert first_relevant_rank(["A", "B", "C"], ["C", "B"]) == 2
    assert first_relevant_rank(["A"], ["Z"]) is None


def test_hit_rate_and_mrr():
    ranks = [1, 2, None, 4]
    assert hit_rate(ranks) == 0.75
    assert mrr(ranks) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)
    assert hit_rate([]) == 0.0


def test_citation_precision():
    urls = ["https://musicbrainz.org/doc/A#x", "https://musicbrainz.org/doc/B"]
    assert citation_precision(urls, ["A"]) == 0.5
    assert citation_precision([], ["A"]) is None


def test_faithfulness_score():
    verdict = FaithfulnessVerdict(
        claims=[
            ClaimCheck(claim="a", supported=True),
            ClaimCheck(claim="b", supported=True),
            ClaimCheck(claim="c", supported=False),
        ]
    )
    assert faithfulness_score(verdict) == pytest.approx(2 / 3)
    assert faithfulness_score(FaithfulnessVerdict(claims=[])) is None


class StubRetriever:
    def search(self, query, k):
        pages = {"q1": ["X", "A"], "q2": ["X", "Y"], "q3": ["A"]}[query]
        return [
            RetrievedChunk(Chunk(p, p, p, None, f"https://musicbrainz.org/doc/{p}", ""), 0)
            for p in pages
        ][:k]


def test_evaluate_retrieval_skips_unanswerable():
    questions = [
        Question("1", "q1", ["A"]),
        Question("2", "q2", ["A"]),
        Question("3", "q3", []),
    ]
    results = evaluate_retrieval(StubRetriever(), questions, k=5)
    assert [r.rank for r in results] == [2, None, None]
    metrics = summarize(results, full=False)
    assert metrics == {"hit_rate": 0.5, "mrr": 0.25}


def test_summarize_full_routing_and_optional_metrics():
    results = [
        QuestionResult(
            "1",
            "q",
            True,
            rank=1,
            fallback=False,
            faithfulness=1.0,
            citation_precision=1.0,
            latency_s=2,
        ),
        QuestionResult("2", "q", True, rank=None, fallback=True, latency_s=1),
        QuestionResult("3", "q", False, fallback=True, latency_s=1),
    ]
    m = summarize(results, full=True)
    assert m["routing_accuracy"] == pytest.approx(2 / 3)
    assert m["answer_rate"] == 0.5
    assert m["faithfulness"] == 1.0
    assert m["mean_latency_s"] == pytest.approx(4 / 3)


def test_format_table():
    table = format_table({"a": {"hit_rate": 0.5}, "b": {"hit_rate": 1, "mrr": 0.25}})
    assert table.splitlines()[0] == "| config | hit_rate | mrr |"
    assert "| a | 0.500 | - |" in table


def test_shipped_question_set_is_well_formed():
    questions = load_questions()
    assert len(questions) >= 30
    assert len({q.id for q in questions}) == len(questions)
    lines = Path("data/pages.txt").read_text().splitlines()
    pages = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    for q in questions:
        assert set(q.sources) <= pages, f"{q.id} cites a page that is not ingested"
    assert any(not q.answerable for q in questions), "need out-of-scope questions"


def test_shipped_configs_are_valid_settings():
    from rag_agent_evals.config import Settings

    for name, overrides in load_configs().items():
        settings = Settings(**overrides)
        assert settings.chunk_overlap < settings.chunk_size, name
