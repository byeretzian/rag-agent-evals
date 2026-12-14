"""Run the eval set against one or more configs and log each config as an MLflow run.

Two tiers:
* ``--retrieval-only``: hit rate and MRR from the vector store alone. Free, no API key.
* full (default): also runs the agent and an LLM judge, adding faithfulness, citation
  precision and fallback accuracy. This calls paid models.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import yaml

from rag_agent_evals.config import Settings
from rag_agent_evals.evals.metrics import (
    citation_precision,
    first_relevant_rank,
    hit_rate,
    mean_or_none,
    mrr,
)
from rag_agent_evals.store import ChromaStore, Retriever

logger = logging.getLogger(__name__)
EVALS_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    sources: list[str]  # expected page slugs; empty means out of scope

    @property
    def answerable(self) -> bool:
        return bool(self.sources)


@dataclass
class QuestionResult:
    id: str
    question: str
    answerable: bool
    rank: int | None = None
    retrieved_pages: list[str] = field(default_factory=list)
    answer: str | None = None
    fallback: bool | None = None
    cited_urls: list[str] = field(default_factory=list)
    citation_precision: float | None = None
    faithfulness: float | None = None
    unsupported_claims: list[str] = field(default_factory=list)
    latency_s: float | None = None


def load_questions(path: Path = EVALS_DIR / "questions.yaml") -> list[Question]:
    return [Question(**q) for q in yaml.safe_load(path.read_text())]


def load_configs(path: Path = EVALS_DIR / "configs.yaml") -> dict[str, dict[str, Any]]:
    return yaml.safe_load(path.read_text())


def evaluate_retrieval(
    retriever: Retriever, questions: list[Question], k: int
) -> list[QuestionResult]:
    results = []
    for q in questions:
        hits = retriever.search(q.question, k)
        pages = [h.chunk.page for h in hits]
        rank = first_relevant_rank(pages, q.sources) if q.answerable else None
        results.append(QuestionResult(q.id, q.question, q.answerable, rank, pages))
    return results


def summarize(results: list[QuestionResult], *, full: bool) -> dict[str, float]:
    answerable = [r for r in results if r.answerable]
    ranks = [r.rank for r in answerable]
    metrics: dict[str, float] = {"hit_rate": hit_rate(ranks), "mrr": mrr(ranks)}
    if not full:
        return metrics

    correct_route = [(not r.fallback) if r.answerable else bool(r.fallback) for r in results]
    optional = {
        "faithfulness": mean_or_none(r.faithfulness for r in results),
        "citation_precision": mean_or_none(r.citation_precision for r in answerable),
    }
    metrics["routing_accuracy"] = sum(correct_route) / len(correct_route)
    metrics["answer_rate"] = sum(not r.fallback for r in answerable) / max(len(answerable), 1)
    metrics["mean_latency_s"] = sum(r.latency_s or 0 for r in results) / len(results)
    metrics.update({k: v for k, v in optional.items() if v is not None})
    return metrics


def _run_agent(settings: Settings, store: ChromaStore, questions, results) -> None:
    # Imported here so --retrieval-only works without any LLM provider installed.
    from rag_agent_evals.evals.judge import FaithfulnessJudge, faithfulness_score
    from rag_agent_evals.graph import build_graph
    from rag_agent_evals.llm import make_llm_fns

    grade, answer, rewrite = make_llm_fns(settings)
    agent = build_graph(
        store,
        grade=grade,
        answer=answer,
        rewrite=rewrite,
        top_k=settings.top_k,
        max_rewrites=settings.max_rewrites,
    )
    judge = FaithfulnessJudge(settings.judge_model)

    for q, result in zip(questions, results, strict=True):
        start = time.perf_counter()
        state = agent.invoke({"question": q.question})
        result.latency_s = round(time.perf_counter() - start, 2)
        result.answer = state["answer"]
        result.fallback = state["fallback"]
        result.cited_urls = [c["url"] for c in state.get("citations", [])]
        if q.answerable:
            result.citation_precision = citation_precision(result.cited_urls, q.sources)
        if not state["fallback"]:
            verdict = judge(q.question, state["answer"], state["relevant"])
            result.faithfulness = faithfulness_score(verdict)
            result.unsupported_claims = [c.claim for c in verdict.claims if not c.supported]
        logger.info("%s fallback=%s faithfulness=%s", q.id, result.fallback, result.faithfulness)


def run_config(
    name: str,
    overrides: dict[str, Any],
    questions: list[Question],
    *,
    full: bool,
) -> dict[str, float]:
    settings = Settings(**overrides)
    store = ChromaStore(settings)
    if store.count() == 0:
        from rag_agent_evals.ingest import ingest

        logger.info("collection %s is empty; ingesting", settings.collection_name)
        ingest(settings)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    with mlflow.start_run(run_name=name):
        params = settings.as_params()
        if not full:  # models are irrelevant to a retrieval-only run
            params = {k: v for k, v in params.items() if not k.endswith("_model")}
        mlflow.log_params({**params, "config": name, "mode": "full" if full else "retrieval"})
        mlflow.log_param("n_questions", len(questions))

        results = evaluate_retrieval(store, questions, settings.top_k)
        if full:
            _run_agent(settings, store, questions, results)

        metrics = summarize(results, full=full)
        mlflow.log_metrics(metrics)
        rows = [asdict(r) for r in results]
        table = {k: [str(row[k]) for row in rows] for k in rows[0]}
        mlflow.log_table(table, artifact_file="per_question.json")
    return metrics


def format_table(all_metrics: dict[str, dict[str, float]]) -> str:
    """Markdown table, one row per config, for the README."""
    columns = list(dict.fromkeys(k for m in all_metrics.values() for k in m))
    lines = [
        "| config | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for name, metrics in all_metrics.items():
        cells = [f"{metrics[c]:.3f}" if c in metrics else "-" for c in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
