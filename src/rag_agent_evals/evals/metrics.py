"""Retrieval and answer metrics. Pure functions: no I/O, no models."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from statistics import mean


def page_of(url: str) -> str:
    """'https://musicbrainz.org/doc/Release_Group#Type' -> 'Release_Group'."""
    return url.split("/doc/", 1)[-1].split("#", 1)[0]


def first_relevant_rank(retrieved_pages: Sequence[str], expected: Iterable[str]) -> int | None:
    """1-based rank of the first retrieved chunk from an expected page, or None."""
    wanted = set(expected)
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in wanted:
            return rank
    return None


def hit_rate(ranks: Sequence[int | None]) -> float:
    """Share of questions with at least one expected page anywhere in the top k."""
    return mean(r is not None for r in ranks) if ranks else 0.0


def mrr(ranks: Sequence[int | None]) -> float:
    """Mean reciprocal rank of the first relevant chunk (0 when none was retrieved)."""
    return mean((1 / r) if r else 0.0 for r in ranks) if ranks else 0.0


def citation_precision(cited_urls: Sequence[str], expected: Iterable[str]) -> float | None:
    """Share of an answer's citations that point at an expected page. None if no citations."""
    if not cited_urls:
        return None
    wanted = set(expected)
    return mean(page_of(u) in wanted for u in cited_urls)


def mean_or_none(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return mean(present) if present else None
