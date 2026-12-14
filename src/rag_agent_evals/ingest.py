"""Download the MusicBrainz docs listed in data/pages.txt, chunk them, and index them.

Raw HTML is cached under data/raw/ (git-ignored: the docs are CC BY-NC-SA 3.0, so this
repo ships the list of pages, not their text). Re-running with a different chunk size
re-chunks from the cache without hitting musicbrainz.org again.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx

from rag_agent_evals import __version__
from rag_agent_evals.config import Settings
from rag_agent_evals.documents import DOC_BASE, Chunk, chunk_sections, parse_page
from rag_agent_evals.store import ChromaStore

logger = logging.getLogger(__name__)

USER_AGENT = f"rag-agent-evals/{__version__} ( https://github.com/byeretzian/rag-agent-evals )"


def read_page_list(path: Path) -> list[str]:
    slugs = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            slugs.append(line.removeprefix(DOC_BASE))
    return slugs


def cache_path(raw_dir: Path, slug: str) -> Path:
    return raw_dir / (slug.replace("/", "__") + ".html")


def download(slugs: list[str], raw_dir: Path, *, delay: float = 1.0, force: bool = False) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True
    ) as client:
        for slug in slugs:
            target = cache_path(raw_dir, slug)
            if target.exists() and not force:
                continue
            response = client.get(DOC_BASE + slug)
            if response.status_code != 200:
                logger.warning("skip %s: HTTP %s", slug, response.status_code)
                continue
            target.write_text(response.text)
            logger.info("fetched %s", slug)
            time.sleep(delay)  # be polite to musicbrainz.org


def build_chunks(slugs: list[str], raw_dir: Path, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for slug in slugs:
        path = cache_path(raw_dir, slug)
        if not path.exists():
            continue
        chunks.extend(chunk_sections(parse_page(slug, path.read_text()), size, overlap))
    return chunks


def ingest(settings: Settings, *, refresh: bool = False) -> int:
    slugs = read_page_list(settings.data_dir / "pages.txt")
    download(slugs, settings.raw_dir, force=refresh)
    chunks = build_chunks(slugs, settings.raw_dir, settings.chunk_size, settings.chunk_overlap)
    store = ChromaStore(settings)
    store.reset()
    store.add(chunks)
    logger.info(
        "indexed %d chunks from %d pages into %s", len(chunks), len(slugs), store.collection_name
    )
    return len(chunks)
