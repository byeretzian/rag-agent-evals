"""Turn MusicBrainz wiki HTML into clean sections, then into overlapping chunks.

Chunks never cross a section boundary, and each one keeps its page URL plus the section
anchor, so the agent can cite ``https://musicbrainz.org/doc/Release_Group#Type`` rather
than a whole page.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

from bs4 import BeautifulSoup, Tag

DOC_BASE = "https://musicbrainz.org/doc/"
_DROP = ["#toc", ".toc", ".mw-editsection", "script", "style", ".noprint", "sup.reference"]


@dataclass(frozen=True)
class Section:
    page: str  # slug, e.g. "Release_Group"
    title: str  # page title
    heading: str | None  # section heading, None for the intro
    anchor: str | None
    text: str

    @property
    def url(self) -> str:
        base = DOC_BASE + self.page
        return f"{base}#{self.anchor}" if self.anchor else base


@dataclass(frozen=True)
class Chunk:
    id: str
    page: str
    title: str
    heading: str | None
    url: str
    text: str

    def metadata(self) -> dict[str, str]:
        meta = asdict(self)
        meta.pop("text")
        meta.pop("id")
        meta["heading"] = self.heading or ""
        return meta


def _clean(text: str) -> str:
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def parse_page(slug: str, html: str) -> list[Section]:
    """Split a wiki page into sections at its h2/h3 headings."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one(".mw-parser-output") or soup.select_one("#content")
    if body is None:
        return []
    for selector in _DROP:
        for el in body.select(selector):
            el.decompose()

    h1 = soup.select_one("h1")
    title = h1.get_text(" ", strip=True) if h1 else slug.replace("_", " ")
    title = title.split("/")[-1].strip() or slug

    sections: list[Section] = []
    heading: str | None = None
    anchor: str | None = None
    parts: list[str] = []

    def flush() -> None:
        text = _clean("\n".join(parts))
        if text:
            sections.append(Section(slug, title, heading, anchor, text))

    for el in body.find_all(recursive=False):
        if not isinstance(el, Tag):
            continue
        # MediaWiki wraps headings in <div class="mw-heading">; older output uses bare <h2>.
        h = el if el.name in ("h2", "h3") else el.find(["h2", "h3"])
        if h is not None and (el.name in ("h2", "h3") or "mw-heading" in el.get("class", [])):
            flush()
            heading = h.get_text(" ", strip=True)
            anchor = h.get("id") or (h.find(id=True) or {}).get("id")
            parts = []
            continue
        if el.name in ("ul", "ol"):
            parts.extend(f"- {li.get_text(' ', strip=True)}" for li in el.find_all("li"))
        elif el.name == "table":
            for row in el.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
                parts.append(" | ".join(cells))
        else:
            parts.append(el.get_text(" ", strip=True))
    flush()
    return sections


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph, then sentence, then word boundaries into pieces <= size chars."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if len(text) <= size:
        return [text]

    units: list[str] = []
    for para in text.split("\n\n"):
        if len(para) <= size:
            units.append(para)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            while len(sentence) > size:  # a single enormous sentence: hard-wrap on words
                cut = sentence.rfind(" ", 0, size)
                cut = cut if cut > 0 else size
                units.append(sentence[:cut])
                sentence = sentence[cut:].lstrip()
            if sentence:
                units.append(sentence)

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= size:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        if tail and " " in tail:
            tail = tail[tail.index(" ") + 1 :]  # don't start mid-word
        current = f"{tail} {unit}".strip() if tail and len(tail) + len(unit) < size else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_sections(sections: list[Section], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in sections:
        prefix = f"{section.title}" + (f" > {section.heading}" if section.heading else "")
        for i, piece in enumerate(split_text(section.text, size, overlap)):
            digest = hashlib.sha1(f"{section.url}|{i}|{piece}".encode()).hexdigest()[:16]
            chunks.append(
                Chunk(
                    id=digest,
                    page=section.page,
                    title=section.title,
                    heading=section.heading,
                    url=section.url,
                    # The heading path is embedded with the text: it helps retrieval a lot
                    # for short sections like "Type" whose body never names the entity.
                    text=f"{prefix}\n{piece}",
                )
            )
    return chunks
