import itertools

import pytest

from rag_agent_evals.documents import chunk_sections, parse_page, split_text

# A trimmed, hand-written page in the same shape as the MusicBrainz wiki HTML.
PAGE = """
<html><body>
<h1 class="hierarchy-links"><a href="/doc/Release">Release</a> / Widget</h1>
<div class="wikicontent" id="content"><div class="mw-content-ltr mw-parser-output">
<p>A widget is a made-up entity used in tests.</p>
<div id="toc" class="toc"><ul><li>1 Type</li></ul></div>
<div class="mw-heading mw-heading2"><h2 id="Type">Type</h2>
  <span class="mw-editsection">[edit]</span></div>
<p>Widgets come in two types:</p>
<ul><li>Round</li><li>Square</li></ul>
<div class="mw-heading mw-heading3"><h3 id="Round_widgets">Round widgets</h3></div>
<table><tr><th>Field</th><th>Meaning</th></tr><tr><td>radius</td><td>size</td></tr></table>
<script>var tracking = 1;</script>
</div></div>
</body></html>
"""


def test_parse_page_splits_sections_and_strips_chrome():
    sections = parse_page("Release/Widget", PAGE)
    assert [s.heading for s in sections] == [None, "Type", "Round widgets"]
    assert sections[0].title == "Widget"
    assert sections[0].text == "A widget is a made-up entity used in tests."
    assert "- Round\n- Square" in sections[1].text
    assert "[edit]" not in sections[1].text
    assert "1 Type" not in sections[0].text  # table of contents removed
    assert sections[2].text == "Field | Meaning\nradius | size"
    assert "tracking" not in sections[2].text


def test_section_urls_carry_anchor():
    intro, typ, _ = parse_page("Release/Widget", PAGE)
    assert intro.url == "https://musicbrainz.org/doc/Release/Widget"
    assert typ.url == "https://musicbrainz.org/doc/Release/Widget#Type"


def test_parse_page_without_content_returns_nothing():
    assert parse_page("X", "<html><body><p>nav only</p></body></html>") == []


def test_split_text_short_text_is_one_chunk():
    assert split_text("short", 100, 10) == ["short"]


def test_split_text_respects_size_and_overlaps():
    sentences = [f"Sentence number {i} is here." for i in range(40)]
    text = " ".join(sentences)
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # Consecutive chunks share some text.
    for a, b in itertools.pairwise(chunks):
        assert any(word in a for word in b.split()[:3])
    # Nothing lost.
    for s in sentences:
        assert any(s in c for c in chunks)


def test_split_text_hard_wraps_giant_sentence():
    chunks = split_text("word " * 300, size=100, overlap=0)
    assert all(len(c) <= 100 for c in chunks)


def test_split_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        split_text("x" * 50, size=10, overlap=10)


def test_chunks_prefix_heading_path_and_have_stable_unique_ids():
    sections = parse_page("Release/Widget", PAGE)
    chunks = chunk_sections(sections, size=500, overlap=50)
    assert chunks[1].text.startswith("Widget > Type\n")
    assert len({c.id for c in chunks}) == len(chunks)
    assert [c.id for c in chunk_sections(sections, 500, 50)] == [c.id for c in chunks]
    assert chunks[1].metadata()["url"].endswith("#Type")
