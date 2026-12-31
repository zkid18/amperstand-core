from __future__ import annotations

import pytest

from amperstand_core.search.errors import SearchError
from amperstand_core.search.filters import DocInfo, SearchFilters, parse_when
from amperstand_core.search.parser import parse_sections
from amperstand_core.search.text import (
    best_passage,
    first_line,
    searchable_text,
    split_front_matter,
)

LONG = "https://click.example.com/redirect/2/" + "aZ09" * 60


# ── searchable_text ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("see [the report](https://example.com/r?utm=1) now", "see the report now"),
        (f"[![Logo]({LONG})]({LONG}) Hello", "Logo Hello"),
        (f"![]({LONG})Hello", "Hello"),
        ("[wiki](https://example.com/A_(b)) page", "wiki page"),
        ('[t](https://example.com "a title") x', "t x"),
        ("go to https://example.com/docs?utm_source=mail today", "go to https://example.com/docs today"),
        (f"go to {LONG} today", "go to click.example.com today"),
        ("pre\u200b\u200bheader\u00ad", "preheader"),
        ("a [bracket] and (parens) stay", "a [bracket] and (parens) stay"),
        ("", ""),
    ],
)
def test_searchable_text(markdown: str, expected: str) -> None:
    assert searchable_text(markdown) == expected


# ── front matter inside a body ──────────────────────────────────────


def test_split_front_matter_reads_a_yaml_block() -> None:
    meta, rest = split_front_matter("---\ntitle: A title\nauthor: Ada\n---\n\nText\n")
    assert meta == {"title": "A title", "author": "Ada"}
    assert rest.strip() == "Text"


@pytest.mark.parametrize("body", [
    "Text\n\n---\n\nmore\n",
    "---\n\nA rule, then prose.\n\n---\n\nmore\n",
    "---\ntitle: [broken\n---\nText\n",
    "",
])
def test_split_front_matter_leaves_other_bodies_alone(body: str) -> None:
    assert split_front_matter(body) == ({}, body)


def test_front_matter_does_not_become_a_heading() -> None:
    sections = parse_sections("---\ntitle: T\ntags: []\n---\n\n# Real heading\n\ntext\n", "T")
    assert [s.title for s in sections] == [None, "Real heading"]
    assert "tags" not in "".join(s.body for s in sections)


# ── passages and names ──────────────────────────────────────────────


def test_best_passage_moves_to_where_the_words_are() -> None:
    text = "filler " * 100 + "the harbor crane lifts containers " + "filler " * 100
    got = best_passage(text, ["crane", "containers"])
    assert "harbor crane lifts containers" in got
    assert got.startswith("…") and got.endswith("…")
    assert len(got) <= 242


def test_best_passage_without_shared_words_is_the_start() -> None:
    assert best_passage("Opening words. " + "x " * 300, ["crane"]).startswith("Opening words.")


def test_first_line_skips_images_and_markup() -> None:
    assert first_line(f"![]({LONG})\n\n---\n\n## **A heading**\n\ntext") == "A heading"
    assert first_line("\n \n") is None


# ── filters ─────────────────────────────────────────────────────────


def test_parse_when_covers_whole_days_and_time_zones() -> None:
    assert parse_when("2026-12-31") == "2026-12-31T00:00:00Z"
    assert parse_when("2026-12-31", end=True) == "2027-01-01T00:00:00Z"
    assert parse_when("2026-12-31T22:00:00-03:00") == "2027-01-01T01:00:00Z"
    assert parse_when("2026-12-31T22:00:00Z", end=True) == "2026-12-31T22:00:01Z"
    with pytest.raises(SearchError, match="last week"):
        parse_when("last week")


def test_empty_filters_are_falsy() -> None:
    assert not SearchFilters.build()
    assert not SearchFilters.build(author="", type=[])
    assert SearchFilters.build(author="ada")


def test_doc_info_fills_gaps_from_the_body() -> None:
    class Meta:
        id = "01X"
        title = source = content_type = captured_at = None
        extra: dict = {}

    body = '---\ntitle: "Dee on X: small teams"\nauthor: Dee\ntype: tweet\n---\n\ntext\n'
    info = DocInfo.from_doc(Meta, body)
    assert (info.title, info.author, info.type) == ("Dee on X: small teams", "Dee", "tweet")
    assert DocInfo.from_doc(Meta, "Just a note.\nMore.\n").title == "Just a note."
