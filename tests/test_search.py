from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

from amperstand_core.search import (
    DocInfo,
    SearchError,
    SearchFilters,
    SearchIndex,
    SearchIndexer,
    SearchResult,
    parse_sections,
)
from amperstand_core.search.parser import Section
from amperstand_core.store import ChangeEvent, ChangeKind, MarkdownStore


# ── parse_sections ───────────────────────────────────────────────────


def test_empty_body_yields_one_preamble() -> None:
    secs = parse_sections("")
    assert len(secs) == 1
    assert secs[0].title is None
    assert secs[0].level == 0
    assert secs[0].body == ""
    assert secs[0].path == []


def test_preamble_then_headings_nest_correctly() -> None:
    body = (
        "intro paragraph\n"
        "\n"
        "# Top\n"
        "before sub\n"
        "\n"
        "## Sub\n"
        "deep content\n"
    )
    secs = parse_sections(body, doc_title="Doc")
    assert len(secs) == 3
    assert secs[0].title is None
    assert secs[0].level == 0
    assert secs[0].path == ["Doc"]
    assert "intro paragraph" in secs[0].body

    assert secs[1].title == "Top"
    assert secs[1].level == 1
    assert secs[1].path == ["Doc", "Top"]
    assert "before sub" in secs[1].body
    assert "deep content" not in secs[1].body

    assert secs[2].title == "Sub"
    assert secs[2].level == 2
    assert secs[2].path == ["Doc", "Top", "Sub"]
    assert "deep content" in secs[2].body


def test_heading_inside_fenced_code_block_is_ignored() -> None:
    body = (
        "# Real\n"
        "\n"
        "```\n"
        "# fake heading inside code\n"
        "more code\n"
        "```\n"
        "\n"
        "after\n"
    )
    secs = parse_sections(body)
    assert len(secs) == 2  # preamble + Real
    assert secs[1].title == "Real"
    assert "# fake heading inside code" in secs[1].body
    assert "after" in secs[1].body


def test_setext_h1_and_h2_recognized() -> None:
    body = (
        "Top Title\n"
        "=========\n"
        "\n"
        "body of top\n"
        "\n"
        "Sub Heading\n"
        "-----------\n"
        "\n"
        "sub body\n"
    )
    secs = parse_sections(body)
    titles = [s.title for s in secs if s.title is not None]
    assert "Top Title" in titles
    assert "Sub Heading" in titles
    sub = next(s for s in secs if s.title == "Sub Heading")
    assert sub.path == ["Top Title", "Sub Heading"]
    assert "sub body" in sub.body


def test_doc_title_prepends_to_every_section_path() -> None:
    body = "# A\nbody A\n## B\nbody B\n"
    secs = parse_sections(body, doc_title="My Doc")
    for s in secs:
        assert s.path[0] == "My Doc"


def test_non_ascii_round_trip() -> None:
    body = "# Über résumé\n\n中文 — 🌍\n"
    secs = parse_sections(body, doc_title="文档")
    h1 = next(s for s in secs if s.title == "Über résumé")
    assert h1.path == ["文档", "Über résumé"]
    assert "中文 — 🌍" in h1.body


def test_h2_then_h1_resets_ancestor_stack() -> None:
    body = "# A\n## A1\n## A2\n# B\n## B1\n"
    secs = parse_sections(body)
    a2 = next(s for s in secs if s.title == "A2")
    b1 = next(s for s in secs if s.title == "B1")
    assert a2.path == ["A", "A2"]
    assert b1.path == ["B", "B1"]


# ── SearchIndex ──────────────────────────────────────────────────────


@pytest.fixture
def index(tmp_path: Path) -> SearchIndex:
    return SearchIndex(tmp_path / "search.db")


def _section(title: str | None, body: str, path: list[str] | None = None) -> Section:
    return Section(
        title=title, level=0 if title is None else 1, path=path or [title or ""], body=body
    )


def test_upsert_and_search_round_trip(index: SearchIndex) -> None:
    index.upsert_doc_sections(
        "doc1",
        [_section("Setup", "run pip install amperstand here")],
    )
    results = index.search("pip install")
    assert len(results) == 1
    assert results[0].doc_id == "doc1"
    assert results[0].section_title == "Setup"
    assert "<mark>pip</mark>" in results[0].snippet
    assert "<mark>install</mark>" in results[0].snippet


def test_bm25_ranks_more_hits_higher(index: SearchIndex) -> None:
    index.upsert_doc_sections(
        "many", [_section("M", "alpha alpha alpha alpha")]
    )
    index.upsert_doc_sections(
        "few", [_section("F", "alpha plus other words here")]
    )
    results = index.search("alpha")
    ids = [r.doc_id for r in results]
    # `many` should rank above `few` (lower bm25 = better)
    assert ids[0] == "many"
    assert ids[1] == "few"


def test_delete_doc_removes_all_its_sections(index: SearchIndex) -> None:
    index.upsert_doc_sections(
        "d", [_section("A", "alpha"), _section("B", "alpha bravo")]
    )
    assert len(index.search("alpha")) == 2
    index.delete_doc("d")
    assert index.search("alpha") == []
    assert index.is_empty()


def test_upsert_replaces_previous_sections(index: SearchIndex) -> None:
    index.upsert_doc_sections(
        "d", [_section("A", "alpha"), _section("B", "alpha bravo")]
    )
    assert len(index.search("alpha")) == 2
    index.upsert_doc_sections("d", [_section("C", "alpha charlie")])
    results = index.search("alpha")
    titles = {r.section_title for r in results}
    assert titles == {"C"}


def test_search_empty_query_raises(index: SearchIndex) -> None:
    with pytest.raises(SearchError):
        index.search("")


def test_search_unknown_mode_raises(index: SearchIndex) -> None:
    with pytest.raises(SearchError):
        index.search("foo", mode="quantum")


def test_substring_mode_treats_OR_as_literal(index: SearchIndex) -> None:
    index.upsert_doc_sections(
        "with_or",
        [_section("X", "either this or that")],
    )
    index.upsert_doc_sections(
        "without_or",
        [_section("Y", "alpha bravo charlie delta")],
    )
    # In FTS mode, `OR` is an operator joining empty terms — would be invalid.
    # In substring mode, we treat it as a literal word and match the doc that has it.
    results = index.search("OR", mode="substring")
    ids = {r.doc_id for r in results}
    assert ids == {"with_or"}


def test_any_mode_or_joins_tokens(index: SearchIndex) -> None:
    index.upsert_doc_sections(
        "robots", [_section("R", "humanoid robotics startup raised funding")]
    )
    index.upsert_doc_sections(
        "gtm", [_section("G", "gtm problems for early-stage startups")]
    )
    index.upsert_doc_sections(
        "off", [_section("O", "completely unrelated topic about gardening")]
    )
    # FTS-AND mode: no section has both "gtm" AND "robotics" → 0 results.
    assert index.search("gtm robotics", mode="fts") == []
    # any mode: ORs the tokens, both robots and gtm sections come back.
    results = index.search("gtm robotics", mode="any")
    ids = {r.doc_id for r in results}
    assert "robots" in ids
    assert "gtm" in ids
    assert "off" not in ids


def test_any_mode_filters_stopwords(index: SearchIndex) -> None:
    index.upsert_doc_sections(
        "doc", [_section("X", "robotics is the future")]
    )
    # query has lots of stopwords; `robotics` is the only meaningful token.
    results = index.search("the in of robotics", mode="any")
    assert len(results) == 1


def test_any_mode_falls_back_when_only_stopwords(index: SearchIndex) -> None:
    index.upsert_doc_sections("doc", [_section("X", "the and or of")])
    # All tokens are stopwords — fall back to using them rather than raising.
    results = index.search("the and or", mode="any")
    assert len(results) >= 0  # no error, may or may not match


@pytest.mark.parametrize(
    "query",
    [
        "brazilian funk, miami bass",  # the prod incident — comma 400'd FTS5
        "go-to-market, sales",         # comma + hyphen
        "alpha, beta, gamma",          # multiple commas
        "tag1,tag2,tag3",              # no spaces
        "name: value",                 # colon — column-filter syntax
        "data {a,b}",                  # braces — column-filter wrapper
        '"phrase" with stuff',         # quote in middle
        "wildcard*?",                  # star + question
        "(grouped) thing",             # parens
    ],
)
def test_any_mode_handles_fts5_operator_chars(
    index: SearchIndex, query: str
) -> None:
    """Bareword queries containing FTS5 syntax chars must not 400. Regression
    test for the comma incident: any of these used to surface as
    `sqlite3.OperationalError: fts5: syntax error near ","` via SearchError.
    """
    index.upsert_doc_sections(
        "doc", [_section("X", "brazilian funk miami bass alpha beta phrase")]
    )
    # Must not raise — that's the contract this regression test enforces.
    results = index.search(query, mode="any")
    # Hits or no hits is fine; the point is no exception.
    assert isinstance(results, list)


def test_substring_mode_handles_fts5_operator_chars(index: SearchIndex) -> None:
    """Same regression check for substring mode."""
    index.upsert_doc_sections(
        "doc", [_section("X", "brazilian funk miami bass")]
    )
    results = index.search("brazilian funk, miami bass", mode="substring")
    assert isinstance(results, list)


# ── keyword mode ────────────────────────────────────────────────────


def _titles(hits) -> list[str | None]:
    return [h.section_title for h in hits]


@pytest.fixture
def posts(index: SearchIndex) -> SearchIndex:
    def add(doc_id: str, title: str, author: str, date: str, *sections: tuple[str, str]) -> None:
        index.upsert_doc_sections(
            doc_id,
            [Section(title=t, level=2, path=[title, t], body=b) for t, b in sections],
            DocInfo(doc_id, title=title, author=author, type="newsletter",
                    captured_at=date, author_key=author.lower()),
        )

    add("old", "Predictions for 2025", "Ada Park", "2024-12-20T09:00:00Z",
        ("Pricing", "usage pricing wins"), ("Teams", "sales teams shrink"), ("Funds", "funds shrink"))
    add("new", "What I expect in 2027", "Ada Park", "2026-12-20T09:00:00Z",
        ("Pricing", "outcome pricing wins"))
    add("other", "Anna's notes", "Bo Lindqvist", "2026-12-21T09:00:00Z",
        ("Go-to-market", "a go-to-market motion, step by step"))
    return index


@pytest.mark.parametrize("query", [
    "Anna's notes", "Anna’s notes", "notes: step", "step (by) step?", "go-to-market", "step, notes!",
    "notes AND step", "a/b step @notes", "“by step” notes", 'notes "step',
])
def test_keyword_mode_survives_punctuation(posts: SearchIndex, query: str) -> None:
    posts.search(query, mode="keyword")  # must not raise


def test_keyword_mode_needs_every_word_but_not_in_the_body(posts: SearchIndex) -> None:
    # 2027 is only in the doc title, Park only in the author.
    hits = posts.search("pricing 2027 park", mode="keyword", one_per_doc=True)
    assert [h.doc_id for h in hits] == ["new"]
    assert posts.search("pricing 2031", mode="keyword", one_per_doc=True) == []


def test_sections_match_on_their_own_text_only(index: SearchIndex) -> None:
    """A word in the doc title or author is on every section; one result per
    section would then return the whole doc."""
    index.upsert_doc_sections(
        "zebra",
        [Section(title=f"S{j}", level=2, path=["Zebra handbook", f"S{j}"], body="plain words")
         for j in range(30)],
        DocInfo("zebra", title="Zebra handbook", author="Cy Zebrowski", author_key="cy zebrowski"),
    )
    index.upsert_doc_sections(
        "other", [Section(title="Animals", level=2, path=["Other", "Animals"], body="a zebra once")],
        DocInfo("other", title="Other"),
    )
    for mode in ("any", "keyword", "substring", "fts"):
        assert [h.doc_id for h in index.search("zebra", mode=mode)] == ["other"], mode
    assert {h.doc_id for h in index.search("zebra", mode="any", one_per_doc=True)} == {"zebra", "other"}


def test_keyword_mode_phrase_exclude_or_and_prefix(posts: SearchIndex) -> None:
    assert _titles(posts.search('"teams shrink"', mode="keyword")) == ["Teams"]
    assert posts.search('"shrink teams"', mode="keyword") == []
    assert _titles(posts.search("shrink -funds", mode="keyword")) == ["Teams"]
    assert set(_titles(posts.search("outcome OR funds", mode="keyword"))) == {"Pricing", "Funds"}
    assert _titles(posts.search("outc*", mode="keyword")) == ["Pricing"]
    with pytest.raises(SearchError):
        posts.search("-funds", mode="keyword")


def test_words_match_their_other_forms(posts: SearchIndex) -> None:
    assert posts.search("prediction price", mode="keyword", one_per_doc=True)[0].doc_id == "old"
    assert posts.search("prices", mode="keyword")[0].doc_id in {"old", "new"}


def test_any_mode_treats_operator_words_as_text(posts: SearchIndex) -> None:
    assert posts.search("NOT AND NEAR pricing", mode="any")


# ── filters, grouping, doc info ─────────────────────────────────────


def test_filters_narrow_by_date_author_and_type(posts: SearchIndex) -> None:
    def ids(**kw) -> set[str]:
        found = posts.search("pricing teams step", mode="any", filters=SearchFilters.build(**kw))
        return {h.doc_id for h in found}

    assert ids() == {"old", "new", "other"}
    assert ids(since="2026-12-21") == {"other"}
    assert ids(until="2026-12-20") == {"old", "new"}
    assert ids(author="ada") == {"old", "new"}
    assert ids(author="park ADA", since="2026-01-01") == {"new"}
    assert ids(author=["lindqvist", "nobody"]) == {"other"}
    assert ids(type="Newsletter") == {"old", "new", "other"}
    assert ids(type="video") == set()


def test_author_words_match_from_the_start_of_a_word(index: SearchIndex) -> None:
    from types import SimpleNamespace

    def add(doc_id: str, author: str, sender: str) -> None:
        meta = SimpleNamespace(id=doc_id, title="T", content_type="newsletter", source=None,
                               captured_at=None, extra={"author": author, "sender_email": sender})
        index.upsert_doc_sections(doc_id, [Section(None, 0, [], "weekly pricing notes")],
                                  DocInfo.from_doc(meta, "weekly pricing notes"))

    add("joanne", "Joanne Smith", "jo@news.example")
    add("ann", "Ann Lee", "")
    add("a7", "Team A7", "")
    add("a70", "Team A70", "")

    def ids(author: str) -> set[str]:
        hits = index.search("pricing", mode="any", filters=SearchFilters.build(author=author))
        return {h.doc_id for h in hits}

    assert ids("ann") == {"ann"}
    assert ids("jo") == {"joanne"}
    assert ids("SMI") == {"joanne"}
    assert ids("jo@news.example") == {"joanne"}
    assert ids("news") == {"joanne"}
    assert ids("a7") == {"a7", "a70"}
    assert ids("team a70") == {"a70"}


def test_a_bare_date_is_a_utc_day_and_an_offset_is_honoured(index: SearchIndex) -> None:
    index.upsert_doc_sections("late", [Section(None, 0, [], "pricing")],
                              DocInfo("late", captured_at="2026-12-01T03:00:00Z"))

    def found(**kw) -> bool:
        return bool(index.search("pricing", mode="any", filters=SearchFilters.build(**kw)))

    assert found(since="2026-12-01")
    assert not found(until="2026-11-30")
    assert found(until="2026-12-01")
    # Midnight in New York is 05:00 UTC, after the doc.
    assert not found(since="2026-12-01T00:00:00-05:00")
    assert found(until="2026-11-30T23:00:00-05:00")


def test_one_per_doc_keeps_the_best_section_and_counts_the_rest(posts: SearchIndex) -> None:
    hits = posts.search("shrink", mode="any", one_per_doc=True)
    assert [(h.doc_id, h.matches) for h in hits] == [("old", 2)]


def test_bodies_are_indexed_without_link_targets(index: SearchIndex) -> None:
    index.upsert_doc_sections("d", [Section(None, 0, [], "[read](https://t.example/abc123) on")])
    assert index.search("abc123", mode="keyword") == []
    assert index.search("read", mode="keyword")[0].snippet == "<mark>read</mark> on"


def test_vector_hits_get_a_snippet(posts: SearchIndex) -> None:
    hit = SearchResult("old", "Teams", ["Predictions for 2025", "Teams"], "", 0.1)
    assert posts.add_snippets("anything", [hit])[0].snippet == "sales teams shrink"


def test_authors_are_counted(posts: SearchIndex) -> None:
    assert posts.authors(SearchFilters())[0] == {
        "author": "Ada Park", "docs": 2, "last_captured": "2026-12-20T09:00:00Z",
    }


def test_delete_doc_forgets_its_info(posts: SearchIndex) -> None:
    posts.delete_doc("other")
    assert posts.doc_info(["other", "new"]).keys() == {"new"}


def test_an_index_from_the_previous_version_is_emptied_for_a_rebuild(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "search.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema_version', '1');
        CREATE VIRTUAL TABLE sections USING fts5(doc_id UNINDEXED, section_path UNINDEXED,
            section_title, section_body, content_hash UNINDEXED);
        CREATE TABLE doc_sections (doc_id TEXT NOT NULL, rowid INTEGER NOT NULL);
        INSERT INTO sections VALUES ('d', '[]', '', 'old text', 'h');
        INSERT INTO doc_sections VALUES ('d', 1);
    """)
    conn.close()
    index = SearchIndex(path)
    assert index.is_empty()
    index.upsert_doc_sections("d", [Section(None, 0, [], "new text")])
    assert index.search("text", mode="keyword")[0].doc_id == "d"


def test_a_doc_saved_before_the_refill_does_not_stop_it(tmp_path: Path) -> None:
    """After an upgrade empties the index, the vault watcher can save one doc
    before the server's first request. The index is then not empty, but the
    server must still refill every other doc."""
    import sqlite3

    store = MarkdownStore(tmp_path / "vault")
    for n in range(3):
        store.create(f"# Post {n}\n\npricing note {n}\n", {"title": f"Post {n}"})
    path = tmp_path / "search.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema_version', '1');
        CREATE VIRTUAL TABLE sections USING fts5(doc_id UNINDEXED, section_path UNINDEXED,
            section_title, section_body, content_hash UNINDEXED);
        CREATE TABLE doc_sections (doc_id TEXT NOT NULL, rowid INTEGER NOT NULL);
    """)
    conn.close()

    watcher = SearchIndex(path)
    watcher.upsert_doc_sections("saved-meanwhile", [Section(None, 0, [], "pricing")])
    server = SearchIndexer(store, SearchIndex(path))
    assert server.bootstrap() == 3
    assert len(watcher.search("pricing", mode="any", one_per_doc=True)) == 4
    assert server.bootstrap() == 0  # refilled once; the next start is a no-op


def test_an_old_index_opened_twice_at_once_is_emptied_once(tmp_path: Path) -> None:
    """The server and the vault watcher open the old index together. The
    second must not empty it again while the first refills it."""
    import sqlite3
    import threading

    from amperstand_core.search import index as index_module

    path = tmp_path / "search.db"
    setup = sqlite3.connect(path)
    setup.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema_version', '1');
        CREATE VIRTUAL TABLE sections USING fts5(doc_id UNINDEXED, section_path UNINDEXED,
            section_title, section_body, content_hash UNINDEXED);
        CREATE TABLE doc_sections (doc_id TEXT NOT NULL, rowid INTEGER NOT NULL);
        CREATE INDEX doc_sections_doc_id ON doc_sections(doc_id);
        CREATE TABLE doc_info (doc_id TEXT PRIMARY KEY, title TEXT, author TEXT,
            author_key TEXT NOT NULL DEFAULT '', type TEXT, source TEXT, captured_at TEXT);
        CREATE INDEX doc_info_captured_at ON doc_info(captured_at);
    """)
    setup.close()

    first = sqlite3.connect(path, isolation_level=None)
    first.execute("BEGIN IMMEDIATE")  # the first process, mid-upgrade
    opened: dict[str, SearchIndex] = {}
    second = threading.Thread(target=lambda: opened.setdefault("index", SearchIndex(path)))
    second.start()
    time.sleep(0.3)
    for table in ("sections", "doc_sections", "doc_info"):
        first.execute(f"DROP TABLE {table}")
    for statement in index_module._INIT_SQL.split(";"):
        if statement.strip():
            first.execute(statement)
    first.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'",
                  (str(index_module.SCHEMA_VERSION),))
    first.execute("INSERT INTO doc_sections VALUES ('refilled', 1)")
    first.execute("COMMIT")
    second.join(timeout=10)
    assert not opened["index"].is_empty()


def test_opening_a_current_index_does_not_wait_for_a_writer(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "search.db"
    SearchIndex(path).close()
    writer = sqlite3.connect(path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")  # the watcher, mid-write
    started = time.monotonic()
    SearchIndex(path).close()
    assert time.monotonic() - started < 1.0
    writer.execute("ROLLBACK")


def test_is_empty_flips_after_first_upsert(index: SearchIndex) -> None:
    assert index.is_empty()
    index.upsert_doc_sections("d", [_section("A", "alpha")])
    assert not index.is_empty()


def test_reset_empties_index(index: SearchIndex) -> None:
    index.upsert_doc_sections("d", [_section("A", "alpha")])
    assert not index.is_empty()
    index.reset()
    assert index.is_empty()


# ── SearchIndexer ────────────────────────────────────────────────────


@pytest.fixture
def store_and_indexer(tmp_path: Path) -> tuple[MarkdownStore, SearchIndexer]:
    idx = SearchIndex(tmp_path / ".store" / "search.db")

    # Late-bound on_change so we can build store first then attach.
    indexer_ref: dict[str, SearchIndexer] = {}

    def on_change(event: ChangeEvent) -> None:
        indexer_ref["x"].handle_change(event)

    store = MarkdownStore(tmp_path / "vault", on_change=on_change)
    indexer = SearchIndexer(store, idx)
    indexer_ref["x"] = indexer
    return store, indexer


def test_create_event_indexes_sections(
    store_and_indexer: tuple[MarkdownStore, SearchIndexer]
) -> None:
    store, indexer = store_and_indexer
    store.create(
        "# Top\n\nalpha bravo\n\n## Sub\n\ncharlie delta\n",
        {"title": "Doc"},
    )
    results = indexer.index.search("charlie")
    assert len(results) == 1
    assert results[0].section_title == "Sub"
    assert results[0].section_path == ["Doc", "Top", "Sub"]


def test_update_event_replaces_sections(
    store_and_indexer: tuple[MarkdownStore, SearchIndexer]
) -> None:
    store, indexer = store_and_indexer
    doc = store.create("# A\n\nalpha\n", {"title": "T"})
    store.update(doc.meta.id, "# A\n\nbravo\n", if_match=doc.meta.content_hash)
    assert indexer.index.search("alpha") == []
    assert len(indexer.index.search("bravo")) == 1


def test_delete_event_removes_sections(
    store_and_indexer: tuple[MarkdownStore, SearchIndexer]
) -> None:
    store, indexer = store_and_indexer
    doc = store.create("# A\n\nalpha\n", {"title": "T"})
    store.delete(doc.meta.id)
    assert indexer.index.search("alpha") == []
    assert indexer.index.is_empty()


def test_indexer_swallows_exceptions(
    store_and_indexer: tuple[MarkdownStore, SearchIndexer],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, indexer = store_and_indexer
    # Force the index to raise by closing it.
    indexer.index.close()
    caplog.set_level(logging.ERROR, logger="amperstand_core.search.indexer")
    # No raise even though the underlying call will fail.
    indexer.handle_change(
        ChangeEvent(
            kind=ChangeKind.CREATED,
            id="anything",
            path="x",
            content_hash="sha256:x",
            occurred_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        )
    )
    assert any("search indexer failed" in rec.message for rec in caplog.records)


def test_bootstrap_no_op_on_populated(
    store_and_indexer: tuple[MarkdownStore, SearchIndexer]
) -> None:
    store, indexer = store_and_indexer
    store.create("# A\n\nalpha\n", {"title": "T"})
    n = indexer.bootstrap(force=False)
    assert n == 0  # already populated, no-op


def test_bootstrap_force_rebuilds(tmp_path: Path) -> None:
    # Create a store with NO indexer wired in, populate it, then attach an
    # indexer afterwards. force=True should rebuild from iter_all().
    store = MarkdownStore(tmp_path / "vault")
    store.create("# A\n\nalpha\n", {"title": "T1"})
    time.sleep(1)
    store.create("# B\n\nbravo\n", {"title": "T2"})

    idx = SearchIndex(tmp_path / ".store" / "search.db")
    indexer = SearchIndexer(store, idx)
    assert idx.is_empty()
    n = indexer.bootstrap(force=True)
    assert n == 2
    assert len(idx.search("alpha")) == 1
    assert len(idx.search("bravo")) == 1
