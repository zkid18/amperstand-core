"""SQLite FTS5 full-text index for vault sections."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Sequence

from amperstand_core.search.errors import NoSearchableWords, SearchError
from amperstand_core.search.filters import DocInfo, SearchFilters
from amperstand_core.search.models import Section, SearchResult
from amperstand_core.search.text import best_passage, query_words, searchable_text

# v2: doc title and author are searchable, bodies are indexed without link
# targets, English words are stemmed, and doc_info holds what filters and
# results need. A version change empties the index; the server refills it from
# the markdown files on its next start.
SCHEMA_VERSION = 2

_META_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
)
"""

# Everything but meta, which says which version they are.
_TABLES = ("sections", "doc_sections", "doc_info")

_INIT_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS sections USING fts5(
    doc_id        UNINDEXED,
    section_path  UNINDEXED,
    section_title,
    section_body,
    content_hash  UNINDEXED,
    doc_title,
    author,
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS doc_sections (
    doc_id TEXT NOT NULL,
    rowid  INTEGER NOT NULL,
    PRIMARY KEY (doc_id, rowid)
);

CREATE INDEX IF NOT EXISTS doc_sections_doc_id ON doc_sections(doc_id);

CREATE TABLE IF NOT EXISTS doc_info (
    doc_id       TEXT PRIMARY KEY,
    title        TEXT,
    author       TEXT,
    author_key   TEXT NOT NULL DEFAULT '',
    type         TEXT,
    source       TEXT,
    captured_at  TEXT
);

CREATE INDEX IF NOT EXISTS doc_info_captured_at ON doc_info(captured_at);
"""

MODES = ("keyword", "any", "substring", "fts")


class SearchIndex:
    """SQLite FTS5 index over heading-bounded markdown sections."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the tables, or empty an index from another version for a
        rebuild.

        The version check and the upgrade run in one write transaction: when
        the server and the vault watcher open an old index at the same moment,
        the second waits and then finds it upgraded, rather than emptying it
        again while the first refills it.
        """
        conn = self._conn
        if self._is_current():
            return  # the common open: nothing to write, so no write lock
        previous, conn.isolation_level = conn.isolation_level, None
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(_META_SQL)
                existing = conn.execute(
                    "SELECT value FROM meta WHERE key='schema_version'"
                ).fetchone()
                emptied = existing is not None and int(existing[0]) != SCHEMA_VERSION
                if emptied:
                    for table in _TABLES:
                        conn.execute(f"DROP TABLE IF EXISTS {table}")
                    existing = None
                for statement in _INIT_SQL.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                if emptied:
                    # A doc saved before the refill runs makes the index
                    # non-empty; this says it still needs every other doc.
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES('needs_refill', '1')"
                    )
                if existing is None:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
                        (str(SCHEMA_VERSION),),
                    )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.isolation_level = previous

    # ── writes ──────────────────────────────────────────────────────

    def upsert_doc_sections(
        self, doc_id: str, sections: list[Section], info: DocInfo | None = None
    ) -> None:
        """Replace all sections for this doc atomically.

        `info` carries the doc's title, author, type and date. Without it the
        doc is still searchable by its text, but no filter can match it.
        """
        info = info or DocInfo(doc_id)
        with self._conn:
            self._conn.execute(
                "DELETE FROM sections WHERE rowid IN ("
                "  SELECT rowid FROM doc_sections WHERE doc_id = ?"
                ")",
                (doc_id,),
            )
            self._conn.execute("DELETE FROM doc_sections WHERE doc_id = ?", (doc_id,))
            self._conn.execute(
                "INSERT OR REPLACE INTO doc_info "
                "(doc_id, title, author, author_key, type, source, captured_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc_id, info.title, info.author, info.author_key, info.type,
                 info.source, info.captured_at),
            )
            for section in sections:
                content_hash = _hash_section(section)
                cur = self._conn.execute(
                    "INSERT INTO sections "
                    "(doc_id, section_path, section_title, section_body, content_hash, "
                    " doc_title, author) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc_id,
                        json.dumps(section.path, ensure_ascii=False),
                        section.title or "",
                        searchable_text(section.body),
                        content_hash,
                        info.title or "",
                        info.author or "",
                    ),
                )
                self._conn.execute(
                    "INSERT INTO doc_sections(doc_id, rowid) VALUES (?, ?)",
                    (doc_id, cur.lastrowid),
                )

    def delete_doc(self, doc_id: str) -> None:
        with self._conn:
            self._conn.execute(
                "DELETE FROM sections WHERE rowid IN ("
                "  SELECT rowid FROM doc_sections WHERE doc_id = ?"
                ")",
                (doc_id,),
            )
            self._conn.execute("DELETE FROM doc_sections WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM doc_info WHERE doc_id = ?", (doc_id,))

    # ── reads ───────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        mode: str = "fts",
        filters: SearchFilters | None = None,
        one_per_doc: bool = False,
        snippets: bool = True,
    ) -> list[SearchResult]:
        """Best-matching sections, or with `one_per_doc` the best section of
        each doc. `limit` counts what is returned: sections, or docs with
        `one_per_doc`, each with `matches` set to its number of matching
        sections.

        `snippets=False` skips the slow part; `add_snippets` fills them in for
        the hits that are actually shown.
        """
        if not query or not query.strip():
            raise SearchError("query cannot be empty")
        if mode not in MODES:
            raise SearchError(f"unknown mode: {mode!r}")
        if not 1 <= limit <= 1000:
            raise SearchError("limit out of range (1..1000)")

        match_query = _build_match(query, mode)
        if not one_per_doc:
            # The doc title and author are on every section of a doc. Where
            # each section is a result of its own, matching them would let
            # one doc fill the page, so only the section's heading and text
            # count.
            match_query = f"{{section_title section_body}} : ({match_query})"
        # bm25 weights are positional, one per column INCLUDING UNINDEXED
        # ones (their weight is ignored but the slot is needed): doc_id,
        # section_path, section_title, section_body, content_hash, doc_title,
        # author. A heading hit counts 5x so that an essay titled "how to make
        # wealth" beats an email that repeats the words.
        condition, params = "", []
        if filters:
            where, params = filters.where()
            condition = f"AND doc_id IN (SELECT doc_id FROM doc_info WHERE {where}) "
        matching = (
            "SELECT rowid AS rid, doc_id, section_path, section_title, "
            "       bm25(sections, 0.0, 0.0, 5.0, 1.0, 0.0, 3.0, 2.0) AS score "
            "FROM sections "
            f"WHERE sections MATCH ? {condition}"
        )
        if one_per_doc:
            # Group before the LIMIT, so `limit` docs come back however many
            # sections each one has. bm25() only works in the FTS query
            # itself, hence the materialized CTE.
            sql = (
                f"WITH hits AS MATERIALIZED ({matching}) "
                "SELECT rid, doc_id, section_path, section_title, score, n FROM ("
                "  SELECT *, row_number() OVER (PARTITION BY doc_id ORDER BY score, rid) AS rn,"
                "         count(*) OVER (PARTITION BY doc_id) AS n FROM hits"
                ") WHERE rn = 1 ORDER BY score, rid LIMIT ?"
            )
        else:
            sql = f"{matching}ORDER BY score, rid LIMIT ?"
        try:
            rows = self._conn.execute(sql, (match_query, *params, limit)).fetchall()
        except sqlite3.OperationalError as exc:
            raise SearchError(f"invalid query: {exc}") from exc

        results = [
            SearchResult(
                doc_id=doc_id,
                section_title=title or None,
                section_path=_load_path(path_json),
                snippet="",
                score=float(score),
                matches=n[0] if n else 1,
                rowid=rowid,
            )
            for rowid, doc_id, path_json, title, score, *n in rows
        ]
        return self.add_snippets(query, results, mode=mode) if snippets else results

    def add_snippets(
        self, query: str, hits: Sequence[SearchResult], *, mode: str = "any"
    ) -> list[SearchResult]:
        """Give each hit without a snippet one: FTS hits with <mark>…</mark>
        around the words that matched, vector hits the passage of their
        section that is closest to the query."""
        words = query_words(query)
        marked: dict[int, str] = {}
        rowids = [h.rowid for h in hits if h.rowid is not None and not h.snippet]
        if rowids:
            marked = dict(self._conn.execute(
                "SELECT rowid, snippet(sections, 3, '<mark>', '</mark>', '…', 32) "
                "FROM sections WHERE sections MATCH ? "
                f"AND rowid IN ({','.join('?' * len(rowids))})",
                (_build_match(query, mode), *rowids),
            ).fetchall())
        out: list[SearchResult] = []
        for h in hits:
            snippet = h.snippet or marked.get(h.rowid, "") if h.rowid is not None else h.snippet
            if not snippet.strip():
                snippet = best_passage(self._section_body(h), words)
            out.append(replace(h, snippet=snippet))
        return out

    def _section_body(self, hit: SearchResult) -> str:
        rows = self._conn.execute(
            "SELECT s.section_path, s.section_body FROM doc_sections d "
            "JOIN sections s ON s.rowid = d.rowid WHERE d.doc_id = ? ORDER BY d.rowid",
            (hit.doc_id,),
        ).fetchall()
        for path_json, body in rows:
            if _load_path(path_json) == hit.section_path and body.strip():
                return body
        # The section is only a heading (a newsletter's title, say): look for
        # the words in the rest of the doc.
        return "\n".join(body for _, body in rows)

    def doc_info(self, doc_ids: Iterable[str]) -> dict[str, DocInfo]:
        """Title, author, type and date for each known doc_id."""
        ids = list(dict.fromkeys(doc_ids))
        if not ids:
            return {}
        rows = self._conn.execute(
            "SELECT doc_id, title, author, type, source, captured_at, author_key "
            "FROM doc_info WHERE doc_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        ).fetchall()
        return {r[0]: DocInfo(*r) for r in rows}

    def matching_doc_ids(self, filters: SearchFilters) -> list[str]:
        """Every doc a filter lets through, for the indexes that can't see
        doc_info themselves."""
        where, params = filters.where()
        return [r[0] for r in self._conn.execute(
            f"SELECT doc_id FROM doc_info WHERE {where}", params
        )]

    def authors(self, filters: SearchFilters, *, limit: int = 100) -> list[dict]:
        """Who is in the vault: name, number of docs, date of the newest."""
        where, params = filters.where()
        rows = self._conn.execute(
            "SELECT author, COUNT(*), MAX(captured_at) FROM doc_info "
            f"WHERE author IS NOT NULL AND {where} "
            "GROUP BY author ORDER BY COUNT(*) DESC, author LIMIT ?",
            (*params, limit),
        ).fetchall()
        return [{"author": a, "docs": n, "last_captured": last} for a, n, last in rows]

    def is_empty(self) -> bool:
        row = self._conn.execute("SELECT COUNT(*) FROM doc_sections").fetchone()
        return (row[0] if row else 0) == 0

    def needs_refill(self) -> bool:
        """True from emptying an index of another version until a full
        refill finishes."""
        return self._conn.execute(
            "SELECT 1 FROM meta WHERE key='needs_refill'"
        ).fetchone() is not None

    def mark_refilled(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM meta WHERE key='needs_refill'")

    def schema_version(self) -> int:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
        return int(row[0]) if row else 0

    def _is_current(self) -> bool:
        try:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key='schema_version'"
            ).fetchone()
        except sqlite3.OperationalError:
            return False  # no meta table: a new file
        present = {name for (name,) in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE name IN (?, ?, ?)", _TABLES)}
        return row is not None and int(row[0]) == SCHEMA_VERSION and present == set(_TABLES)

    def reset(self) -> None:
        with self._conn:
            for table in (*_TABLES, "meta"):
                self._conn.execute(f"DROP TABLE IF EXISTS {table}")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()


# ── helpers ─────────────────────────────────────────────────────────


def _hash_section(section: Section) -> str:
    h = hashlib.sha256()
    h.update((section.title or "").encode("utf-8"))
    h.update(b"\x00")
    h.update(section.body.encode("utf-8"))
    return f"sha256:{h.hexdigest()}"


def _load_path(path_json: str | None) -> list[str]:
    try:
        return json.loads(path_json) if path_json else []
    except json.JSONDecodeError:
        return []


def best_per_doc(hits: Iterable[SearchResult]) -> list[SearchResult]:
    """Keep each doc's first (best) hit, in order, and count its others."""
    counts: dict[str, int] = {}
    first: dict[str, SearchResult] = {}
    for h in hits:
        counts[h.doc_id] = counts.get(h.doc_id, 0) + h.matches
        first.setdefault(h.doc_id, h)
    return [replace(h, matches=counts[h.doc_id]) for h in first.values()]


_STOPWORDS = frozenset({
    "a", "an", "and", "or", "the", "of", "in", "on", "at", "to", "for", "is",
    "are", "be", "with", "as", "by", "from", "this", "that", "it", "i", "you",
    "my", "me", "we", "our", "your", "what", "when", "where", "which", "who",
    "why", "how", "will", "would", "do", "does", "did", "about", "not",
})

# `"a phrase"` or a word, each with an optional leading minus.
_TERM_RE = re.compile(r'(-?)(?:"([^"]*)"|(\S+))')
_CURLY_QUOTES = str.maketrans("“”„«»", '"""""')


def _quote(text: str) -> str | None:
    """`text` as an FTS5 string, or None if there is nothing to match.

    Inside a quoted string FTS5 has no operators, so no punctuation a person
    types can break the query: "Anna's" matches the words anna, s in a row,
    "go-to-market" matches go, to, market in a row.
    """
    text = text.replace('"', " ").strip()
    return f'"{text}"' if re.search(r"\w", text) else None


def _build_match(query: str, mode: str) -> str:
    query = query.strip()
    if mode == "fts":
        # Power-user mode — pass through verbatim, supports `foo OR bar`,
        # `"phrase"`, `prefix*`, etc.
        return query

    if mode == "keyword":
        return _keyword_match(query)

    # Split on whitespace AND on hyphens, so each part of "go-to-market" is a
    # word of its own.
    terms = [q for t in re.split(r"[\s\-‐-―]+", query) if (q := _quote(t))]
    if not terms:
        raise NoSearchableWords("query has no usable tokens")
    if mode == "any":
        # OR-join every non-stopword token; bm25 ranks. Stopwords are only
        # dropped when something else is left.
        terms = [t for t in terms if t.strip('"').lower() not in _STOPWORDS] or terms
        return " OR ".join(terms)
    return " ".join(terms)  # substring: every token, taken literally


def _keyword_match(query: str) -> str:
    """Search-box syntax: every word must be in the section, "phrases" match in
    order, -word excludes, OR between terms widens, word* matches a prefix."""
    groups: list[list[str]] = [[]]
    excluded: list[str] = []
    join_next = False
    for minus, phrase, word in _TERM_RE.findall(query.translate(_CURLY_QUOTES)):
        if word == "OR" and not minus and groups[-1]:
            join_next = True
            continue
        term = _quote(phrase or word)
        if term is None:
            continue
        if word.endswith("*") and len(word) > 1:
            term += "*"
        if minus:
            excluded.append(term)
        elif join_next:
            groups[-1].append(term)
        elif groups[-1]:
            groups.append([term])
        else:
            groups[-1].append(term)
        join_next = False
    if not groups[0]:
        raise NoSearchableWords("query has no words to look for")
    match = " AND ".join(g[0] if len(g) == 1 else f"({' OR '.join(g)})" for g in groups)
    return f"({match}) NOT ({' OR '.join(excluded)})" if excluded else match


def iter_doc_ids(index: SearchIndex) -> Iterable[str]:
    """Distinct doc_ids currently in the index. Useful for diagnostics."""
    cur = index._conn.execute("SELECT DISTINCT doc_id FROM doc_sections")
    for row in cur.fetchall():
        yield row[0]
