"""Pydantic request/response models for the vault API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class CreateDocRequest(BaseModel):
    body: str
    frontmatter: dict[str, Any] | None = None


class UpdateDocRequest(BaseModel):
    body: str
    frontmatter: dict[str, Any] | None = None


class DocMetaResponse(BaseModel):
    """Identity + metadata of a doc.

    Schema unification note: PKM v2 friction inventory flagged drift between
    the on-disk frontmatter (which uses Obsidian-friendly short names
    `type`/`captured`/`updated` — Dataview reads from these) and the JSON
    response (which historically used Pydantic-style `content_type`/
    `captured_at`/`updated_at`). Both name sets are now emitted with
    identical values so callers can pick whichever fits. The on-disk names
    are the canonical / preferred ones for new code; the *_at variants are
    retained for backward compat and will likely stay forever — they're
    cheap.
    """

    id: str
    path: str
    title: str | None = None
    source: str | None = None
    # Canonical (matches on-disk frontmatter / Obsidian's Dataview style).
    type: str | None = None
    captured: datetime
    updated: datetime
    # Legacy snake-case-at names. Same values as the canonical fields above.
    content_type: str | None = None
    captured_at: datetime
    updated_at: datetime
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    content_hash: str
    body_hash: str | None = None


class DocResponse(DocMetaResponse):
    body: str


class AssetResponse(BaseModel):
    """Returned after attaching an asset to a doc."""

    doc_id: str
    link: str  # markdown-relative link to embed in the doc body


class ListResponse(BaseModel):
    items: list[DocMetaResponse]
    next_cursor: str | None = None


# The deepest result a search can page to is MAX_OFFSET + MAX_LIMIT.
MAX_LIMIT = 100
MAX_OFFSET = 500


class SearchOptions(BaseModel):
    """What every search endpoint accepts besides the query itself."""

    q: str
    limit: int = Field(default=20, ge=1, le=MAX_LIMIT)
    offset: int = Field(
        default=0, ge=0, le=MAX_OFFSET, description="Results to skip, for the next page."
    )
    since: str | None = Field(
        default=None,
        description="Only docs captured on or after this date (YYYY-MM-DD, from midnight UTC) or "
        "ISO 8601 date-time. A newsletter counts from when it was sent.",
    )
    until: str | None = Field(
        default=None,
        description="Only docs captured up to this date, that whole UTC day included, or this "
        "date-time.",
    )
    author: str | list[str] | None = Field(
        default=None,
        description="Author name or sender address. Each word matches the start of a word "
        "('ann' finds Ann, not Joanne). Case and accents don't matter. A list matches any of its names.",
    )
    type: str | list[str] | None = Field(
        default=None, description="Doc type, e.g. newsletter, article, video. A list matches any."
    )
    group_by: Literal["section", "doc"] = Field(
        default="section",
        description="'section': each section is a result, matched on its own heading and text. "
        "'doc': one result per doc, its best section, with the doc's title and author searched "
        "too and `matches` saying how many of its sections matched.",
    )
    prefer_recent: bool = Field(
        default=False,
        description="Let newer docs move up among the best matches. Relevance still leads.",
    )


class SearchRequest(SearchOptions):
    # `any`        — OR-joins every word, BM25 ranks. Friendliest UX.
    # `keyword`    — what a search box does: every word must match, "phrases",
    #                -exclude, OR, prefix*. Any punctuation is safe. When no
    #                section has every word, answers with `any` and says so
    #                in meta.warnings.
    # `fts`        — power-user, passes the query verbatim to FTS5 (AND
    #                default, `foo OR bar`, `"phrase"`, `prefix*`, NEAR). A
    #                query FTS5 can't parse is answered as `keyword`, with a
    #                warning.
    # `substring`  — every token treated as a literal phrase (no operators).
    # `semantic`   — embed the query, KNN over section vectors. Catches
    #                conceptual matches keywords miss; needs OPENAI_API_KEY
    #                + a populated vec_index (run `amperstand-admin vec-rebuild`).
    # `hybrid`     — combine FTS BM25 and semantic via reciprocal rank
    #                fusion. Best general-purpose mode when both indexes
    #                are available.
    mode: str = Field(default="any", pattern=r"^(any|keyword|fts|substring|semantic|hybrid)$")


class SearchHit(BaseModel):
    doc_id: str
    section_title: str | None = None
    section_path: list[str] = Field(default_factory=list)
    snippet: str
    score: float
    # The doc the section belongs to, so a hit can be judged without opening it.
    title: str | None = None
    author: str | None = None
    type: str | None = None
    source: str | None = None
    captured_at: datetime | None = None
    matches: int = 1


class SearchMeta(BaseModel):
    """How a search was actually answered — so a caller can tell a real
    hybrid result from a BM25 fallback or an un-reranked list."""

    mode: str
    embed_provider: str | None = None
    embed_model: str | None = None
    rerank_requested: bool = False
    rerank_applied: bool = False
    rerank_kind: str | None = None
    # "bm25" when vectors were unavailable and the caller opted in with
    # allow_bm25_fallback — never set silently.
    fallback: str | None = None
    warnings: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    results: list[SearchHit] = Field(default_factory=list)
    meta: SearchMeta | None = None
    has_more: bool = False
    # The options that shaped this answer. Older servers ignore fields they
    # don't know, so a client that sent a filter can check here that it was used.
    applied: dict[str, Any] = Field(default_factory=dict)


class AuthorSummary(BaseModel):
    author: str
    docs: int
    last_captured: datetime | None = None


class AuthorsResponse(BaseModel):
    items: list[AuthorSummary]


class SemanticSearchRequest(SearchOptions):
    """Dedicated body for POST /vault/search/semantic — same as a SearchRequest
    with mode pinned to semantic (no mode field, fewer ways to misuse)."""


class HybridSearchRequest(SearchOptions):
    """Dedicated body for POST /vault/search/hybrid."""

    rerank: bool = Field(
        default=False,
        description=(
            "Adds an LLM re-rank stage after RRF fusion. Expands the candidate "
            "pool, asks gpt-4o-mini to score relevance, returns top `limit` by "
            "LLM judgement. +1-2s latency, ~$0.001/query. Server-wide kill "
            "switch: AMPERSTAND_RERANK_ENABLED=0."
        ),
    )
    allow_bm25_fallback: bool = Field(
        default=False,
        description=(
            "Explicit opt-in: when the embedding provider is down (or no "
            "vector index is configured) answer with BM25-only results and "
            "meta.fallback='bm25' instead of a 503. Off by default so a "
            "hybrid request never silently degrades."
        ),
    )
