"""FastAPI router exposing the markdown vault over HTTP."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse

from amperstand_core.embeddings import EmbeddingError
from amperstand_core.search import (
    BaseReranker,
    IndexSignatureMismatch,
    NoSearchableWords,
    RerankError,
    SearchError,
    SearchFilters,
    SearchIndexer,
    SearchResult,
    VectorIndexer,
)
from amperstand_core.search.rerank import RerankCache, section_body_lookup
from amperstand_core.classifier_feedback import record_delete_as_skip
from amperstand_core.store.lift import lift_front_matter
from amperstand_core.store import (
    Conflict,
    DocMeta,
    MarkdownStore,
    NotFound,
    StoreError,
)

from amperstand_core.server.vault_api.auth import require_api_key
from amperstand_core.server.vault_api.schemas import (
    AssetResponse,
    MAX_LIMIT,
    MAX_OFFSET,
    AuthorsResponse,
    CreateDocRequest,
    DocMetaResponse,
    DocResponse,
    HybridSearchRequest,
    ListResponse,
    SearchHit,
    SearchMeta,
    SearchOptions,
    SearchRequest,
    SearchResponse,
    SemanticSearchRequest,
    UpdateDocRequest,
)
from amperstand_core.server.vault_api.store_factory import (
    get_indexer,
    get_reranker,
    get_store,
    get_vec_indexer,
    get_vec_unavailable_reason,
)

router = APIRouter(
    prefix="/vault",
    tags=["vault"],
    dependencies=[Depends(require_api_key)],
)


def _meta_to_response(meta: DocMeta) -> DocMetaResponse:
    return DocMetaResponse(
        id=meta.id,
        path=meta.path,
        title=meta.title,
        source=meta.source,
        # Dual-emit: canonical on-disk names + legacy snake_case_at aliases.
        # See DocMetaResponse docstring — closes PKM v2 schema-drift item.
        type=meta.content_type,
        captured=meta.captured_at,
        updated=meta.updated_at,
        content_type=meta.content_type,
        captured_at=meta.captured_at,
        updated_at=meta.updated_at,
        tags=list(meta.tags),
        extra=dict(meta.extra),
        content_hash=meta.content_hash,
        body_hash=getattr(meta, "body_hash", None),
    )


def _doc_to_response(doc) -> DocResponse:
    base = _meta_to_response(doc.meta)
    return DocResponse(**base.model_dump(), body=doc.body)


def _store_dep() -> MarkdownStore:
    return get_store()


def _indexer_dep() -> SearchIndexer:
    return get_indexer()


def _vec_indexer_dep() -> VectorIndexer | None:
    return get_vec_indexer()


def _reranker_dep() -> BaseReranker:
    return get_reranker()


# ── provider failure → explicit 503s ───────────────────────────────
#
# Before providers were pluggable an embedding failure escaped as a bare
# 500 (the 2026-10-24 outage: OpenAI balance at zero → 14s of retries →
# "Internal Server Error" with the cause only in the journal). Every
# provider problem now maps to a 503 whose detail names the provider and
# the cause, and hybrid search degrades to BM25 only when the caller asks.


def _embedding_unavailable(exc: EmbeddingError, vec: VectorIndexer) -> HTTPException:
    sig = vec.embedder.signature
    return HTTPException(
        status_code=503,
        detail={
            "error": "embedding_provider_unavailable",
            "provider": sig.provider,
            "model": sig.model,
            "detail": str(exc),
        },
    )


def _index_mismatch(exc: IndexSignatureMismatch) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={
            "error": "vec_index_model_mismatch",
            "index": exc.stored.as_dict(),
            "configured": exc.configured.as_dict(),
            "detail": str(exc),
        },
    )


def _embed_query(vec: VectorIndexer, q: str) -> list[float]:
    """Embed a query with the configured provider, or raise a 503 that says
    exactly what is wrong (provider down / index built by another model)."""
    try:
        vec.index.check_signature()
        return vec.embedder.embed(q)
    except IndexSignatureMismatch as exc:
        raise _index_mismatch(exc)
    except EmbeddingError as exc:
        raise _embedding_unavailable(exc, vec)


def _vec_meta(vec: VectorIndexer | None, mode: str, **kw) -> SearchMeta:
    sig = vec.embedder.signature if vec is not None else None
    return SearchMeta(
        mode=mode,
        embed_provider=sig.provider if sig else None,
        embed_model=sig.model if sig else None,
        **kw,
    )


def _make_body_lookup(store: MarkdownStore):
    """Section bodies for the passages rerank scores (memoized per request)."""
    return section_body_lookup(store)


# Results (sections, or docs with group_by=doc) read from each index before
# they are fused and cut to a page: deep enough for the last page a request
# can ask for, plus one to tell whether there is more. The same depth for
# every page, so page 2 continues page 1. Reading is cheap; snippets and
# reranking, which aren't, only touch what is returned.
_POOL = MAX_OFFSET + MAX_LIMIT + 1

# How far down the ranking a new doc can be and still be moved up by
# prefer_recent. At 50, the newest doc can at most draw level with the best
# match, never pass it from the bottom of the list.
_RECENT_WINDOW = 50

_RRF_K = 60

# Each page of a reranked search reranks the same candidates; this keeps the
# scores for a few minutes, so paging is fast and keeps one order.
_rerank_cache = RerankCache(ttl_s=300.0)


def _rrf_fuse(
    fts_hits: list[SearchResult],
    vec_hits: list[SearchResult],
    *,
    k: int = _RRF_K,
    limit: int = 20,
    by_doc: bool = False,
) -> list[SearchResult]:
    """Reciprocal Rank Fusion of two ranked result lists.

    Standard RRF: score(item) = Σ 1 / (k + rank_i). k=60 from the original
    Cormack et al. paper. Dedupes by (doc_id, section_path) so the same
    section appearing in both lists doesn't double-count. With `by_doc` the
    lists hold one hit per doc and a doc is credited for both, even when
    keywords and meaning point at different sections of it.

    The returned hits keep the FTS side when available: its snippet can
    highlight the words that matched.
    """
    by_key: dict[object, dict] = {}

    def _key(r: SearchResult) -> object:
        return r.doc_id if by_doc else (r.doc_id, tuple(r.section_path))

    for hits in (fts_hits, vec_hits):
        for rank, hit in enumerate(hits):
            entry = by_key.setdefault(_key(hit), {"hit": hit, "score": 0.0, "matches": 0})
            entry["score"] += 1.0 / (k + rank + 1)
            entry["matches"] = max(entry["matches"], hit.matches)

    fused = sorted(by_key.values(), key=lambda e: -e["score"])
    # A normalized fusion score (negative so "lower=better" mirrors BM25)
    return [
        replace(e["hit"], score=-e["score"], matches=e["matches"]) for e in fused[:limit]
    ]


def _favor_recent(hits: list[SearchResult], indexer: SearchIndexer) -> list[SearchResult]:
    """Fuse the order of the best matches with their order by date."""
    head = hits[:_RECENT_WINDOW]
    info = indexer.index.doc_info(h.doc_id for h in head)
    dates = {h.doc_id: (info[h.doc_id].captured_at or "") if h.doc_id in info else "" for h in head}
    newest_first = sorted(set(dates.values()), reverse=True)
    age_rank = {d: i for i, d in enumerate(newest_first)}
    scored = [
        1.0 / (_RRF_K + rank + 1)
        + 1.0 / (_RRF_K + age_rank[dates[h.doc_id]] + 1)
        for rank, h in enumerate(head)
    ]
    # A tie goes to the newer doc.
    order = sorted(range(len(head)), key=lambda i: (-scored[i], age_rank[dates[head[i].doc_id]]))
    return [replace(head[i], score=-scored[i]) for i in order] + hits[_RECENT_WINDOW:]


def _filters(payload: SearchOptions) -> SearchFilters:
    try:
        return SearchFilters.build(
            since=payload.since, until=payload.until, author=payload.author, type=payload.type
        )
    except SearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _vector_hits(
    vec: VectorIndexer, qvec: list[float], filters: SearchFilters, indexer: SearchIndexer,
    *, by_doc: bool,
) -> list[SearchResult]:
    doc_ids = indexer.index.matching_doc_ids(filters) if filters else None
    if doc_ids == []:
        return []
    if by_doc:
        return vec.index.nearest_docs(qvec, limit=_POOL, doc_ids=doc_ids)
    return vec.index.search(qvec, limit=_POOL, doc_ids=doc_ids)


def _respond(
    payload: SearchOptions,
    hits: list[SearchResult],
    meta: SearchMeta,
    indexer: SearchIndexer,
    *,
    fts_mode: str = "any",
) -> SearchResponse:
    """Cut a ranked list to the page asked for and describe each hit."""
    if payload.prefer_recent:
        hits = _favor_recent(hits, indexer)
    end = payload.offset + payload.limit
    page = indexer.index.add_snippets(payload.q, hits[payload.offset:end], mode=fts_mode)
    options = payload.model_dump(
        include={"since", "until", "author", "type", "group_by", "prefer_recent", "offset"},
        exclude_none=True,
    )
    return SearchResponse(
        results=_to_hits(page, indexer), meta=meta, has_more=len(hits) > end, applied=options
    )


_NO_WORDS = "the query has no words to look for by keyword"


def _fts_side(indexer: SearchIndexer, q: str, warnings: list[str], **kw) -> list[SearchResult]:
    """The keyword half of a hybrid search: empty, with a warning, when the
    query has no word to look for, so the vectors still answer it."""
    try:
        return indexer.index.search(q, mode="any", **kw)
    except NoSearchableWords:
        warnings.append(f"{_NO_WORDS}; only the vector index can match it")
        return []


def _keyword_hits(
    q: str, mode: str, indexer: SearchIndexer, meta: SearchMeta, **kw
) -> tuple[list[SearchResult], str]:
    """FTS hits and the mode that found them. `keyword` widens to any-word
    when nothing has every word; `fts` falls back to `keyword` on a query FTS5
    can't parse; a query with no word to look for finds nothing. Each says so
    in `meta.warnings`."""
    try:
        return _keyword_hits_or_raise(q, mode, indexer, meta, **kw)
    except NoSearchableWords:
        meta.warnings.append(_NO_WORDS)
        return [], mode


def _keyword_hits_or_raise(
    q: str, mode: str, indexer: SearchIndexer, meta: SearchMeta, **kw
) -> tuple[list[SearchResult], str]:
    search_index = indexer.index
    if mode == "fts":
        try:
            return search_index.search(q, mode="fts", **kw), "fts"
        except SearchError as exc:
            if not q.strip():
                raise
            meta.warnings.append(f"{exc}; searched for the words instead")
            mode = "keyword"
    hits = search_index.search(q, mode=mode, **kw)
    if not hits and mode == "keyword":
        hits = search_index.search(q, mode="any", **kw)
        if hits:
            meta.warnings.append("nothing has every word; showing the closest matches")
            return hits, "any"
    return hits, mode


@router.get("", response_model=ListResponse)
def list_docs(
    store: Annotated[MarkdownStore, Depends(_store_dep)],
    indexer: Annotated[SearchIndexer, Depends(_indexer_dep)],
    since: datetime | None = Query(default=None, description="Changed at or after this time."),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    order: str = Query(default="updated", pattern="^(updated|captured)$"),
    captured_since: str | None = Query(default=None, description="Captured on or after this date."),
    captured_until: str | None = Query(default=None, description="Captured up to and including this date."),
    author: list[str] | None = Query(default=None, description="Author or sender; repeat for several."),
    type: list[str] | None = Query(default=None, description="Doc type; repeat for several."),
) -> ListResponse:
    try:
        filters = SearchFilters.build(
            since=captured_since, until=captured_until, author=author, type=type
        )
        ids = indexer.index.matching_doc_ids(filters) if filters else None
        page = store.list(since=since, cursor=cursor, limit=limit, order=order, ids=ids)
    except (StoreError, SearchError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return ListResponse(
        items=[_meta_to_response(m) for m in page.items],
        next_cursor=page.next_cursor,
    )


@router.post("", response_model=DocResponse, status_code=201)
def create_doc(
    payload: CreateDocRequest,
    response: Response,
    store: Annotated[MarkdownStore, Depends(_store_dep)],
) -> DocResponse:
    doc = store.create(*lift_front_matter(payload.body, payload.frontmatter or {}))
    response.headers["ETag"] = doc.meta.content_hash
    return _doc_to_response(doc)


@router.get("/authors", response_model=AuthorsResponse)
def list_authors(
    indexer: Annotated[SearchIndexer, Depends(_indexer_dep)],
    since: str | None = Query(default=None, description="Count docs captured on or after this date."),
    until: str | None = Query(default=None, description="Count docs captured up to this date."),
    type: list[str] | None = Query(default=None, description="Doc type; repeat for several."),
    limit: int = Query(default=100, ge=1, le=1000),
) -> AuthorsResponse:
    """Who the vault holds, most docs first — the names the `author` filter takes."""
    try:
        filters = SearchFilters.build(since=since, until=until, type=type)
    except SearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return AuthorsResponse(items=indexer.index.authors(filters, limit=limit))


# Upper bound on a single asset upload (bytes). Telegram photos are well
# under this; documents can be larger but we cap to avoid filling the disk.
_MAX_ASSET_BYTES = 50 * 1024 * 1024


@router.post("/{doc_id}/assets/{filename}", response_model=AssetResponse, status_code=201)
async def add_asset(
    doc_id: str,
    filename: str,
    request: Request,
    store: Annotated[MarkdownStore, Depends(_store_dep)],
) -> AssetResponse:
    """Attach a binary asset (image/file) to a doc.

    The raw bytes are the request body (no multipart — keeps the dep
    surface small). Returns the markdown-relative link to embed in the
    doc body, e.g. `./{id}-slug/photo-01.jpg`.
    """
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="empty asset body")
    if len(data) > _MAX_ASSET_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"asset too large ({len(data)} bytes > {_MAX_ASSET_BYTES})",
        )
    try:
        link = store.add_asset(doc_id, filename, data)
    except NotFound:
        raise HTTPException(status_code=404, detail="doc not found")
    except StoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return AssetResponse(doc_id=doc_id, link=link)


@router.get("/{doc_id}/assets/{filename}")
def get_asset(
    doc_id: str,
    filename: str,
    store: Annotated[MarkdownStore, Depends(_store_dep)],
) -> FileResponse:
    """Serve a doc's asset bytes (so the web UI can render embedded images)."""
    try:
        path = store.get_asset_path(doc_id, filename)
    except NotFound:
        raise HTTPException(status_code=404, detail="asset not found")
    return FileResponse(path)


@router.post("/search", response_model=SearchResponse)
def search(
    payload: SearchRequest,
    indexer: Annotated[SearchIndexer, Depends(_indexer_dep)],
    vec: Annotated[VectorIndexer | None, Depends(_vec_indexer_dep)],
) -> SearchResponse:
    mode = payload.mode
    filters = _filters(payload)
    by_doc = payload.group_by == "doc"
    kw = {"limit": _POOL, "filters": filters, "one_per_doc": by_doc, "snippets": False}
    meta = _vec_meta(vec if mode in ("semantic", "hybrid") else None, mode)
    fts_mode = "any"
    try:
        if mode in ("any", "keyword", "fts", "substring"):
            hits, fts_mode = _keyword_hits(payload.q, mode, indexer, meta, **kw)
        elif mode == "semantic":
            v = _require_vec(vec, feature="semantic_search")
            qvec = _embed_query(v, payload.q)
            hits = _vector_hits(v, qvec, filters, indexer, by_doc=by_doc)
        elif mode == "hybrid":
            if vec is None:
                # Legacy endpoint: hybrid degrades to FTS rather than 503-ing,
                # but says so in meta (fallback="bm25"). The dedicated
                # /search/hybrid endpoint requires an explicit opt-in.
                meta = _vec_meta(
                    None, "hybrid", fallback="bm25",
                    warnings=[f"vector index unavailable: {get_vec_unavailable_reason()}"],
                )
            hits = _fts_side(indexer, payload.q, meta.warnings, **kw)
            if vec is not None:
                qvec = _embed_query(vec, payload.q)
                vec_hits = _vector_hits(vec, qvec, filters, indexer, by_doc=by_doc)
                hits = _rrf_fuse(hits, vec_hits, limit=_POOL, by_doc=by_doc)
        else:
            raise HTTPException(status_code=400, detail=f"unknown mode: {mode!r}")
        return _respond(payload, hits, meta, indexer, fts_mode=fts_mode)
    except SearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"search failed: {exc}")


def _require_vec(vec: VectorIndexer | None, feature: str = "semantic_search") -> VectorIndexer:
    if vec is None:
        reason = get_vec_unavailable_reason() or "no embedding provider configured"
        # Keep the historical error code for the historical cause (no
        # OpenAI key with the default provider); everything else is a
        # generic "not available" with the actual reason attached.
        needs_key = "OPENAI_API_KEY" in reason
        raise HTTPException(
            status_code=503,
            detail={
                "error": "feature_requires_openai_key" if needs_key else "vector_index_unavailable",
                "feature": feature,
                "reason": reason,
                "detail": (
                    "Semantic search is disabled. Set OPENAI_API_KEY on the "
                    "server and run `amperstand-admin vec-rebuild` to populate "
                    "the vector index."
                    if needs_key else
                    f"Semantic search is disabled: {reason}. Configure "
                    "AMPERSTAND_EMBED_* on the server and run "
                    "`amperstand-admin vec-rebuild` to populate the vector index."
                ),
            },
        )
    return vec


def _to_hits(results: list[SearchResult], indexer: SearchIndexer) -> list[SearchHit]:
    info = indexer.index.doc_info(r.doc_id for r in results)
    out = []
    for r in results:
        doc = info.get(r.doc_id)
        out.append(SearchHit(
            doc_id=r.doc_id,
            section_title=r.section_title,
            section_path=r.section_path,
            snippet=r.snippet,
            score=r.score,
            matches=r.matches,
            title=doc.title if doc else None,
            author=doc.author if doc else None,
            type=doc.type if doc else None,
            source=doc.source if doc else None,
            captured_at=doc.captured_at if doc else None,
        ))
    return out


@router.post("/search/semantic", response_model=SearchResponse)
def search_semantic(
    payload: SemanticSearchRequest,
    indexer: Annotated[SearchIndexer, Depends(_indexer_dep)],
    vec: Annotated[VectorIndexer | None, Depends(_vec_indexer_dep)],
) -> SearchResponse:
    """Embed the query, run KNN over section vectors. Pure semantic — no
    keyword fallback. Returns 503 when the vector index isn't available."""
    v = _require_vec(vec)
    filters = _filters(payload)
    qvec = _embed_query(v, payload.q)
    hits = _vector_hits(v, qvec, filters, indexer, by_doc=payload.group_by == "doc")
    return _respond(payload, hits, _vec_meta(v, "semantic"), indexer)


@router.post("/search/hybrid", response_model=SearchResponse)
def search_hybrid(
    payload: HybridSearchRequest,
    store: Annotated[MarkdownStore, Depends(_store_dep)],
    indexer: Annotated[SearchIndexer, Depends(_indexer_dep)],
    vec: Annotated[VectorIndexer | None, Depends(_vec_indexer_dep)],
    reranker: Annotated[BaseReranker, Depends(_reranker_dep)],
) -> SearchResponse:
    """Reciprocal rank fusion of FTS BM25 + vector KNN, with optional
    re-rank as a final precision stage.

    Returns 503 when the vector index isn't available (no embedding
    provider configured, the index hasn't been populated, the provider is
    down, or the index was built by a different model) — clients that
    want a BM25 fallback must say so with `allow_bm25_fallback=true`, and
    then get `meta.fallback="bm25"` in the response. Silent fallback was
    found to deceive callers about which retrieval mode they were
    actually getting.

    When `rerank=True` the top AMPERSTAND_RERANK_MAX_CANDIDATES (default 30)
    of the fused list — docs with `group_by="doc"`, sections otherwise — are
    re-scored by the configured reranker (LLM grader, a cross-encoder
    sidecar, or a vendor rerank API) and re-sorted by relevance. Results
    past that cap keep their fused order, with a warning in `meta`. If rerank
    was requested but isn't available, responds 503 rather than silently
    dropping the rerank stage. If the reranker fails mid-request the
    fused order is returned with `meta.rerank_applied=false` (or a 503
    when AMPERSTAND_RERANK_FAIL_MODE=hard).
    """
    use_rerank = bool(payload.rerank)
    if use_rerank and not reranker.available:
        reason = reranker.unavailable_reason() or "rerank is not available"
        raise HTTPException(
            status_code=503,
            detail={
                "error": "feature_requires_openai_key" if "OPENAI_API_KEY" in reason
                         else "rerank_unavailable",
                "feature": "hybrid_search_rerank",
                "detail": (
                    f"{reason} Or set rerank=false in the request body to get "
                    "BM25+vector results without rerank."
                ),
            },
        )
    filters = _filters(payload)
    by_doc = payload.group_by == "doc"
    warnings: list[str] = []
    try:
        fts_hits = _fts_side(
            indexer, payload.q, warnings,
            limit=_POOL, filters=filters, one_per_doc=by_doc, snippets=False,
        )
    except SearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Vector side — or the explicit BM25 fallback.
    try:
        v = _require_vec(vec, feature="hybrid_search")
        qvec = _embed_query(v, payload.q)
    except HTTPException as exc:
        if not payload.allow_bm25_fallback or exc.status_code != 503:
            raise
        detail = exc.detail if isinstance(exc.detail, dict) else {"detail": str(exc.detail)}
        meta = _vec_meta(
            vec, "hybrid",
            rerank_requested=use_rerank, rerank_applied=False,
            rerank_kind=reranker.kind,
            fallback="bm25",
            warnings=[f"{detail.get('error')}: {detail.get('detail')}", *warnings],
        )
        return _respond(payload, fts_hits, meta, indexer)
    vec_hits = _vector_hits(v, qvec, filters, indexer, by_doc=by_doc)
    fused = _rrf_fuse(fts_hits, vec_hits, limit=_POOL, by_doc=by_doc)

    meta = _vec_meta(v, "hybrid", rerank_requested=use_rerank, rerank_kind=reranker.kind)
    meta.warnings.extend(warnings)
    if use_rerank:
        try:
            outcome = _rerank_cache.rerank(
                reranker,
                payload.q,
                fused,
                body_lookup=_make_body_lookup(store),
                limit=len(fused),
            )
        except RerankError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "rerank_provider_unavailable",
                    "kind": reranker.kind,
                    "provider": reranker.provider,
                    "detail": str(exc),
                },
            )
        fused = outcome.results
        meta.rerank_applied = outcome.applied
        if outcome.error:
            meta.warnings.append(f"rerank not applied: {outcome.error}")
        elif outcome.applied and min(len(fused), payload.offset + payload.limit) > outcome.pool:
            meta.warnings.append(
                f"rerank scored the top {outcome.pool} candidates; results after "
                f"position {outcome.pool} keep their fused order"
            )
    return _respond(payload, fused, meta, indexer)


@router.get("/{doc_id}/related", response_model=SearchResponse)
def get_related(
    doc_id: str,
    indexer: Annotated[SearchIndexer, Depends(_indexer_dep)],
    vec: Annotated[VectorIndexer | None, Depends(_vec_indexer_dep)],
    limit: int = Query(default=20, ge=1, le=100),
    group_by: str = Query(default="section", pattern="^(section|doc)$"),
) -> SearchResponse:
    """Return docs semantically similar to `doc_id` — KNN around the
    centroid of all of doc_id's section vectors. Same doc is excluded
    from the returned hits.

    Useful for "I just read this, find me 10 like it" — the natural
    workflow when you're triaging a research vault.
    """
    v = _require_vec(vec)
    centroid = v.index.doc_centroid(doc_id)
    if centroid is None:
        raise HTTPException(
            status_code=404,
            detail=f"doc {doc_id} has no vectors in the index "
                   f"(unknown id, or never embedded)",
        )
    # Read one more than asked for besides the doc itself, to tell whether there is more.
    if group_by == "doc":
        hits = v.index.nearest_docs(centroid, limit=limit + 2)
    else:
        hits = v.index.search(centroid, limit=_POOL)
    hits = [h for h in hits if h.doc_id != doc_id]
    page = indexer.index.add_snippets("", hits[:limit])
    return SearchResponse(results=_to_hits(page, indexer), has_more=len(hits) > limit,
                          applied={"group_by": group_by})


@router.get("/{doc_id}", response_model=DocResponse)
def get_doc(
    doc_id: str,
    response: Response,
    store: Annotated[MarkdownStore, Depends(_store_dep)],
) -> DocResponse:
    try:
        doc = store.get(doc_id)
    except NotFound:
        raise HTTPException(status_code=404, detail="doc not found")
    response.headers["ETag"] = doc.meta.content_hash
    return _doc_to_response(doc)


@router.put("/{doc_id}", response_model=DocResponse)
def upsert_doc(
    doc_id: str,
    payload: UpdateDocRequest,
    response: Response,
    store: Annotated[MarkdownStore, Depends(_store_dep)],
    if_match: str | None = Header(default=None, alias="If-Match"),
) -> DocResponse:
    try:
        doc = store.upsert(
            doc_id,
            payload.body,
            payload.frontmatter,
            if_match=if_match,
        )
    except Conflict as exc:
        raise HTTPException(status_code=412, detail=str(exc))
    except StoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    response.headers["ETag"] = doc.meta.content_hash
    return _doc_to_response(doc)


@router.delete("/{doc_id}", status_code=204, response_class=Response)
def delete_doc(
    doc_id: str,
    store: Annotated[MarkdownStore, Depends(_store_dep)],
    if_match: str | None = Header(default=None, alias="If-Match"),
) -> Response:
    # Read first so we can record the delete as classifier feedback before
    # the file is gone. Best-effort: a missing doc still 404s normally, and
    # feedback failures must never block the delete.
    feedback_payload: dict | None = None
    try:
        doc = store.get(doc_id)
        feedback_payload = {
            "doc_id": doc.meta.id,
            "source": doc.meta.source or "",
            "sender": (doc.meta.extra or {}).get("sender_email", ""),
            "subject": doc.meta.title or "",
            "body": doc.body,
        }
    except NotFound:
        pass  # delete will 404 below; nothing to record

    try:
        store.delete(doc_id, if_match=if_match)
    except NotFound:
        raise HTTPException(status_code=404, detail="doc not found")
    except Conflict as exc:
        raise HTTPException(status_code=412, detail=str(exc))

    if feedback_payload is not None:
        record_delete_as_skip(**feedback_payload)
    return Response(status_code=204)


@router.get("/{doc_id}/raw", response_class=PlainTextResponse)
def get_doc_raw(
    doc_id: str,
    response: Response,
    store: Annotated[MarkdownStore, Depends(_store_dep)],
) -> PlainTextResponse:
    try:
        doc = store.get(doc_id)
    except NotFound:
        raise HTTPException(status_code=404, detail="doc not found")
    raw_path = store.root / doc.meta.path
    text = raw_path.read_text(encoding="utf-8")
    return PlainTextResponse(
        content=text,
        media_type="text/markdown; charset=utf-8",
        headers={"ETag": doc.meta.content_hash},
    )
