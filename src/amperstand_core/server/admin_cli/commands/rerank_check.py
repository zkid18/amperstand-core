"""`amperstand-admin rerank-check` — try rerank providers before the server uses one.

With no SPEC it checks the reranker the server is configured with
(AMPERSTAND_RERANK_* in the env file). Each SPEC is `provider[:model]`,
for example `voyage:rerank-3`, `openrouter:cohere/rerank-4-pro` or
`openrouter:typesafe/jev-1.14`. A SPEC takes its key from the provider's
own variable (OPENROUTER_API_KEY, VOYAGE_API_KEY, ...); the configured
AMPERSTAND_RERANK_API_KEY and _BASE_URL apply only to the configured
provider.

Without --query every reranker sorts a fixed five-passage probe in which
one passage answers the query and the others share its words or topic.
A reranker passes when that passage comes first. With --query the
candidates are the vault's keyword (BM25) hits for the query, read from
the local index without loading an embedder, and each reranker's order is
printed with every hit's keyword rank next to it.

Failures are never softened here: the exit code is 1 when any reranker
errors or misranks the probe.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import typer

from amperstand_core.search.models import SearchResult
from amperstand_core.search.rerank import (
    BaseReranker,
    NoReranker,
    RerankError,
    build_reranker,
    rerank_config_from_env,
    section_body_lookup,
)

from amperstand_core.server.admin_cli.config import AdminConfig

PROBE_QUERY = "Why did the server crash after a long article was saved?"
PROBE_PASSAGES: list[tuple[str, str]] = [
    ("Release notes",
     "Dark mode for the docs site, and the typo on the install page is fixed."),
    ("Saving articles",
     "Long articles are saved as notes and split into sections, so the server "
     "can search each part of an article on its own."),
    ("Backups",
     "A backup streams the data directory as a tarball, which you can pipe to "
     "S3 or copy to another server."),
    ("Incident: out of memory",
     "The embedder sent every section of a 200 KB note through the model in one "
     "batch. Memory went past the 2 GB limit and the kernel killed the process. "
     "Capping tokens per batch fixed it."),
    ("Sourdough",
     "Knead the dough for ten minutes, then let it rest for an hour before shaping."),
]
PROBE_ANSWER = 3  # index of the passage that answers PROBE_QUERY

# Settings that belong to the configured provider and must not leak into a
# SPEC for a different one (its URL and key would be sent to the wrong host).
_PROVIDER_BOUND = ("AMPERSTAND_RERANK_KIND", "AMPERSTAND_RERANK_PROVIDER",
                   "AMPERSTAND_RERANK_MODEL", "AMPERSTAND_RERANK_BASE_URL",
                   "AMPERSTAND_RERANK_API_KEY")


@dataclass
class Check:
    label: str
    status: str = "ok"            # ok | misranked | error
    error: str | None = None
    seconds: float = 0.0
    order: list[int] = field(default_factory=list)   # candidate indices, best first
    scores: list[float] = field(default_factory=list)  # aligned with order
    describe: dict = field(default_factory=dict)


def _norm(provider: str) -> str:
    return provider.strip().lower().replace("-", "_")


def spec_env(spec: str | None, env: Mapping[str, str], base_url: str | None = None) -> dict[str, str]:
    """The env a reranker for `spec` is built from.

    None means the configured reranker. A SPEC for the configured provider
    keeps its URL and key; a SPEC for another provider drops them, so that
    provider falls back to its own key variable and default URL.
    """
    e = dict(env)
    if spec is not None:
        provider, _, model = spec.partition(":")
        provider = _norm(provider)
        if not provider:
            raise RerankError(f"bad reranker spec {spec!r}; expected provider[:model]")
        same = _norm(e.get("AMPERSTAND_RERANK_PROVIDER", "")) == provider
        if not same:
            for k in _PROVIDER_BOUND:
                e.pop(k, None)
        e.pop("AMPERSTAND_RERANK_KIND", None)
        e["AMPERSTAND_RERANK_PROVIDER"] = provider
        if model.strip():
            e["AMPERSTAND_RERANK_MODEL"] = model.strip()
        elif not same:
            e.pop("AMPERSTAND_RERANK_MODEL", None)
    if base_url:
        e["AMPERSTAND_RERANK_BASE_URL"] = base_url
    return e


def build_for(spec: str | None, env: Mapping[str, str], base_url: str | None = None) -> BaseReranker:
    cfg = rerank_config_from_env(spec_env(spec, env, base_url))
    cfg.fail_mode = "hard"  # a check must surface the error, not fall back
    return build_reranker(cfg)


def _label(spec: str | None, reranker: BaseReranker | None) -> str:
    if spec is not None:
        return spec
    if reranker is None:
        return "configured"
    d = reranker.describe()
    model = d.get("model")
    return f"configured ({d.get('provider')}{':' + str(model) if model else ''})"


def run_check(
    spec: str | None,
    env: Mapping[str, str],
    query: str,
    candidates: list[SearchResult],
    lookup,
    *,
    base_url: str | None = None,
    reranker: BaseReranker | None = None,
) -> Check:
    """Rerank `candidates` with one reranker and report what happened."""
    try:
        reranker = reranker or build_for(spec, env, base_url)
    except RerankError as exc:
        return Check(_label(spec, None), status="error", error=str(exc))
    check = Check(_label(spec, reranker), describe=reranker.describe())
    if isinstance(reranker, NoReranker) or not reranker.available:
        check.status, check.error = "error", reranker.unavailable_reason() or "rerank is disabled"
        return check
    reranker.fail_mode = "hard"
    position = {(c.doc_id, tuple(c.section_path)): i for i, c in enumerate(candidates)}
    t0 = time.perf_counter()
    try:
        outcome = reranker.rerank(query, candidates, lookup, limit=len(candidates))
    except RerankError as exc:
        check.seconds = time.perf_counter() - t0
        check.status, check.error = "error", str(exc)
        return check
    check.seconds = time.perf_counter() - t0
    if not outcome.applied:
        check.status, check.error = "error", outcome.error or "rerank was not applied"
        return check
    for r in outcome.results:
        idx = position.get((r.doc_id, tuple(r.section_path)))
        if idx is not None:
            check.order.append(idx)
            check.scores.append(-r.score)
    return check


# ── probe ────────────────────────────────────────────────────────────


def probe_candidates() -> list[SearchResult]:
    return [
        SearchResult(doc_id=f"probe-{i + 1}", section_title=title, section_path=[title],
                     snippet=text, score=0.0)
        for i, (title, text) in enumerate(PROBE_PASSAGES)
    ]


def _probe_lookup(c: SearchResult) -> str:
    return dict(PROBE_PASSAGES)[c.section_title]


def _fmt_time(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.1f} s"


def run_probe(env: Mapping[str, str], specs: list[str | None], *, base_url: str | None = None) -> int:
    cands = probe_candidates()
    typer.echo(f"Probe query: {PROBE_QUERY}")
    typer.echo(f"Answer: passage {PROBE_ANSWER + 1} \"{PROBE_PASSAGES[PROBE_ANSWER][0]}\" "
               f"(keyword order puts it at #{PROBE_ANSWER + 1})\n")
    checks = []
    for spec in specs:
        c = run_check(spec, env, PROBE_QUERY, cands, _probe_lookup, base_url=base_url)
        if c.status == "ok" and (not c.order or c.order[0] != PROBE_ANSWER):
            c.status = "misranked"
        checks.append(c)
    width = max(len(c.label) for c in checks)
    for c in checks:
        if c.status == "error":
            typer.echo(f"  {c.label:<{width}}  ERROR      {c.error}")
            continue
        order = " ".join(str(i + 1) for i in c.order)
        scores = " ".join(f"{s:.3g}" for s in c.scores)
        status = "ok" if c.status == "ok" else "MISRANKED"
        typer.echo(f"  {c.label:<{width}}  {status:<9}  {_fmt_time(c.seconds):>7}  "
                   f"order {order}  scores {scores}")
    failed = [c for c in checks if c.status != "ok"]
    typer.echo("")
    typer.echo(f"{len(checks) - len(failed)}/{len(checks)} rerankers passed.")
    return 1 if failed else 0


# ── vault query ──────────────────────────────────────────────────────


def _title(c: SearchResult) -> str:
    path = " › ".join(c.section_path) if c.section_path else (c.section_title or "")
    return path[:90]


def run_query(
    cfg: AdminConfig,
    specs: list[str | None],
    query: str,
    *,
    show: int = 10,
    base_url: str | None = None,
) -> int:
    from amperstand_core.search.index import SearchIndex
    from amperstand_core.store import MarkdownStore

    data_dir = Path(cfg.data_dir)
    db = data_dir / ".store" / "search.db"
    if not db.exists():
        raise SystemExit(f"no keyword index at {db}; is AMPERSTAND_DATA_DIR right?")
    env = cfg.env
    try:  # the same pool the server reranks
        pool = rerank_config_from_env(spec_env(None, env)).max_candidates
    except RerankError:
        pool = 30
    candidates = SearchIndex(db).search(query, limit=pool, mode="any")
    if not candidates:
        typer.echo(f"No keyword hits for {query!r}; nothing to rerank.")
        return 0
    lookup = section_body_lookup(MarkdownStore(data_dir, on_change=None))
    typer.echo(f"Query: {query}")
    typer.echo(f"{len(candidates)} keyword (BM25) candidates from {db}\n")
    typer.echo("Keyword order:")
    for i, c in enumerate(candidates[:show]):
        typer.echo(f"  {i + 1:>2}. {_title(c)}  [{c.doc_id}]")
    failed = 0
    for spec in specs:
        c = run_check(spec, env, query, candidates, lookup, base_url=base_url)
        typer.echo("")
        if c.status == "error":
            failed += 1
            typer.echo(f"{c.label}: ERROR {c.error}")
            continue
        typer.echo(f"{c.label}  ({_fmt_time(c.seconds)})")
        for rank, (idx, score) in enumerate(zip(c.order[:show], c.scores[:show]), 1):
            cand = candidates[idx]
            typer.echo(f"  {rank:>2}. {_title(cand)}  [{cand.doc_id}]  "
                       f"score {score:.3g}, keyword #{idx + 1}")
    return 1 if failed else 0


def run(
    cfg: AdminConfig,
    specs: list[str],
    *,
    query: str | None = None,
    show: int = 10,
    base_url: str | None = None,
) -> None:
    targets: list[str | None] = list(specs) or [None]
    if query:
        code = run_query(cfg, targets, query, show=show, base_url=base_url)
    else:
        code = run_probe(cfg.env, targets, base_url=base_url)
    raise typer.Exit(code=code)
