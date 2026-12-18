"""`amperstand-admin rerank-check`: probe and vault-query modes, with every
HTTP reranker served by a MockTransport (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from amperstand_core.search import SearchIndex, SearchIndexer
from amperstand_core.search import rerank as rerank_mod
from amperstand_core.store import MarkdownStore

from amperstand_core.server.admin_cli.cli import app
from amperstand_core.server.admin_cli.commands import rerank_check


def _relevance(query: str, text: str) -> float:
    """Toy scorer: the passage about the crash wins the probe; otherwise
    count query words in the passage."""
    if "kernel killed" in text:
        return 0.95
    words = {w for w in query.lower().split() if len(w) > 3}
    return sum(w in text.lower() for w in words) / (len(words) or 1) * 0.5


def _handler(request: httpx.Request) -> httpx.Response:
    b = json.loads(request.content)
    if request.url.path.endswith("/systemone"):
        passages = b["state"]["passages"]
        return httpx.Response(200, json={"answers": {
            pid: {"type": "noul", "noul": _relevance(b["state"]["query"], text)}
            for pid, text in passages.items()}})
    docs = b["documents"]
    return httpx.Response(200, json={"results": [
        {"index": i, "relevance_score": _relevance(b["query"], d)} for i, d in enumerate(docs)]})


@pytest.fixture
def mocked(monkeypatch):
    """Route every HTTP reranker the command builds through the toy scorer."""
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return _handler(request)

    real = rerank_mod.build_reranker
    monkeypatch.setattr(rerank_check, "build_reranker",
                        lambda cfg: real(cfg, transport=httpx.MockTransport(handler)))
    for k in ("AMPERSTAND_RERANK_KIND", "AMPERSTAND_RERANK_PROVIDER", "AMPERSTAND_RERANK_MODEL",
              "AMPERSTAND_RERANK_BASE_URL", "AMPERSTAND_RERANK_API_KEY", "AMPERSTAND_RERANK_ENABLED",
              "OPENROUTER_API_KEY", "TYPESAFE_API_KEY", "VOYAGE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    return seen


def test_probe_passes_for_each_spec(mocked, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    r = CliRunner().invoke(app, ["rerank-check", "--env-file", str(tmp_path / "none.env"),
                                 "openrouter:voyageai/rerank-3", "openrouter:typesafe/jev-1.14"])
    assert r.exit_code == 0, r.stdout
    assert "2/2 rerankers passed." in r.stdout
    assert {req.url.path for req in mocked} == {"/api/v1/rerank", "/api/v1/systemone"}
    assert all(req.headers["authorization"] == "Bearer or" for req in mocked)


def test_probe_reports_missing_key_and_fails(mocked, tmp_path: Path) -> None:
    r = CliRunner().invoke(app, ["rerank-check", "--env-file", str(tmp_path / "none.env"),
                                 "voyage:rerank-3"])
    assert r.exit_code == 1
    assert "VOYAGE_API_KEY" in r.stdout and "0/1 rerankers passed." in r.stdout
    assert mocked == []


def test_probe_flags_a_misranking(monkeypatch, tmp_path: Path) -> None:
    # A reranker that keeps the keyword order puts the answer 4th.
    flat = httpx.MockTransport(lambda req: httpx.Response(200, json={"results": [
        {"index": i, "relevance_score": 1.0 - i / 10} for i in range(5)]}))
    real = rerank_mod.build_reranker
    monkeypatch.setattr(rerank_check, "build_reranker", lambda cfg: real(cfg, transport=flat))
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    r = CliRunner().invoke(app, ["rerank-check", "--env-file", str(tmp_path / "none.env"),
                                 "openrouter:some/model"])
    assert r.exit_code == 1 and "MISRANKED" in r.stdout


def test_configured_reranker_is_checked_without_specs(mocked, tmp_path: Path) -> None:
    env = tmp_path / "env"
    env.write_text("AMPERSTAND_RERANK_PROVIDER=typesafe\nTYPESAFE_API_KEY=ts\n")
    r = CliRunner().invoke(app, ["rerank-check", "--env-file", str(env)])
    assert r.exit_code == 0, r.stdout
    assert "configured (typesafe:jev-latest)" in r.stdout
    assert str(mocked[0].url) == "https://api.typesafe.ai/v1/systemone"


def test_spec_env_keeps_url_and_key_only_for_the_configured_provider() -> None:
    env = {"AMPERSTAND_RERANK_PROVIDER": "tei", "AMPERSTAND_RERANK_BASE_URL": "http://127.0.0.1:8081",
           "AMPERSTAND_RERANK_API_KEY": "sidecar-secret", "AMPERSTAND_RERANK_MAX_CANDIDATES": "20",
           "VOYAGE_API_KEY": "vk"}
    other = rerank_check.spec_env("voyage:rerank-3", env)
    assert "AMPERSTAND_RERANK_BASE_URL" not in other and "AMPERSTAND_RERANK_API_KEY" not in other
    assert other["AMPERSTAND_RERANK_MODEL"] == "rerank-3"
    assert other["AMPERSTAND_RERANK_MAX_CANDIDATES"] == "20"  # tuning carries over
    same = rerank_check.spec_env("tei", env)
    assert same["AMPERSTAND_RERANK_BASE_URL"] == "http://127.0.0.1:8081"
    assert same["AMPERSTAND_RERANK_API_KEY"] == "sidecar-secret"


def test_query_mode_reranks_the_vaults_keyword_hits(mocked, monkeypatch, tmp_path: Path) -> None:
    data = tmp_path / "vault"
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(data))
    store = MarkdownStore(data)
    store.create("# Garden\n\nThe garden server room has plants.\n", {"title": "Garden"})
    store.create("# Outage\n\nThe server memory spiked and the kernel killed it.\n", {"title": "Outage"})
    SearchIndexer(store=store, index=SearchIndex(data / ".store" / "search.db")).bootstrap(force=True)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    r = CliRunner().invoke(app, ["rerank-check", "--env-file", str(tmp_path / "none.env"),
                                 "--query", "server memory", "openrouter:voyageai/rerank-3"])
    assert r.exit_code == 0, r.stdout
    assert "keyword (BM25) candidates" in r.stdout
    block = r.stdout.split("openrouter:voyageai/rerank-3")[1]
    assert block.index("Outage") < block.index("Garden")
    # the reranker saw section bodies, not just snippets
    sent = json.loads(mocked[0].content)["documents"]
    assert any("kernel killed" in d for d in sent)
