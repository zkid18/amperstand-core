"""Rerankers: LLM grader (stubbed OpenAI client), HTTP cross-encoders in
every supported API shape (MockTransport), soft/hard failure, config."""

from __future__ import annotations

import json

import httpx
import pytest

from amperstand_core.search.models import SearchResult
from amperstand_core.search.rerank import (
    HTTPCrossEncoderReranker,
    LLMReranker,
    NoReranker,
    RerankCache,
    RerankError,
    build_reranker_from_env,
    rerank_config_from_env,
    rerank_with_llm,
    section_body_lookup,
)


def _cands(n=4):
    return [SearchResult(doc_id=f"d{i}", section_title=f"t{i}", section_path=["Doc", f"t{i}"],
                         snippet=f"snippet {i}", score=-1.0 / (i + 1)) for i in range(n)]


def _lookup(c: SearchResult) -> str:
    return f"body of {c.doc_id} " + "x" * 2000


def _transport(handler):
    seen: list[httpx.Request] = []

    def _h(request):
        seen.append(request)
        return handler(request, json.loads(request.content or b"{}"))

    return httpx.MockTransport(_h), seen


# ── HTTP cross-encoders ──────────────────────────────────────────────


def test_tei_shape_reorders_by_score() -> None:
    def handler(r, b):
        assert b["texts"] and "documents" not in b
        return httpx.Response(200, json=[{"index": 2, "score": 0.9}, {"index": 0, "score": 0.5},
                                         {"index": 1, "score": 0.1}, {"index": 3, "score": 0.0}])

    t, seen = _transport(handler)
    rr = HTTPCrossEncoderReranker(provider="tei", base_url="http://127.0.0.1:8081", transport=t)
    out = rr.rerank("q", _cands(), _lookup, limit=3)
    assert out.applied and out.kind == "cross_encoder"
    assert [r.doc_id for r in out.results] == ["d2", "d0", "d1"]
    assert out.results[0].score == -0.9  # negative = lower is better convention
    body = json.loads(seen[0].content)
    assert body["query"] == "q" and body["truncate"] is True
    assert len(body["texts"][0]) <= 600 + len("Doc > t0\n")  # passage cap honoured
    assert str(seen[0].url) == "http://127.0.0.1:8081/rerank"


def test_infinity_cohere_jina_shape() -> None:
    def handler(r, b):
        assert b["documents"] and b["top_n"] == 4
        return httpx.Response(200, json={"results": [{"index": 3, "relevance_score": 0.99},
                                                     {"index": 1, "relevance_score": 0.4}]})

    for provider, base in [("infinity", "http://127.0.0.1:7997"), ("cohere", None), ("jina", None)]:
        t, seen = _transport(handler)
        kw = {"api_key": "k", "model": "rerank-x"} if provider != "infinity" else {"model": "ce"}
        rr = HTTPCrossEncoderReranker(provider=provider, base_url=base, transport=t, **kw)
        out = rr.rerank("q", _cands(), _lookup, limit=4)
        assert out.applied
        # scored ones first by score, unscored keep fused order after them
        assert [r.doc_id for r in out.results] == ["d3", "d1", "d0", "d2"]
        assert json.loads(seen[0].content)["model"] == kw["model"]
    assert str(seen[0].url) == "https://api.jina.ai/v1/rerank"


def test_voyage_shape_uses_top_k_and_data() -> None:
    def handler(r, b):
        assert b["top_k"] == 4 and "top_n" not in b
        return httpx.Response(200, json={"data": [{"index": 1, "relevance_score": 0.8}]})

    t, seen = _transport(handler)
    rr = HTTPCrossEncoderReranker(provider="voyage", api_key="k", model="rerank-2.5", transport=t)
    out = rr.rerank("q", _cands(), _lookup, limit=2)
    assert [r.doc_id for r in out.results] == ["d1", "d0"]
    assert str(seen[0].url) == "https://api.voyageai.com/v1/rerank"
    assert seen[0].headers["authorization"] == "Bearer k"


def test_only_the_top_max_candidates_are_scored() -> None:
    looked: list[str] = []

    def lookup(c: SearchResult) -> str:
        looked.append(c.doc_id)
        return f"body of {c.doc_id}"

    def handler(r, b):
        return httpx.Response(200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}])

    t, seen = _transport(handler)
    rr = HTTPCrossEncoderReranker(provider="tei", base_url="http://h", transport=t, max_candidates=2)
    out = rr.rerank("q", _cands(5), lookup, limit=4)
    assert out.applied and out.pool == 2
    assert len(json.loads(seen[0].content)["texts"]) == 2
    assert looked == ["d0", "d1"]  # bodies are read for the head only
    # reranked head first, then the tail in fused order
    assert [r.doc_id for r in out.results] == ["d1", "d0", "d2", "d3"]


def test_rerank_cache_reuses_scores_for_the_next_page() -> None:
    now = [0.0]
    replies = [[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}]]
    t, seen = _transport(lambda r, b: httpx.Response(200, json=replies[0]))
    rr = HTTPCrossEncoderReranker(provider="tei", base_url="http://h", transport=t, max_candidates=2)
    cache = RerankCache(ttl_s=60, clock=lambda: now[0])

    first = cache.rerank(rr, "q", _cands(5), _lookup, limit=5)
    # The grader would now order the head differently; the cache keeps one order.
    replies[0] = [{"index": 0, "score": 0.9}, {"index": 1, "score": 0.1}]
    tail_changed = _cands(5)[:4]
    second = cache.rerank(rr, "q", tail_changed, _lookup, limit=5)
    assert len(seen) == 1
    assert [r.doc_id for r in first.results] == ["d1", "d0", "d2", "d3", "d4"]
    assert [r.doc_id for r in second.results] == ["d1", "d0", "d2", "d3"]
    assert second.applied and second.pool == 2

    cache.rerank(rr, "another query", _cands(5), _lookup, limit=5)
    cache.rerank(rr, "q", list(reversed(_cands(5))), _lookup, limit=5)  # new head
    assert len(seen) == 3
    now[0] = 61
    assert [r.doc_id for r in cache.rerank(rr, "q", _cands(5), _lookup).results][:2] == ["d0", "d1"]
    assert len(seen) == 4


def test_rerank_cache_does_not_keep_a_failure() -> None:
    t, seen = _transport(lambda r, b: httpx.Response(502, text="bad gateway"))
    rr = HTTPCrossEncoderReranker(provider="tei", base_url="http://h", transport=t)
    cache = RerankCache()
    assert not cache.rerank(rr, "q", _cands(), _lookup).applied
    assert not cache.rerank(rr, "q", _cands(), _lookup).applied
    assert len(seen) == 2


def test_body_lookup_reads_a_stale_section_path_as_the_whole_doc() -> None:
    from types import SimpleNamespace

    from amperstand_core.store.errors import NotFound

    doc = SimpleNamespace(body="## Pricing\n\nusage pricing wins\n\n## Teams\n\nteams shrink\n",
                          meta=SimpleNamespace(title="Predictions"))

    class Store:
        def get(self, doc_id: str):
            if doc_id != "d":
                raise NotFound(doc_id)
            return doc

    lookup = section_body_lookup(Store())

    def hit(doc_id: str, *path: str) -> SearchResult:
        return SearchResult(doc_id, None, list(path), "", 0.0)

    assert lookup(hit("d", "Predictions", "Teams")) == "teams shrink"
    whole = lookup(hit("d", "Predictions", "author: Cleo"))
    assert "usage pricing wins" in whole and "teams shrink" in whole
    assert lookup(hit("gone", "x")) == ""


def test_soft_failure_returns_fused_order_and_flags_it() -> None:
    t, _ = _transport(lambda r, b: httpx.Response(502, text="bad gateway"))
    rr = HTTPCrossEncoderReranker(provider="tei", base_url="http://h", transport=t)
    out = rr.rerank("q", _cands(), _lookup, limit=2)
    assert not out.applied
    assert [r.doc_id for r in out.results] == ["d0", "d1"]
    assert "502" in (out.error or "")


def test_hard_failure_raises() -> None:
    t, _ = _transport(lambda r, b: httpx.Response(500, text="boom"))
    rr = HTTPCrossEncoderReranker(provider="tei", base_url="http://h", transport=t, fail_mode="hard")
    with pytest.raises(RerankError, match="500"):
        rr.rerank("q", _cands(), _lookup, limit=2)


def test_empty_scores_is_a_soft_failure() -> None:
    t, _ = _transport(lambda r, b: httpx.Response(200, json={"results": []}))
    rr = HTTPCrossEncoderReranker(provider="infinity", base_url="http://h", transport=t)
    out = rr.rerank("q", _cands(), _lookup, limit=2)
    assert not out.applied and "no scores" in (out.error or "")


def test_vendor_rerankers_require_key_and_model() -> None:
    with pytest.raises(RerankError, match="API_KEY"):
        HTTPCrossEncoderReranker(provider="cohere", model="m")
    with pytest.raises(RerankError, match="MODEL"):
        HTTPCrossEncoderReranker(provider="jina", api_key="k")
    with pytest.raises(RerankError, match="BASE_URL"):
        HTTPCrossEncoderReranker(provider="tei")


# ── LLM grader ───────────────────────────────────────────────────────


class _StubOpenAI:
    last_kwargs: dict = {}
    script: list = []

    def __init__(self, **kwargs):
        _StubOpenAI.last_kwargs = kwargs
        self.chat = type("Chat", (), {})()
        self.chat.completions = type("Comp", (), {"create": staticmethod(self._create)})()

    @staticmethod
    def _create(**params):
        nxt = _StubOpenAI.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        msg = type("M", (), {"content": json.dumps(nxt)})()
        choice = type("C", (), {"message": msg})()
        return type("R", (), {"choices": [choice]})()


@pytest.fixture
def stub_openai(monkeypatch):
    import openai
    monkeypatch.setattr(openai, "OpenAI", _StubOpenAI)
    _StubOpenAI.script = []
    return _StubOpenAI


def test_llm_reranker_scores_and_base_url(stub_openai) -> None:
    stub_openai.script = [{"scores": [{"id": 1, "score": 9}, {"id": 0, "score": 2}]}]
    rr = LLMReranker(api_key="sk", model="gpt-4o-mini", base_url="https://api.together.xyz/v1",
                     provider="openai_compatible")
    out = rr.rerank("q", _cands(3), _lookup, limit=3)
    assert out.applied and out.kind == "llm"
    assert [r.doc_id for r in out.results] == ["d1", "d0", "d2"]
    assert stub_openai.last_kwargs["base_url"] == "https://api.together.xyz/v1"


def test_llm_reranker_soft_fallback_on_error(stub_openai) -> None:
    stub_openai.script = [RuntimeError("429 insufficient_quota")]
    rr = LLMReranker(api_key="sk")
    out = rr.rerank("q", _cands(3), _lookup, limit=2)
    assert not out.applied and [r.doc_id for r in out.results] == ["d0", "d1"]
    assert "insufficient_quota" in (out.error or "")


def test_llm_reranker_without_key_is_unavailable() -> None:
    rr = LLMReranker(api_key=None)
    assert not rr.available
    assert "OPENAI_API_KEY" in (rr.unavailable_reason() or "")


def test_rerank_with_llm_backcompat(monkeypatch, stub_openai) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert [r.doc_id for r in rerank_with_llm("q", _cands(3), _lookup, limit=2)] == ["d0", "d1"]
    stub_openai.script = [{"scores": [{"id": 2, "score": 10}]}]
    assert [r.doc_id for r in rerank_with_llm("q", _cands(3), _lookup, limit=2, api_key="sk")] == ["d2", "d0"]
    # The wrapper keeps grading every candidate it is given, past the default cap.
    stub_openai.script = [{"scores": [{"id": 34, "score": 10}]}]
    assert rerank_with_llm("q", _cands(35), _lookup, limit=1, api_key="sk")[0].doc_id == "d34"


# ── config / factory ─────────────────────────────────────────────────


def test_rerank_config_defaults_to_llm_openai() -> None:
    cfg = rerank_config_from_env({"OPENAI_API_KEY": "sk"})
    assert (cfg.kind, cfg.provider, cfg.model, cfg.api_key) == ("llm", "openai", "gpt-4o-mini", "sk")
    assert cfg.fail_mode == "soft"


def test_rerank_config_validates_kind_provider_combos() -> None:
    with pytest.raises(RerankError):
        rerank_config_from_env({"AMPERSTAND_RERANK_KIND": "magic"})
    with pytest.raises(RerankError):
        rerank_config_from_env({"AMPERSTAND_RERANK_KIND": "llm", "AMPERSTAND_RERANK_PROVIDER": "tei"})
    with pytest.raises(RerankError):
        rerank_config_from_env({"AMPERSTAND_RERANK_KIND": "cross_encoder", "AMPERSTAND_RERANK_PROVIDER": "openai"})
    cfg = rerank_config_from_env({"AMPERSTAND_RERANK_KIND": "cross-encoder", "COHERE_API_KEY": "c",
                                  "AMPERSTAND_RERANK_PROVIDER": "cohere", "AMPERSTAND_RERANK_MODEL": "rerank-v3.5"})
    assert cfg.kind == "cross_encoder" and cfg.api_key == "c"


def test_rerank_max_candidates_config(monkeypatch) -> None:
    monkeypatch.delenv("AMPERSTAND_RERANK_ENABLED", raising=False)
    assert rerank_config_from_env({}).max_candidates == 30
    assert rerank_config_from_env({"AMPERSTAND_RERANK_MAX_CANDIDATES": "40"}).max_candidates == 40
    rr = build_reranker_from_env({"OPENAI_API_KEY": "sk", "AMPERSTAND_RERANK_MAX_CANDIDATES": "12"})
    assert rr.max_candidates == 12
    for bad in ("0", "-3", "many"):
        with pytest.raises(RerankError, match="MAX_CANDIDATES"):
            rerank_config_from_env({"AMPERSTAND_RERANK_MAX_CANDIDATES": bad})


def test_factory_kinds(monkeypatch) -> None:
    monkeypatch.delenv("AMPERSTAND_RERANK_ENABLED", raising=False)
    assert isinstance(build_reranker_from_env({"AMPERSTAND_RERANK_KIND": "none"}), NoReranker)
    assert isinstance(build_reranker_from_env({"OPENAI_API_KEY": "sk"}), LLMReranker)
    ce = build_reranker_from_env({"AMPERSTAND_RERANK_KIND": "cross_encoder",
                                  "AMPERSTAND_RERANK_BASE_URL": "http://127.0.0.1:8081"})
    assert isinstance(ce, HTTPCrossEncoderReranker) and ce.provider == "tei"
    monkeypatch.setenv("AMPERSTAND_RERANK_ENABLED", "0")
    assert isinstance(build_reranker_from_env({"OPENAI_API_KEY": "sk"}), NoReranker)


# ── provider table: routers, DeepInfra, decision models ──────────────


def test_openrouter_uses_cohere_shape_and_its_own_key() -> None:
    def handler(r, b):
        assert b["model"] == "voyageai/rerank-3" and b["top_n"] == 4
        return httpx.Response(200, json={"results": [{"index": 2, "relevance_score": 0.7,
                                                      "document": {"text": "..."}}]})

    t, seen = _transport(handler)
    rr = build_reranker_from_env({"AMPERSTAND_RERANK_PROVIDER": "openrouter",
                                  "AMPERSTAND_RERANK_MODEL": "voyageai/rerank-3",
                                  "OPENROUTER_API_KEY": "or-key"}, transport=t)
    assert rr.kind == "cross_encoder"  # inferred: no AMPERSTAND_RERANK_KIND set
    out = rr.rerank("q", _cands(), _lookup, limit=2)
    assert [r.doc_id for r in out.results] == ["d2", "d0"]
    assert str(seen[0].url) == "https://openrouter.ai/api/v1/rerank"
    assert seen[0].headers["authorization"] == "Bearer or-key"


def test_fireworks_url() -> None:
    t, seen = _transport(lambda r, b: httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1}]}))
    rr = build_reranker_from_env({"AMPERSTAND_RERANK_PROVIDER": "fireworks",
                                  "AMPERSTAND_RERANK_MODEL": "fireworks/qwen3-reranker-8b",
                                  "FIREWORKS_API_KEY": "fw"}, transport=t)
    assert rr.rerank("q", _cands(), _lookup).applied
    assert str(seen[0].url) == "https://api.fireworks.ai/inference/v1/rerank"


def test_cohere_compatible_needs_only_a_base_url() -> None:
    t, seen = _transport(lambda r, b: httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 2}]}))
    rr = build_reranker_from_env({"AMPERSTAND_RERANK_PROVIDER": "cohere-compatible",
                                  "AMPERSTAND_RERANK_BASE_URL": "http://10.0.0.5:8000/v1/",
                                  "AMPERSTAND_RERANK_MODEL": "Qwen/Qwen3-Reranker-8B"}, transport=t)
    assert rr.rerank("q", _cands(), _lookup, limit=1).results[0].doc_id == "d1"
    assert str(seen[0].url) == "http://10.0.0.5:8000/v1/rerank"
    assert "authorization" not in seen[0].headers


def test_deepinfra_shape_posts_to_model_path_and_reads_positional_scores() -> None:
    def handler(r, b):
        assert b == {"queries": ["q"], "documents": b["documents"]} and len(b["documents"]) == 4
        return httpx.Response(200, json={"scores": [0.1, 0.2, 0.9, 0.05]})

    t, seen = _transport(handler)
    rr = HTTPCrossEncoderReranker(provider="deepinfra", api_key="di", model="Qwen/Qwen3-Reranker-8B",
                                  transport=t)
    out = rr.rerank("q", _cands(), _lookup, limit=4)
    assert [r.doc_id for r in out.results] == ["d2", "d1", "d0", "d3"]
    assert str(seen[0].url) == "https://api.deepinfra.com/v1/inference/Qwen/Qwen3-Reranker-8B"


def _systemone_handler(r, b):
    # Jev: one noul question per passage, all against one shared state.
    assert set(b["state"]) == {"query", "passages"} and b["state"]["query"] == "q"
    assert set(b["questions"]) == set(b["state"]["passages"]) == {"p00", "p01", "p02", "p03"}
    q = b["questions"]["p02"]
    assert q["type"] == "noul" and "p02" in q["instructions"] and set(q["criteria"]) == {"true", "false"}
    return httpx.Response(200, json={"model": "jev-1.14.0", "answers": {
        "p00": {"type": "noul", "noul": 0.2}, "p01": {"type": "noul", "noul": 0.05},
        "p02": {"type": "noul", "noul": 0.97}, "p03": {"type": "noul", "noul": 0.4},
    }, "usage": {"input_tokens": 900, "output_tokens": 40}})


def test_typesafe_jev_scores_one_noul_per_passage() -> None:
    t, seen = _transport(_systemone_handler)
    rr = build_reranker_from_env({"AMPERSTAND_RERANK_PROVIDER": "typesafe",
                                  "TYPESAFE_API_KEY": "ts"}, transport=t)
    assert rr.model == "jev-latest"  # host default when no model is set
    out = rr.rerank("q", _cands(), _lookup, limit=4)
    assert [r.doc_id for r in out.results] == ["d2", "d3", "d0", "d1"]
    assert str(seen[0].url) == "https://api.typesafe.ai/v1/systemone"
    assert json.loads(seen[0].content)["model"] == "jev-latest"


def test_openrouter_routes_typesafe_models_to_systemone() -> None:
    t, seen = _transport(_systemone_handler)
    rr = build_reranker_from_env({"AMPERSTAND_RERANK_PROVIDER": "openrouter",
                                  "AMPERSTAND_RERANK_MODEL": "~typesafe/jev-latest",
                                  "OPENROUTER_API_KEY": "or"}, transport=t)
    assert rr.describe()["shape"] == "systemone"
    assert rr.rerank("q", _cands(), _lookup, limit=1).results[0].doc_id == "d2"
    assert str(seen[0].url) == "https://openrouter.ai/api/v1/systemone"


def test_error_body_and_bad_indexes() -> None:
    t, _ = _transport(lambda r, b: httpx.Response(200, json={"error": {"message": "model not found"}}))
    rr = HTTPCrossEncoderReranker(provider="openrouter", api_key="k", model="nope", transport=t)
    out = rr.rerank("q", _cands(), _lookup)
    assert not out.applied and "model not found" in (out.error or "")
    # an index outside the candidate list is ignored, not an IndexError
    t, _ = _transport(lambda r, b: httpx.Response(200, json={"results": [{"index": 9, "relevance_score": 1},
                                                                         {"index": 1, "relevance_score": 0.5}]}))
    rr = HTTPCrossEncoderReranker(provider="infinity", base_url="http://h", transport=t)
    assert rr.rerank("q", _cands(), _lookup, limit=1).results[0].doc_id == "d1"


def test_kind_follows_provider_and_keys_fall_back_per_host(monkeypatch) -> None:
    monkeypatch.delenv("AMPERSTAND_RERANK_ENABLED", raising=False)
    cases = {
        "voyage": "VOYAGE_API_KEY", "cohere": "COHERE_API_KEY", "jina": "JINA_API_KEY",
        "openrouter": "OPENROUTER_API_KEY", "fireworks": "FIREWORKS_API_KEY",
        "deepinfra": "DEEPINFRA_API_KEY", "typesafe": "TYPESAFE_API_KEY",
    }
    for provider, key_env in cases.items():
        cfg = rerank_config_from_env({"AMPERSTAND_RERANK_PROVIDER": provider, key_env: "k-" + provider})
        assert (cfg.kind, cfg.api_key) == ("cross_encoder", "k-" + provider)
    assert rerank_config_from_env({"AMPERSTAND_RERANK_PROVIDER": "openai_compatible"}).kind == "llm"
    assert rerank_config_from_env({"AMPERSTAND_RERANK_PROVIDER": "none"}).kind == "none"
    assert rerank_config_from_env({}).kind == "llm"  # nothing set: unchanged default
    with pytest.raises(RerankError, match="not one of"):
        rerank_config_from_env({"AMPERSTAND_RERANK_PROVIDER": "bogus"})
    # an explicit KIND still wins and is still validated against the provider
    with pytest.raises(RerankError):
        rerank_config_from_env({"AMPERSTAND_RERANK_KIND": "llm", "AMPERSTAND_RERANK_PROVIDER": "voyage"})
