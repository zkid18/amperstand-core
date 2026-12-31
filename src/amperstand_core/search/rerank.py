"""Re-ranking for the final stage of hybrid search.

After BM25 + vector + RRF give us ~30-60 candidate sections, a reranker
sees the query and each passage together and reorders them. Three kinds:

  llm            the original grader: a chat model (gpt-4o-mini by default,
                 or any OpenAI-compatible chat endpoint) rates every passage
                 0-10 in one JSON-mode call.
  cross_encoder  a scoring model behind an API: a TEI or Infinity sidecar, a
                 vendor rerank API (Voyage, Cohere, Jina), a router that
                 serves many of them behind one key (OpenRouter, Fireworks,
                 DeepInfra), a decision model scored yes/no per passage
                 (TypeSafe Jev), or an in-process ONNX cross-encoder.
  none           rerank is not offered; requests that ask for it get a 503.

Every API host is one row in RERANK_HOSTS: its request format, default
URL and key variable. Supporting another host that speaks a known format
is one new row.

Failure policy is explicit: `soft` (default) returns the fused order and
flags `rerank_applied=false` in the response meta; `hard` raises so the
API answers 503. Neither is silent.

Configuration (env):
  AMPERSTAND_RERANK_PROVIDER    llm: openai (default) | openai_compatible
                                cross_encoder: any key of RERANK_HOSTS | onnx
  AMPERSTAND_RERANK_MODEL       chat model (llm, default gpt-4o-mini) or rerank model
  AMPERSTAND_RERANK_KIND        llm | cross_encoder | none; optional, follows
                                from the provider when unset
  AMPERSTAND_RERANK_ENABLED     kill switch (0 → behaves like none)
  AMPERSTAND_RERANK_BASE_URL    endpoint host; required for hosts without a default URL
  AMPERSTAND_RERANK_API_KEY     key; falls back to the host's own variable
                                (OPENROUTER_API_KEY, VOYAGE_API_KEY, ...)
  AMPERSTAND_RERANK_MAX_CHARS   passage cap sent to the reranker (default 600)
  AMPERSTAND_RERANK_MAX_CANDIDATES  how many of the top fused candidates are
                                re-scored, whatever `limit` is (default 30)
  AMPERSTAND_RERANK_TIMEOUT_S   HTTP timeout (default 20)
  AMPERSTAND_RERANK_FAIL_MODE   soft (default) | hard
  AMPERSTAND_RERANK_ONNX_DIR / _ONNX_FILE / _ONNX_THREADS / _ONNX_MAX_TOKENS   (provider=onnx)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import httpx

from amperstand_core.search.models import SearchResult
from amperstand_core.search.text import searchable_text

logger = logging.getLogger(__name__)

# gpt-4o-mini is the sweet spot for re-ranking: cheap enough at the
# personal-vault query rate, smart enough to grade short passages on a
# numeric scale, and stable across runs at temperature=0.
RERANK_MODEL = os.environ.get("AMPERSTAND_RERANK_MODEL", "gpt-4o-mini")
DEFAULT_LLM_MODEL = "gpt-4o-mini"

# Per-candidate body cap. ~600 chars ≈ 150 tokens — long enough to be
# graded fairly, short enough that 30 candidates fit in one request.
RERANK_MAX_CHARS = 600

# How many of the top fused candidates the reranker scores. Rerank cost is
# linear in this number, and the in-process cross-encoder on a 1 vCPU droplet
# takes ~0.4 s per passage: before this cap, limit=15 sent 60 passages
# (~30-45 s each), and a burst of those OOM-killed the server on 2026-11-13.
# 30 is the pool small limits already used. Results past the cap keep their
# fused order and the response says so.
RERANK_MAX_CANDIDATES = 30

KINDS = ("llm", "cross_encoder", "none")
LLM_PROVIDERS = ("openai", "openai_compatible")


@dataclass(frozen=True)
class RerankHost:
    """One rerank API: how it is called, where it lives, which key it takes.

    `shape` names the request/response format (see HTTPCrossEncoderReranker).
    A host without `base_url` needs AMPERSTAND_RERANK_BASE_URL.
    """

    shape: str
    base_url: str | None = None
    key_env: str | None = None
    needs_key: bool = False
    needs_model: bool = False
    default_model: str | None = None


RERANK_HOSTS: dict[str, RerankHost] = {
    # Self-hosted servers: point AMPERSTAND_RERANK_BASE_URL at them.
    "tei": RerankHost("tei"),
    "infinity": RerankHost("cohere"),
    # Any server with a Cohere-style POST /rerank: vLLM, LiteLLM proxy,
    # SiliconFlow, Together, a self-hosted Qwen3-Reranker, ...
    "cohere_compatible": RerankHost("cohere"),
    # Vendor rerank APIs.
    "voyage": RerankHost("voyage", "https://api.voyageai.com/v1", "VOYAGE_API_KEY",
                         needs_key=True, needs_model=True),
    "cohere": RerankHost("cohere", "https://api.cohere.com/v2", "COHERE_API_KEY",
                         needs_key=True, needs_model=True),
    "jina": RerankHost("cohere", "https://api.jina.ai/v1", "JINA_API_KEY",
                       needs_key=True, needs_model=True),
    # Routers that serve several vendors' rerankers behind one key.
    "openrouter": RerankHost("cohere", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                             needs_key=True, needs_model=True),
    "fireworks": RerankHost("cohere", "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY",
                            needs_key=True, needs_model=True),
    "deepinfra": RerankHost("deepinfra", "https://api.deepinfra.com/v1/inference",
                            "DEEPINFRA_API_KEY", needs_key=True, needs_model=True),
    # Decision models: one yes/no question per passage, ranked by P(yes).
    "typesafe": RerankHost("systemone", "https://api.typesafe.ai/v1", "TYPESAFE_API_KEY",
                           needs_key=True, default_model="jev-latest"),
}

CROSS_ENCODER_PROVIDERS = (*RERANK_HOSTS, "onnx")

# Kept for callers that import them.
COHERE_RERANK_URL = RERANK_HOSTS["cohere"].base_url
JINA_RERANK_URL = RERANK_HOSTS["jina"].base_url
VOYAGE_RERANK_URL = RERANK_HOSTS["voyage"].base_url

# Jev scores one Noul (yes/no) question per passage. The state carries the
# query and every passage once; questions are evaluated in parallel.
SYSTEMONE_QUESTION = "Does passage `{pid}` in `passages` help answer `query`?"
SYSTEMONE_CRITERIA = {
    "true": "The passage answers the query or holds information someone asking it needs.",
    "false": "The passage is unrelated, or shares only words or a broad topic with the query.",
}


def _shape_for(provider: str, model: str | None) -> str:
    """The request format for `provider`. OpenRouter serves TypeSafe's
    decision models on its System One endpoint, not on /rerank."""
    if provider == "openrouter" and (model or "").lstrip("~").startswith("typesafe/"):
        return "systemone"
    return RERANK_HOSTS[provider].shape


BodyLookup = Callable[[SearchResult], str]


class RerankError(RuntimeError):
    """The reranker could not produce an order (provider down, bad key, ...)."""


def rerank_enabled() -> bool:
    """Server-wide off switch. Operations can disable rerank via env var."""
    return os.environ.get("AMPERSTAND_RERANK_ENABLED", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


@dataclass
class RerankOutcome:
    results: list[SearchResult]
    applied: bool
    kind: str
    error: str | None = None
    # How many of the top candidates were sent to the reranker; results
    # past this position keep their fused order.
    pool: int = 0


# ── shared helpers ───────────────────────────────────────────────────


def _passages(
    candidates: Sequence[SearchResult], body_lookup: BodyLookup, max_chars: int,
) -> list[dict[str, Any]]:
    items = []
    for i, c in enumerate(candidates):
        try:
            body = body_lookup(c)
        except Exception:  # noqa: BLE001
            body = ""
        if not body:
            body = c.snippet or ""
        items.append({
            "id": i,
            "title": c.section_title or "",
            "path": " > ".join(c.section_path) if c.section_path else "",
            "text": body[:max_chars],
        })
    return items


def _passage_text(item: dict[str, Any]) -> str:
    """Flatten a passage for cross-encoders: heading context + body."""
    head = item["path"] or item["title"]
    return f"{head}\n{item['text']}" if head else item["text"]


def _apply_scores(
    candidates: Sequence[SearchResult], scores: Mapping[int, float], limit: int,
) -> list[SearchResult]:
    """Re-order by score desc; unscored candidates keep their fused position."""
    indexed = list(enumerate(candidates))
    indexed.sort(key=lambda p: (-scores.get(p[0], float("-inf")), p[0]))
    return [
        # Surface the rerank score on the SearchResult so the UI can show
        # "why this came back first" — negative so lower=better matches
        # the rest of the codebase's score convention.
        replace(c, score=-scores.get(i, 0.0))
        for i, c in indexed[:limit]
    ]


class RerankCache:
    """Recent rerank results, so the next page of a reranked search does not
    rerank again: that costs seconds, and an LLM grader can order the same
    candidates differently each time, which would repeat or skip results
    between pages.

    A result is reused while the query and the candidates sent to the
    reranker are the same; a new doc that reaches them means a new rerank.
    The unscored tail always comes from the current candidates.
    """

    def __init__(self, *, ttl_s: float = 300.0, size: int = 32,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl_s = ttl_s
        self.size = size
        self._clock = clock
        self._entries: OrderedDict[tuple, tuple[float, RerankOutcome]] = OrderedDict()
        self._lock = threading.Lock()

    def rerank(
        self,
        reranker: BaseReranker,
        query: str,
        candidates: Sequence[SearchResult],
        body_lookup: BodyLookup,
        *,
        limit: int = 10,
    ) -> RerankOutcome:
        candidates = list(candidates)
        head = candidates[: reranker.max_candidates]
        key = (id(reranker), reranker.kind, reranker.provider, query,
               tuple((c.doc_id, tuple(c.section_path)) for c in head))
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and now - entry[0] < self.ttl_s:
                self._entries.move_to_end(key)
                cached = entry[1]
                results = cached.results[: cached.pool] + candidates[cached.pool:]
                return replace(cached, results=results[:limit])
        outcome = reranker.rerank(query, candidates, body_lookup, limit=limit)
        if outcome.applied and len(outcome.results) >= outcome.pool:
            with self._lock:
                self._entries[key] = (now, outcome)
                self._entries.move_to_end(key)
                while len(self._entries) > self.size:
                    self._entries.popitem(last=False)
        return outcome


def section_body_lookup(store: Any) -> BodyLookup:
    """A memoized (doc_id, section_path) → section body reader over a
    MarkdownStore, for the passages a reranker scores.

    Candidates often share a source doc, so each doc is parsed once per
    lookup. A missing doc reads as "", which the reranker replaces with the
    candidate's snippet. A section path the doc no longer has reads as the
    whole doc's text: a vector embedded before the parser changed can carry
    a path the current parse doesn't produce.
    """
    from amperstand_core.search.parser import parse_sections
    from amperstand_core.store.errors import NotFound

    doc_cache: dict[str, dict[tuple | None, str]] = {}

    def lookup(c: SearchResult) -> str:
        section_map = doc_cache.get(c.doc_id)
        if section_map is None:
            try:
                doc = store.get(c.doc_id)
            except NotFound:
                doc_cache[c.doc_id] = {}
                return ""
            sections = parse_sections(doc.body, doc_title=doc.meta.title)
            # Without link targets: a passage is cut to max_chars, which one
            # tracking link could fill on its own.
            section_map = {tuple(s.path): searchable_text(s.body).strip() for s in sections}
            section_map[None] = "\n\n".join(filter(None, section_map.values()))
            doc_cache[c.doc_id] = section_map
        path = tuple(c.section_path)
        return section_map[path] if path in section_map else section_map.get(None, "")

    return lookup


# ── rerankers ────────────────────────────────────────────────────────


class BaseReranker:
    kind: str = "none"
    provider: str = "none"

    def __init__(
        self,
        *,
        max_chars: int = RERANK_MAX_CHARS,
        fail_mode: str = "soft",
        max_candidates: int = RERANK_MAX_CANDIDATES,
    ) -> None:
        self.max_chars = max_chars
        self.fail_mode = fail_mode
        self.max_candidates = max(1, max_candidates)

    @property
    def available(self) -> bool:
        return True

    def unavailable_reason(self) -> str | None:
        return None

    def describe(self) -> dict[str, object]:
        return {"kind": self.kind, "provider": self.provider}

    def rerank(
        self,
        query: str,
        candidates: Sequence[SearchResult],
        body_lookup: BodyLookup,
        *,
        limit: int = 10,
    ) -> RerankOutcome:
        candidates = list(candidates)
        if not candidates:
            return RerankOutcome([], applied=False, kind=self.kind)
        # Score only the head; _apply_scores keeps the unscored tail in
        # fused order after it.
        head = candidates[: self.max_candidates]
        items = _passages(head, body_lookup, self.max_chars)
        try:
            scores = self._score(query, items)
        except RerankError as exc:
            if self.fail_mode == "hard":
                raise
            logger.warning("rerank (%s/%s) failed: %s; returning fused order",
                           self.kind, self.provider, exc)
            return RerankOutcome(candidates[:limit], applied=False, kind=self.kind, error=str(exc))
        if not scores:
            msg = "reranker returned no scores"
            if self.fail_mode == "hard":
                raise RerankError(msg)
            logger.warning("rerank: %s; returning fused order", msg)
            return RerankOutcome(candidates[:limit], applied=False, kind=self.kind, error=msg)
        return RerankOutcome(_apply_scores(candidates, scores, limit), applied=True,
                             kind=self.kind, pool=len(head))

    def _score(self, query: str, items: list[dict[str, Any]]) -> dict[int, float]:  # pragma: no cover
        raise NotImplementedError


class NoReranker(BaseReranker):
    kind = "none"

    @property
    def available(self) -> bool:
        return False

    def unavailable_reason(self) -> str | None:
        return "rerank is disabled on this server (AMPERSTAND_RERANK_KIND=none)"

    def rerank(self, query, candidates, body_lookup, *, limit=10) -> RerankOutcome:
        return RerankOutcome(list(candidates)[:limit], applied=False, kind="none",
                             error=self.unavailable_reason())


class LLMReranker(BaseReranker):
    """The original grader: one JSON-mode chat completion scoring every
    passage 0-10. Works against OpenAI or any OpenAI-compatible chat host."""

    kind = "llm"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_LLM_MODEL,
        base_url: str | None = None,
        provider: str = "openai",
        timeout_s: float = 20.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.provider = provider
        self.timeout_s = timeout_s

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def unavailable_reason(self) -> str | None:
        if not self.api_key:
            return ("Rerank was requested but is disabled. Set OPENAI_API_KEY "
                    "(or AMPERSTAND_RERANK_API_KEY) on the server to enable.")
        return None

    def describe(self) -> dict[str, object]:
        return {"kind": self.kind, "provider": self.provider, "model": self.model}

    def _score(self, query: str, items: list[dict[str, Any]]) -> dict[int, float]:
        if not self.api_key:
            raise RerankError("OPENAI_API_KEY not set")
        prompt = (
            f"You are a search relevance judge. Rate each passage on how well "
            f"it answers the query, 0-10 (10 = directly answers, 5 = related, "
            f"0 = unrelated). Be strict: most passages should score below 5.\n\n"
            f"Query: {query}\n\n"
            f"Passages:\n{json.dumps(items, ensure_ascii=False)}\n\n"
            f"Return JSON: {{\"scores\": [{{\"id\": <int>, \"score\": <int>}}, ...]}}"
        )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RerankError("openai package not installed") from exc
        try:
            kwargs: dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout_s}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            client = OpenAI(**kwargs)
            resp = client.chat.completions.create(
                model=self.model,
                response_format={"type": "json_object"},
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            parsed = json.loads(resp.choices[0].message.content or "{}")
        except Exception as exc:  # noqa: BLE001
            raise RerankError(f"LLM call failed: {exc}") from exc
        return {
            int(s["id"]): float(s["score"])
            for s in parsed.get("scores", [])
            if isinstance(s, dict) and "id" in s and "score" in s
        }


class HTTPCrossEncoderReranker(BaseReranker):
    """A scoring model behind an HTTP API: any host in RERANK_HOSTS.

    Request/response formats (`shape`), verified Dec 2026:
      tei        POST {base}/rerank {query, texts, raw_scores:false, truncate:true}
                 → [{index, score}]
      cohere     POST {base}/rerank {query, documents, model?, top_n}
                 → {results:[{index, relevance_score}]}
                 Cohere, Jina, Infinity, OpenRouter, Fireworks, vLLM, ...
      voyage     POST {base}/rerank {query, documents, model, top_k}
                 → {data:[{index, relevance_score}]}
      deepinfra  POST {base}/{model} {queries:[query], documents}
                 → {scores:[float, ...]}   (one per document, in order)
      systemone  POST {base}/systemone {model, state, questions}
                 → {answers:{<id>:{noul}}}  (TypeSafe Jev, direct or via OpenRouter)
    """

    kind = "cross_encoder"

    def __init__(
        self,
        *,
        provider: str,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 20.0,
        transport: httpx.BaseTransport | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        host = RERANK_HOSTS.get(provider)
        if host is None:
            raise RerankError(
                f"unknown rerank provider {provider!r}; one of {', '.join(RERANK_HOSTS)}"
            )
        self.provider = provider
        base_url = base_url or host.base_url
        if not base_url:
            raise RerankError(f"AMPERSTAND_RERANK_BASE_URL is required for provider={provider}")
        if host.needs_key and not api_key:
            hint = f" (or {host.key_env})" if host.key_env else ""
            raise RerankError(f"AMPERSTAND_RERANK_API_KEY{hint} is required for provider={provider}")
        model = model or host.default_model
        if host.needs_model and not model:
            raise RerankError(f"AMPERSTAND_RERANK_MODEL is required for provider={provider}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.shape = _shape_for(provider, model)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(headers=headers, timeout=timeout_s, transport=transport)

    def describe(self) -> dict[str, object]:
        return {"kind": self.kind, "provider": self.provider, "model": self.model,
                "shape": self.shape, "base_url": self.base_url}

    # ── request ──

    def _url(self) -> str:
        if self.shape == "deepinfra":
            return f"{self.base_url}/{self.model}"
        if self.shape == "systemone":
            return f"{self.base_url}/systemone"
        return f"{self.base_url}/rerank"

    def _body(self, query: str, docs: list[str]) -> dict[str, Any]:
        if self.shape == "tei":
            return {"query": query, "texts": docs, "raw_scores": False, "truncate": True}
        if self.shape == "deepinfra":
            return {"queries": [query], "documents": docs}
        if self.shape == "systemone":
            ids = _systemone_ids(len(docs))
            return {
                "model": self.model,
                "state": {"query": query, "passages": dict(zip(ids, docs))},
                "questions": {
                    pid: {"type": "noul",
                          "instructions": SYSTEMONE_QUESTION.format(pid=pid),
                          "criteria": SYSTEMONE_CRITERIA}
                    for pid in ids
                },
            }
        body: dict[str, Any] = {"query": query, "documents": docs}
        if self.model:
            body["model"] = self.model
        if self.shape == "voyage":
            body["top_k"] = len(docs)
        else:
            body["top_n"] = len(docs)
        return body

    # ── response ──

    def _parse(self, payload: Any, n_docs: int) -> dict[int, float]:
        if isinstance(payload, dict) and payload.get("error"):
            raise RerankError(f"{self.provider} rerank error: {str(payload['error'])[:300]}")
        scores: dict[int, float] = {}
        if self.shape == "deepinfra":
            vals = payload.get("scores") if isinstance(payload, dict) else None
            for i, v in enumerate(vals or []):
                if i < n_docs and isinstance(v, (int, float)):
                    scores[i] = float(v)
            return scores
        if self.shape == "systemone":
            answers = payload.get("answers") if isinstance(payload, dict) else None
            for i, pid in enumerate(_systemone_ids(n_docs)):
                ans = (answers or {}).get(pid)
                if isinstance(ans, dict) and isinstance(ans.get("noul"), (int, float)):
                    scores[i] = float(ans["noul"])
            return scores
        if isinstance(payload, list):                       # TEI
            rows: Any = payload
        elif isinstance(payload, dict):
            rows = payload.get("results") or payload.get("data") or []
        else:
            rows = []
        for r in rows:
            if not isinstance(r, dict) or "index" not in r:
                continue
            val = r.get("relevance_score", r.get("score"))
            if val is None:
                continue
            idx = int(r["index"])
            if 0 <= idx < n_docs:
                scores[idx] = float(val)
        return scores

    def _score(self, query: str, items: list[dict[str, Any]]) -> dict[int, float]:
        docs = [_passage_text(it) for it in items]
        try:
            resp = self._client.post(self._url(), json=self._body(query, docs))
        except httpx.HTTPError as exc:
            raise RerankError(f"{self.provider} rerank request failed: {exc}") from exc
        if resp.status_code >= 300:
            raise RerankError(f"{self.provider} rerank HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise RerankError(f"{self.provider} rerank returned non-JSON") from exc
        return self._parse(payload, len(docs))


def _systemone_ids(n: int) -> list[str]:
    return [f"p{i:02d}" for i in range(n)]


class ONNXCrossEncoderReranker(BaseReranker):
    """In-process cross-encoder (optional extra: amperstand-core[onnx]).

    Tested with cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
    (`onnx/model_quint8_avx2.onnx`): query/passage pairs → one logit each.
    """

    kind = "cross_encoder"
    provider = "onnx"

    def __init__(
        self,
        *,
        model_dir: str,
        onnx_file: str = "onnx/model.onnx",
        threads: int = 1,
        max_tokens: int = 512,
        batch_size: int = 8,
        model: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        try:
            import numpy as np  # noqa: F401
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RerankError(
                "onnx reranker needs onnxruntime+tokenizers+numpy; "
                "pip install 'amperstand-core[onnx]'"
            ) from exc
        from pathlib import Path

        d = Path(model_dir)
        if not (d / "tokenizer.json").exists() or not (d / onnx_file).exists():
            raise RerankError(f"onnx reranker: missing tokenizer.json or {onnx_file} in {d}")
        self.model = model or d.name
        self.batch_size = max(1, batch_size)
        self._tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self._tok.enable_truncation(max_tokens)
        self._tok.no_padding()
        pad = self._tok.token_to_id("<pad>")
        self._pad_id = pad if pad is not None else 0
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        so.inter_op_num_threads = 1
        # Every batch has a different sequence length. The default CPU arena and
        # memory-pattern cache keep each shape's peak and never return it, which
        # took a 1 GB server to 2.3 GB on a 2 GB droplet. Allocate per run instead.
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        self._sess = ort.InferenceSession(str(d / onnx_file), so, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}

    def describe(self) -> dict[str, object]:
        return {"kind": self.kind, "provider": self.provider, "model": self.model}

    def _score(self, query: str, items: list[dict[str, Any]]) -> dict[int, float]:
        import numpy as np

        docs = [_passage_text(it) for it in items]
        scores: dict[int, float] = {}
        try:
            for start in range(0, len(docs), self.batch_size):
                chunk = docs[start : start + self.batch_size]
                encs = self._tok.encode_batch([(query, d) for d in chunk])
                L = max(len(e.ids) for e in encs)
                ids = np.full((len(encs), L), self._pad_id, dtype=np.int64)
                mask = np.zeros((len(encs), L), dtype=np.int64)
                for r, e in enumerate(encs):
                    ids[r, : len(e.ids)] = e.ids
                    mask[r, : len(e.ids)] = 1
                feeds = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self._inputs:
                    feeds["token_type_ids"] = np.zeros_like(ids)
                logits = self._sess.run(None, feeds)[0]
                for r in range(len(chunk)):
                    scores[start + r] = float(np.asarray(logits[r]).reshape(-1)[0])
        except Exception as exc:  # noqa: BLE001
            raise RerankError(f"onnx reranker failed: {exc}") from exc
        return scores


# ── config + factory ─────────────────────────────────────────────────


@dataclass
class RerankConfig:
    kind: str = "llm"
    provider: str = "openai"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    max_chars: int = RERANK_MAX_CHARS
    max_candidates: int = RERANK_MAX_CANDIDATES
    timeout_s: float = 20.0
    fail_mode: str = "soft"
    onnx_dir: str | None = None
    onnx_file: str = "onnx/model.onnx"
    onnx_threads: int = 1
    onnx_max_tokens: int = 512
    extra: dict[str, str] = field(default_factory=dict)


def _key_env(provider: str) -> str | None:
    """The vendor variable a provider's key falls back to."""
    if provider in LLM_PROVIDERS:
        return "OPENAI_API_KEY"
    host = RERANK_HOSTS.get(provider)
    return host.key_env if host else None


def _infer_kind(provider: str | None) -> str:
    """AMPERSTAND_RERANK_KIND is optional: the provider says what it is."""
    if provider is None or provider in LLM_PROVIDERS:
        return "llm"
    if provider == "none":
        return "none"
    if provider in CROSS_ENCODER_PROVIDERS:
        return "cross_encoder"
    raise RerankError(
        f"AMPERSTAND_RERANK_PROVIDER={provider!r} is not one of "
        f"{', '.join((*LLM_PROVIDERS, *CROSS_ENCODER_PROVIDERS, 'none'))}"
    )


def rerank_config_from_env(env: Mapping[str, str] | None = None) -> RerankConfig:
    e = os.environ if env is None else env
    g = lambda k, d=None: (e.get(k) or "").strip() or d  # noqa: E731
    provider = g("AMPERSTAND_RERANK_PROVIDER")
    provider = provider.lower().replace("-", "_") if provider else None
    raw_kind = g("AMPERSTAND_RERANK_KIND")
    kind = raw_kind.lower().replace("-", "_") if raw_kind else _infer_kind(provider)
    if kind not in KINDS:
        raise RerankError(f"AMPERSTAND_RERANK_KIND={kind!r} is not one of {', '.join(KINDS)}")
    if not provider:
        provider = "openai" if kind == "llm" else ("tei" if kind == "cross_encoder" else "none")
    if kind == "llm" and provider not in LLM_PROVIDERS:
        raise RerankError(f"rerank kind=llm needs provider in {LLM_PROVIDERS}, got {provider!r}")
    if kind == "cross_encoder" and provider not in CROSS_ENCODER_PROVIDERS:
        raise RerankError(
            f"rerank kind=cross_encoder needs provider in {CROSS_ENCODER_PROVIDERS}, got {provider!r}"
        )
    model = g("AMPERSTAND_RERANK_MODEL") or (DEFAULT_LLM_MODEL if kind == "llm" else None)
    key_env = _key_env(provider)
    api_key = g("AMPERSTAND_RERANK_API_KEY") or (g(key_env) if key_env else None)
    base_url = g("AMPERSTAND_RERANK_BASE_URL")
    if not base_url and provider == "openai":
        base_url = g("OPENAI_BASE_URL")
    fail_mode = (g("AMPERSTAND_RERANK_FAIL_MODE", "soft") or "soft").lower()
    if fail_mode not in ("soft", "hard"):
        raise RerankError("AMPERSTAND_RERANK_FAIL_MODE must be soft|hard")
    raw_cands = g("AMPERSTAND_RERANK_MAX_CANDIDATES", str(RERANK_MAX_CANDIDATES))
    try:
        max_candidates = int(raw_cands)
    except ValueError:
        max_candidates = 0
    if max_candidates < 1:
        raise RerankError(
            f"AMPERSTAND_RERANK_MAX_CANDIDATES must be a positive integer, got {raw_cands!r}"
        )
    return RerankConfig(
        kind=kind, provider=provider, model=model, base_url=base_url, api_key=api_key,
        max_chars=int(g("AMPERSTAND_RERANK_MAX_CHARS", str(RERANK_MAX_CHARS)) or RERANK_MAX_CHARS),
        max_candidates=max_candidates,
        timeout_s=float(g("AMPERSTAND_RERANK_TIMEOUT_S", "20") or 20),
        fail_mode=fail_mode,
        onnx_dir=g("AMPERSTAND_RERANK_ONNX_DIR"),
        onnx_file=g("AMPERSTAND_RERANK_ONNX_FILE", "onnx/model.onnx") or "onnx/model.onnx",
        onnx_threads=int(g("AMPERSTAND_RERANK_ONNX_THREADS", "1") or 1),
        onnx_max_tokens=int(g("AMPERSTAND_RERANK_ONNX_MAX_TOKENS", "512") or 512),
    )


def build_reranker(cfg: RerankConfig, **overrides) -> BaseReranker:
    common = dict(max_chars=cfg.max_chars, fail_mode=cfg.fail_mode,
                  max_candidates=cfg.max_candidates)
    if cfg.kind == "none" or not rerank_enabled():
        return NoReranker(**common)
    if cfg.kind == "llm":
        return LLMReranker(
            api_key=cfg.api_key, model=cfg.model or DEFAULT_LLM_MODEL, base_url=cfg.base_url,
            provider=cfg.provider, timeout_s=cfg.timeout_s, **common,
        )
    if cfg.provider == "onnx":
        if not cfg.onnx_dir:
            raise RerankError("AMPERSTAND_RERANK_ONNX_DIR is required for provider=onnx")
        return ONNXCrossEncoderReranker(
            model_dir=cfg.onnx_dir, onnx_file=cfg.onnx_file, threads=cfg.onnx_threads,
            max_tokens=cfg.onnx_max_tokens, model=cfg.model, **common,
        )
    return HTTPCrossEncoderReranker(
        provider=cfg.provider, base_url=cfg.base_url, api_key=cfg.api_key, model=cfg.model,
        timeout_s=cfg.timeout_s, **common, **overrides,
    )


def build_reranker_from_env(env: Mapping[str, str] | None = None, **overrides) -> BaseReranker:
    return build_reranker(rerank_config_from_env(env), **overrides)


# ── back-compat wrapper ──────────────────────────────────────────────


def rerank_with_llm(
    query: str,
    candidates: Sequence[SearchResult],
    body_lookup: BodyLookup,
    *,
    limit: int = 10,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> list[SearchResult]:
    """Re-rank `candidates` by LLM-judged relevance to `query`.

    Kept for callers of the pre-provider API. On any LLM error returns the
    first `limit` candidates in their original (RRF) order — never raises.
    New code should use `build_reranker_from_env().rerank(...)`, which also
    reports whether the rerank was applied.
    """
    if not candidates:
        return []
    api_key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        logger.warning("rerank: OPENAI_API_KEY not set; falling back to RRF order")
        return list(candidates)[:limit]
    # Pre-provider behaviour: grade every candidate the caller passed.
    r = LLMReranker(api_key=api_key, model=model or RERANK_MODEL, base_url=base_url,
                    fail_mode="soft", max_candidates=len(candidates))
    return r.rerank(query, candidates, body_lookup, limit=limit).results
