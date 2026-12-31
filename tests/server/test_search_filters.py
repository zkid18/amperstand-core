"""Search over HTTP: filters, one result per doc, paging, and what a hit says
about its doc. Vector tests use FakeEmbedder; no network."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from amperstand_core.server.app import app
from amperstand_core.server.vault_api import store_factory

from tests.fakes import FakeEmbedder, sqlite_vec_loadable

HEAD = {"Authorization": "Bearer devkey"}
TRACKER = "https://click.example.com/redirect/2/" + "aZ09" * 90
needs_vec = pytest.mark.skipif(not sqlite_vec_loadable(), reason="sqlite-vec not loadable here")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AMPERSTAND_API_KEY", "devkey")
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    store_factory.reset_store_cache()
    yield TestClient(app)
    store_factory.reset_store_cache()


@pytest.fixture
def vec_client(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> TestClient:
    monkeypatch.setenv("AMPERSTAND_EMBED_PROVIDER", "openai_compatible")
    monkeypatch.setenv("AMPERSTAND_EMBED_BASE_URL", "http://fake.invalid")
    monkeypatch.setenv("AMPERSTAND_EMBED_MODEL", "fake-model")
    monkeypatch.setenv("AMPERSTAND_EMBED_DIM", "64")
    monkeypatch.setattr(store_factory, "build_embedder", lambda cfg, **kw: FakeEmbedder(dim=64))
    store_factory.reset_store_cache()
    return client


def _add(client: TestClient, title: str, author: str, sender: str, date: str, body: str,
         kind: str = "newsletter") -> str:
    r = client.post("/vault", headers=HEAD, json={"body": body, "frontmatter": {
        "title": title, "author": author, "sender_email": sender, "type": kind,
        "captured_at": date,
    }})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _seed(client: TestClient) -> dict[str, str]:
    ids = {}
    for year in (2024, 2025, 2026):
        forecasts = "\n\n".join(
            f"## Forecast {i}\n\n[Open]({TRACKER}) forecasts about item {i}" for i in range(4)
        )
        ids[f"ada{year}"] = _add(
            client, f"Ada: forecasts for {year}", "Ada Park", "ada@news.example",
            f"{year - 1}-12-20T09:00:00Z", f"# Ada: forecasts for {year}\n\n{forecasts}\n",
        )
    # The words people would search for are in the title only.
    ids["bo"] = _add(client, "What 2027 holds: my forecasts", "Bó Lindqvist", "bo@letters.example",
                     "2026-12-17T09:00:00Z", f"[Open]({TRACKER}) Small teams ship more.\n")
    ids["video"] = _add(client, "A 2027 talk", "Cy", "", "2026-12-18T09:00:00Z",
                        "forecasts, on video\n", kind="video")
    return ids


def _search(client: TestClient, path: str = "/vault/search", **body) -> dict:
    r = client.post(path, headers=HEAD, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _ids(data: dict) -> list[str]:
    return [h["doc_id"] for h in data["results"]]


def test_filters_that_the_docs_promise_are_applied(client: TestClient) -> None:
    ids = _seed(client)
    data = _search(client, q="forecasts", since="2026-12-01", group_by="doc")
    assert set(_ids(data)) == {ids["bo"], ids["video"]}
    assert data["applied"] == {"since": "2026-12-01", "group_by": "doc",
                               "prefer_recent": False, "offset": 0}
    newsletters = _search(client, q="forecasts", since="2026-12-01", type="newsletter", group_by="doc")
    assert _ids(newsletters) == [ids["bo"]]
    assert set(_ids(_search(client, q="forecasts", until="2024-12-31", group_by="doc"))) == {
        ids["ada2024"], ids["ada2025"]}


def test_author_filter_takes_a_name_or_an_address(client: TestClient) -> None:
    ids = _seed(client)
    for author in ("bo lindqvist", "Lindqvist", "bo@letters.example", ["nobody", "bo"]):
        assert _ids(_search(client, q="forecasts", author=author, group_by="doc")) == [ids["bo"]]


def test_a_bad_date_is_a_400_that_names_it(client: TestClient) -> None:
    r = client.post("/vault/search", headers=HEAD, json={"q": "x", "since": "last week"})
    assert r.status_code == 400
    assert "last week" in r.json()["detail"]


def test_one_result_per_doc_described_well_enough_to_judge(client: TestClient) -> None:
    ids = _seed(client)
    sections = _search(client, q="forecasts", limit=50)
    assert len(_ids(sections)) > len(set(_ids(sections)))
    data = _search(client, q="forecasts", limit=50, group_by="doc")
    assert sorted(_ids(data)) == sorted(ids.values())
    hit = next(h for h in data["results"] if h["doc_id"] == ids["ada2026"])
    assert hit["title"] == "Ada: forecasts for 2026"
    assert hit["author"] == "Ada Park"
    assert hit["type"] == "newsletter"
    assert hit["captured_at"] == "2025-12-20T09:00:00Z"
    assert hit["matches"] >= 4
    assert "forecasts about item" in hit["snippet"]
    assert "click.example.com" not in hit["snippet"]


def test_a_section_page_is_not_filled_by_the_doc_whose_title_matches(client: TestClient) -> None:
    """Clients that ask for sections (the Telegram bot, older MCP servers) see
    every doc that mentions the word, not 19 sections of the one titled with it."""
    many = "\n\n".join(f"## S{j}\n\nplain words {j}" for j in range(30))
    titled = _add(client, "Zebra handbook", "Cy", "", "2026-12-11T00:00:00Z", many)
    other = _add(client, "Other", "Dee", "", "2026-12-11T00:00:00Z", "## Animals\n\nI saw a zebra once.")
    assert _ids(_search(client, q="zebra", limit=20)) == [other]
    assert set(_ids(_search(client, q="zebra", group_by="doc"))) == {titled, other}


def test_a_title_is_found_even_when_the_body_never_repeats_it(client: TestClient) -> None:
    ids = _seed(client)
    data = _search(client, q="my forecasts 2027", mode="keyword", group_by="doc")
    assert _ids(data) == [ids["bo"]]


def test_keyword_widens_when_no_doc_has_every_word_and_says_so(client: TestClient) -> None:
    _seed(client)
    data = _search(client, q="forecasts zeppelin", mode="keyword")
    assert data["results"]
    assert "every word" in data["meta"]["warnings"][0]


def test_fts_query_that_does_not_parse_is_searched_as_words(client: TestClient) -> None:
    ids = _seed(client)
    data = _search(client, q="Bó's forecasts: 2027", mode="fts", group_by="doc")
    assert ids["bo"] in _ids(data)
    assert "searched for the words instead" in data["meta"]["warnings"][0]
    assert _search(client, q="forecasts OR zeppelin", mode="fts")["meta"]["warnings"] == []


def test_a_query_with_no_words_finds_nothing_rather_than_failing(client: TestClient) -> None:
    _seed(client)
    for mode in ("any", "keyword", "substring", "fts", "hybrid"):
        data = _search(client, q="🚀 !!", mode=mode)
        assert data["results"] == [], mode
        assert any("no words to look for" in w for w in data["meta"]["warnings"]), mode
    r = client.post("/vault/search", headers=HEAD, json={"q": "   "})
    assert r.status_code == 400


def test_pages_continue_without_repeats(client: TestClient) -> None:
    ids = _seed(client)
    first = _search(client, q="forecasts", limit=2, group_by="doc")
    second = _search(client, q="forecasts", limit=2, offset=2, group_by="doc")
    third = _search(client, q="forecasts", limit=2, offset=4, group_by="doc")
    assert sorted(_ids(first) + _ids(second) + _ids(third)) == sorted(ids.values())
    assert [first["has_more"], second["has_more"], third["has_more"]] == [True, True, False]


def _long_docs(client: TestClient, docs: int, sections: int) -> set[str]:
    def body(i: int) -> str:
        return "\n\n".join(f"## Part {j}\n\nharbor crane log {i} {j}" for j in range(sections))

    return {_add(client, f"Log {i}", "Ada", "", "2026-12-01T00:00:00Z", body(i)) for i in range(docs)}


def test_one_result_per_doc_pages_through_docs_with_many_sections(client: TestClient) -> None:
    """1,200 matching sections in 60 docs: every doc is reachable, one page
    at a time, and has_more stays true until the last page."""
    ids = _long_docs(client, 60, 20)
    seen: list[str] = []
    offset = 0
    while True:
        data = _search(client, q="harbor crane", group_by="doc", limit=25, offset=offset)
        seen += _ids(data)
        if not data["has_more"]:
            break
        offset += 25
    assert sorted(seen) == sorted(ids)
    assert {h["matches"] for h in data["results"]} == {20}


def test_section_pages_reach_the_deepest_offset(client: TestClient) -> None:
    _long_docs(client, 31, 20)  # 620 matching sections
    deepest = _search(client, q="harbor crane", limit=100, offset=500)
    assert len(deepest["results"]) == 100
    assert deepest["has_more"] is True


def test_prefer_recent_lifts_new_docs_among_equal_matches(client: TestClient) -> None:
    old = _add(client, "Report", "A", "", "2020-01-01T00:00:00Z", "quarterly crane report\n")
    new = _add(client, "Report", "A", "", "2026-01-01T00:00:00Z", "quarterly crane report, again\n")
    assert _ids(_search(client, q="crane report", group_by="doc")) == [old, new]
    assert _ids(_search(client, q="crane report", group_by="doc", prefer_recent=True)) == [new, old]


def test_list_can_be_narrowed_by_author_type_and_capture_date(client: TestClient) -> None:
    ids = _seed(client)

    def listed(query: str) -> list[str]:
        r = client.get(f"/vault?order=captured&{query}", headers=HEAD)
        assert r.status_code == 200, r.text
        return [m["id"] for m in r.json()["items"]]

    assert listed("author=ada") == [ids["ada2026"], ids["ada2025"], ids["ada2024"]]
    assert listed("author=ada&captured_since=2025-01-01") == [ids["ada2026"]]
    assert listed("type=video") == [ids["video"]]
    assert listed("author=nobody") == []
    assert len(listed("limit=10")) == 5
    assert client.get("/vault?captured_since=soon", headers=HEAD).status_code == 400


def test_filtered_list_pages_with_its_cursor(client: TestClient) -> None:
    ids = _seed(client)
    first = client.get("/vault?order=captured&author=ada&limit=2", headers=HEAD).json()
    rest = client.get(
        f"/vault?order=captured&author=ada&limit=2&cursor={first['next_cursor']}", headers=HEAD
    ).json()
    assert [m["id"] for m in first["items"] + rest["items"]] == [
        ids["ada2026"], ids["ada2025"], ids["ada2024"]]


def test_authors_lists_who_is_in_the_vault(client: TestClient) -> None:
    _seed(client)
    r = client.get("/vault/authors", headers=HEAD)
    assert r.status_code == 200, r.text
    assert r.json()["items"][0] == {
        "author": "Ada Park", "docs": 3, "last_captured": "2025-12-20T09:00:00Z"}
    recent = client.get("/vault/authors?since=2026-01-01&type=newsletter", headers=HEAD).json()
    assert [a["author"] for a in recent["items"]] == ["Bó Lindqvist"]


# ── with vectors ────────────────────────────────────────────────────


@needs_vec
def test_filters_apply_before_the_nearest_neighbour_cut(vec_client: TestClient) -> None:
    """A filter on the KNN result would leave nothing when all the nearest
    sections belong to docs outside it."""
    wanted = _add(vec_client, "Far", "Zed", "", "2026-12-01T00:00:00Z", "unrelated words here\n")
    for i in range(450):
        _add(vec_client, f"Near {i}", "Ada", "", "2024-01-01T00:00:00Z", f"crane harbor {i}\n")
    for path in ("/vault/search/semantic", "/vault/search/hybrid"):
        data = _search(vec_client, path, q="crane harbor", since="2026-01-01", limit=5)
        assert _ids(data) == [wanted], path


@needs_vec
def test_semantic_and_hybrid_hits_are_described_too(vec_client: TestClient) -> None:
    ids = _seed(vec_client)
    for path in ("/vault/search/semantic", "/vault/search/hybrid"):
        data = _search(vec_client, path, q="small teams ship more", group_by="doc", limit=10)
        assert sorted(_ids(data)) == sorted(ids.values())
        hit = next(h for h in data["results"] if h["doc_id"] == ids["bo"])
        assert hit["title"] == "What 2027 holds: my forecasts"
        assert "ship more" in hit["snippet"].replace("<mark>", "").replace("</mark>", "")


@needs_vec
def test_related_can_return_one_result_per_doc(vec_client: TestClient) -> None:
    ids = _seed(vec_client)
    r = vec_client.get(f"/vault/{ids['bo']}/related?group_by=doc&limit=10", headers=HEAD)
    assert r.status_code == 200, r.text
    got = _ids(r.json())
    assert sorted(got) == sorted(set(ids.values()) - {ids["bo"]})
    assert all(h["title"] and h["snippet"] for h in r.json()["results"])


@needs_vec
def test_nearest_docs_reads_on_until_it_has_enough_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two long docs fill every KNN cut; the short ones behind them still come back."""
    from amperstand_core.search import Section, VectorIndex, vec_index

    monkeypatch.setattr(vec_index, "_KNN_MAX", 8)
    index = VectorIndex(tmp_path / "vec.db", dim=2)
    for doc_id, offset in (("long1", 0.0), ("long2", 0.02)):
        sections = [Section(title=f"s{j}", level=2, path=[doc_id, f"s{j}"], body="x") for j in range(10)]
        index.upsert_doc_sections(doc_id, sections, [[1.0, offset + 0.001 * j] for j in range(10)])
    for i in range(5):
        index.upsert_doc_sections(
            f"short{i}", [Section(title="s", level=2, path=[f"short{i}"], body="x")], [[1.0, 0.5 + i]]
        )
    docs = index.nearest_docs([1.0, 0.0], limit=7)
    assert [h.doc_id for h in docs] == ["long1", "long2", *(f"short{i}" for i in range(5))]
    assert docs[0].matches == 8
    narrowed = index.nearest_docs([1.0, 0.0], limit=5, doc_ids=["short3", "long2", "short1"])
    assert [h.doc_id for h in narrowed] == ["long2", "short1", "short3"]


@needs_vec
def test_hybrid_answers_a_query_with_no_words_from_vectors(vec_client: TestClient) -> None:
    _seed(vec_client)
    for path, body in (("/vault/search/hybrid", {}), ("/vault/search", {"mode": "hybrid"})):
        data = _search(vec_client, path, q="🚀", **body)
        assert data["results"], path
        assert any("only the vector index" in w for w in data["meta"]["warnings"]), path


def test_requests_during_the_first_build_wait_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refilling the keyword index after a schema change makes the first
    build slow; requests arriving meanwhile must not each build (and load
    an embedder) of their own."""
    import threading
    import time

    from amperstand_core.search import SearchIndexer

    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    store_factory.reset_store_cache()
    builds: list[int] = []
    real = SearchIndexer.bootstrap

    def slow_bootstrap(self, force: bool = False) -> int:
        builds.append(1)
        time.sleep(0.3)
        return real(self, force=force)

    monkeypatch.setattr(SearchIndexer, "bootstrap", slow_bootstrap)
    got: list[object] = []
    threads = [threading.Thread(target=lambda: got.append(store_factory.get_indexers()))
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    store_factory.reset_store_cache()
    assert len(builds) == 1
    assert len(got) == 4 and all(g is got[0] for g in got)
