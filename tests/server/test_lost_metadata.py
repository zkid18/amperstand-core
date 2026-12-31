from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from amperstand_core.extractor import _looks_like_challenge
from amperstand_core.server.admin_cli.cli import app as admin
from amperstand_core.server.app import app
from amperstand_core.server.vault_api.store_factory import reset_store_cache
from amperstand_core.store import MarkdownStore
from amperstand_core.store.lift import lift_front_matter

HEAD = {"Authorization": "Bearer devkey"}
FILE = """---
title: "Pricing: a guide"
source: https://blog.example/pricing
type: article
author: Ann Lee
captured: 2025-11-02T10:00:00Z
tags: [money]
rating: 5
---

# Pricing: a guide

Text.
"""


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AMPERSTAND_API_KEY", "devkey")
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    reset_store_cache()
    yield TestClient(app)
    reset_store_cache()


def post(client: TestClient, body: str, **fm) -> dict:
    r = client.post("/vault", headers=HEAD, json={"body": body, "frontmatter": fm})
    assert r.status_code == 201, r.text
    return r.json()


def test_a_whole_file_posted_as_the_body_keeps_its_metadata(client: TestClient) -> None:
    d = post(client, FILE)
    assert (d["title"], d["type"], d["source"]) == ("Pricing: a guide", "article", "https://blog.example/pricing")
    assert d["captured_at"].startswith("2025-11-02T10:00:00")
    assert d["tags"] == ["money"] and d["extra"] == {"author": "Ann Lee", "rating": 5}
    assert d["body"].startswith("# Pricing")
    assert post(client, FILE)["id"] == d["id"]  # its source is known, so no second doc


def test_what_was_sent_beside_the_body_wins(client: TestClient) -> None:
    d = post(client, FILE, title="Mine", type="")
    assert (d["title"], d["type"]) == ("Mine", "article")


@pytest.mark.parametrize("body", [
    "Plain text.\n",
    "---\n\nA rule on top.\n\n---\n\nText.\n",
    "---\nstep: 1\n---\n\nA config example.\n",
    "---\ntitle: [broken\n---\n\nText.\n",
    "---\ntitle: {a: b}\n---\n\nText.\n",
])
def test_other_text_is_left_alone(body: str) -> None:
    assert lift_front_matter(body, {"x": 1}) == (body, {"x": 1})


def test_odd_dates_and_tags() -> None:
    _, fm = lift_front_matter("---\ntitle: 2027\ncaptured: soon\ntags: a, b\n---\nText\n", {})
    assert fm == {"title": "2027", "tags": ["a", "b"]}


def test_repair_lists_first_and_changes_only_on_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    store = MarkdownStore(tmp_path)
    lost = store.create(FILE).meta.id
    note = store.create("A note without a title.\n").meta.id
    before = store.get(lost).body

    r = CliRunner().invoke(admin, ["repair-metadata"])
    assert r.exit_code == 0, r.output
    assert "Pricing: a guide" in r.output and "1 doc(s) to repair" in r.output
    assert MarkdownStore(tmp_path).get(lost).body == before

    assert "1 doc(s) repaired" in CliRunner().invoke(admin, ["repair-metadata", "--apply"]).output
    fixed = MarkdownStore(tmp_path).get(lost)
    assert fixed.meta.title == "Pricing: a guide" and fixed.meta.content_type == "article"
    assert fixed.meta.captured_at.isoformat() == "2025-11-02T10:00:00+00:00"
    assert fixed.body.startswith("# Pricing")
    assert MarkdownStore(tmp_path).get(note).meta.title is None
    assert MarkdownStore(tmp_path).find_by_source("https://blog.example/pricing").id == lost
    assert "0 doc(s) to repair" in CliRunner().invoke(admin, ["repair-metadata"]).output


def test_the_page_shown_without_scripts_is_not_a_post() -> None:
    wall = ("JavaScript is not available. We’ve detected that JavaScript is disabled in this browser. "
            "Please enable JavaScript or switch to a supported browser to continue.")
    assert _looks_like_challenge(wall, "X", None, url="https://x.com/someone/status/1")
    assert not _looks_like_challenge("An essay on the web. " * 100 + wall, "On the web", None)


# ── what the front matter says, read the way it was written ─────────────────


def test_a_title_or_a_source_alone_is_enough() -> None:
    assert lift_front_matter("---\ntitle: Only a title\n---\nHi\n", {}) == ("Hi\n", {"title": "Only a title"})
    assert lift_front_matter("---\nsource: https://a.example/\n---\nHi\n", {}) == (
        "Hi\n", {"source": "https://a.example/"})


def test_url_is_a_source() -> None:
    _, fm = lift_front_matter("---\ntitle: T\nurl: https://u.example/p\n---\nHi\n", {})
    assert fm == {"title": "T", "source": "https://u.example/p"}
    _, fm = lift_front_matter("---\nsource: https://s.example/\nurl: https://u.example/\n---\nHi\n", {})
    assert fm == {"source": "https://s.example/", "url": "https://u.example/"}


def test_only_a_link_is_a_source() -> None:
    # A web clipper's `source: x.com` names the site, not the post: seven
    # different posts with it would all be taken for one.
    block = "---\ntitle: T\nsource: x.com\nurl: https://x.com/a/status/1\n---\nHi\n"
    _, fm = lift_front_matter(block, {})
    assert fm == {"title": "T", "source": "https://x.com/a/status/1", "site": "x.com"}
    _, fm = lift_front_matter("---\ntitle: T\nsource: x.com\n---\nHi\n", {})
    assert fm == {"title": "T", "site": "x.com"}
    assert lift_front_matter("---\nsource: x.com\n---\nHi\n", {}) == ("---\nsource: x.com\n---\nHi\n", {})
    _, fm = lift_front_matter("---\ntitle: T\nsource: email://msg-id/a@b\n---\nHi\n", {})
    assert fm["source"] == "email://msg-id/a@b"


def test_titles_stay_as_written() -> None:
    _, fm = lift_front_matter("---\ntitle: yes\n---\nHi\n", {})
    assert fm == {"title": "yes"}
    _, fm = lift_front_matter("---\ntitle: 1.10\n---\nHi\n", {})
    assert fm == {"title": "1.10"}


def test_several_authors_are_joined() -> None:
    body = '---\ntitle: T\nauthor:\n  - "[[Ann Lee]]"\n  - Bob\n---\nHi\n'
    assert lift_front_matter(body, {}) == ("Hi\n", {"title": "T", "author": "Ann Lee, Bob"})


@pytest.mark.parametrize("body", [
    "---\ntitle: T\nauthor: {name: Ann}\n---\nHi\n",
    "---\ntitle: T\nauthor: [{name: Ann}]\n---\nHi\n",
    "---\ntitle: [a, b]\nsource: https://l.example/\n---\nHi\n",
    "---\ntitle: T\nsource: {href: https://l.example/}\n---\nHi\n",
])
def test_a_field_that_is_not_text_keeps_the_block_in_the_body(body: str) -> None:
    assert lift_front_matter(body, {}) == (body, {})


def test_a_block_with_aliases_stays_in_the_body() -> None:
    rows = ["title: T", "a0: &a0 [x, x, x, x, x, x, x, x]"]
    rows += [f"a{i}: &a{i} [" + ", ".join([f"*a{i - 1}"] * 8) + "]" for i in range(1, 8)]
    body = "---\n" + "\n".join(rows) + "\n---\nHi\n"
    assert lift_front_matter(body, {}) == (body, {})


@pytest.mark.parametrize("block, when, left", [
    ("created: 2024-03-01", "2024-03-01T00:00:00", {}),
    ("date: 2023-05-06T07:08:09Z", "2023-05-06T07:08:09+00:00", {}),
    ("captured: 2025-01-01T00:00:00Z\ncreated: 2024-03-01", "2025-01-01T00:00:00+00:00",
     {"created": date(2024, 3, 1)}),
])
def test_created_and_date_say_when(block: str, when: str, left: dict) -> None:
    _, fm = lift_front_matter(f"---\ntitle: T\n{block}\n---\nHi\n", {})
    assert fm == {"title": "T", "captured_at": when, **left}


def test_a_date_that_does_not_read_as_one_is_kept() -> None:
    _, fm = lift_front_matter("---\ntitle: T\ndate: last spring\ncreated: 2024-03-01\n---\nHi\n", {})
    assert fm == {"title": "T", "date": "last spring", "captured_at": "2024-03-01T00:00:00"}


# ── POST and PUT ─────────────────────────────────────────────────────────────


def test_a_changed_file_updates_in_place_and_keeps_its_date(client: TestClient) -> None:
    first = post(client, FILE)
    again = post(client, FILE.replace("Text.", "Text, edited."))
    assert again["id"] == first["id"] and again["body"].endswith("Text, edited.\n")
    assert again["captured_at"] == first["captured_at"]
    assert "captured_at" not in again["extra"]


def test_put_moves_front_matter_too(client: TestClient) -> None:
    d = post(client, "A note.\n")
    r = client.put(f"/vault/{d['id']}", headers={**HEAD, "If-Match": d["content_hash"]},
                   json={"body": FILE})
    assert r.status_code == 200, r.text
    put = r.json()
    assert (put["title"], put["source"], put["type"]) == ("Pricing: a guide", "https://blog.example/pricing", "article")
    assert put["body"].startswith("# Pricing") and put["captured_at"].startswith("2025-11-02T10:00:00")
    assert "captured_at" not in put["extra"] and r.headers["ETag"] == put["content_hash"]
    stale = client.put(f"/vault/{d['id']}", headers={**HEAD, "If-Match": d["content_hash"]},
                       json={"body": FILE})
    assert stale.status_code == 412


def test_an_older_stray_date_is_dropped_on_the_next_write(tmp_path: Path) -> None:
    store = MarkdownStore(tmp_path)
    doc = store.create("one\n", {"source": "https://s.example/", "captured_at": "2020-01-01T00:00:00Z"})
    store.update(doc.meta.id, "one\n", {"captured_at": "2021-01-01T00:00:00Z", "x": 1})
    meta = store.get(doc.meta.id).meta
    assert meta.captured_at.isoformat() == "2021-01-01T00:00:00+00:00" and meta.extra == {"x": 1}


# ── repair-metadata ──────────────────────────────────────────────────────────


def repair(*args: str):
    return CliRunner().invoke(admin, ["repair-metadata", *args])


def test_repair_leaves_docs_with_a_source_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    store = MarkdownStore(tmp_path)
    # What a feed saves: an empty title, its post's date, and the capture's
    # own front matter with the day it was read.
    saved = store.create(
        "---\ntitle: ''\nsource: https://essays.example/one\ntype: article\n"
        "captured: '2026-12-01T09:00:00Z'\n---\n\n# \n\nEssay.\n",
        {"title": "", "source": "https://essays.example/one", "type": "article",
         "feed_url": "https://essays.example/feed", "captured_at": "2019-04-01T00:00:00Z"},
    ).meta
    r = repair("--apply")
    assert r.exit_code == 0, r.output
    assert "0 doc(s) repaired" in r.output
    after = MarkdownStore(tmp_path).get(saved.id)
    assert after.meta.captured_at == saved.captured_at and after.meta.content_hash == saved.content_hash


def test_repair_keeps_a_feed_docs_date(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    store = MarkdownStore(tmp_path)
    saved = store.create(FILE, {"feed_url": "https://blog.example/feed",
                                "captured_at": "2019-04-01T00:00:00Z"}).meta
    r = repair("--apply")
    assert r.exit_code == 0 and "1 doc(s) repaired" in r.output and "->" not in r.output
    after = MarkdownStore(tmp_path).get(saved.id).meta
    assert after.title == "Pricing: a guide" and after.captured_at == saved.captured_at


def test_repair_shows_the_date_it_would_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    saved = MarkdownStore(tmp_path).create(FILE).meta
    r = repair()
    old = saved.captured_at.strftime("%Y-%m-%d %H:%M")
    assert f"{old} -> 2025-11-02 10:00" in r.output


def test_repair_reports_a_source_another_doc_has(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    store = MarkdownStore(tmp_path)
    good = store.create("# Pricing\n\nText.\n", {"title": "Pricing", "source": "https://blog.example/pricing"}).meta.id
    first = store.create(FILE).meta.id
    second = store.create(FILE).meta.id
    r = repair()
    assert r.exit_code == 0, r.output
    assert f"is also on {good}\n" in r.output and f"is also on {good}, {first}\n" in r.output
    assert "2 of them share a source with another doc" in r.output
    assert "dedupe_by_source.py" in r.output and second in r.output


def test_repair_skips_what_it_cannot_read_and_does_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    store = MarkdownStore(tmp_path)
    orphan = store.create(FILE.replace("pricing", "orphan")).meta
    (tmp_path / ".store" / "by-id" / f"{orphan.id}.path").unlink()
    (tmp_path / "docs" / "broken.md").write_text("no front matter\n", encoding="utf-8")
    lost = store.create(FILE).meta.id
    r = repair("--apply")
    assert r.exit_code == 1
    assert f"{orphan.id} is not in the id index" in r.output and "broken.md" in r.output
    assert "1 doc(s) repaired" in r.output and "2 doc(s) skipped" in r.output
    assert MarkdownStore(tmp_path).get(lost).meta.title == "Pricing: a guide"
