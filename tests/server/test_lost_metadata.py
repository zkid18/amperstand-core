from __future__ import annotations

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
