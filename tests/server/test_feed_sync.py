"""What a sync does with feeds and pages as they are in the wild."""

from __future__ import annotations

import importlib
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from amperstand_core.feed import parse_feed
from amperstand_core.models import CapturedContent
from amperstand_core.server.app import app
from amperstand_core.server.feed_registry import FeedRegistry
from amperstand_core.server.vault_api.store_factory import reset_store_cache

# The package exports the APIRouter under the module's name.
feeds = importlib.import_module("amperstand_core.server.feed_api.router")

HEAD = {"Authorization": "Bearer devkey"}
LONG = "<p>" + "word " * 200 + "</p><script>x()</script>"


def rss(*items: str) -> str:
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>Blog</title>{"".join(items)}</channel></rss>'


def item(n: int, text: str = "teaser") -> str:
    return (f"<item><title>Post {n}</title><link>https://blog.example/{n}</link>"
            f"<pubDate>Mon, 0{n} Dec 2025 09:00:00 GMT</pubDate>"
            f"<description><![CDATA[{text}]]></description></item>")


@pytest.fixture
def site():
    """A web server. `site.pages[path] = (status, body)`."""
    pages: dict[str, tuple[int, str]] = {}

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, body = pages[self.path]
            self.send_response(status)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *a) -> None: ...

    srv = HTTPServer(("127.0.0.1", 0), H)
    srv.pages, srv.url = pages, f"http://127.0.0.1:{srv.server_port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AMPERSTAND_API_KEY", "devkey")
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    reset_store_cache()
    feeds.reset_registry_cache()
    yield TestClient(app)
    reset_store_cache()
    feeds.reset_registry_cache()


def sync(client: TestClient, url: str) -> dict:
    client.post("/feeds/register", headers=HEAD, json={"url": url})
    result = client.post("/feeds/sync", headers=HEAD).json()["results"][0]
    row = client.get("/feeds", headers=HEAD).json()["items"][0]
    return {**result, "row": row}


@pytest.mark.parametrize("status, body, why", [
    (404, "<html><body>gone</body></html>", "HTTP 404"),
    (500, "", "HTTP 500"),
    (200, "<html><body>Welcome to our new site</body></html>", "not an RSS or Atom feed"),
])
def test_an_address_without_a_feed_is_a_failure(site, client: TestClient, status: int, body: str, why: str) -> None:
    site.pages["/feed"] = (status, body)
    r = sync(client, site.url + "/feed")
    assert r["row"]["last_status"] == "failed"
    assert why in r["row"]["last_error"]


def test_a_new_feed_without_posts_is_fine(site, client: TestClient) -> None:
    site.pages["/feed"] = (200, rss())
    assert sync(client, site.url + "/feed")["row"]["last_status"] == "ok"


def test_the_feeds_own_text_is_used_when_the_page_fails(site, client: TestClient, monkeypatch) -> None:
    def blocked(url: str):
        raise RuntimeError("bot check")

    monkeypatch.setattr(feeds, "extract_article", blocked)
    site.pages["/feed"] = (200, rss(item(2, LONG), item(1)))
    r = sync(client, site.url + "/feed")
    assert (r["captured"], r["failed"], r["status"]) == (1, 1, "ok")
    assert "1 of 2 entries not saved, first: https://blog.example/1: bot check" == r["row"]["last_error"]
    assert r["row"]["last_new_at"]
    doc_id = client.get("/vault", headers=HEAD).json()["items"][0]["id"]
    doc = client.get(f"/vault/{doc_id}", headers=HEAD).json()
    assert doc["title"] == "Post 2" and "word word" in doc["body"] and "x()" not in doc["body"]
    assert doc["captured_at"].startswith("2025-12-02T09:00:00")


def test_a_newest_entry_that_fails_marks_the_feed(site, client: TestClient, monkeypatch) -> None:
    broken: set[str] = set()

    def page(url: str) -> CapturedContent:
        if url in broken:
            raise RuntimeError("paywall")
        return CapturedContent(url=url, title="T", content_markdown="text")

    monkeypatch.setattr(feeds, "extract_article", page)
    broken.add("https://blog.example/1")
    site.pages["/feed"] = (200, rss(item(2), item(1)))
    assert sync(client, site.url + "/feed")["status"] == "ok"
    assert sync(client, site.url + "/feed")["status"] == "ok"  # one old entry never works
    broken.add("https://blog.example/3")
    site.pages["/feed"] = (200, rss(item(3), item(2), item(1)))
    assert sync(client, site.url + "/feed")["status"] == "failed"


def test_a_page_with_another_address_is_saved_once(site, client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(feeds, "extract_article", lambda url: CapturedContent(
        url="https://www.blog.example/post", title="T", content_markdown="text"))
    site.pages["/feed"] = (200, rss(item(1)))
    assert sync(client, site.url + "/feed")["captured"] == 1
    r = sync(client, site.url + "/feed")
    assert (r["captured"], r["skipped"]) == (0, 1)
    assert len(client.get("/vault", headers=HEAD).json()["items"]) == 1


def test_dates_do_not_depend_on_the_servers_time_zone(site, monkeypatch: pytest.MonkeyPatch) -> None:
    site.pages["/feed"] = (200, rss(item(1)))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        entry = parse_feed(site.url + "/feed").entries[0]
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()
    assert entry.published.isoformat() == "2025-12-01T09:00:00+00:00"


def test_an_existing_registry_gets_the_new_column(tmp_path: Path) -> None:
    path = tmp_path / "feeds.db"
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE feeds (id TEXT PRIMARY KEY, url TEXT NOT NULL UNIQUE, name TEXT, "
                  "tags TEXT NOT NULL DEFAULT '[]', enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, "
                  "last_sync_at TEXT, last_status TEXT, last_error TEXT)")
        c.execute("INSERT INTO feeds(id, url, created_at) VALUES ('a', 'https://a.example', '2025-01-01T00:00:00Z')")
    reg = FeedRegistry(path)
    reg.record_sync("a", status="ok", new=2)
    assert reg.get("a")["last_new_at"]
    reg.record_sync("a", status="ok")
    assert reg.get("a")["last_new_at"]
