"""What a sync does with feeds and pages as they are in the wild."""

from __future__ import annotations

import importlib
import logging
import os
import sqlite3
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import amperstand_core.feed as feed_mod
from amperstand_core.extractor import CaptureError, CaptureWalledError
from amperstand_core.feed import FeedEntry, parse_feed
from amperstand_core.models import CapturedContent, ContentType
from amperstand_core.server.app import app
from amperstand_core.server.feed_registry import FeedRegistry
from amperstand_core.server.vault_api.store_factory import reset_store_cache
from amperstand_core.store import MarkdownStore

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


def youtube_feed(description: str) -> str:
    return ('<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:media="http://search.yahoo.com/mrss/"><title>Channel</title><entry>'
            '<id>yt:video:dQw4w9WgXcQ</id><title>Video</title>'
            '<link rel="alternate" href="https://www.youtube.com/watch?v=dQw4w9WgXcQ"/>'
            '<published>2025-12-01T09:00:00+00:00</published>'
            f'<media:group><media:description>{description}</media:description></media:group>'
            '</entry></feed>')


@pytest.fixture(autouse=True)
def _local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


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


def docs(client: TestClient) -> list[dict]:
    items = client.get("/vault", headers=HEAD).json()["items"]
    return [client.get(f"/vault/{i['id']}", headers=HEAD).json() for i in items]


def article(url: str) -> CapturedContent:
    return CapturedContent(url=url, title="From the page", content_markdown="the page's own text")


def end_backoff() -> None:
    """Let every page that failed be fetched again, as if its wait were over."""
    with sqlite3.connect(feeds._registry().path) as conn:
        conn.execute("UPDATE entry_failures SET next_attempt_at = '2000-01-01T00:00:00Z'")


@pytest.mark.parametrize("status, body, why", [
    (404, "<html><body>gone</body></html>", "HTTP 404"),
    (500, "", "HTTP 500"),
    (200, "", "empty response (HTTP 200)"),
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
        raise CaptureWalledError("bot check", reason="made up")

    monkeypatch.setattr(feeds, "extract_article", blocked)
    site.pages["/feed"] = (200, rss(item(2, LONG), item(1)))
    r = sync(client, site.url + "/feed")
    assert (r["captured"], r["failed"], r["status"]) == (1, 1, "ok")
    assert "1 of 2 entries not saved, first: https://blog.example/1: bot check" == r["row"]["last_error"]
    assert r["row"]["last_new_at"]
    (doc,) = docs(client)
    assert doc["title"] == "Post 2" and "word word" in doc["body"] and "x()" not in doc["body"]
    assert doc["captured_at"].startswith("2025-12-02T09:00:00")
    assert doc["extra"]["captured_from"] == "feed"


def test_the_feeds_text_is_replaced_once_the_page_works(site, client: TestClient, monkeypatch) -> None:
    calls: list[str] = []
    up = False

    def page(url: str) -> CapturedContent:
        calls.append(url)
        if not up:
            raise CaptureError("Failed to fetch URL: timed out")
        return article(url)

    monkeypatch.setattr(feeds, "extract_article", page)
    site.pages["/feed"] = (200, rss(item(1, LONG)))
    assert sync(client, site.url + "/feed")["captured"] == 1
    first_new_at = client.get("/feeds", headers=HEAD).json()["items"][0]["last_new_at"]

    still_down = sync(client, site.url + "/feed")
    assert (still_down["captured"], still_down["skipped"], still_down["failed"]) == (0, 1, 0)
    (doc,) = docs(client)
    assert doc["extra"]["captured_from"] == "feed"
    assert len(calls) == 1  # the page waits out its backoff

    up = True
    end_backoff()
    r = sync(client, site.url + "/feed")
    assert (r["captured"], r["skipped"], r["failed"]) == (0, 1, 0)
    assert r["row"]["last_new_at"] == first_new_at
    (replaced,) = docs(client)
    assert replaced["id"] == doc["id"]
    assert "the page's own text" in replaced["body"] and "word word" not in replaced["body"]
    assert replaced["title"] == "From the page"
    assert replaced["extra"]["captured_from"] == "page"
    assert replaced["extra"]["feed_url"] == site.url + "/feed"
    assert replaced["captured_at"].startswith("2025-12-01T09:00:00")

    sync(client, site.url + "/feed")
    assert len(calls) == 2  # a page read once is not read again


def test_a_youtube_entry_waits_for_its_transcript(site, client: TestClient, monkeypatch) -> None:
    blocked = True

    def video(url: str) -> CapturedContent:
        if blocked:
            raise RuntimeError("No transcript: YouTube blocked this server's IP")
        return CapturedContent(url=url, title="Video", content_markdown="## Transcript\n\nhello",
                               content_type=ContentType.VIDEO)

    monkeypatch.setattr(feeds, "extract_youtube", video)
    site.pages["/yt"] = (200, youtube_feed("word " * 200))
    r = sync(client, site.url + "/yt")
    assert (r["captured"], r["failed"]) == (0, 1)
    assert docs(client) == []

    blocked = False
    assert sync(client, site.url + "/yt")["captured"] == 1
    (doc,) = docs(client)
    assert doc["type"] == "video" and "Transcript" in doc["body"]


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


def test_the_newest_entry_is_found_by_its_date(site, client: TestClient, monkeypatch) -> None:
    broken = {"https://blog.example/1"}

    def page(url: str) -> CapturedContent:
        if url in broken:
            raise RuntimeError("paywall")
        return CapturedContent(url=url, title="T", content_markdown="text")

    monkeypatch.setattr(feeds, "extract_article", page)
    site.pages["/feed"] = (200, rss(item(1), item(2)))  # oldest first
    assert sync(client, site.url + "/feed")["status"] == "ok"
    assert sync(client, site.url + "/feed")["status"] == "ok"  # only the oldest entry fails
    broken.add("https://blog.example/3")
    site.pages["/feed"] = (200, rss(item(1), item(2), item(3)))
    assert sync(client, site.url + "/feed")["status"] == "failed"


def test_an_entry_in_the_vault_is_not_fetched_again(site, client: TestClient, monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(feeds, "extract_article", lambda url: calls.append(url) or article(url))
    site.pages["/feed"] = (200, rss(item(1)))
    assert sync(client, site.url + "/feed")["captured"] == 1
    r = sync(client, site.url + "/feed")
    assert (r["captured"], r["skipped"]) == (0, 1)
    assert len(calls) == 1 and len(docs(client)) == 1


def test_a_save_that_fails_is_logged_with_its_traceback(site, client: TestClient, monkeypatch, caplog) -> None:
    def full(self, body, frontmatter_in=None):
        raise OSError("disk full")

    monkeypatch.setattr(feeds, "extract_article", article)
    monkeypatch.setattr(MarkdownStore, "create", full)
    site.pages["/feed"] = (200, rss(item(1)))
    with caplog.at_level(logging.WARNING):
        r = sync(client, site.url + "/feed")
    assert r["failed"] == 1 and "disk full" in r["row"]["last_error"]
    assert any(rec.exc_info and isinstance(rec.exc_info[1], OSError) for rec in caplog.records)


@pytest.mark.parametrize("html, is_post", [
    ("<p>" + "word " * 149 + "</p>", False),
    ("<p>" + "word " * 150 + "</p>", True),
    ("<p>" + "这是一个句子" * 40 + "</p>", False),  # 240 characters: 120 words
    ("<p>" + "这是一个句子" * 60 + "</p>", True),  # 360 characters: 180 words
])
def test_a_teaser_is_told_from_a_post(html: str, is_post: bool) -> None:
    entry = FeedEntry(url="https://blog.example/1", title="Post", content_html=html)
    assert (entry.full_text() is not None) is is_post


def test_reading_a_feed_leaves_its_posts_unparsed(site, monkeypatch) -> None:
    def parse(*a, **k):
        raise AssertionError("a post was parsed")

    monkeypatch.setattr(feed_mod, "BeautifulSoup", parse)
    site.pages["/feed"] = (200, rss(item(2, LONG), item(1, LONG)))
    assert len(parse_feed(site.url + "/feed").entries) == 2


def test_dates_do_not_depend_on_the_servers_time_zone() -> None:
    # A child process gets the zone: time.tzset is missing on some builds.
    code = ("import sys; from amperstand_core.feed import parse_feed; "
            "print(parse_feed(sys.stdin.read()).entries[0].published.isoformat())")
    out = subprocess.run(
        [sys.executable, "-c", code], input=rss(item(1)), capture_output=True, text=True,
        env={**os.environ, "TZ": "America/New_York"}, check=True,
    )
    assert out.stdout.split()[-1] == "2025-12-01T09:00:00+00:00"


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


# ── a page behind a lasting wall ───────────────────────────────────


def test_a_walled_page_is_not_fetched_at_every_sync(site, client: TestClient, monkeypatch) -> None:
    calls: list[str] = []

    def walled(url: str):
        calls.append(url)
        raise CaptureWalledError(f"Anti-bot wall served for {url}: made up.", reason="made up")

    monkeypatch.setattr(feeds, "extract_article", walled)
    site.pages["/feed"] = (200, rss(item(1)))  # a teaser: no text to fall back on
    first = sync(client, site.url + "/feed")
    assert first["failed"] == 1 and len(calls) == 1

    again = sync(client, site.url + "/feed")
    assert again["failed"] == 1 and len(calls) == 1
    assert "next try after" in again["row"]["last_error"]

    end_backoff()
    sync(client, site.url + "/feed")
    assert len(calls) == 2


def test_a_post_saved_from_the_feed_waits_before_its_page_is_tried_again(
    site, client: TestClient, monkeypatch
) -> None:
    calls: list[str] = []

    def walled(url: str):
        calls.append(url)
        raise CaptureWalledError("bot check", reason="made up")

    monkeypatch.setattr(feeds, "extract_article", walled)
    site.pages["/feed"] = (200, rss(item(1, LONG)))
    assert sync(client, site.url + "/feed")["captured"] == 1
    for _ in range(3):
        sync(client, site.url + "/feed")
    assert len(calls) == 1
    (doc,) = docs(client)
    assert doc["extra"]["captured_from"] == "feed"


def test_each_failure_doubles_the_wait(tmp_path: Path) -> None:
    from datetime import datetime, timezone

    registry = FeedRegistry(tmp_path / "feeds.db")
    url = "https://blog.example/1"

    def hours_left(next_at: str) -> float:
        due = datetime.fromisoformat(next_at.replace("Z", "+00:00"))
        return (due - datetime.now(timezone.utc)).total_seconds() / 3600

    waits = [round(hours_left(registry.record_entry_failure(url, "wall"))) for _ in range(9)]
    assert waits == [2, 4, 8, 16, 32, 64, 128, 168, 168]
    assert registry.entry_retry_at(url) is not None
    registry.clear_entry_failure(url)
    assert registry.entry_retry_at(url) is None


def test_a_page_that_reads_again_is_forgotten(site, client: TestClient, monkeypatch) -> None:
    up = False

    def page(url: str) -> CapturedContent:
        if not up:
            raise CaptureWalledError("bot check", reason="made up")
        return article(url)

    monkeypatch.setattr(feeds, "extract_article", page)
    site.pages["/feed"] = (200, rss(item(1)))
    sync(client, site.url + "/feed")
    assert feeds._registry().entry_retry_at("https://blog.example/1") is not None

    up = True
    end_backoff()
    assert sync(client, site.url + "/feed")["captured"] == 1
    with sqlite3.connect(feeds._registry().path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM entry_failures").fetchone()[0] == 0


def test_a_fault_that_is_not_a_page_failure_is_not_hidden(
    site, client: TestClient, monkeypatch
) -> None:
    def broken(url: str):
        raise TypeError("a bug in the extractor")

    monkeypatch.setattr(feeds, "extract_article", broken)
    site.pages["/feed"] = (200, rss(item(1, LONG)))
    r = sync(client, site.url + "/feed")
    assert (r["captured"], r["failed"]) == (0, 1)
    assert docs(client) == []
