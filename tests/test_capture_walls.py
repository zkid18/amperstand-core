"""Bot-check pages: which routes are tried, and what the error says.

Every page here is made up and nothing touches the network.
"""

from __future__ import annotations

import pytest

from amperstand_core import extractor, proxy, youtube
from amperstand_core.extractor import (
    CaptureWalledError,
    PageNotFoundError,
    _looks_like_challenge,
    extract_article,
    extract_article_from_html,
)

URL = "https://blog.example.com/pruning-pear-trees"
PASSIVE = '<script src="/cdn-cgi/challenge-platform/scripts/main.js"></script>'
PARAGRAPH = (
    "Pear trees fruit on short spurs, so the winter cut should keep them and "
    "take out the crossing branches that shade the middle of the tree. "
)


def _page(title: str, body: str, head: str = "") -> str:
    return (
        f"<html><head><title>{title}</title>{head}</head>"
        f"<body><article><h1>{title}</h1>{body}</article></body></html>"
    )


ARTICLE = _page("Pruning pear trees", "".join(f"<p>{i}. {PARAGRAPH}</p>" for i in range(20)))
ARTICLE_WITH_SCRIPT = ARTICLE.replace("</head>", PASSIVE + "</head>")
WALL = _page("Just a moment...", "<p>Enable JavaScript and cookies to continue.</p>", PASSIVE)
TITLE_WALL = _page("Just a moment...", "<p>Enable JavaScript and cookies to continue.</p>")
NOT_FOUND = _page("Page not found", "<p>The page you wanted has moved or never was here.</p>")


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    for env in proxy.PROXY_ENVS:
        monkeypatch.delenv(env, raising=False)


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch):
    """Serve a made-up page per route and record the routes that were used."""

    def serve(*, direct=None, via_proxy=None, browser=None) -> list[str]:
        used: list[str] = []

        def fetch_direct(url):
            used.append("direct")
            return direct

        def fetch_proxy(url):
            if proxy.get_proxy() is None:
                return None
            used.append("proxy")
            return via_proxy

        def fetch_browser(url):
            used.append("browser")
            if browser is None:
                raise RuntimeError("Chromium is not installed")
            return browser

        monkeypatch.setattr(extractor.trafilatura, "fetch_url", fetch_direct)
        monkeypatch.setattr(extractor, "_fetch_via_proxy", fetch_proxy)
        monkeypatch.setattr(extractor, "_fetch_with_playwright", fetch_browser)
        return used

    return serve


# ── which pages count as a wall ────────────────────────────────────


def test_article_with_a_background_cloudflare_script_is_kept(web) -> None:
    used = web(direct=ARTICLE_WITH_SCRIPT)
    assert "Pear trees fruit" in extract_article(URL).content_markdown
    assert used == ["direct"]


def test_clipped_article_with_a_background_cloudflare_script_is_kept() -> None:
    doc = extract_article_from_html(URL, ARTICLE_WITH_SCRIPT)
    assert doc.title == "Pruning pear trees"


def test_short_page_with_the_same_script_is_still_a_wall() -> None:
    assert _looks_like_challenge("One moment.", "Example blog", PASSIVE) is True


def test_long_page_titled_like_a_wall_is_still_a_wall() -> None:
    assert _looks_like_challenge(PARAGRAPH * 20, "Just a moment...", PASSIVE) is True


# ── which routes are tried ─────────────────────────────────────────


def test_wall_on_the_plain_fetch_goes_on_to_the_browser(web) -> None:
    used = web(direct=WALL, browser=ARTICLE)
    assert extract_article(URL).title == "Pruning pear trees"
    assert used == ["direct", "browser"]


def test_proxy_comes_before_the_browser(web, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", "http://proxy.example:8080")
    used = web(direct=WALL, via_proxy=ARTICLE, browser=ARTICLE)
    assert extract_article(URL).title == "Pruning pear trees"
    assert used == ["direct", "proxy"]


def test_blank_page_goes_on_to_the_browser(web) -> None:
    used = web(direct="<html><body><div id='app'></div></body></html>", browser=ARTICLE)
    assert extract_article(URL).title == "Pruning pear trees"
    assert used == ["direct", "browser"]


def test_browser_is_not_started_twice(web, monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_a, **_k):
        raise extractor.httpx.ConnectError("refused")

    used = web(direct=None, browser=WALL)
    monkeypatch.setattr(extractor.httpx, "get", refused)
    with pytest.raises(CaptureWalledError, match="Tried: headless browser"):
        extract_article(URL)
    assert used == ["direct", "browser"]


def test_short_real_page_does_not_start_the_browser(web) -> None:
    used = web(direct=_page("A short note", "<p>The shop is closed on Monday this week.</p>"))
    assert extract_article(URL).title == "A short note"
    assert used == ["direct"]


# ── what the error says ────────────────────────────────────────────


def test_error_names_the_marker_the_routes_and_the_way_out(web) -> None:
    web(direct=WALL, browser=WALL)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL)
    message = str(caught.value)
    assert message.startswith(f"Anti-bot wall served for {URL}: ")
    assert "/cdn-cgi/challenge-platform/" in message
    assert "Tried: direct, headless browser." in message
    assert "browser extension" in message
    assert "AMPERSTAND_HTTP_PROXY" in message


def test_error_names_the_title_when_that_was_the_sign(web) -> None:
    web(direct=TITLE_WALL)
    with pytest.raises(CaptureWalledError, match='the page title says "just a moment"'):
        extract_article(URL)


def test_error_does_not_suggest_a_proxy_that_is_already_set(
    web, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", "http://user:hunter2@proxy.example:8080")
    web(direct=WALL, via_proxy=WALL, browser=WALL)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL)
    assert "Tried: direct, proxy, headless browser." in str(caught.value)
    assert "AMPERSTAND_HTTP_PROXY" not in str(caught.value)
    assert "hunter2" not in str(caught.value)


def test_missing_page_is_not_called_a_bot_check(web) -> None:
    used = web(direct=NOT_FOUND, browser=ARTICLE)
    with pytest.raises(PageNotFoundError, match="Page not found"):
        extract_article(URL)
    assert used == ["direct"]


def test_blank_page_is_not_called_a_bot_check(web) -> None:
    web(direct="<html><body></body></html>", browser="<html><body></body></html>")
    with pytest.raises(ValueError, match="Failed to extract content"):
        extract_article(URL)


# ── the proxy setting ──────────────────────────────────────────────


@pytest.mark.parametrize("name", proxy.PROXY_ENVS)
def test_every_documented_name_sets_the_proxy(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, "http://proxy.example:8080")
    assert proxy.get_proxy() == "http://proxy.example:8080"
    assert youtube._proxy_url() == "http://proxy.example:8080"


def test_youtube_keeps_its_own_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", "http://shared.example:8080")
    monkeypatch.setenv("AMPERSTAND_YOUTUBE_PROXY", "http://video.example:8080")
    assert proxy.get_proxy() == "http://shared.example:8080"
    assert youtube._proxy_url() == "http://video.example:8080"
