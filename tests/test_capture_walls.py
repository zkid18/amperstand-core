"""Bot-check pages: which routes are tried, and what the error says.

Every page here is made up and nothing touches the network: trafilatura's
download, httpx and the headless browser are all replaced.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from amperstand_core import audio, extractor, proxy, youtube
from amperstand_core.extractor import (
    CaptureError,
    CaptureWalledError,
    PageNotFoundError,
    _looks_like_challenge,
    _wall_reason,
    extract_article,
    extract_article_from_html,
)

URL = "https://blog.example.com/pruning-pear-trees"
PROXY_URL = "http://user:hunter2@proxy.example:8080"
# Cloudflare adds this script to ordinary pages of the sites it fronts.
JSD = (
    "<script>(function(){var a=document.createElement('script');"
    "a.src='/cdn-cgi/challenge-platform/scripts/jsd/main.js';"
    "document.head.appendChild(a);})();</script>"
)
# The challenge page loads this one.
CHALLENGE = (
    '<script src="/cdn-cgi/challenge-platform/h/g/orchestrate/chl_page/v1?ray=8f1"></script>'
)
PARAGRAPH = (
    "Pear trees fruit on short spurs, so the winter cut should keep them and "
    "take out the crossing branches that shade the middle of the tree. "
)


def _page(title: str, body: str, head: str = "") -> str:
    return (
        f"<html><head><title>{title}</title>{head}</head>"
        f"<body><article><h1>{title}</h1>{body}</article></body></html>"
    )


def _article(paragraphs: int, head: str = "") -> str:
    body = "".join(f"<p>{i}. {PARAGRAPH}</p>" for i in range(paragraphs))
    return _page("Pruning pear trees", body, head)


ARTICLE = _article(20)
SHORT_ARTICLE = _article(6, JSD)  # about 900 characters of text
WALL = _page("Just a moment...", "<p>Enable JavaScript and cookies to continue.</p>", CHALLENGE)
TITLE_WALL = _page("Just a moment...", "<p>Enable JavaScript and cookies to continue.</p>")
NOT_FOUND = _page("Page not found", "<p>The page you wanted has moved or never was here.</p>")
BLANK = "<html><body><div id='app'></div></body></html>"


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    for env in proxy.PROXY_ENVS:
        monkeypatch.delenv(env, raising=False)


class Calls(list):
    """The routes used, in order, plus the trafilatura configs passed."""

    def __init__(self) -> None:
        super().__init__()
        self.configs: list = []


class Route:
    """What one route answers: a page with a status, or a refused connection."""

    def __init__(self, html: str | None = None, status: int = 200) -> None:
        self.html, self.status = html, status


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch):
    """Serve a made-up answer per route and record the calls, in order:
    "trafilatura", "httpx", "proxy", "browser"."""

    def serve(*, direct=None, via_proxy=None, browser=None) -> Calls:
        direct = direct if isinstance(direct, Route) else Route(direct)
        via_proxy = via_proxy if isinstance(via_proxy, Route) else Route(via_proxy)
        used = Calls()

        def fetch_url(url, **kwargs):
            used.append("trafilatura")
            used.configs.append(kwargs.get("config"))
            return direct.html if direct.status == 200 else None

        def get(url, *, proxy=None, **_kwargs):
            route = via_proxy if proxy else direct
            used.append("proxy" if proxy else "httpx")
            request = httpx.Request("GET", url)
            if route.html is None:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(route.status, text=route.html, request=request)

        def fetch_browser(url):
            used.append("browser")
            if isinstance(browser, Exception):
                raise browser
            if browser is None:
                raise RuntimeError("Executable doesn't exist at /opt/chromium/chrome")
            return browser

        monkeypatch.setattr(extractor.trafilatura, "fetch_url", fetch_url)
        monkeypatch.setattr(extractor.httpx, "get", get)
        monkeypatch.setattr(extractor, "_fetch_with_playwright", fetch_browser)
        return used

    return serve


# ── which pages count as a wall ────────────────────────────────────


def test_article_with_the_cloudflare_detection_script_is_kept(web) -> None:
    used = web(direct=_article(20, JSD))
    assert "Pear trees fruit" in extract_article(URL).content_markdown
    assert used == ["trafilatura"]


def test_short_article_with_the_cloudflare_detection_script_is_kept(web) -> None:
    used = web(direct=SHORT_ARTICLE)
    doc = extract_article(URL)
    assert doc.title == "Pruning pear trees"
    assert 500 < len(doc.content_markdown) < 1500
    assert used == ["trafilatura"]


def test_clipped_article_with_the_detection_script_is_kept() -> None:
    doc = extract_article_from_html(URL, SHORT_ARTICLE)
    assert doc.title == "Pruning pear trees"


def test_newer_detection_script_path_is_kept_too() -> None:
    script = '<script src="/cdn-cgi/challenge-platform/h/b/scripts/jsd/a1b2c3/main.js"></script>'
    assert _looks_like_challenge(PARAGRAPH * 4, "Pruning pear trees", script) is False


def test_short_page_with_the_challenge_script_is_a_wall() -> None:
    assert _looks_like_challenge("One moment.", "Example blog", CHALLENGE) is True


def test_challenge_script_next_to_the_detection_script_is_a_wall() -> None:
    html = JSD + CHALLENGE
    assert _looks_like_challenge(PARAGRAPH * 4, "Example blog", html) is True


def test_long_page_titled_like_a_wall_is_still_a_wall() -> None:
    assert _looks_like_challenge(PARAGRAPH * 20, "Just a moment...", CHALLENGE) is True


# ── which routes are tried ─────────────────────────────────────────


def test_wall_on_the_plain_fetch_goes_on_to_the_browser(web) -> None:
    used = web(direct=WALL, browser=ARTICLE)
    assert extract_article(URL).title == "Pruning pear trees"
    assert used == ["trafilatura", "browser"]


def test_proxy_comes_before_the_browser(web, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", PROXY_URL)
    used = web(direct=WALL, via_proxy=ARTICLE, browser=ARTICLE)
    assert extract_article(URL).title == "Pruning pear trees"
    assert used == ["trafilatura", "proxy"]


def test_blank_page_goes_on_to_the_browser(web) -> None:
    used = web(direct=BLANK, browser=ARTICLE)
    assert extract_article(URL).title == "Pruning pear trees"
    assert used == ["trafilatura", "browser"]


def test_refused_fetch_goes_on_to_the_browser(web) -> None:
    used = web(direct=Route(WALL, status=403), browser=ARTICLE)
    assert extract_article(URL).title == "Pruning pear trees"
    assert used == ["trafilatura", "httpx", "browser"]


def test_short_real_page_does_not_start_the_browser(web) -> None:
    used = web(direct=_page("A short note", "<p>The shop is closed on Monday this week.</p>"))
    assert extract_article(URL).title == "A short note"
    assert used == ["trafilatura"]


def test_missing_page_does_not_start_the_browser(web) -> None:
    used = web(direct=NOT_FOUND, browser=ARTICLE)
    with pytest.raises(PageNotFoundError, match="Page not found"):
        extract_article(URL)
    assert used == ["trafilatura"]


# ── "Tried:" names every route ─────────────────────────────────────


def test_tried_lists_every_route_on_a_refused_fetch(web, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", PROXY_URL)
    web(direct=Route(WALL, status=403), via_proxy=Route(WALL, status=403), browser=WALL)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL)
    assert "Tried: direct (HTTP 403), proxy (HTTP 403), headless browser (bot check)." in str(
        caught.value
    )
    assert caught.value.tried == (
        "direct (HTTP 403)", "proxy (HTTP 403)", "headless browser (bot check)",
    )


def test_tried_says_when_the_browser_could_not_start(web) -> None:
    web(direct=Route(None))
    with pytest.raises(CaptureError) as caught:
        extract_article(URL)
    message = str(caught.value)
    assert message.startswith(f"Failed to fetch URL: {URL}.")
    assert "Tried: direct (ConnectError), headless browser (failed: Executable doesn't exist" in message


def test_browser_error_does_not_show_the_proxy_password(
    web, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", PROXY_URL)
    web(
        direct=Route(None),
        via_proxy=Route(None),
        browser=RuntimeError(f"net::ERR_PROXY_CONNECTION_FAILED via {PROXY_URL}"),
    )
    with pytest.raises(CaptureError) as caught:
        extract_article(URL)
    assert "headless browser (failed: net::ERR_PROXY_CONNECTION_FAILED" in str(caught.value)
    assert "hunter2" not in str(caught.value)


# ── what the error says ────────────────────────────────────────────


def test_error_names_the_marker_the_routes_and_the_way_out(web) -> None:
    web(direct=WALL, browser=WALL)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL)
    message = str(caught.value)
    assert message.startswith(f"Anti-bot wall served for {URL}: ")
    assert "/cdn-cgi/challenge-platform/" in message
    assert "Tried: direct (bot check), headless browser (bot check)." in message
    assert "browser extension" in message
    assert "AMPERSTAND_HTTP_PROXY" in message


def test_error_names_the_title_when_that_was_the_sign(web) -> None:
    web(direct=TITLE_WALL)
    with pytest.raises(CaptureWalledError, match='the page title says "just a moment"'):
        extract_article(URL)


def test_error_does_not_suggest_a_proxy_that_is_already_set(
    web, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", PROXY_URL)
    web(direct=WALL, via_proxy=WALL, browser=WALL)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL)
    assert "Tried: direct (bot check), proxy (bot check), headless browser (bot check)." in str(
        caught.value
    )
    assert "AMPERSTAND_HTTP_PROXY" not in str(caught.value)
    assert "hunter2" not in str(caught.value)


def test_wall_met_on_a_later_route_is_reported_as_a_wall(web) -> None:
    web(direct=BLANK, browser=WALL)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL)
    assert "Tried: direct (no text), headless browser (bot check)." in str(caught.value)
    assert "challenge-platform" in caught.value.reason


def test_blank_page_is_not_called_a_bot_check(web) -> None:
    web(direct="<html><body></body></html>", browser="<html><body></body></html>")
    with pytest.raises(CaptureError, match="Failed to extract content") as caught:
        extract_article(URL)
    assert not isinstance(caught.value, CaptureWalledError)


def test_reason_quotes_the_page_when_no_known_sign_matched() -> None:
    text = "JavaScript is not available. We've detected that JavaScript is disabled in this browser."
    reason = _wall_reason(text, "X", "<html></html>", url="https://x.com/someone/status/1")
    assert reason.startswith('the page reads "JavaScript is not available. We')


def test_reason_names_the_account_a_mirror_served_instead() -> None:
    reason = _wall_reason(
        "Μια ανάρτηση", "Pathfinder (@pathfindersport)", "<html></html>",
        url="https://fxtwitter.com/karpathy/status/1234567890",
    )
    assert reason == "the page shows a post by @pathfindersport, not @karpathy"


# ── what can't change isn't retried ────────────────────────────────


def test_missing_page_is_not_retried(web) -> None:
    web(direct=NOT_FOUND)
    with pytest.raises(PageNotFoundError) as caught:
        extract_article(URL)
    assert caught.value.retryable is False


def test_wall_in_supplied_html_is_not_retried() -> None:
    with pytest.raises(CaptureWalledError) as caught:
        extract_article_from_html(URL, WALL)
    assert caught.value.retryable is False


def test_empty_supplied_html_is_not_retried() -> None:
    with pytest.raises(CaptureError) as caught:
        extract_article_from_html(URL, "<html><body></body></html>")
    assert caught.value.retryable is False


def test_wall_met_by_every_route_is_retried_later(web) -> None:
    web(direct=WALL, browser=WALL)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL)
    assert caught.value.retryable is True
    assert caught.value.retry_delay_s == 1800


# ── a time budget, for POST /capture ───────────────────────────────


def test_budget_never_starts_the_browser(web) -> None:
    used = web(direct=WALL, browser=ARTICLE)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL, budget_s=20)
    assert used == ["trafilatura"]
    assert caught.value.untried == ("headless browser",)
    message = str(caught.value)
    assert message.endswith("Tried: direct (bot check). Left for the retry queue: headless browser.")


def test_budget_hands_a_blank_page_to_the_queue(web) -> None:
    web(direct=BLANK)
    with pytest.raises(CaptureError) as caught:
        extract_article(URL, budget_s=20)
    assert caught.value.untried == ("headless browser",)


def test_budget_still_returns_a_good_page(web) -> None:
    used = web(direct=ARTICLE)
    assert extract_article(URL, budget_s=20).title == "Pruning pear trees"
    assert used == ["trafilatura"]


def test_budget_still_uses_the_proxy_when_there_is_time(
    web, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", PROXY_URL)
    used = web(direct=WALL, via_proxy=ARTICLE)
    assert extract_article(URL, budget_s=20).title == "Pruning pear trees"
    assert used == ["trafilatura", "proxy"]


def test_budget_skips_the_proxy_when_time_is_up(web, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", PROXY_URL)
    clock = [1000.0]
    monkeypatch.setattr(extractor.time, "monotonic", lambda: clock[0])
    used = web(direct=WALL, via_proxy=ARTICLE)
    real_fetch = extractor.trafilatura.fetch_url

    def slow_fetch(url, **kwargs):
        clock[0] += 18  # a slow site eats most of the budget
        return real_fetch(url, **kwargs)

    monkeypatch.setattr(extractor.trafilatura, "fetch_url", slow_fetch)
    with pytest.raises(CaptureWalledError) as caught:
        extract_article(URL, budget_s=20)
    assert used == ["trafilatura"]
    assert caught.value.untried == ("proxy", "headless browser")


def test_budget_caps_the_download_timeout(web) -> None:
    used = web(direct=ARTICLE)
    extract_article(URL, budget_s=20)
    (config,) = used.configs
    assert config.getint("DEFAULT", "DOWNLOAD_TIMEOUT") == 5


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


def test_old_docs_name_does_not_override_a_proxy_already_in_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AMPERSTAND_YOUTUBE_PROXY", "http://video.example:8080")
    monkeypatch.setenv("AMPERSTAND_PROXY_URL", "http://stale.example:8080")
    assert proxy.get_proxy() == "http://video.example:8080"


def _audio_proxy_used(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Run extract_youtube to its audio fallback; return the proxy it got."""
    seen: list[str | None] = []
    monkeypatch.setattr(youtube, "_oembed", lambda url: {"title": "A talk"})
    monkeypatch.setattr(youtube, "_transcript", lambda vid: (None, None, "no_transcript"))
    monkeypatch.setattr(audio, "youtube_audio_fallback_enabled", lambda: True)

    def transcribe(url, *, proxy=None, **_kwargs):
        seen.append(proxy)
        return SimpleNamespace(text="hello from the talk", audio_bytes=1)

    monkeypatch.setattr(audio, "transcribe_youtube", transcribe)
    youtube.extract_youtube("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    return seen


def test_audio_does_not_go_through_the_shared_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", "http://shared.example:8080")
    assert _audio_proxy_used(monkeypatch) == [None]


def test_audio_goes_through_the_youtube_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_HTTP_PROXY", "http://shared.example:8080")
    monkeypatch.setenv("AMPERSTAND_YOUTUBE_PROXY", "http://video.example:8080")
    assert _audio_proxy_used(monkeypatch) == ["http://video.example:8080"]
