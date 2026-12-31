"""Content extraction from URLs using trafilatura."""

from __future__ import annotations

import html as html_lib
import logging
import re
import time
from dataclasses import dataclass

import httpx
import trafilatura

from amperstand_core.models import CapturedContent, ContentType
from amperstand_core.proxy import get_proxy

logger = logging.getLogger(__name__)

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_YOUTUBE_PATTERNS = [
    re.compile(r"(?:youtube\.com/watch\?v=|youtu\.be/)([\w-]{11})"),
    re.compile(r"youtube\.com/embed/([\w-]{11})"),
    re.compile(r"youtube\.com/shorts/([\w-]{11})"),
]


def is_youtube_url(url: str) -> bool:
    return any(p.search(url) for p in _YOUTUBE_PATTERNS)


def extract_youtube_id(url: str) -> str | None:
    for p in _YOUTUBE_PATTERNS:
        m = p.search(url)
        if m:
            return m.group(1)
    return None


# All LinkedIn URLs we route to the dedicated `extract_linkedin` extractor
# instead of the general article extractor. The general one hits the login
# wall and either saves it as garbage (pre-2026-06-14) or now rejects it
# entirely (post the wall-detection commit). The LinkedIn extractor always
# at least gets og:meta back, even for text/image posts where the body is
# JS-rendered and unreachable.
#
# The original pattern set was video-only (it required `ugcPost`/`activity`
# markers, which only appeared on legacy video URL shapes). Modern LinkedIn
# share URLs look like
#   /posts/<author-slug>_<title-slug>-share-<19-digit-activity-id>-<4chars>/
# and don't contain those markers, so we now also match any /posts/ URL.
# `extract_linkedin` already routes correctly internally: video posts go
# through the transcript path, text/image posts fall through to og:meta stub.
_LINKEDIN_PATTERNS = [
    re.compile(r"://(?:www\.)?linkedin\.com/posts/"),
    re.compile(r"://(?:www\.)?linkedin\.com/feed/update/urn:li:(ugcPost|activity):\d+"),
    re.compile(r"://(?:www\.)?linkedin\.com/video/[^/]+"),
    re.compile(r"://(?:www\.)?linkedin\.com/embed/feed/update/urn:li:(ugcPost|activity):\d+"),
]


def is_linkedin_url(url: str) -> bool:
    return any(p.search(url) for p in _LINKEDIN_PATTERNS)


# How a page was fetched. Named in the error when no route yields the article.
_ROUTE_DIRECT = "direct"
_ROUTE_PROXY = "proxy"
_ROUTE_BROWSER = "headless browser"

# A readable page shorter than this still goes on to the proxy, in case the
# direct fetch got a cut-down version.
_SHORT_TEXT_CHARS = 200

# Under a time budget the proxy is skipped when less than this is left.
_PROXY_MIN_S = 5.0


class CaptureError(ValueError):
    """No route yielded the article.

    `tried` lists each route with what came of it. `untried` lists the routes
    this call left out to stay inside its time budget; the job queue runs
    them. `retryable` is False when the same input can only give the same
    result.
    """

    retryable = True
    retry_delay_s = 0

    def __init__(
        self,
        message: str,
        *,
        tried: tuple[str, ...] | list[str] = (),
        untried: tuple[str, ...] | list[str] = (),
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.tried = tuple(tried)
        self.untried = tuple(untried)
        if retryable is not None:
            self.retryable = retryable


class CaptureWalledError(CaptureError):
    """The site answered with a bot check or a login page, not the article.

    `retry_delay_s` tells the job queue not to come back within the minute:
    the next attempt uses the same address and the same routes.
    """

    retry_delay_s = 1800

    def __init__(self, message: str, *, reason: str, **kwargs) -> None:
        super().__init__(message, **kwargs)
        self.reason = reason


class PageNotFoundError(CaptureError):
    """The site answered with its "page not found" page. Asking again gets
    the same answer, so the queue doesn't."""

    retryable = False


class _Budget:
    """Time left for fetching; unlimited when made with None."""

    def __init__(self, seconds: float | None) -> None:
        self.limited = seconds is not None
        self._end = time.monotonic() + (seconds or 0.0)

    def left(self) -> float:
        if not self.limited:
            return float("inf")
        return max(0.0, self._end - time.monotonic())

    def cap(self, seconds: float) -> float:
        return min(seconds, self.left())


def _playwright_proxy_kwargs() -> dict | None:
    """Translate AMPERSTAND_HTTP_PROXY (user:pass@host:port URL) into the
    shape playwright expects for chromium.launch(proxy=...). None if no
    proxy is configured.
    """
    from urllib.parse import urlparse

    raw = get_proxy()
    if not raw:
        return None
    parsed = urlparse(raw)
    if not parsed.hostname or not parsed.port:
        return None
    kwargs: dict = {"server": f"{parsed.scheme or 'http'}://{parsed.hostname}:{parsed.port}"}
    if parsed.username:
        kwargs["username"] = parsed.username
    if parsed.password:
        kwargs["password"] = parsed.password
    return kwargs


def _fetch_with_playwright(url: str) -> str:
    """Fetch a page using a headless Chromium browser (JS-rendered).

    Routes through the residential proxy if one is configured — JS-heavy
    sites often also enforce per-ASN blocks, and a datacenter Chromium hit
    fails the same way trafilatura would.
    """
    from playwright.sync_api import sync_playwright

    launch_kwargs: dict = {"headless": True}
    proxy_kwargs = _playwright_proxy_kwargs()
    if proxy_kwargs:
        launch_kwargs["proxy"] = proxy_kwargs
        logger.info("playwright launching with proxy=%s", proxy_kwargs["server"])

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        # Give JS a moment to render dynamic content
        page.wait_for_timeout(3000)
        html = page.content()
        browser.close()
    return html


_USERINFO_RE = re.compile(r"(\w+://)[^/@\s]+@")


def _scrub(text: str) -> str:
    """Remove proxy credentials from text that may end up in an error."""
    proxy = get_proxy()
    if proxy:
        text = text.replace(proxy, "<proxy>")
    return _USERINFO_RE.sub(r"\1***@", text)


def _trafilatura_config(seconds_left: float):
    """trafilatura's config with a download timeout that fits the budget.
    It retries 5xx answers with a backoff of half the timeout, so the
    timeout is a quarter of what is left."""
    from copy import deepcopy

    from trafilatura.settings import DEFAULT_CONFIG

    config = deepcopy(DEFAULT_CONFIG)
    timeout = max(2, min(30, round(seconds_left / 4)))
    config.set("DEFAULT", "DOWNLOAD_TIMEOUT", str(timeout))
    return config


def _httpx_fetch(url: str, *, timeout: float, proxy: str | None) -> tuple[str | None, str]:
    """GET with browser headers. Returns (html, note); note says why there
    is no html."""
    kwargs = {"proxy": proxy} if proxy else {}
    try:
        resp = httpx.get(
            url, headers=_BROWSER_HEADERS, follow_redirects=True, timeout=timeout, **kwargs,
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        return None, f"HTTP {exc.response.status_code}"
    except httpx.TimeoutException:
        return None, "timed out"
    except httpx.HTTPError as exc:
        return None, type(exc).__name__
    if resp.text and len(resp.text.strip()) > 200:
        return resp.text, ""
    return None, "empty page"


def _direct_attempt(url: str, budget: _Budget) -> tuple[str | None, str]:
    """trafilatura (fast, urllib), then httpx with browser headers. Neither
    uses the proxy."""
    if budget.limited:
        downloaded = trafilatura.fetch_url(url, config=_trafilatura_config(budget.left()))
    else:
        downloaded = trafilatura.fetch_url(url)
    if downloaded:
        return downloaded, ""
    logger.debug("trafilatura failed for %s, trying httpx", url)
    if budget.left() < 1:
        return None, "out of time"
    return _httpx_fetch(url, timeout=budget.cap(30), proxy=None)


def _proxy_attempt(url: str, budget: _Budget) -> tuple[str | None, str]:
    """httpx through the residential proxy, which escapes datacenter IP
    blocks."""
    proxy = get_proxy()
    if not proxy:
        return None, "not set"
    html, note = _httpx_fetch(url, timeout=budget.cap(45), proxy=proxy)
    if html:
        logger.info("Fetched %s via proxy (%d bytes)", url, len(html))
    return html, note


def _browser_attempt(url: str) -> tuple[str | None, str]:
    """Headless Chromium, for pages that are blank without JavaScript. A
    missing or crashed browser is a note, not an exception, so it doesn't
    hide what the other routes saw."""
    try:
        return _fetch_with_playwright(url), ""
    except Exception as exc:  # noqa: BLE001
        message = _scrub(str(exc))
        logger.warning("headless browser failed for %s: %s", url, message)
        first_line = (message.strip().splitlines() or [type(exc).__name__])[0]
        return None, f"failed: {first_line[:120]}"


# HTML markers (widgets/scripts) that indicate the page is an anti-bot
# wall, regardless of the wall's display language. These are concrete
# structural elements, not localized strings.
_CHALLENGE_HTML_MARKERS = (
    "challenges.cloudflare.com",        # Cloudflare Turnstile widget
    "/cdn-cgi/challenge-platform/",     # Cloudflare challenge platform
    "g-recaptcha",                      # Google reCAPTCHA widget
    "h-captcha",                        # hCaptcha widget
    "data-sitekey=",                    # generic captcha sitekey attribute
)

_CF_PLATFORM = "/cdn-cgi/challenge-platform/"

# Cloudflare's bot-detection script, ".../challenge-platform/scripts/jsd/
# main.js" or ".../challenge-platform/h/<x>/scripts/jsd/...", which Cloudflare
# adds to ordinary pages of the sites it fronts. The challenge page loads
# other paths under the same prefix (".../orchestrate/..."). The script alone
# is no sign of a wall, at any length.
_CF_JSD_RE = re.compile(r"/cdn-cgi/challenge-platform/(?:h/[^/\s\"']+/)?scripts/jsd/")

# Any other path under the prefix is ignored once a page has yielded this
# much readable text: a challenge page never does.
_PASSIVE_MARKER_MIN_CHARS = 1500

# Title patterns of a missing page. Never saved either, but calling it a bot
# check would send people looking in the wrong place.
_NOT_FOUND_TITLE_STEMS = (
    # 404 / not-found pages — many sites serve these with HTTP 200 + a
    # standard error page body, which the extractor used to silently
    # save (friction test: Verge "404 Not Found | The Verge" landed in
    # vault as a real article). Phrases are deliberately specific to
    # avoid false-positives on legit articles whose title contains "404".
    "404 not found",
    "page not found",
    "this page could not be found",
    "page can't be found",
    "page can’t be found",  # smart-quote variant
    "this page isn't available",
    "this page isn’t available",
)

# Title patterns that strongly suggest the page is a wall, not content.
# Substring match is intentional — Cloudflare/Akamai/etc localize the
# trailing text but keep these stems.
_CHALLENGE_TITLE_STEMS = (
    "just a moment",
    "attention required",
    "access denied",
    "ddos protection",
    "verify you are",
    "verifying you are",
    "checking your browser",
    "security check",
    # LinkedIn login walls — surfaced 2026-06-14 testing public profile URLs.
    # Some profiles extract fine; others (rate-limited / A/B'd) get the login
    # wall served with title "Sign Up | LinkedIn". Body lands around 450 chars,
    # above the weak-title cutoff, so the title check is what actually catches it.
    "sign up | linkedin",
    "join linkedin",
    # Twitter / X no-JS fallback — title `JavaScript is not available.` is
    # served by twitter.com when the user-agent has JS disabled (which is what
    # trafilatura looks like). Hit during 2026-06-14 testing of bogus tweet URLs.
    "javascript is not available",
)


# Said by the page a site shows when scripts are off. x.com serves it under
# the title "X", so the title alone doesn't give it away. Only believed on a
# short page: an article may quote it.
_NO_SCRIPT_MARKERS = (
    "javascript is not available",
    "javascript is disabled in this browser",
    "please enable javascript or switch to a supported browser",
)
_NO_SCRIPT_MAX_CHARS = 1500


# Hosts whose HTML is deliberately built for og:meta scraping rather than
# rendered for humans — the anti-bot heuristic must NOT fire on these even
# when their body is short and "challenge-shaped". Order matters less than
# correctness; we match on a `host in url` substring (cheap, no parse).
_OG_META_FALLBACK_HOSTS = (
    "fxtwitter.com",
    "vxtwitter.com",
    "nitter.net",
    "nitter.privacydev.net",
    "twiiit.com",
)

# Markers in title or body that indicate an og:meta-fallback host's OWN 404
# page (i.e. the tweet was deleted / never existed). Only checked under the
# `_OG_META_FALLBACK_HOSTS` bypass — we don't want to false-positive on real
# articles whose body happens to contain "this page doesn't exist."
# Surfaced 2026-06-14 capturing a missing fxtwitter tweet which served
# title "Nothing to see here" + body "Looks like this page doesn't exist.
# Here's a picture of a poodle..."
_OG_META_FALLBACK_NOT_FOUND_MARKERS = (
    "nothing to see here",
    "this page doesn't exist",
    "this page doesn’t exist",  # smart-quote variant
)


# Capture the `<account>` segment of a Twitter-style URL path:
#   twitter.com/karpathy/status/123  →  "karpathy"
#   x.com/karpathy/status/123        →  "karpathy"
#   fxtwitter.com/karpathy/status/123→  "karpathy"
# Used by the silent-corruption guard for fxtwitter URLs whose bogus IDs
# get resolved to a real but unrelated tweet (e.g. /karpathy/status/1234567890
# → a 2009 @pathfinderSport post in Greek).
_TWITTER_URL_ACCOUNT_RE = re.compile(
    r"(?:twitter\.com|x\.com|fxtwitter\.com|vxtwitter\.com|nitter\.[\w.-]+|twiiit\.com)"
    r"/([A-Za-z0-9_]+)/status/",
    re.IGNORECASE,
)

# Capture the actual `@username` from og:title. Twitter and its mirrors all
# format their og:title as something like "Display Name (@username)" or
# "Display Name on X". We pull `@username` when present.
_TWITTER_TITLE_ACCOUNT_RE = re.compile(r"\(@([A-Za-z0-9_]+)\)")


def _twitter_account_from_url(url: str) -> str | None:
    m = _TWITTER_URL_ACCOUNT_RE.search(url)
    return m.group(1).lower() if m else None


def _twitter_account_from_title(title: str | None) -> str | None:
    if not title:
        return None
    m = _TWITTER_TITLE_ACCOUNT_RE.search(title)
    return m.group(1).lower() if m else None


def _html_marker(text: str | None, html: str | None) -> str | None:
    """The first bot-check marker in the page's HTML that counts, or None."""
    if not html:
        return None
    h = html[:50_000]  # cap scan for huge SPA payloads
    has_article = len((text or "").strip()) >= _PASSIVE_MARKER_MIN_CHARS
    for marker in _CHALLENGE_HTML_MARKERS:
        if marker not in h:
            continue
        if marker == _CF_PLATFORM and (
            has_article or h.count(marker) == len(_CF_JSD_RE.findall(h))
        ):
            continue
        return marker
    return None


def _is_not_found(title: str | None) -> bool:
    norm_title = (title or "").strip().lower()
    return any(stem in norm_title for stem in _NOT_FOUND_TITLE_STEMS)


def _wall_reason(
    text: str | None, title: str | None, html: str | None, *, url: str | None = None
) -> str:
    """Say which sign made `_looks_like_challenge` reject this page."""
    norm_title = (title or "").strip().lower()
    body = " ".join((text or "").split())
    if url and any(host in url.lower() for host in _OG_META_FALLBACK_HOSTS):
        for marker in _OG_META_FALLBACK_NOT_FOUND_MARKERS:
            if marker in norm_title or marker in body.lower():
                return f'the page says "{marker}"'
        wanted, shown = _twitter_account_from_url(url), _twitter_account_from_title(title)
        if wanted and shown and wanted != shown:
            return f"the page shows a post by @{shown}, not @{wanted}"
    marker = _html_marker(text, html)
    if marker:
        return f"the page contains a bot check ({marker})"
    for stem in (*_CHALLENGE_TITLE_STEMS, *_NOT_FOUND_TITLE_STEMS):
        if stem in norm_title:
            return f'the page title says "{stem}"'
    length = len((text or "").strip())
    if norm_title in {"", "untitled"} and length < 400:
        return f"no title and only {length} characters of text"
    snippet = body[:80] + ("…" if len(body) > 80 else "")
    return f'the page reads "{snippet}"'


def _looks_like_challenge(
    text: str | None, title: str | None, html: str | None, *, url: str | None = None
) -> bool:
    """Heuristic: does this look like a wall/challenge page rather than an
    article? Three orthogonal signals — any one trips it:

    1. Concrete HTML widget markers (Cloudflare/captcha) anywhere in the
       fetched HTML. Language-independent.
    2. Title is a known wall-page stem ("Just a Moment...", "Access Denied").
    3. Extracted text body is suspiciously short AND the title is missing
       or generic — articles with weak metadata still tend to have body.

    `url` is an optional bypass: if the URL is a known og:meta fallback host
    (fxtwitter, vxtwitter, nitter, ...) we return False unconditionally — those
    hosts deliberately serve short, structured pages that the heuristic would
    otherwise misread as a wall.

    Real articles can be short, so we lean on combinations rather than
    length alone.
    """
    # Trusted og:meta-only hosts: bypass the general heuristic. fxtwitter/
    # nitter return short structured pages by design — the body-length
    # heuristic would otherwise classify their valid responses as walls.
    # We do still check for the host's *own* 404 / deleted-tweet pages,
    # and for "wrong tweet served" silent-corruption cases (fxtwitter
    # resolves bogus IDs to a real-but-unrelated tweet — caught 2026-06-16
    # in queue e2e testing).
    if url:
        url_lower = url.lower()
        for trusted_host in _OG_META_FALLBACK_HOSTS:
            if trusted_host in url_lower:
                norm_title = (title or "").strip().lower()
                body_lower = (text or "").strip().lower()
                for marker in _OG_META_FALLBACK_NOT_FOUND_MARKERS:
                    if marker in norm_title or marker in body_lower:
                        return True
                # Cross-check the URL's intended account against the og:title's
                # actual @username. If they disagree, the host returned a
                # DIFFERENT tweet than the one requested — saving it would
                # attribute someone else's words to the URL's account. Only
                # fires when BOTH are extractable; if the title has no
                # @username we can't compare, so we fall through.
                url_account = _twitter_account_from_url(url)
                title_account = _twitter_account_from_title(title)
                if (
                    url_account is not None
                    and title_account is not None
                    and url_account != title_account
                ):
                    return True
                return False

    if _html_marker(text, html):
        return True

    norm_title = (title or "").strip().lower()
    if norm_title:
        for stem in (*_CHALLENGE_TITLE_STEMS, *_NOT_FOUND_TITLE_STEMS):
            if stem in norm_title:
                return True

    body = (text or "").strip()
    if len(body) < _NO_SCRIPT_MAX_CHARS:
        body_lower = body.lower().replace("’", "'")
        if any(m in body_lower for m in _NO_SCRIPT_MARKERS):
            return True
    weak_title = norm_title in {"", "untitled"}
    if weak_title and len(body) < 400:
        return True
    return False


_OG_TITLE_RE = re.compile(
    r'<meta[^>]*\bproperty=["\']og:title["\'][^>]*\bcontent=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_OG_TITLE_REVERSE_RE = re.compile(
    r'<meta[^>]*\bcontent=["\']([^"\']+)["\'][^>]*\bproperty=["\']og:title["\']',
    re.IGNORECASE,
)
_HTML_TITLE_RE = re.compile(r"<title[^>]*>([^<]+)</title>", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _extract_og_title(html: str) -> str | None:
    """Pull <meta property="og:title" content="..."> with attribute order
    tolerance (some sites put content before property). Returns the
    HTML-entity-decoded title or None."""
    if not html:
        return None
    m = _OG_TITLE_RE.search(html) or _OG_TITLE_REVERSE_RE.search(html)
    return html_lib.unescape(m.group(1).strip()) if m else None


def _extract_html_title(html: str) -> str | None:
    if not html:
        return None
    m = _HTML_TITLE_RE.search(html)
    return html_lib.unescape(m.group(1).strip()) if m else None


def _title_appears_in_body(title: str | None, body: str | None) -> bool:
    """Does a meaningful chunk of `title`'s words appear in the body's first
    1500 chars? Used to detect when trafilatura picked a heading from an
    adjacent article on the same page — the wrong-title bug PKM/Researcher
    surfaced on Stratechery, and today's Dan Luu /keyboard-latency/ capture
    landed as 'Appendix: techniques that only work at small scale.'"""
    if not title or not body:
        return False
    title_words = {w.lower() for w in _WORD_RE.findall(title) if len(w) > 2}
    if not title_words:
        return False
    body_words = {w.lower() for w in _WORD_RE.findall(body[:1500])}
    overlap = len(title_words & body_words) / len(title_words)
    return overlap >= 0.5


def _pick_best_title(
    traf_title: str | None,
    og_title: str | None,
    html_title: str | None,
    body: str | None,
) -> str | None:
    """Decide which extracted title to trust. Trafilatura sometimes scrapes a
    heading from an adjacent article on the same page (sidebar listings,
    'related posts' blocks, appendix linkbacks). Cross-check against the
    body — if trafilatura's pick doesn't appear in the body's opening
    1500 chars, prefer og:title (which is page-level metadata and reliably
    matches the URL)."""
    if traf_title and _title_appears_in_body(traf_title, body):
        return traf_title
    if og_title:
        return og_title
    if html_title:
        return html_title
    return traf_title


def _extract_pieces(html: str) -> tuple[str | None, str | None, str | None]:
    """Run trafilatura.extract + extract_metadata once on a downloaded HTML
    blob. Returns (markdown_text, title, author) — any may be None.

    Title pick goes through `_pick_best_title` which cross-checks
    trafilatura's choice against the body and falls back to og:title /
    <title> when trafilatura grabbed a heading from a different article
    on the same page.
    """
    text = trafilatura.extract(
        html,
        output_format="markdown",
        include_links=True,
        include_images=True,
        include_tables=True,
    )
    metadata = trafilatura.extract_metadata(html)
    traf_title = metadata.title if metadata and metadata.title else None
    author = metadata.author if metadata and metadata.author else None
    title = _pick_best_title(
        traf_title,
        _extract_og_title(html),
        _extract_html_title(html),
        text,
    )
    return text, title, author


def extract_article_from_html(
    url: str, html: str, *, fallback_title: str | None = None
) -> CapturedContent:
    """Run the article extraction pipeline on caller-supplied HTML.

    Used by /capture/html (browser-extension clipper) where the user's
    authenticated browser session has already fetched the page; we don't
    want to refetch from the server. Skips fetch tiers and the proxy
    retry — the caller already got the real page. Challenge detection
    still applies (the HTML may include a captcha widget if the page is
    a paywall stub).
    """
    # The queue would replay the same HTML, so none of these is retried.
    if not html or not html.strip():
        raise CaptureError(f"Empty HTML for {url}", retryable=False)

    text, title, author = _extract_pieces(html)
    if not text:
        raise CaptureError(
            f"Failed to extract content from supplied HTML for: {url}", retryable=False,
        )

    if not title:
        title = fallback_title

    if _looks_like_challenge(text, title, html, url=url):
        reason = _wall_reason(text, title, html, url=url)
        raise CaptureWalledError(
            f"Supplied HTML for {url} looks like a wall/challenge page: "
            f"{reason}. Capture aborted.",
            reason=reason,
            retryable=False,
        )

    text = re.sub(r"!\[\]\(\)\s*\|?\s*", "", text)
    text = re.sub(r"^\|?\s*\n", "", text, flags=re.MULTILINE)
    text = text.lstrip("\n")

    return CapturedContent(
        url=url,
        title=title or "Untitled",
        content_markdown=text,
        content_type=ContentType.ARTICLE,
        author=author,
    )


def _wall_advice() -> str:
    advice = (
        "Open the page in your browser and save it with the browser extension, "
        "which sends the page as you see it"
    )
    if not get_proxy():
        advice += (
            ". If many sites do this, the server's address may be blocked: "
            "set AMPERSTAND_HTTP_PROXY"
        )
    return advice + "."


# What a fetched page turned out to be, worst first. Names appear in "Tried:".
_PAGE_OK = ""
_PAGE_BLANK = "no text"
_PAGE_WALL = "bot check"
_PAGE_NOT_FOUND = "page not found"
# Between two unusable pages, the one that says more about why is kept.
_PAGE_RANK = {_PAGE_BLANK: 1, _PAGE_WALL: 2, _PAGE_NOT_FOUND: 3}


@dataclass
class _Page:
    html: str
    text: str | None
    title: str | None
    author: str | None
    kind: str

    @classmethod
    def read(cls, html: str, url: str) -> _Page:
        text, title, author = _extract_pieces(html)
        walled = _looks_like_challenge(text, title, html, url=url)
        if _is_not_found(title) and (walled or not text):
            kind = _PAGE_NOT_FOUND
        elif not text and (not walled or (not title and not _html_marker(text, html))):
            kind = _PAGE_BLANK
        elif walled:
            kind = _PAGE_WALL
        else:
            kind = _PAGE_OK
        return cls(html, text, title, author, kind)

    @property
    def length(self) -> int:
        return len((self.text or "").strip())

    def better_than(self, other: _Page | None) -> bool:
        if other is None:
            return True
        if self.kind == _PAGE_OK:
            return other.kind != _PAGE_OK or self.length > other.length
        return other.kind != _PAGE_OK and _PAGE_RANK[self.kind] > _PAGE_RANK[other.kind]


def _capture_failure(
    url: str, page: _Page | None, tried: list[str], untried: list[str]
) -> CaptureError:
    routes = f"Tried: {', '.join(tried)}."
    if untried:
        routes += f" Left for the retry queue: {', '.join(untried)}."
    kwargs = {"tried": tried, "untried": untried}
    if page is None:
        return CaptureError(f"Failed to fetch URL: {url}. {routes}", **kwargs)
    if page.kind == _PAGE_NOT_FOUND:
        return PageNotFoundError(
            f'Page not found: {url} answered with "{page.title}". {routes}', **kwargs,
        )
    if page.kind == _PAGE_BLANK:
        return CaptureError(f"Failed to extract content from: {url}. {routes}", **kwargs)
    reason = _wall_reason(page.text, page.title, page.html, url=url)
    advice = "" if untried else f" {_wall_advice()}"
    return CaptureWalledError(
        f"Anti-bot wall served for {url}: {reason}. {routes}{advice}",
        reason=reason,
        **kwargs,
    )


def extract_article(url: str, *, budget_s: float | None = None) -> CapturedContent:
    """Fetch a URL and extract its article content as markdown.

    Routes, in order: direct; the proxy, if one is set and the page is
    missing, short, blank or a bot check; the headless browser, if the page
    is still missing, blank or a bot check. A missing page ("page not found")
    never starts the browser.

    With `budget_s`, fetching stops after about that many seconds and the
    browser is never started. The routes left out are named in the error's
    `untried`, for the job queue to run.
    """
    budget = _Budget(budget_s)
    tried: list[str] = []
    untried: list[str] = []
    page: _Page | None = None

    def attempt(route: str, fetch) -> None:
        nonlocal page
        html, note = fetch()
        if not html:
            tried.append(f"{route} ({note})")
            return
        new = _Page.read(html, url)
        tried.append(f"{route} ({new.kind})" if new.kind else route)
        if new.better_than(page):
            if page is not None:
                logger.info("extract via %s improved content for %s", route, url)
            page = new

    attempt(_ROUTE_DIRECT, lambda: _direct_attempt(url, budget))

    wants_more = page is None or page.kind != _PAGE_OK or page.length < _SHORT_TEXT_CHARS
    if wants_more and get_proxy():
        if budget.left() >= _PROXY_MIN_S:
            attempt(_ROUTE_PROXY, lambda: _proxy_attempt(url, budget))
        else:
            untried.append(_ROUTE_PROXY)

    if page is None or page.kind in (_PAGE_BLANK, _PAGE_WALL):
        if budget.limited:
            untried.append(_ROUTE_BROWSER)
        else:
            attempt(_ROUTE_BROWSER, lambda: _browser_attempt(url))

    if page is None or page.kind != _PAGE_OK:
        raise _capture_failure(url, page, tried, untried)

    # Clean up empty image tags and table artifacts
    text = re.sub(r"!\[\]\(\)\s*\|?\s*", "", page.text or "")
    text = re.sub(r"^\|?\s*\n", "", text, flags=re.MULTILINE)
    text = text.lstrip("\n")

    return CapturedContent(
        url=url,
        title=page.title or "Untitled",
        content_markdown=text,
        content_type=ContentType.ARTICLE,
        author=page.author,
    )
