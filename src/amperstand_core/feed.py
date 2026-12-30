"""RSS/Atom feed parsing."""

from __future__ import annotations

from calendar import timegm
from dataclasses import dataclass
from datetime import datetime, timezone

import feedparser
from bs4 import BeautifulSoup
from markdownify import markdownify

from amperstand_core.extractor import is_youtube_url


@dataclass
class FeedEntry:
    """A single item from an RSS/Atom feed."""

    url: str
    title: str
    author: str | None = None
    published: datetime | None = None
    is_youtube: bool = False
    content_html: str | None = None
    """The post itself, when the feed carries more than a teaser."""

    def content_markdown(self) -> str:
        soup = BeautifulSoup(self.content_html or "", "html.parser")
        for tag in soup.find_all(["script", "style", "noscript"]):
            tag.decompose()
        return markdownify(str(soup), heading_style="ATX").strip()


@dataclass
class FeedInfo:
    """Metadata about a feed itself."""

    url: str
    title: str
    description: str | None = None
    entries: list[FeedEntry] | None = None


def parse_feed(feed_url: str) -> FeedInfo:
    """Parse an RSS/Atom feed and return its info and entries.

    Raises ValueError when there is no feed at the address: feedparser itself
    returns an empty result for an error page.
    """
    d = feedparser.parse(feed_url)

    status = d.get("status", 200)
    if status >= 400 and not d.entries:
        raise ValueError(f"HTTP {status} from {feed_url}")
    # A wrong content type or charset is worth a complaint, not a failure.
    harmless = (feedparser.NonXMLContentType, feedparser.CharacterEncodingOverride)
    if d.bozo and not d.entries and not isinstance(d.bozo_exception, harmless):
        raise ValueError(f"Failed to parse feed: {feed_url} — {d.bozo_exception}")
    if not d.version and not d.entries:
        raise ValueError(f"not an RSS or Atom feed: {feed_url}")

    feed_title = d.feed.get("title", feed_url)
    feed_desc = d.feed.get("description") or d.feed.get("subtitle")

    entries = []
    for entry in d.entries:
        link = entry.get("link", "")
        if not link:
            continue

        published = None
        parsed = entry.get("published_parsed") or entry.get("updated_parsed")
        if parsed:
            # feedparser gives UTC; mktime would read it as local time.
            published = datetime.fromtimestamp(timegm(parsed), tz=timezone.utc)

        entries.append(
            FeedEntry(
                url=link,
                title=entry.get("title", "Untitled"),
                author=entry.get("author"),
                published=published,
                is_youtube=is_youtube_url(link),
                content_html=_full_text(entry),
            )
        )

    return FeedInfo(
        url=feed_url,
        title=feed_title,
        description=feed_desc,
        entries=entries,
    )


_TEASER_WORDS = 150


def _full_text(entry) -> str | None:
    """The longest text in the entry, if it is long enough to be the post."""
    texts = [c.get("value") or "" for c in entry.get("content") or []] + [entry.get("summary") or ""]
    longest = max(texts, key=len)
    words = len(BeautifulSoup(longest, "html.parser").get_text(" ").split()) if longest else 0
    return longest if words >= _TEASER_WORDS else None
