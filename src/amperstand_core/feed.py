"""RSS/Atom feed parsing."""

from __future__ import annotations

import re
from calendar import timegm
from dataclasses import dataclass
from datetime import datetime, timezone

import feedparser
from bs4 import BeautifulSoup
from markdownify import markdownify

from amperstand_core.extractor import is_youtube_url

# A feed text shorter than this is a teaser, not the post.
_TEASER_WORDS = 150
# Chinese and Japanese write words without spaces between them: two of these
# characters count as one word.
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]")


@dataclass
class FeedEntry:
    """A single item from an RSS/Atom feed."""

    url: str
    title: str
    author: str | None = None
    published: datetime | None = None
    is_youtube: bool = False
    content_html: str | None = None
    """The longest text the feed gives for the entry: a teaser or the post."""

    def full_text(self) -> str | None:
        """The entry's text as markdown, or None when it is only a teaser.

        Parsed on demand: most entries are read from their page, so the feed's
        text is only needed when the page fails.
        """
        if not self.content_html:
            return None
        soup = BeautifulSoup(self.content_html, "html.parser")
        for tag in soup.find_all(["script", "style", "noscript"]):
            tag.decompose()
        if _word_count(soup.get_text(" ")) < _TEASER_WORDS:
            return None
        return markdownify(str(soup), heading_style="ATX").strip()


def _word_count(text: str) -> int:
    cjk = len(_CJK.findall(text))
    return len(_CJK.sub(" ", text).split()) + cjk // 2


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
    # feedparser stops before it sets a version when the body is empty.
    if "version" not in d and not d.entries:
        raise ValueError(f"empty response (HTTP {status}) from {feed_url}")
    if not d.get("version") and not d.entries:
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
                content_html=_longest_text(entry),
            )
        )

    return FeedInfo(
        url=feed_url,
        title=feed_title,
        description=feed_desc,
        entries=entries,
    )


def _longest_text(entry) -> str | None:
    """The entry's longest text: the post when the feed carries it, else the teaser."""
    texts = [c.get("value") or "" for c in entry.get("content") or []]
    texts.append(entry.get("summary") or "")
    return max(texts, key=len) or None
