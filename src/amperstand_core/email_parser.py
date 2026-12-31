"""Parse email messages (newsletters) into markdown."""

from __future__ import annotations

import email
import email.policy
import logging
import re
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

logger = logging.getLogger(__name__)

from bs4 import BeautifulSoup
try:
    from html_to_markdown import convert as _html_to_md_convert  # type: ignore[import-not-found]
    _HAS_KREUZBERG = True
except ImportError:  # pragma: no cover
    _HAS_KREUZBERG = False

from markdownify import markdownify  # fallback if kreuzberg isn't installed

from amperstand_core.models import CapturedContent, ContentType


def parse_eml_file(path: Path) -> CapturedContent:
    """Parse a .eml file and return captured content."""
    raw = path.read_bytes()
    return parse_email_bytes(raw)


def parse_email_bytes(raw: bytes) -> CapturedContent:
    """Parse raw email bytes into captured content."""
    msg = parse_raw_to_message(raw)
    return extract_from_message(msg)


def parse_raw_to_message(raw: bytes) -> EmailMessage:
    """Parse raw email bytes into an EmailMessage (for header inspection)."""
    raw = _fix_raw_preamble(raw)
    return email.message_from_bytes(raw, policy=email.policy.default)


def sent_at(msg: EmailMessage) -> datetime:
    """The `Date` header, as `extract_from_message` reads it, without the
    cost of converting the body."""
    return _parse_date(str(msg.get("date", "")))


def extract_from_message(msg: EmailMessage) -> CapturedContent:
    """Extract content and metadata from an EmailMessage."""
    return _extract_from_message(msg)


# Pattern matching a valid RFC 2822 header line: "Header-Name: value"
_HEADER_RE = re.compile(rb"^[A-Za-z][A-Za-z0-9-]*:\s", re.MULTILINE)


def _fix_raw_preamble(raw: bytes) -> bytes:
    """Strip any junk before the first valid email header.

    Yahoo Mail's 'View raw message' prepends a bare date line and other
    non-header text. Python's email parser treats that as the body start
    and silently ignores all real headers.
    """
    # Check if the first line is already a valid header
    first_line_end = raw.find(b"\n")
    if first_line_end == -1:
        return raw
    first_line = raw[:first_line_end]
    if _HEADER_RE.match(first_line):
        return raw  # Already starts with a valid header

    # Find the first valid header line
    m = _HEADER_RE.search(raw)
    if m:
        return raw[m.start():]
    return raw


def _extract_from_message(msg: EmailMessage) -> CapturedContent:
    """Extract content and metadata from an EmailMessage."""
    # Cast to str — Python email policy returns header objects, not plain strings
    subject = str(msg.get("subject", "Untitled Newsletter"))
    from_header = str(msg.get("from", ""))
    date_header = str(msg.get("date", ""))
    logger.debug("Parsing email: subject=%r from=%r", subject, from_header)

    # Parse author and sender email from "Name <email>" format
    author = _parse_author(from_header)
    sender_email = _parse_sender_email(from_header)

    # Parse date
    captured_at = _parse_date(date_header)

    # Get HTML body (preferred) or plain text fallback
    html_body = _get_html_body(msg)
    if html_body:
        logger.debug("Using HTML body (%d chars)", len(html_body))
        markdown = _html_to_clean_markdown(html_body)
        if not markdown.strip():
            plain_body = _get_plain_body(msg)
            if plain_body and plain_body.strip():
                logger.warning(
                    "HTML extraction returned no content for %r; using text/plain fallback",
                    subject,
                )
                markdown = plain_body.strip()
    else:
        plain_body = _get_plain_body(msg)
        logger.debug("Using plain text body (%d chars)", len(plain_body) if plain_body else 0)
        markdown = plain_body if plain_body else "*No content found in email.*"

    # Build a unique URL using Message-ID (RFC 2822) for dedup
    message_id = str(msg.get("message-id", "")).strip().strip("<>")
    if message_id:
        url = f"email://msg-id/{message_id}"
    else:
        url = f"email://{from_header}/{subject}"

    return CapturedContent(
        url=url,
        title=subject,
        content_markdown=markdown,
        content_type=ContentType.NEWSLETTER,
        author=author,
        sender_email=sender_email,
        captured_at=captured_at,
    )


def _get_html_body(msg: EmailMessage) -> str | None:
    """Extract HTML body from a MIME message."""
    if msg.get_content_type() == "text/html":
        return msg.get_content()

    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                return part.get_content()
    return None


def _get_plain_body(msg: EmailMessage) -> str | None:
    """Extract plain text body from a MIME message."""
    if msg.get_content_type() == "text/plain":
        return msg.get_content()

    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                return part.get_content()
    return None


_ZERO = r"\s*0(?![.\d])"
# Each of these hides an element and everything in it.
_HIDDEN_STYLE = re.compile(
    rf"display:\s*none|visibility:\s*hidden|opacity:{_ZERO}|max-height:{_ZERO}",
    re.IGNORECASE,
)
# `overflow: hidden` alone hides nothing: layouts use it for rounded corners.
# It hides what it clips only in a box of no height or width.
_CLIPS = re.compile(r"overflow:\s*hidden", re.IGNORECASE)
_ZERO_BOX = re.compile(rf"(?<![-\w])(?:height|width|max-width):{_ZERO}", re.IGNORECASE)
# MJML and other builders put `font-size: 0` on the cells around columns,
# pictures and buttons, and set the size again inside. Only text left at
# size 0 is hidden.
_ZERO_FONT = re.compile(rf"(?<![-\w])font-size:{_ZERO}", re.IGNORECASE)
_SETS_FONT = re.compile(r"(?<![-\w])font(?:-size)?:", re.IGNORECASE)
_PREVIEW_WORDS = 60
# Characters newsletters pad previews with, which a reader never sees.
_INVISIBLE = re.compile(r"[\u00ad\u034f\u180e\u200b-\u200f\u2060-\u2064\ufeff]")
_LINK_TARGET = re.compile(r"\]\([^)]*\)")


def _count_words(text: str) -> int:
    """Words a reader sees: without link and image addresses, which are most
    of a footer, and without invisible padding."""
    return len(_LINK_TARGET.sub("]", _INVISIBLE.sub("", text)).split())


def _is_hidden(tag) -> bool:
    style = tag.get("style", "")
    if _HIDDEN_STYLE.search(style):
        return True
    if _CLIPS.search(style) and _ZERO_BOX.search(style):
        return True
    if not _ZERO_FONT.search(style):
        return False
    # Text at size 0, unless something inside is shown at a size of its own.
    # The word limit keeps an article whose sizes come from a stylesheet.
    return (
        tag.find("img") is None
        and tag.find(style=_SETS_FONT) is None
        and _count_words(tag.get_text(" ")) <= _PREVIEW_WORDS
    )


def _html_to_clean_markdown(html: str) -> str:
    """Convert newsletter HTML to clean markdown, stripping email cruft."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove elements that are never useful content
    for tag in soup.find_all(["style", "script", "noscript", "head"]):
        tag.decompose()

    # Remove tracking pixels (1x1 images) first: a hidden preview that holds
    # one is still hidden.
    for img in soup.find_all("img"):
        attrs = img.attrs
        if not attrs:
            continue
        if attrs.get("width") in ("1", "0") or attrs.get("height") in ("1", "0"):
            img.decompose()
            continue
        src = attrs.get("src", "")
        if any(k in src.lower() for k in ("track", "beacon", "pixel", "open.", "spacer")):
            img.decompose()

    # Remove hidden preheader/preview text (Ghost, Substack, Mailchimp)
    for tag in soup.find_all(attrs={"class": re.compile(r"preheader|preview-text")}):
        tag.decompose()
    for tag in soup.find_all(style=True):
        if not tag.decomposed and _is_hidden(tag):
            tag.decompose()

    # Remove email header chrome (Ghost: site logo, title, byline, feature image)
    # Use class_ for exact CSS class matching (avoids "header" matching "header-anchor-post")
    for cls in ["header-image", "site-info", "site-url", "post-title",
                "post-meta", "feature-image", "header-main", "header",
                "post-header"]:
        for tag in soup.find_all(class_=cls):
            tag.decompose()

    # Remove Beehiiv header section (contains duplicate title, date, subtitle)
    for tag in soup.find_all(id="header"):
        tag.decompose()

    # Remove Substack UI chrome (like/comment/share buttons, subscribe widgets)
    for cls in ["email-ufi-2-top", "email-ufi-2-bottom",
                "subscription-widget-wrap", "footer"]:
        for tag in soup.find_all(class_=cls):
            tag.decompose()

    # Identify data tables — those with <thead> or <th> as direct children,
    # not inherited from nested tables inside layout wrappers.
    for table in soup.find_all("table"):
        if table.find("thead", recursive=False):
            table["data-keep"] = "1"
            continue
        for tr in table.find_all("tr", recursive=False):
            if tr.find("th", recursive=False):
                table["data-keep"] = "1"
                break

    # Unwrap layout tables — email newsletters use <table> for layout, not data.
    # Preserve data tables and their internal structure.
    for tag_name in ["table", "tbody", "thead", "tr", "td", "th"]:
        for tag in soup.find_all(tag_name):
            if tag.get("data-keep") == "1":
                continue
            if tag.find_parent("table", attrs={"data-keep": "1"}):
                continue
            tag.unwrap()

    # Clean up data-keep markers
    for table in soup.find_all("table", attrs={"data-keep": "1"}):
        del table["data-keep"]

    # Remove MS Office / MJML junk wrappers
    for div in soup.find_all("div"):
        classes = " ".join(div.get("class", []))
        if any(k in classes for k in ("mj-", "outlook", "wrapper")):
            div.unwrap()

    clean_html = str(soup)

    # Convert to markdown — prefer kreuzberg's html_to_markdown (Rust, faster,
    # cleaner table/link handling), fall back to markdownify if not installed.
    if _HAS_KREUZBERG:
        md = _html_to_md_convert(clean_html).content
    else:
        md = markdownify(clean_html, heading_style="ATX")

    # Clean up the result
    md = _clean_markdown(md)
    # Remove first H1 if present (converter.py adds its own from the title)
    md = re.sub(r"^#\s+.+\n*", "", md, count=1, flags=re.MULTILINE).lstrip("\n")
    return md


def _clean_markdown(md: str) -> str:
    """Clean up converted markdown — remove email footer cruft."""
    lines = md.split("\n")
    # Count once: the footer test below looks at the words before and after
    # each footer line, and a digest can have one such line per item.
    words = [_count_words(line) for line in lines]
    kinds = [_footer_kind(line, n) for line, n in zip(lines, words)]
    signs_below = _footer_below(lines, words, kinds)
    after = sum(words)  # words below the current line
    kept = 0  # words kept so far
    cleaned = []

    for i, line in enumerate(lines):
        after -= words[i]
        lower = line.lower().strip()

        # These links are commonly placed in the preheader, before the actual
        # newsletter body. Drop only the chrome line; treating it as a footer
        # marker discards the entire body for templates such as Stratechery
        # (and everything after the banner for TechCrunch/Sailthru).
        if "view in browser" in lower or "view this email" in lower:
            continue

        # Skip "forwarded this newsletter" subscribe prompts (ConvertKit, etc.)
        if "forwarded this newsletter" in lower or "forwarded this email" in lower:
            continue

        if kinds[i]:
            if _footer_starts(kinds[i], kept, after, signs_below[i]):
                break
            continue  # above or inside the text: drop the line, keep the rest

        cleaned.append(line)
        kept += words[i]

    result = "\n".join(cleaned)
    # Collapse multiple blank lines
    result = re.sub(r"\n{3,}", "\n\n", result)
    # Strip zero-width spaces
    result = result.replace("\u200b", "")
    # Trim trailing footer cruft (postal addresses, short non-content lines)
    lines_out = result.rstrip().split("\n")
    while lines_out and _is_footer_cruft(lines_out[-1]):
        lines_out.pop()
    return "\n".join(lines_out).strip()


# Phrases only a footer uses.
_FOOTER_PHRASES = (
    "update your preferences",
    "manage your subscription",
    "email preferences",
    "you are receiving this",
    "this email was sent",
    "to stop receiving",
    "if you no longer wish",
)
_FOOTER_LINE_WORDS = 40
# The lines a footer has: phrases, links, an address, a copyright. A digest
# repeats such a line for every item, so many of them below are not the end.
_FOOTER_SIGNS = 5
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
_PHRASE, _MENTION = "phrase", "mention"


def _footer_kind(line: str, words: int) -> str | None:
    """`_PHRASE` for a line with a footer phrase, `_MENTION` for one that
    only mentions unsubscribing, None for the rest. Long lines and headings
    belong to the article."""
    lower = line.lower()
    if words > _FOOTER_LINE_WORDS or _HEADING.match(lower):
        return None
    if any(p in _LINK_TARGET.sub("]", lower) for p in _FOOTER_PHRASES):
        return _PHRASE
    if "unsubscribe" in lower or any(p in lower for p in _FOOTER_PHRASES):
        return _MENTION
    return None


def _footer_below(lines: list[str], words: list[int], kinds: list[str | None]) -> list[int]:
    """For each line: how many footer lines, postal addresses and copyright
    lines are below it. Addresses and copyrights are short lines."""
    below = [0] * len(lines)
    seen = 0
    for i in range(len(lines) - 1, -1, -1):
        below[i] = seen
        if kinds[i] is not None or (
            words[i] <= _FOOTER_LINE_WORDS and _is_address_or_copyright(lines[i].strip())
        ):
            seen += 1
    return below


def _footer_starts(kind: str, before: int, after: int, signs_below: int) -> bool:
    """Does the footer start at this line, or is the article still going?"""
    if after * 4 <= before or (after <= 150 and after <= before):
        return True  # what follows is short next to the article
    # A footer phrase past the middle, with the rest of a footer below: what
    # follows is promotion and legal text, not the article.
    return kind == _PHRASE and before >= after and 0 < signs_below <= _FOOTER_SIGNS


_ADDRESS_RE = re.compile(
    r"\d+\s+\w+.*\b(road|street|st|ave|avenue|blvd|suite|ste|po box)\b", re.IGNORECASE
)


def _is_address_or_copyright(stripped: str) -> bool:
    if _ADDRESS_RE.search(stripped):
        return True
    lower = stripped.lower()
    return lower.startswith("©") or lower.startswith("copyright")


def _is_footer_cruft(line: str) -> bool:
    """Check if a trailing line looks like footer cruft (address, copyright, etc.)."""
    stripped = line.strip()
    return not stripped or _is_address_or_copyright(stripped)


def _parse_author(from_header: str) -> str | None:
    """Extract display name from 'Name <email>' format."""
    if not from_header:
        return None
    # Match "Display Name <email@example.com>"
    m = re.match(r'"?([^"<]+)"?\s*<', from_header)
    if m:
        return m.group(1).strip()
    return from_header.strip()


def _parse_sender_email(from_header: str) -> str | None:
    """Extract bare email address from 'Name <email>' format."""
    if not from_header:
        return None
    m = re.search(r'<([^>]+)>', from_header)
    if m:
        return m.group(1).strip()
    # Bare email without angle brackets
    if "@" in from_header:
        return from_header.strip()
    return None


def _parse_date(date_header: str) -> datetime:
    """Parse email date header, fallback to now."""
    if not date_header:
        return datetime.now(timezone.utc)
    try:
        parsed = email.utils.parsedate_to_datetime(date_header)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        # UTC, because everything downstream writes it with a "Z".
        return parsed.astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)
