"""Metadata that arrived inside the body instead of beside it.

Some clients post a finished markdown file, front matter and all, as the
`body`. Stored like that the doc has no title, source, type or author: it
shows as untitled, no filter finds it, and saving its page again makes a
second doc.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from amperstand_core.search.text import split_front_matter

# Written by the store itself; a copy in the body says nothing new.
_NOT_OURS = {"id", "updated", "updated_at", "content_hash", "body_hash"}
# Read as text. `url` is a second name for `source`.
_TEXT_KEYS = ("title", "source", "url", "type")
# Can say when the doc was captured, the most specific first. The first one
# that reads as a date is used. `captured_at` and `captured` belong to the
# store and are dropped either way; the others stay when they aren't used.
_DATE_KEYS = ("captured_at", "captured", "created", "date")
_LINK_RE = re.compile(r"^[a-z][a-z0-9+.-]*://\S", re.IGNORECASE)
_WIKI_LINK_RE = re.compile(r"^\[\[([^\]|]+)(?:\|[^\]]*)?\]\]$")


def lift_front_matter(body: str, frontmatter: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Move front matter from the top of the body to where it belongs.

    What the caller sent beside the body wins. The block stays in the body
    when it names neither a title nor a source, or when a title, source,
    type or author in it can't be read as text: moving it would lose that.
    """
    found, rest = split_front_matter(body)
    if not found:
        return body, frontmatter
    raw, _ = split_front_matter(body, raw=True)

    text: dict[str, str | None] = {}
    for key in _TEXT_KEYS:
        text[key] = _text(found.get(key), raw.get(key))
        if text[key] is None and not _empty(found.get(key)):
            return body, frontmatter
    author = _author(found.get("author"), raw.get("author"))
    if author is None and not _empty(found.get("author")):
        return body, frontmatter
    # The source says which post this is, and a second doc with the same
    # source is taken for the same post. Only a link can say that: a bare
    # site name such as `source: x.com`, which web clippers write, is kept
    # as `site` and the link in `url` is the source.
    links = [v for v in (text["source"], text["url"]) if v and _LINK_RE.match(v)]
    source = links[0] if links else None
    if not (text["title"] or source):
        return body, frontmatter

    lifted: dict[str, Any] = {
        "title": text["title"], "source": source, "type": text["type"], "author": author,
    }
    if text["url"] and text["url"] != source:
        lifted["url"] = text["url"]
    if text["source"] and text["source"] != source:
        lifted["site"] = text["source"]
    used = {*_TEXT_KEYS, "author", "captured_at", "captured"}
    captured = None
    for key in _DATE_KEYS:
        captured = _when(found.get(key))
        if captured:
            used.add(key)
            break
    for key, value in found.items():
        if key in used or key in _NOT_OURS or _empty(value):
            continue
        lifted[key] = _tags(value) if key == "tags" else value

    out = {k: v for k, v in frontmatter.items() if not _empty(v, list_too=False)}
    for key, value in lifted.items():
        if value is not None and key not in out:
            out[key] = value
    if captured and "captured_at" not in out:
        out["captured_at"] = captured
    return rest.lstrip("\n"), out


def _empty(value: Any, *, list_too: bool = True) -> bool:
    return value is None or value == "" or (list_too and value == [])


def _text(value: Any, raw: Any) -> str | None:
    """A scalar as it was written: `title: yes` is "yes", not True."""
    if not isinstance(value, (str, int, float, date)):  # bool is an int
        return None
    return (raw if isinstance(raw, str) else str(value)).strip() or None


def _author(value: Any, raw: Any) -> str | None:
    """One author, or several joined by commas. `[[Ann Lee]]` is "Ann Lee"."""
    if isinstance(value, list):
        if not all(isinstance(v, (str, int, float, date)) for v in value):
            return None
        names = raw if isinstance(raw, list) and len(raw) == len(value) else value
        parts = [_unlink(str(n).strip()) for n in names]
        return ", ".join(p for p in parts if p) or None
    name = _text(value, raw)
    return _unlink(name) if name else None


def _unlink(name: str) -> str:
    m = _WIKI_LINK_RE.match(name)
    return m.group(1).strip() if m else name


def _tags(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(t).strip() for t in value if not _empty(t) and str(t).strip()]
    return [t.strip() for t in str(value).split(",") if t.strip()]


def _when(value: Any) -> str | None:
    if _empty(value):
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):  # YAML reads a bare date by itself
        return datetime(value.year, value.month, value.day).isoformat()
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).isoformat()
    except ValueError:
        return None
