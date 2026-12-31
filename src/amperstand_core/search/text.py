"""Text helpers shared by indexing and search.

Stored bodies keep everything the source had. For a newsletter that means
tracking links and image addresses that can outweigh the prose, so what we
index, show in snippets and hand to a reranker goes through
`searchable_text` first. The markdown files themselves are never changed.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable

import yaml

# A link target: no spaces, one level of balanced parentheses, optional title.
_TARGET = r"\((?:[^()\s]|\([^()\s]*\))*(?:\s+\"[^\"]*\")?\)"
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]" + _TARGET)
_LINK_RE = re.compile(r"\[([^\[\]]*)\]" + _TARGET)
_BARE_URL_RE = re.compile(r"<?(https?://[^\s<>\"')\]]+)>?")
_INVISIBLE_RE = re.compile("[\u00ad\u034f\u200b-\u200f\u2060\ufeff]")
_SPACES_RE = re.compile(r"[ \t\u00a0]{2,}")
_BLANK_LINES_RE = re.compile(r"\n\s*\n\s*\n+")

# Longer than this and a URL is a tracker or a signed asset, not something a
# person would type into a search box.
_MAX_URL_CHARS = 100

_FRONT_MATTER_RE = re.compile(r"\A\s*---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_MAX_FRONT_MATTER_CHARS = 4000


class _NoAliases:
    """Refuse YAML aliases. With `&a` and `*a` a few hundred characters
    stand for megabytes once the values are written out again."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):  # type: ignore[attr-defined]
            event = self.peek_event()  # type: ignore[attr-defined]
            raise yaml.composer.ComposerError(
                None, None, "front matter may not use aliases", event.start_mark
            )
        return super().compose_node(parent, index)  # type: ignore[misc]


class _Loader(_NoAliases, yaml.SafeLoader):
    pass


class _RawLoader(_NoAliases, yaml.BaseLoader):
    """Every scalar stays the text it was written as: `title: yes` is "yes"."""


def split_front_matter(body: str, *, raw: bool = False) -> tuple[dict[str, Any], str]:
    """Split a YAML block off the top of a *body*.

    Clippers and `POST /capture` save markdown that starts with its own
    front matter, below the one the store writes. Returns ({}, body) when
    there is no such block; a horizontal rule, broken YAML or a block with
    aliases is body text. With *raw*, every scalar is returned as a string.
    """
    m = _FRONT_MATTER_RE.match(body or "")
    if m is None or len(m.group(1)) > _MAX_FRONT_MATTER_CHARS:
        return {}, body
    try:
        meta = yaml.load(m.group(1), Loader=_RawLoader if raw else _Loader)
    except yaml.YAMLError:
        return {}, body
    if not isinstance(meta, dict) or not meta:
        return {}, body
    return {str(k): v for k, v in meta.items()}, body[m.end():]


def searchable_text(markdown: str) -> str:
    """Markdown without link targets, image addresses and invisible padding.

    Link text and image alt text stay. A bare URL stays when it is short
    enough to be meaningful, without its query string.
    """
    if not markdown:
        return ""
    text = _INVISIBLE_RE.sub("", markdown)
    text = _IMAGE_RE.sub(r"\1", text)
    # Twice: a linked image leaves `[alt](target)` behind after the first pass.
    text = _LINK_RE.sub(r"\1", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _BARE_URL_RE.sub(_short_url, text)
    text = _SPACES_RE.sub(" ", text)
    return _BLANK_LINES_RE.sub("\n\n", text)


def _short_url(m: re.Match[str]) -> str:
    url = re.split(r"[?#]", m.group(1), maxsplit=1)[0]
    if len(url) <= _MAX_URL_CHARS:
        return url
    return url.split("/", 3)[2]  # host only


def fold(text: str) -> str:
    """Lower-case and strip accents, for matching names."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def query_words(query: str) -> list[str]:
    return re.findall(r"\w+", fold(query))


def best_passage(text: str, words: Iterable[str], *, max_chars: int = 240) -> str:
    """The stretch of `text` that holds the most distinct query words.

    Vector hits come back without a snippet; this gives them one. With no
    word in common (a purely semantic match) it is the start of the text.
    """
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    wanted = {w for w in words if len(w) > 1}
    spans = [(m.start(), fold(m.group())) for m in re.finditer(r"\w+", flat)]
    hits = [(pos, w) for pos, w in spans if w in wanted]
    start, best = 0, 0
    lead = max_chars // 6
    for i, (pos, _) in enumerate(hits):
        seen = {w for p, w in hits[i:] if p < pos + max_chars - lead}
        if len(seen) > best:
            start, best = max(0, pos - lead), len(seen)
    if start:
        start = flat.find(" ", start) + 1
    end = start + max_chars
    if end < len(flat):
        cut = flat.rfind(" ", start, end)
        end = cut if cut > start else end
    return ("…" if start else "") + flat[start:end].strip() + ("…" if end < len(flat) else "")


def first_line(markdown: str, *, max_chars: int = 120) -> str | None:
    """The first line with words in it, for naming a doc that has no title."""
    for raw in searchable_text(markdown).splitlines():
        line = re.sub(r"^[#>*\-\s]+", "", raw).replace("**", "").strip()
        if re.search(r"\w", line):
            return line if len(line) <= max_chars else line[: max_chars - 1].rstrip() + "…"
    return None
