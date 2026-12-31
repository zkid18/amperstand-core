"""What a search may be narrowed by, and the per-doc facts it is checked against."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

from amperstand_core.search.errors import SearchError
from amperstand_core.search.text import first_line, query_words, split_front_matter


@dataclass(frozen=True)
class DocInfo:
    """The doc-level facts a search result shows and filters look at."""

    doc_id: str
    title: str | None = None
    author: str | None = None
    type: str | None = None
    source: str | None = None
    captured_at: str | None = None
    """UTC, `YYYY-MM-DDTHH:MM:SSZ`, so text order is time order."""

    author_key: str = ""
    """The words of the author name and sender address, folded and joined
    by spaces: what the author filter matches."""

    @classmethod
    def from_doc(cls, meta: Any, body: str) -> DocInfo:
        """Build from a DocMeta and body, filling gaps from the body.

        A save can lack a title or author in its own metadata and still
        carry them in front matter inside the body.
        """
        inner, rest = split_front_matter(body)
        extra = dict(meta.extra or {})
        author = _text(extra.get("author")) or _text(inner.get("author")) or _text(
            extra.get("forwarded_from")
        )
        sender = _text(extra.get("sender_email"))
        return cls(
            doc_id=meta.id,
            title=_text(meta.title) or _text(inner.get("title")) or first_line(rest),
            author=author,
            type=_text(meta.content_type) or _text(inner.get("type")),
            source=_text(meta.source) or _text(inner.get("url")) or _text(inner.get("source")),
            captured_at=_utc(meta.captured_at),
            author_key=" ".join(query_words(" ".join(filter(None, [author, sender])))),
        )


@dataclass(frozen=True)
class SearchFilters:
    """Narrow a search. Every field that is set must match."""

    since: str | None = None
    """Captured at or after this instant (UTC, same format as DocInfo)."""

    before: str | None = None
    """Captured strictly before this instant."""

    authors: tuple[str, ...] = ()
    """Any of these. Each is a name, part of one, or a sender address; every
    word in it must start a word of the author or address."""

    types: tuple[str, ...] = ()

    @classmethod
    def build(
        cls,
        *,
        since: str | None = None,
        until: str | None = None,
        author: str | list[str] | None = None,
        type: str | list[str] | None = None,  # noqa: A002 - the public field name
    ) -> SearchFilters:
        return cls(
            since=parse_when(since) if since else None,
            before=parse_when(until, end=True) if until else None,
            authors=_as_tuple(author),
            types=_as_tuple(type),
        )

    def __bool__(self) -> bool:
        return bool(self.since or self.before or self.authors or self.types)

    def where(self) -> tuple[str, list[str]]:
        """SQL over the doc_info table: (condition, params)."""
        clauses: list[str] = []
        params: list[str] = []
        if self.since:
            clauses.append("captured_at >= ?")
            params.append(self.since)
        if self.before:
            clauses.append("captured_at < ?")
            params.append(self.before)
        if self.types:
            clauses.append(f"lower(type) IN ({','.join('?' * len(self.types))})")
            params.extend(t.lower() for t in self.types)
        names: list[str] = []
        for name in self.authors:
            words = query_words(name)
            if not words:
                continue
            # `ann` finds Ann and Annika, not Joanne.
            clause = "instr(' ' || author_key, ?) > 0"
            names.append("(" + " AND ".join([clause] * len(words)) + ")")
            params.extend(f" {w}" for w in words)
        if names:
            clauses.append("(" + " OR ".join(names) + ")")
        return " AND ".join(clauses) or "1", params


def parse_when(value: str, *, end: bool = False) -> str:
    """A date or date-time as a UTC instant.

    `end=True` turns an upper bound into an exclusive one: a bare date
    covers that whole day, and a time covers its own second.
    """
    raw = value.strip()
    try:
        if len(raw) == 10:
            moment = datetime.combine(date.fromisoformat(raw), time(), tzinfo=timezone.utc)
            step = timedelta(days=1)
        else:
            moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            step = timedelta(seconds=1)
    except ValueError as exc:
        raise SearchError(
            f"not a date: {value!r} (use YYYY-MM-DD or an ISO 8601 date-time)"
        ) from exc
    return _utc(moment + step if end else moment) or ""


def _utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _text(value: Any) -> str | None:
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value if v)
    text = str(value).strip() if value is not None else ""
    return text or None


def _as_tuple(value: str | list[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    items = [value] if isinstance(value, str) else value
    return tuple(v.strip() for v in items if v and v.strip())
