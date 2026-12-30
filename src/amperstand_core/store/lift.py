"""Metadata that arrived inside the body instead of beside it.

Some clients post a finished markdown file, front matter and all, as the
`body`, with no `frontmatter`. Stored like that the doc has no title, source,
type or author: it shows as untitled, no filter finds it, and saving its page
again makes a second doc.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from amperstand_core.search.text import split_front_matter

_NOT_OURS = {"id", "updated", "updated_at", "content_hash", "body_hash"}


def lift_front_matter(body: str, frontmatter: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Move front matter from the top of the body to where it belongs.

    What the caller sent beside the body wins. A block that names neither a
    title nor a source is left where it is: it may be part of the text.
    """
    found, rest = split_front_matter(body)
    if not (_text(found.get("title")) or _text(found.get("source"))):
        return body, frontmatter
    out = {k: v for k, v in frontmatter.items() if v not in (None, "")}
    captured = found.pop("captured_at", None) or found.pop("captured", None)
    if captured and "captured_at" not in out:
        out["captured_at"] = _when(captured)
    for key, value in found.items():
        if key in _NOT_OURS or key in out or value in (None, "", []):
            continue
        if key in ("title", "source", "type", "author"):
            value = _text(value)
        elif key == "tags":
            value = [str(t) for t in value] if isinstance(value, list) else [t.strip() for t in str(value).split(",")]
        out[key] = value
    return rest.lstrip("\n"), {k: v for k, v in out.items() if v is not None}


def _text(value: Any) -> str | None:
    return str(value).strip() or None if isinstance(value, (str, int, float)) else None


def _when(value: Any) -> str | None:
    if isinstance(value, (datetime, date)):  # YAML reads bare dates by itself
        return value.isoformat()
    try:
        return datetime.fromisoformat(str(value).strip().replace("Z", "+00:00")).isoformat()
    except ValueError:
        return None
