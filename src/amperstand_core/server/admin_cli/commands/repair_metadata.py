"""`amperstand-admin repair-metadata`: see `amperstand_core.store.lift`.

Only docs without a source are touched. A doc with one was saved by a
capture, a feed or a mail account, which keep their metadata beside the
body already; the copy in their text is older and can carry another date.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import typer

from amperstand_core.server.admin_cli.config import AdminConfig
from amperstand_core.store import MarkdownStore, NotFound, StoreError, VaultDoc
from amperstand_core.store import frontmatter, paths
from amperstand_core.store.lift import lift_front_matter


def run(cfg: AdminConfig, *, apply: bool) -> None:
    if not cfg.data_dir.exists():
        typer.echo(f"error: data dir does not exist: {cfg.data_dir}", err=True)
        raise typer.Exit(code=1)
    store = MarkdownStore(cfg.data_dir)
    typer.echo(f"vault: {cfg.data_dir}")

    holders: dict[str, list[str]] = defaultdict(list)  # source -> doc ids
    candidates: list[str] = []
    seen: set[str] = set()
    skipped = 0
    for rel, doc_id, error in _scan(store.root):
        meta = None
        if error is None:
            try:
                meta = store.get(doc_id).meta
            except NotFound:
                error = StoreError(f"{doc_id} is not in the id index (.store/by-id)")
            except StoreError as exc:
                error = exc
        if meta is None:
            typer.echo(f"skipped {rel}: {_reason(error)}", err=True)
            skipped += 1
        elif meta.id in seen:
            continue
        elif meta.source:
            holders[meta.source].append(meta.id)
        else:
            candidates.append(meta.id)
        if meta is not None:
            seen.add(meta.id)

    repaired = shared = 0
    for doc_id in candidates:
        try:
            doc = store.get(doc_id)
            plan = _plan(doc)
            if plan is None:
                continue
            body, fields, new_at = plan
            source = fields.get("source")
            others = [i for i in holders.get(source, []) if i != doc_id] if source else []
            typer.echo(_row(doc, fields, new_at, others))
            if apply:
                store.update(doc_id, body, fields, captured_at=new_at)
        except (StoreError, OSError) as exc:
            typer.echo(f"skipped {doc_id}: {_reason(exc)}", err=True)
            skipped += 1
            continue
        if source:
            holders[source].append(doc_id)
        shared += bool(others)
        repaired += 1

    typer.echo(f"{repaired} doc(s) repaired" if apply else f"{repaired} doc(s) to repair; run again with --apply")
    if shared:
        typer.echo(
            f"{shared} of them have a source another doc already has. "
            f"To see every source held by more than one doc{' once these are applied' if not apply else ''}: "
            f"python3 scripts/dedupe_by_source.py --root {cfg.data_dir} --dry-run"
        )
    if skipped:
        typer.echo(f"{skipped} doc(s) skipped, listed above", err=True)
        raise typer.Exit(code=1)


def _scan(root: Path) -> Iterator[tuple[str, str | None, BaseException | None]]:
    """(path, doc id, why it can't be read) for every doc file."""
    for path in sorted(paths.docs_root(root).rglob("*.md")):
        if path.name.startswith(".tmp-"):
            continue
        rel = paths.relative_to_root(root, path)
        try:
            meta, _ = frontmatter.parse(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - one bad file doesn't stop the rest
            yield rel, None, exc
            continue
        if meta.get("id"):
            yield rel, str(meta["id"]), None
        else:
            yield rel, None, StoreError("no id in its front matter")


def _plan(doc: VaultDoc) -> tuple[str, dict[str, Any], datetime | None] | None:
    """The new body, metadata and date, or None when there is nothing to move."""
    meta = doc.meta
    extra = {k: v for k, v in (meta.extra or {}).items() if k != "captured_at"}
    known = {"title": meta.title, "type": meta.content_type, "tags": meta.tags or None, **extra}
    body, fields = lift_front_matter(doc.body, known)
    if body == doc.body:
        return None
    captured = fields.pop("captured_at", None)
    new_at = None
    if captured and not extra.get("feed_url"):  # a feed's date is its post's date
        at = datetime.fromisoformat(captured)
        at = at.replace(tzinfo=timezone.utc) if at.tzinfo is None else at.astimezone(timezone.utc)
        if at.replace(microsecond=0) != meta.captured_at:
            new_at = at.replace(microsecond=0)
    return body, fields, new_at


def _row(doc: VaultDoc, fields: dict[str, Any], new_at: datetime | None, others: list[str]) -> str:
    when = _minute(doc.meta.captured_at) + (f" -> {_minute(new_at)}" if new_at else "")
    line = f"{doc.meta.id}  {fields.get('type') or '-':<10}  {when:<36}  {fields.get('title') or '-'}"
    if others:
        line += f"\n    source {fields['source']} is also on {', '.join(others)}"
    return line


def _minute(at: datetime) -> str:
    return at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")


def _reason(exc: BaseException | None) -> str:
    if exc is None:
        return "unknown error"
    text = str(exc).strip()
    if type(exc) is StoreError:
        return text
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__
