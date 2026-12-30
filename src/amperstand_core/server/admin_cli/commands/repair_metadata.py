"""`amperstand-admin repair-metadata` — see `amperstand_core.store.lift`."""

from __future__ import annotations

from datetime import datetime, timezone

import typer

from amperstand_core.server.admin_cli.config import AdminConfig
from amperstand_core.store import MarkdownStore
from amperstand_core.store.lift import lift_front_matter


def run(cfg: AdminConfig, *, apply: bool) -> None:
    if not cfg.data_dir.exists():
        typer.echo(f"error: data dir does not exist: {cfg.data_dir}", err=True)
        raise typer.Exit(code=1)
    store = MarkdownStore(cfg.data_dir)
    repaired = 0
    for meta in list(store.iter_all()):
        if meta.title and meta.content_type and meta.source:
            continue
        doc = store.get(meta.id)
        known = {"title": meta.title, "source": meta.source, "type": meta.content_type,
                 "tags": meta.tags or None, **(meta.extra or {})}
        body, fields = lift_front_matter(doc.body, known)
        if body == doc.body:
            continue
        captured = fields.pop("captured_at", None)
        at = datetime.fromisoformat(captured) if captured else None
        if at and at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        typer.echo(f"{meta.id}  {fields.get('type') or '-':<11} {fields.get('title') or '-'}")
        if apply:
            store.update(meta.id, body, fields, captured_at=at)
        repaired += 1
    typer.echo(f"{repaired} doc(s) repaired" if apply else f"{repaired} doc(s) to repair; run again with --apply")
