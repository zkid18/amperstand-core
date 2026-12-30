"""`amperstand-admin check-sources` — one look at every source, for
amperstand-check-sources.timer. See `amperstand_core.alerts`."""

from __future__ import annotations

import logging

import typer

from amperstand_core.alerts import Alerts, check, sender, watched_types
from amperstand_core.server.admin_cli.config import AdminConfig


def run(cfg: AdminConfig, *, base_url: str, dry_run: bool, test: bool) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # it logs addresses, tokens included
    try:
        channel, send = sender(cfg.env)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2)

    if test:
        if not send("Amperstand test alert. Alerts reach you here."):
            typer.echo(f"error: the test alert did not go out by {channel}", err=True)
            raise typer.Exit(code=1)
        typer.echo(f"test alert sent by {channel}")
        return

    problems = check(cfg.data_dir, base_url=base_url, types=watched_types(cfg.env))
    for p in problems:
        typer.echo(f"{p.name} {p.text}")
    typer.echo(f"{len(problems)} problem(s); alerts go by {channel}")
    if not dry_run:
        Alerts(cfg.data_dir / ".store" / "alerts.json").update(problems, send)
