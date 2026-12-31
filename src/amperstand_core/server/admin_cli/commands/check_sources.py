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
    channel = sender(cfg.env)
    if channel.error:
        # Still look and log, so a typo in the settings doesn't hide a problem.
        # The exit code marks the unit failed until the settings are fixed.
        typer.echo(f"error: {channel.error}; using {channel.name}", err=True)
    elif channel.name == "log" and cfg.env.get("TELEGRAM_BOT_TOKEN", "").strip():
        typer.echo("note: set AMPERSTAND_ALERT_TELEGRAM_CHATS to receive alerts by Telegram", err=True)

    if test:
        if not channel.send("Amperstand test alert. Alerts reach you here."):
            typer.echo(f"error: the test alert did not go out by {channel.name}", err=True)
            raise typer.Exit(code=1)
        typer.echo(f"test alert sent by {channel.name}")
        if channel.error:
            raise typer.Exit(code=1)
        return

    problems = check(cfg.data_dir, base_url=base_url, types=watched_types(cfg.env))
    for p in problems:
        typer.echo(f"{p.name} {p.text}")
    typer.echo(f"{len(problems)} problem(s); alerts go by {channel.name}")
    if not dry_run:
        Alerts(cfg.data_dir / ".store" / "alerts.json").update(problems, channel.send)
    if channel.error:
        raise typer.Exit(code=1)
