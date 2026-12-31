"""`amperstand-admin mail-*` — run the IMAP watcher and look after it.

`mail-watch` is what amperstand-email-watch.service runs. `mail-status` and
`mail-resync` talk to it through the files it keeps under `.store/mail/`.
"""

from __future__ import annotations

import logging
import os
import shlex
import threading
from datetime import date, timezone
from email.message import EmailMessage

import httpx
import typer

from amperstand_core import imap
from amperstand_core.backend import BackendError, HTTPBackend, VaultBackend
from amperstand_core.mail_accounts import MailSettings
from amperstand_core.mail_state import health, read_all, state_dir
from amperstand_core.models import CapturedContent
from amperstand_core.newsletter_domains import load_domains
from amperstand_core.newsletter_domains import reload as reload_domains
from amperstand_core.newsletter_filter import get_sender_email, verdict
from amperstand_core.server.admin_cli.config import AdminConfig

logger = logging.getLogger("amperstand.mail")

# The server is down or refuses us: nothing can be saved, so the mailbox waits.
_NOT_THE_MAIL = {401, 403, 502, 503, 504}
# No complete answer for this mail, or any other 5xx: this mail is tried again
# later while the others go on. Any other error is about the mail itself.
_MAY_PASS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


def run_watch(cfg: AdminConfig, *, base_url: str, interval: int) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = MailSettings()
    accounts = settings.accounts()
    if not accounts:
        typer.echo("error: no mail account; add one with `amperstand-admin mail-add`", err=True)
        raise typer.Exit(code=1)
    try:
        vault = HTTPBackend(base_url, api_key=cfg.env.get("AMPERSTAND_API_KEY"))
    except BackendError as exc:
        typer.echo(f"error: AMPERSTAND_API_KEY is not set ({exc})", err=True)
        raise typer.Exit(code=2)

    logger.info("watching %d mailbox(es): %s", len(accounts), ", ".join(a["name"] for a in accounts))
    threads = [
        threading.Thread(
            target=imap.watch,
            args=(a, saver(settings, vault, a["name"]), interval, chooser(settings, a["name"])),
            kwargs={"state_dir": state_dir(cfg.data_dir)},
            name=a["name"], daemon=True,
        )
        for a in accounts
    ]
    for t in threads:
        t.start()
    # `watch` handles its own errors. If one ends all the same, stop the whole
    # process, so that systemd starts every mailbox again.
    while all(t.is_alive() for t in threads):
        threads[0].join(timeout=5)
    typer.echo(f"error: stopped: {[t.name for t in threads if not t.is_alive()]}", err=True)
    raise typer.Exit(code=1)


def chooser(settings: MailSettings, account: str):
    """Says which mail to save."""

    def wanted(msg: EmailMessage) -> bool:
        sender = get_sender_email(msg)
        keep, reason = verdict(msg, allowed=settings.allowlist_entry(sender))
        if not keep:
            logger.info("[%s] skipped mail from %s: %s", account, sender, reason)
        return keep

    return wanted


def saver(settings: MailSettings, vault: VaultBackend, account: str):
    """Saves one mail, and raises when it could not."""

    def save(content: CapturedContent) -> None:
        if settings.is_saved(content.url):
            return
        try:
            doc = vault.create(*_as_doc(content))
        except BackendError as exc:
            cause = exc.__cause__
            status = cause.response.status_code if isinstance(cause, httpx.HTTPStatusError) else None
            if isinstance(cause, (httpx.ConnectError, httpx.ConnectTimeout)) or status in _NOT_THE_MAIL:
                raise imap.TryLater(str(exc)) from exc
            if isinstance(cause, _MAY_PASS) or (status or 0) >= 500:
                # Slow, restarted or broken mid-request: try this one again
                # later, without holding up the rest.
                raise imap.TryMailLater(str(exc)) from exc
            raise
        settings.mark_saved(content.url)
        logger.info("[%s] saved %s", account, doc.get("id"))

    return save


def _as_doc(content: CapturedContent) -> tuple[str, dict]:
    body = content.content_markdown.rstrip() + "\n"
    if content.title and not body.lstrip().startswith("#"):
        body = f"# {content.title}\n\n{body}"
    captured = content.captured_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fields = {
        "title": content.title, "source": content.url, "type": content.content_type.value,
        "captured_at": captured, "tags": list(content.tags),
        "author": content.author, "sender_email": content.sender_email,
    }
    return body, {k: v for k, v in fields.items() if v is not None}


def run_add(*, server: str, email: str, password: str, port: int, mailbox: str, name: str | None) -> None:
    account = {"name": name or email, "server": server, "port": port, "email": email,
               "password": password, "mailbox": mailbox}
    try:
        imap.check(account)
    except Exception as exc:  # noqa: BLE001 - say what the mail server said
        typer.echo(f"error: could not open {mailbox} on {server}: {exc}\nNothing was saved. "
                   "Most providers want an app password here, not the usual one.", err=True)
        raise typer.Exit(code=1)
    MailSettings().put_account(account)
    typer.echo(f"{account['name']}: connected and added. Restart the watcher to start on it:\n"
               "  sudo systemctl restart amperstand-email-watch")


def run_remove(email: str) -> None:
    if not MailSettings().remove_account(email):
        typer.echo(f"error: no account {email}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"{email}: removed. Restart amperstand-email-watch to stop watching it.")


def run_allow(cfg: AdminConfig, senders: list[str], *, remove: bool) -> None:
    settings = MailSettings()
    for sender in senders:
        sender = sender.strip().lower()
        if "@" not in sender or sender.endswith("@"):
            typer.echo(f"error: {sender!r} is neither an address nor an @domain", err=True)
            raise typer.Exit(code=2)
    for sender in senders:
        sender = sender.strip().lower()
        if remove:
            done = settings.disallow(sender)
            typer.echo(f"{sender}: {'removed' if done else 'was not on the allowlist'}")
        else:
            done = settings.allow(sender)
            typer.echo(f"{sender}: {'added' if done else 'already on the allowlist'}")
    if senders:
        return
    os.environ["AMPERSTAND_DATA_DIR"] = str(cfg.data_dir)  # for the user's own lists
    reload_domains()
    notifications = load_domains().notification_domains
    allowed = settings.allowed_senders()
    if not allowed:
        typer.echo("The allowlist is empty.")
    for entry in allowed:
        domain = entry.partition("@")[2]
        listed = next((d for d in notifications if domain == d or domain.endswith(f".{d}")), None)
        if listed is None:
            typer.echo(entry)
        elif entry.startswith("@"):
            typer.echo(f"{entry}  (notification domain {listed}: has no effect)")
        else:
            typer.echo(f"{entry}  (notification domain {listed}: its mail is saved)")


def run_status(cfg: AdminConfig) -> None:
    states = read_all(state_dir(cfg.data_dir))
    known = {(s.account, s.server) for s in states}
    for a in MailSettings().accounts():
        if (a["name"], a["server"]) not in known:
            typer.echo(f"{a['name']} ({a['mailbox']} on {a['server']}): never checked")
    if not states:
        typer.echo("No mailbox has been checked yet. Is amperstand-email-watch running?")
    for s in states:
        typer.echo(f"{s.account} ({s.mailbox} on {s.server}): {health(s)}")
        typer.echo(f"  last check    {s.last_check_at or 'never'}")
        typer.echo(f"  newest mail   {s.last_message_at or 'none seen'}")
        typer.echo(f"  last saved    {s.last_saved_at or 'nothing'}")
        to_retry = set(s.retry) | set(s.waiting)
        if to_retry or s.gave_up:
            typer.echo(f"  not saved     {len(to_retry)} to retry ({len(s.waiting)} waiting on the "
                       f"server), {s.gave_up} given up")
        latest = sorted(s.gave_up_mail.items(), key=lambda kv: kv[1].get("at") or "")[-5:]
        for uid, g in latest:
            typer.echo(f"  given up      mail {uid} sent {g.get('sent') or '?'}: {g.get('error')}")
        sent = sorted(g["sent"] for g in s.gave_up_mail.values() if g.get("sent"))
        if sent:
            typer.echo("  to try again  amperstand-admin mail-resync "
                       f"--since {sent[0][:10]} --account {shlex.quote(s.account)}")
        if s.last_error:
            typer.echo(f"  last error    {s.last_error_at}  {s.last_error}")


def run_resync(cfg: AdminConfig, *, since: str, account: str | None) -> None:
    try:
        day = date.fromisoformat(since)
    except ValueError:
        typer.echo(f"error: --since must be YYYY-MM-DD, got {since!r}", err=True)
        raise typer.Exit(code=2)
    states = [s for s in read_all(state_dir(cfg.data_dir)) if account in (None, s.account)]
    if not states:
        typer.echo("error: no such account; see `amperstand-admin mail-status`", err=True)
        raise typer.Exit(code=1)
    for s in states:
        s.resync_path.write_text(day.isoformat(), encoding="utf-8")
        typer.echo(f"{s.account}: will go back to {day.isoformat()} at its next check")
