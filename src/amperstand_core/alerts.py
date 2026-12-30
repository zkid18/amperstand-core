"""Tell someone when a source stops bringing things in.

`check()` looks at every source from the outside: at the files the mail watcher
and the feed sync leave behind, at the queue of saves, and at the server
itself. It runs from its own timer, so it still speaks up when the process it
watches has hung or died.

`Alerts` remembers what was already said. A problem is told once, when it has
lasted for two checks in a row, and once more when it is over.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from amperstand_core.mail_accounts import MailSettings
from amperstand_core.mail_state import MailboxState, health, quiet_after, state_dir, when

logger = logging.getLogger("amperstand.alerts")

FEEDS_LATE_AFTER = timedelta(hours=3)  # the sync timer fires every 30 minutes
FAILED_SAVES_IN_A_ROW = 5
UNITS = (
    "amperstand-server.service",
    "amperstand-vault-watcher.service",
    "amperstand-email-watch.service",
    "amperstand-feed-sync.timer",
    "amperstand-tg-bot.service",
)


@dataclass(frozen=True)
class Problem:
    source: str
    """What it is about. Stays the same while the problem lasts."""
    name: str
    text: str


# ── looking ─────────────────────────────────────────────────────────


def check(
    data_dir: Path,
    *,
    settings: MailSettings | None = None,
    base_url: str = "http://127.0.0.1:8765",
    types: Iterable[str] = ("newsletter",),
    now: datetime | None = None,
) -> list[Problem]:
    now = now or datetime.now(timezone.utc)
    checks: list[tuple[str, Callable[[], list[Problem]]]] = [
        ("server", lambda: _server(base_url)),
        ("services", _services),
        ("mail", lambda: _mailboxes(data_dir, settings or MailSettings(), now)),
        ("feeds", lambda: _feeds(data_dir, now)),
        ("saves", lambda: _saves(data_dir)),
        ("types", lambda: _types(data_dir, types, now)),
    ]
    found: list[Problem] = []
    for name, look in checks:
        try:
            found += look()
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others
            logger.exception("check %s failed", name)
            found.append(Problem(f"check:{name}", f"The {name} check", f"could not run: {type(exc).__name__}"))
    return found


def _server(base_url: str) -> list[Problem]:
    try:
        ok = httpx.get(f"{base_url.rstrip('/')}/health", timeout=20).status_code == 200
    except httpx.HTTPError:
        ok = False
    return [] if ok else [Problem("server", "The Amperstand server", "is not answering")]


def _services() -> list[Problem]:
    """Units that are switched on but not running. Nothing outside systemd."""
    def ask(verb: str, unit: str) -> str:
        r = subprocess.run(["systemctl", verb, unit], capture_output=True, text=True, timeout=20)
        return r.stdout.strip()

    try:
        return [
            Problem(f"service:{u}", u.partition(".")[0], f"is {state}")
            for u in UNITS
            if ask("is-enabled", u) == "enabled"
            and (state := ask("is-active", u)) in ("inactive", "failed")
        ]
    except (OSError, subprocess.TimeoutExpired):
        return []


def _mailboxes(data_dir: Path, settings: MailSettings, now: datetime) -> list[Problem]:
    out = []
    for account in settings.accounts():
        s = MailboxState.load(account, state_dir(data_dir))
        state = health(s, now)
        if state == "ok":
            continue
        last_check = f"last time {_ago(s.last_check_at, now)}" if s.last_check_at else "and never was"
        text = {
            "failing": f"can't be read: {s.last_error}",
            "stopped": f"is not being checked, {last_check}",
            "quiet": "is being checked, but "
            + (f"the newest mail is from {_ago(s.last_message_at, now)}" if s.last_message_at else "no mail has come"),
        }[state]
        out.append(Problem(f"mail:{account['email']}", f"Mailbox {s.account}", text))
    return out


def _feeds(data_dir: Path, now: datetime) -> list[Problem]:
    from amperstand_core.server.feed_registry import FeedRegistry

    path = data_dir / ".store" / "feed_registry.db"
    if not path.exists():
        return []
    out, late = [], []
    for f in FeedRegistry(path).list(enabled_only=True):
        name = f["name"] or f["url"]
        since = when(f["last_sync_at"]) or when(f["created_at"])
        if since and now - since > FEEDS_LATE_AFTER:
            late.append(since)
        elif f["last_status"] == "failed":
            out.append(Problem(f"feed:{f['id']}", f"Feed {name}", f"fails: {f['last_error'] or 'no reason recorded'}"))
    if late:
        last = max(late).strftime("%Y-%m-%dT%H:%M:%SZ")
        out.append(Problem("feeds", "RSS sync", f"has not reached {len(late)} feed(s), last time {_ago(last, now)}"))
    return out


def _saves(data_dir: Path) -> list[Problem]:
    """Links sent to be saved: did the last few all fail?"""
    from amperstand_core.server.capture_jobs import JobStore

    path = data_dir / ".store" / "capture_jobs.db"
    if not path.exists():
        return []
    last = JobStore(path).last_finished(FAILED_SAVES_IN_A_ROW)
    if len(last) < FAILED_SAVES_IN_A_ROW or any(status == "done" for status, _ in last):
        return []
    return [Problem("saves", "Saving links", f"failed {len(last)} times in a row, last with: {last[0][1]}")]


def _types(data_dir: Path, types: Iterable[str], now: datetime) -> list[Problem]:
    from amperstand_core.store import MarkdownStore

    types = list(types)
    if not types or not (data_dir / ".store" / "meta.db").exists():
        return []
    out = []
    store = MarkdownStore(data_dir)
    for t in types:
        days = store.capture_days(t)
        if not days:
            continue
        silent = now.date() - datetime.fromisoformat(days[-1]).date()
        if len(days) > 5 and silent > quiet_after(days):
            out.append(Problem(f"type:{t}", f"Documents of type {t}", f"stopped arriving, newest from {days[-1]}"))
    return out


def _ago(value: str | None, now: datetime) -> str:
    at = when(value)
    if at is None:
        return "never"
    hours = (now - at).total_seconds() / 3600
    if hours < 1:
        return f"{max(1, round(hours * 60))} min ago"
    return f"{round(hours)} h ago" if hours < 48 else f"{round(hours / 24)} days ago"


# ── telling ─────────────────────────────────────────────────────────


class Alerts:
    """What has been said, kept in one JSON file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        try:
            self._open: dict[str, dict] = json.loads(path.read_text(encoding="utf-8"))["open"]
        except (OSError, ValueError, KeyError):
            self._open = {}

    def update(self, problems: list[Problem], send: Callable[[str], bool]) -> str | None:
        """Take in the result of a check. Returns the message sent, if any."""
        now = {p.source: p for p in problems}
        begun, over = [], []
        for p in problems:
            entry = self._open.setdefault(p.source, {"seen": 0, "told": False})
            entry.update(seen=entry["seen"] + 1, name=p.name)
            if entry["seen"] >= 2 and not entry["told"]:
                begun.append(p)
        for source, entry in list(self._open.items()):
            if source in now:
                continue
            if entry["told"]:
                over.append(source)
            else:
                del self._open[source]

        lines = [f"⚠️ {p.name} {p.text}" for p in begun]
        lines += [f"✅ {self._open[s]['name']} is working again" for s in over]
        message = "\n".join(lines) or None
        if message and send(message):
            for p in begun:
                self._open[p.source]["told"] = True
            for s in over:
                del self._open[s]
        elif message:
            logger.error("alert not delivered, will try again: %s", message)
            message = None
        self._save()
        return message

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"open": self._open}, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self._path)


def sender(env: Mapping[str, str]) -> tuple[str, Callable[[str], bool]]:
    """(name, send) for the channel the settings ask for.

    `AMPERSTAND_ALERTS` is `telegram`, `webhook` or `log`. Without it, Telegram
    is used when the bot is set up on this server, and the log otherwise.
    `send` returns whether the message was delivered.
    """
    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    chats = _list(env.get("AMPERSTAND_ALERT_TELEGRAM_CHATS") or env.get("BOT_ALLOWED_USER_IDS"))
    url = env.get("AMPERSTAND_ALERT_WEBHOOK_URL", "").strip()
    channel = env.get("AMPERSTAND_ALERTS", "").strip().lower()
    if not channel:
        channel = "telegram" if token and chats else "webhook" if url else "log"

    if channel == "telegram":
        if not (token and chats):
            raise ValueError("telegram alerts need TELEGRAM_BOT_TOKEN and AMPERSTAND_ALERT_TELEGRAM_CHATS")
        api = f"https://api.telegram.org/bot{token}/sendMessage"
        # Delivered once it reaches anyone: trying again would repeat it to them.
        return channel, lambda text: any(
            [_post(channel, api, {"chat_id": c, "text": text[:4000]}) for c in chats]
        )
    if channel == "webhook":
        if not url:
            raise ValueError("webhook alerts need AMPERSTAND_ALERT_WEBHOOK_URL")
        return channel, lambda text: _post(channel, url, {"text": text})
    if channel == "log":
        def log(text: str) -> bool:
            logger.warning("%s", text)
            return True
        return channel, log
    raise ValueError(f"AMPERSTAND_ALERTS is {channel!r}; use telegram, webhook or log")


def _post(channel: str, url: str, payload: dict) -> bool:
    """Never logs the address: a bot token or a webhook secret is part of it."""
    try:
        r = httpx.post(url, json=payload, timeout=20)
    except httpx.HTTPError as exc:
        logger.error("%s alert not sent: %s", channel, type(exc).__name__)
        return False
    if r.is_success:
        return True
    logger.error("%s alert refused with HTTP %d", channel, r.status_code)
    return False


def _list(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def watched_types(env: Mapping[str, str]) -> list[str]:
    return _list(env.get("AMPERSTAND_ALERT_TYPES", "newsletter"))
