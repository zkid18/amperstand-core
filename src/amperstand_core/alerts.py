"""Tell someone when a source stops bringing things in.

`check()` looks at every source from the outside: at the files the mail watcher
and the feed sync leave behind, at the queue of saves, and at the server
itself. It runs from its own timer, so it still speaks up when the process it
watches has hung or died.

`Alerts` remembers what was already said. A problem is told once it has lasted
for two checks in a row, and its end once it has been gone for two checks. A
source that was just told to work again is not told about again for six hours.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from amperstand_core.mail_accounts import MailSettings
from amperstand_core.mail_state import (
    FIRST_WAIT, MAX_WAIT, MailboxState, health, quiet_after, state_dir, when,
)

logger = logging.getLogger("amperstand.alerts")

FEEDS_LATE_AFTER = timedelta(hours=3)  # the sync timer fires every 30 minutes
FAILED_SAVES_IN_A_ROW = 5
QUEUE_STUCK_AFTER = timedelta(minutes=30)  # a capture job gives up after 10 minutes at most
MAIL_WAITING_AFTER = timedelta(hours=2)
GAVE_UP_WITHIN = timedelta(days=1)

CHECKS_TO_TELL = 2
"""A problem is told when it shows in this many checks in a row..."""
CHECKS_TO_CLEAR = 2
"""...and its end when it is gone for as many."""
COOLDOWN = timedelta(hours=6)
"""After its end is told, a source is not told about again for this long."""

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
    fixed: str = "is working again"
    """Said after `name` once the problem is over."""
    check: str = ""
    """The check that found it, filled in by `check()`."""


# ── looking ─────────────────────────────────────────────────────────


def check(
    data_dir: Path,
    *,
    settings: MailSettings | None = None,
    base_url: str = "http://127.0.0.1:8765",
    types: Iterable[str] = ("newsletter",),
    now: datetime | None = None,
) -> list[Problem]:
    """Every problem found now. A check that could not run is a problem of
    its own, `check:<name>`; what that check found before stays open."""
    now = now or datetime.now(timezone.utc)
    checks: list[tuple[str, Callable[[], list[Problem]]]] = [
        ("server", lambda: _server(base_url)),
        ("services", _services),
        ("mail", lambda: _mailboxes(data_dir, settings or MailSettings(), now)),
        ("feeds", lambda: _feeds(data_dir, now)),
        ("saves", lambda: _saves(data_dir, now)),
        ("types", lambda: _types(data_dir, types, now)),
    ]
    found: list[Problem] = []
    for name, look in checks:
        try:
            found += [replace(p, check=name) for p in look()]
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others
            logger.exception("check %s failed", name)
            found.append(Problem(f"check:{name}", f"The {name} check", f"could not run: {type(exc).__name__}",
                                 fixed="runs again", check=name))
    return found


def _server(base_url: str) -> list[Problem]:
    try:
        ok = httpx.get(f"{base_url.rstrip('/')}/health", timeout=20).status_code == 200
    except httpx.HTTPError:
        ok = False
    return [] if ok else [Problem("server", "The Amperstand server", "is not answering")]


def _services() -> list[Problem]:
    """Units that are switched on but not running, or that keep restarting.
    Nothing when there is no systemd; an error when systemd doesn't answer."""
    try:
        r = subprocess.run(
            ["systemctl", "show", "--property=Id,UnitFileState,ActiveState,SubState", *UNITS],
            capture_output=True, text=True, timeout=20,
        )
    except FileNotFoundError:
        return []
    if r.returncode != 0:
        raise RuntimeError(f"systemctl show exited with {r.returncode}")
    out = []
    for block in r.stdout.strip().split("\n\n"):
        unit = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if unit.get("UnitFileState") != "enabled":
            continue
        active, sub = unit.get("ActiveState"), unit.get("SubState")
        if active == "activating" and sub == "auto-restart":
            text = "keeps restarting"
        elif active == "failed":
            text = "has failed"
        elif active == "inactive":
            text = "is not running"
        else:
            continue
        name = unit.get("Id", "").removesuffix(".service")
        out.append(Problem(f"service:{unit.get('Id')}", name, text))
    return out


def _mailboxes(data_dir: Path, settings: MailSettings, now: datetime) -> list[Problem]:
    out = []
    for account in settings.accounts():
        s = MailboxState.load(account, state_dir(data_dir))
        key, name = account["email"], f"Mailbox {s.account}"
        state = health(s, now)
        if state != "ok":
            out.append(Problem(f"mail:{key}", name, _mailbox_text(s, state, now)))

        lost = [g for g in s.gave_up_mail.values() if (at := when(g.get("at"))) and now - at < GAVE_UP_WITHIN]
        if lost:
            last = max(lost, key=lambda g: g["at"])
            out.append(Problem(
                f"mail-lost:{key}", name,
                f"gave up on {len(lost)} mail(s) in the last day, the last with: {_short(last.get('error'))}. "
                "`amperstand-admin mail-status` shows how to try them again",
                fixed="has given up on no mail for a day",
            ))

        stuck = [(since, w) for w in s.waiting.values()
                 if (since := _waiting_since(w)) and now - since > MAIL_WAITING_AFTER]
        if stuck:
            oldest = min(since for since, _ in stuck)
            last = max((w for _, w in stuck), key=lambda w: w.get("next_at") or "")
            out.append(Problem(
                f"mail-waiting:{key}", name,
                f"has {len(stuck)} mail(s) the server hasn't saved for {_span(now - oldest)}: {_short(last.get('error'))}",
                fixed="saves its mail again",
            ))
    return out


def _mailbox_text(s: MailboxState, state: str, now: datetime) -> str:
    if state == "failing":
        error = s.last_error or ""
        if error.startswith("TryLater:"):
            # The mailbox answered; the vault server did not take the mail.
            if re.search(r"\b40[13]\b", error):
                return f"is read, but the server refuses to save its mail: {_short(error)}"
            return f"is read, but its mail can't be saved: {_short(error)}"
        return f"can't be read: {_short(error)}"
    if state == "stopped":
        return f"is not being checked, last time {_ago(s.last_check_at, now)}" if s.last_check_at \
            else "is not being checked, and never was"
    return "is being checked, but " + (
        f"the newest mail is from {_ago(s.last_message_at, now)}" if s.last_message_at else "no mail has come")


def _waiting_since(w: dict) -> datetime | None:
    """When a waiting mail first failed. Entries written before `since` was
    kept get it back from their number of tries and the waits between them."""
    if w.get("since"):
        return when(w["since"])
    next_at = when(w.get("next_at"))
    if next_at is None:
        return None
    return next_at - sum((min(FIRST_WAIT * 2 ** k, MAX_WAIT) for k in range(int(w.get("tries", 1)))),
                         timedelta())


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
        # Reported whether or not the sync is late: a sync that stopped
        # doesn't make a feed work again.
        if f["last_status"] == "failed":
            text = f"fails: {_short(f['last_error'])}"
            if f.get("last_new_at"):
                text += f"; the last new entry came {_ago(f['last_new_at'], now)}"
            out.append(Problem(f"feed:{f['id']}", f"Feed {name}", text))
    if late:
        last = max(late).strftime("%Y-%m-%dT%H:%M:%SZ")
        out.append(Problem("feeds", "RSS sync", f"has not reached {len(late)} feed(s), last time {_ago(last, now)}"))
    return out


def _saves(data_dir: Path, now: datetime) -> list[Problem]:
    """Links sent to be saved: did the last few all fail, or does the queue
    no longer move?"""
    from amperstand_core.server.capture_jobs import JobStore

    path = data_dir / ".store" / "capture_jobs.db"
    if not path.exists():
        return []
    jobs = JobStore(path)
    out = []
    last = jobs.last_finished(FAILED_SAVES_IN_A_ROW)
    if len(last) == FAILED_SAVES_IN_A_ROW and all(status == "failed" for status, _ in last):
        out.append(Problem("saves", "Saving links", f"failed {len(last)} times in a row, the last with: "
                           f"{_short(last[0][1])}", fixed="works again"))

    ready, running, moved = (when(t) for t in jobs.progress())
    if running and now - running > QUEUE_STUCK_AFTER:
        out.append(Problem("queue", "Saving links", f"is stuck: one link has been saving for {_span(now - running)}",
                           fixed="moves again"))
    elif ready and now - ready > QUEUE_STUCK_AFTER and not (moved and now - moved < QUEUE_STUCK_AFTER):
        out.append(Problem("queue", "Saving links", f"is stuck: a link has waited {_span(now - ready)} for its turn",
                           fixed="moves again"))
    return out


def _types(data_dir: Path, types: Iterable[str], now: datetime) -> list[Problem]:
    from amperstand_core.store import MarkdownStore

    types = list(types)
    if not types or not (data_dir / ".store" / "meta.db").exists():
        return []
    out = []
    store = MarkdownStore(data_dir)
    for t in types:
        days = store.capture_days(t, now)
        if not days:
            continue
        silent = now.date() - datetime.fromisoformat(days[-1]).date()
        if len(days) > 5 and silent > quiet_after(days):
            out.append(Problem(f"type:{t}", f"Documents of type {t}", f"stopped arriving, newest from {days[-1]}",
                               fixed="arrive again"))
    return out


def _short(error: str | None) -> str:
    """The gist of an error, on one line: `HTTP 401 Unauthorized` rather than
    the whole of what httpx says."""
    lines = (error or "").strip().splitlines()
    text = lines[0] if lines else "no reason recorded"
    for prefix in ("TryLater: ", "TryMailLater: ", "http create failed: "):
        text = text.removeprefix(prefix)
    if m := re.search(r"'(\d{3}) ([^']*)' for url", text):
        text = f"HTTP {m[1]} {m[2]}"
    return text[:200]


def _span(delta: timedelta) -> str:
    hours = delta.total_seconds() / 3600
    if hours < 1:
        return f"{max(1, round(hours * 60))} min"
    return f"{round(hours)} h" if hours < 48 else f"{round(hours / 24)} days"


def _ago(value: str | None, now: datetime) -> str:
    at = when(value)
    return "never" if at is None else f"{_span(now - at)} ago"


# ── telling ─────────────────────────────────────────────────────────


class Alerts:
    """What has been said, kept in one JSON file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        self._open: dict[str, dict] = data.get("open", {}) if isinstance(data, dict) else {}
        self._closed: dict[str, str] = data.get("closed", {}) if isinstance(data, dict) else {}

    def update(
        self, problems: list[Problem], send: Callable[[str], bool], now: datetime | None = None,
    ) -> str | None:
        """Take in the result of a check. Returns the message sent, if any."""
        now = now or datetime.now(timezone.utc)
        current = {p.source: p for p in problems}
        # A check that could not run says nothing about what it found before.
        unknown = {p.check for p in problems if p.source.startswith("check:")}

        begun, over = [], []
        for p in current.values():
            entry = self._open.setdefault(p.source, {"seen": 0, "told": False})
            entry.update(seen=entry["seen"] + 1, clean=0, name=p.name, fixed=p.fixed, check=p.check)
            if not entry["told"] and entry["seen"] >= CHECKS_TO_TELL and not self._cooling(p.source, now):
                begun.append(p)
        for source, entry in list(self._open.items()):
            if source in current or entry.get("check") in unknown:
                continue
            if not entry["told"]:
                del self._open[source]
                continue
            entry["clean"] = entry.get("clean", 0) + 1
            if entry["clean"] >= CHECKS_TO_CLEAR:
                over.append(source)

        lines = [f"⚠️ {p.name} {p.text}" for p in begun]
        lines += [f"✅ {self._open[s]['name']} {self._open[s].get('fixed', 'is working again')}" for s in over]
        message = "\n".join(lines) or None
        if message and send(message):
            for p in begun:
                self._open[p.source]["told"] = True
            for s in over:
                del self._open[s]
                self._closed[s] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif message:
            logger.error("alert not delivered, will try again: %s", message)
            message = None
        self._closed = {s: at for s, at in self._closed.items() if not self._expired(at, now)}
        self._save()
        return message

    def _cooling(self, source: str, now: datetime) -> bool:
        at = self._closed.get(source)
        return at is not None and not self._expired(at, now)

    @staticmethod
    def _expired(at: str, now: datetime) -> bool:
        closed = when(at)
        return closed is None or now - closed >= COOLDOWN

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"open": self._open, "closed": self._closed}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, self._path)


@dataclass(frozen=True)
class Channel:
    name: str
    """`telegram`, `webhook` or `log`: where alerts go."""
    send: Callable[[str], bool]
    """Returns whether the message was delivered."""
    error: str | None = None
    """Set when the settings ask for a channel that can't work; `name` is
    then the one used instead."""


def sender(env: Mapping[str, str]) -> Channel:
    """The channel the settings ask for.

    `AMPERSTAND_ALERTS` is `telegram`, `webhook` or `log`. Without it, Telegram
    is used when `TELEGRAM_BOT_TOKEN` and `AMPERSTAND_ALERT_TELEGRAM_CHATS` are
    set, else the webhook if there is one, else the log. A value that can't
    work falls back to that same choice, with `error` set. If that leaves only
    the log, nothing counts as delivered, so every alert waits for a channel
    that works.
    """
    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    chats = _list(env.get("AMPERSTAND_ALERT_TELEGRAM_CHATS"))
    url = env.get("AMPERSTAND_ALERT_WEBHOOK_URL", "").strip()
    asked = env.get("AMPERSTAND_ALERTS", "").strip().lower()
    auto = "telegram" if token and chats else "webhook" if url else "log"

    error = None
    if asked not in ("", "telegram", "webhook", "log"):
        error = f"AMPERSTAND_ALERTS is {asked!r}; use telegram, webhook or log"
    elif asked == "telegram" and not (token and chats):
        error = "telegram alerts need TELEGRAM_BOT_TOKEN and AMPERSTAND_ALERT_TELEGRAM_CHATS"
    elif asked == "webhook" and not url:
        error = "webhook alerts need AMPERSTAND_ALERT_WEBHOOK_URL"
    channel = auto if error or not asked else asked

    if channel == "telegram":
        api = f"https://api.telegram.org/bot{token}/sendMessage"
        # Delivered once it reaches anyone: trying again would repeat it to them.
        send = lambda text: any(  # noqa: E731
            [_post(channel, api, {"chat_id": c, "text": text[:4000]}) for c in chats]
        )
    elif channel == "webhook":
        send = lambda text: _post(channel, url, {"text": text})  # noqa: E731
    else:
        delivered = error is None  # the log was asked for, or nothing else was set up

        def send(text: str) -> bool:
            logger.warning("%s", text)
            return delivered
    return Channel(channel, send, error)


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
