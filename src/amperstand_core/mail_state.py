"""What the mail watcher knows about each mailbox, kept on disk.

One small JSON file per account under `{data_dir}/.store/mail/`. The watcher
writes it; the server reads it for `GET /sync/status`. It holds the position
in the mailbox, so a restart carries on where the last run stopped, and the
times that show whether an account has gone quiet.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

STATE_DIR_RELPATH = Path(".store") / "mail"
DEFAULT_DATA_DIR = Path.home() / ".amperstand" / "vault"

# The watcher checks every 30 s, and waits at most 15 minutes after an error.
STOPPED_AFTER = timedelta(minutes=30)
DAYS_KEPT = 60

# A mail whose save failed for a reason that may pass (the server timed out,
# dropped the connection or answered 5xx) waits this long before its next try,
# twice as long after each further failure, never longer than the cap.
FIRST_WAIT = timedelta(minutes=5)
MAX_WAIT = timedelta(hours=6)
GAVE_UP_KEPT = 100


def state_dir(data_dir: Path | None = None) -> Path:
    if data_dir is None:
        raw = os.environ.get("AMPERSTAND_DATA_DIR")
        data_dir = Path(raw).expanduser() if raw else DEFAULT_DATA_DIR
    return data_dir / STATE_DIR_RELPATH


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso(value: datetime | None) -> str | None:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if value else None


def _time(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _slug(account: str, mailbox: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@-]+", "-", f"{account}-{mailbox}").strip("-")


@dataclass
class MailboxState:
    account: str
    server: str = ""
    mailbox: str = "INBOX"

    uidvalidity: int | None = None
    last_uid: int | None = None
    """Everything up to this UID has been looked at. None: never completed a
    first pass."""

    retry: dict[str, int] = field(default_factory=dict)
    """UIDs whose save failed because of the mail itself, with the number of
    such failures so far. Tried again on every look until the limit."""

    waiting: dict[str, dict] = field(default_factory=dict)
    """UIDs whose save failed for a reason that may pass:
    {"tries", "since", "next_at", "sent", "error"}, `since` being the first
    failure. Tried again from `next_at` on, with no limit."""

    last_check_at: str | None = None
    """Last time the mailbox answered."""

    last_message_at: str | None = None
    """Send date of the newest mail seen, saved or not."""

    days: list[str] = field(default_factory=list)
    """The last days that brought mail, to know what is usual here."""

    last_saved_at: str | None = None
    last_error: str | None = None
    last_error_at: str | None = None
    gave_up: int = 0
    """Mails dropped after repeated failures."""

    gave_up_mail: dict[str, dict] = field(default_factory=dict)
    """The latest of those by UID: {"sent", "error", "at"}. `mail-resync` from
    the send date tries them again."""

    pass_progress: dict | None = None
    """In a first pass or a resync that has not finished: {"pass", "upto"},
    every candidate up to that UID has been handled."""

    path: Path | None = field(default=None, repr=False)

    @classmethod
    def load(cls, config: dict, directory: Path | None = None) -> MailboxState:
        account = config.get("name") or config["email"]
        mailbox = config.get("mailbox") or "INBOX"
        path = (directory or state_dir()) / f"{_slug(config['email'], mailbox)}.json"
        state = cls(account=account, server=config.get("server", ""), mailbox=mailbox, path=path)
        for key, value in _read(path).items():
            if key in _STORED and key not in ("account", "server", "mailbox"):
                setattr(state, key, value)
        return state

    def saw_mail(self, sent: datetime) -> None:
        sent = min(sent.astimezone(timezone.utc), datetime.now(timezone.utc))
        self.last_message_at = max(self.last_message_at or "", sent.strftime("%Y-%m-%dT%H:%M:%SZ"))
        day = sent.date().isoformat()
        if day not in self.days:
            self.days = sorted([*self.days, day])[-DAYS_KEPT:]

    # ── mail that could not be saved ────────────────────────────────

    def due(self, now: datetime) -> set[int]:
        """UIDs to try again now."""
        waiting_later = self.not_due(now)
        return {int(k) for k in (*self.retry, *self.waiting)} - waiting_later

    def not_due(self, now: datetime) -> set[int]:
        return {int(k) for k, w in self.waiting.items() if w.get("next_at") and _time(w["next_at"]) > now}

    def failed(self, uid: int, error: str, sent: datetime | None, max_tries: int) -> bool:
        """A failure caused by the mail. True when it is given up."""
        key = str(uid)
        self.waiting.pop(key, None)
        tries = self.retry.get(key, 0) + 1
        if tries < max_tries:
            self.retry[key] = tries
            return False
        self.retry.pop(key, None)
        self.gave_up += 1
        self.gave_up_mail[key] = {"sent": _iso(sent), "error": error[:300], "at": now_iso()}
        if len(self.gave_up_mail) > GAVE_UP_KEPT:
            oldest = sorted(self.gave_up_mail, key=lambda k: self.gave_up_mail[k]["at"])
            for k in oldest[: len(self.gave_up_mail) - GAVE_UP_KEPT]:
                del self.gave_up_mail[k]
        return True

    def wait(self, uid: int, error: str, sent: datetime | None, now: datetime) -> datetime:
        """A failure that may pass. Returns when the mail is tried next."""
        key = str(uid)
        before = self.waiting.get(key, {})
        tries = before.get("tries", 0) + 1
        pause = min(FIRST_WAIT * 2 ** (tries - 1), MAX_WAIT)
        self.waiting[key] = {"tries": tries, "since": before.get("since") or _iso(now),
                             "next_at": _iso(now + pause), "sent": _iso(sent), "error": error[:300]}
        return now + pause

    def done_with(self, uid: int, saved: bool = False) -> None:
        key = str(uid)
        self.retry.pop(key, None)
        self.waiting.pop(key, None)
        if saved:
            self.gave_up_mail.pop(key, None)

    # ── a mailbox whose UIDs were reassigned ────────────────────────

    def renumbered(self, validity: int) -> str | None:
        """The server gave the mailbox a new UIDVALIDITY: every UID kept here
        now means nothing. Start over, and ask for a resync from the day
        before the oldest of the newest mail seen and the mail still waiting
        or given up, so nothing between is missed. Returns that day."""
        sent = [self.last_message_at, *(w.get("sent") for w in self.waiting.values()),
                *(g.get("sent") for g in self.gave_up_mail.values())]
        days = sorted(s for s in sent if s)
        since = None
        if self.uidvalidity is not None and days:
            since = (_time(days[0]) - timedelta(days=1)).date().isoformat()
            self.request_resync(since)
        self.uidvalidity, self.last_uid, self.pass_progress = validity, None, None
        self.retry, self.waiting, self.gave_up_mail = {}, {}, {}
        return since

    def save(self) -> None:
        """Best effort: a full disk must not stop the mail."""
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = {k: v for k, v in asdict(self).items() if k in _STORED}
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".tmp-")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            os.chmod(tmp, 0o640)
            os.replace(tmp, self.path)
        except OSError as exc:
            logger.warning("mail state for %s not saved: %s", self.account, exc)

    # ── catching up on request ──────────────────────────────────────

    @property
    def resync_path(self) -> Path | None:
        return self.path.with_suffix(".resync") if self.path else None

    def request_resync(self, day: str) -> None:
        """Ask the watcher to go back to `day` (YYYY-MM-DD). An earlier
        request that is still pending wins."""
        pending = self.requested_resync()
        if self.resync_path is None or (pending and pending <= day):
            return
        self.resync_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.resync_path.with_suffix(".resync-tmp")
        tmp.write_text(day, encoding="utf-8")
        os.replace(tmp, self.resync_path)

    def requested_resync(self) -> str | None:
        """The date `amperstand-admin mail-resync` asked to go back to."""
        try:
            return self.resync_path.read_text(encoding="utf-8").strip() or None
        except (OSError, AttributeError):
            return None

    def finish_resync(self) -> None:
        if self.resync_path:
            self.resync_path.unlink(missing_ok=True)


_STORED = {f.name for f in fields(MailboxState)} - {"path"}


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("mail state %s unreadable, starting over: %s", path, exc)
        return {}


def read_all(directory: Path | None = None) -> list[MailboxState]:
    directory = directory or state_dir()
    out = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        data = _read(path)
        if data.get("account"):
            out.append(MailboxState(**{k: v for k, v in data.items() if k in _STORED}, path=path))
    return out


def quiet_after(days: Iterable[str]) -> timedelta:
    """How long a silence is longer than usual, given the days (YYYY-MM-DD)
    that brought something: a day more than all but the longest tenth of the
    gaps between them. Two days for a source that delivers daily, four for one
    that rests at weekends. Never less than two; three while too little is
    known."""
    dates = sorted({date.fromisoformat(d) for d in days})
    gaps = sorted((b - a).days for a, b in zip(dates, dates[1:]))
    if len(gaps) < 5:
        return timedelta(days=3)
    return timedelta(days=max(2, gaps[math.ceil(len(gaps) * 0.9) - 1] + 1))


def health(state: MailboxState, now: datetime | None = None) -> str:
    """One word for how an account is doing:

    failing  the last attempt ended in an error
    stopped  nothing has checked it for half an hour
    quiet    checked and fine, but no mail for longer than usual
    ok
    """
    now = now or datetime.now(timezone.utc)
    checked, errored = when(state.last_check_at), when(state.last_error_at)
    if errored and (checked is None or errored >= checked):
        return "failing" if now - errored < STOPPED_AFTER else "stopped"
    if checked is None or now - checked > STOPPED_AFTER:
        return "stopped"
    newest = when(state.last_message_at)
    if newest is None or now - newest > quiet_after(state.days):
        return "quiet"
    return "ok"


def when(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)

