"""IMAP connector for fetching emails from a mailbox."""

from __future__ import annotations

import imaplib
import logging
import threading
import time
from datetime import timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Callable, Generator

from amperstand_core.email_parser import extract_from_message, parse_raw_to_message
from amperstand_core.mail_state import MailboxState, now_iso
from amperstand_core.models import CapturedContent

# Python's imaplib defaults _MAXLINE to 1MB which is fine for tiny INBOXes but
# blows up on a long-running Gmail account where `SEARCH UNSEEN` can return
# hundreds of thousands of UIDs on a single line. 10MB covers ~1M UIDs.
imaplib._MAXLINE = 10 * 1024 * 1024

logger = logging.getLogger(__name__)

# Without a timeout a read on a connection the server has silently dropped
# waits forever, and the account stops with nothing in the log.
SOCKET_TIMEOUT_S = 60
RECONNECT_DELAY_S = 5
MAX_RECONNECT_DELAY_S = 15 * 60
MAX_TRIES_PER_MAIL = 5


def check(config: dict) -> None:
    """Log in and open the mailbox once. Raises what the server answers."""
    _close(_connect(config))


def _build_search_criterion(config: dict) -> str:
    """Compose the IMAP SEARCH expression from per-account config.

    Recognized keys (all optional, in addition to the literal escape hatch):
      - `since`: ISO date or `dd-Mmm-YYYY`. Restricts to messages newer
                 than this — critical on mailboxes with huge unread backlogs
                 (`raveforlive@gmail.com` had a >1MB SEARCH response).
      - `search_criterion`: raw IMAP expression, used as-is if set.

    Default is plain `UNSEEN` when nothing is configured.
    """
    raw = config.get("search_criterion")
    if raw:
        return raw
    parts = ["UNSEEN"]
    since = config.get("since")
    if since:
        parts.append(f'SINCE "{_imap_date(since)}"')
    if len(parts) == 1:
        return parts[0]
    return "(" + " ".join(parts) + ")"


def _imap_date(value: str) -> str:
    """Normalize a date string to IMAP's `dd-Mmm-YYYY` format.

    Accepts ISO `YYYY-MM-DD` (the easy thing for users to type into JSON)
    and the native `dd-Mmm-YYYY`. Anything else is returned verbatim so a
    typo surfaces as an IMAP server error rather than getting silently
    rewritten.
    """
    import datetime as _dt
    try:
        d = _dt.date.fromisoformat(value)
        return d.strftime("%d-%b-%Y")
    except ValueError:
        return value


def _connect(config: dict) -> imaplib.IMAP4_SSL:
    """Open an IMAP connection."""
    conn = imaplib.IMAP4_SSL(config["server"], config["port"], timeout=SOCKET_TIMEOUT_S)
    try:
        conn.login(config["email"], config["password"])
        status, data = conn.select(config["mailbox"])
        if status != "OK":
            raise imaplib.IMAP4.error(f"cannot open {config['mailbox']}: {data}")
    except Exception:
        _close(conn)
        raise
    return conn


class TryLater(Exception):
    """Raise from `on_email` when nothing can be saved for now, for example
    because the server is down. The watcher stops there and comes back to the
    same mail, however long it takes."""


def _close(conn: imaplib.IMAP4_SSL | None) -> None:
    if conn is None:
        return
    try:
        conn.logout()
    except Exception:  # noqa: BLE001 - the connection may already be gone
        pass


def fetch_unseen(
    config: dict,
    email_filter: Callable[[EmailMessage], bool] | None = None,
    batch_size: int = 50,
    search_criterion: str | None = None,
) -> Generator[tuple[bytes, CapturedContent], None, None]:
    """Fetch emails matching *search_criterion* and parse them. Yields (uid, content) pairs.

    Processes emails in batches with automatic reconnection on failure.
    If *email_filter* is provided, only emails where the callback returns True
    are yielded. When *search_criterion* is None the SEARCH is built from
    the per-account config (`since`, `search_criterion` keys) and falls
    back to plain UNSEEN.
    """
    if search_criterion is None:
        search_criterion = _build_search_criterion(config)
    conn = _connect(config)
    try:
        _, msg_ids = conn.search(None, search_criterion)
        if not msg_ids[0]:
            return
        uids = msg_ids[0].split()
        logger.info("Found %d unseen email(s)", len(uids))
    except Exception:
        try:
            conn.logout()
        except Exception:
            pass
        raise

    processed = set()
    retries = 0
    max_retries = 3
    i = 0

    while i < len(uids):
        uid = uids[i]
        if uid in processed:
            i += 1
            continue
        try:
            # PEEK: a mail that fails below stays unread and is seen again.
            _, data = conn.fetch(uid, "(BODY.PEEK[])")
            if not (data and data[0] and isinstance(data[0], tuple)):
                logger.warning("Empty response for UID %s, skipping", uid)
                i += 1
                continue
            raw = data[0][1]
            msg = parse_raw_to_message(raw)
            if email_filter and not email_filter(msg):
                conn.store(uid, "+FLAGS", "\\Seen")
                i += 1
                continue
            content = extract_from_message(msg)
            conn.store(uid, "+FLAGS", "\\Seen")
            processed.add(uid)
            yield (uid, content)
            i += 1
            retries = 0  # reset on success
        except (imaplib.IMAP4.error, OSError, ConnectionError) as exc:
            logger.warning("Connection lost at UID %s: %s", uid, exc)
            retries += 1
            if retries > max_retries:
                logger.error("Max retries (%d) reached, stopping", max_retries)
                return
            time.sleep(2 ** retries)
            try:
                conn = _connect(config)
            except Exception as reconn_exc:
                logger.error("Reconnect failed: %s", reconn_exc)
                return
        except Exception as exc:
            # Parse error — skip this email, continue
            logger.warning("Failed to process UID %s: %s", uid, exc)
            i += 1

    try:
        conn.close()
        conn.logout()
    except Exception:
        pass


def mark_seen(config: dict, uid: bytes) -> None:
    """Mark an email as seen by UID."""
    conn = _connect(config)
    try:
        conn.store(uid, "+FLAGS", "\\Seen")
    finally:
        conn.close()
        conn.logout()


def watch(
    config: dict,
    on_email: Callable[[CapturedContent], None],
    poll_interval: int = 30,
    email_filter: Callable[[EmailMessage], bool] | None = None,
    *,
    state_dir: Path | None = None,
    stop: threading.Event | None = None,
) -> None:
    """Hand every new mail in one mailbox to `on_email`. Runs until `stop` is set.

    Looks every `poll_interval` seconds for mail that arrived since the last
    look, whether or not it has been read elsewhere. The position is kept on
    disk (see `mail_state`), so mail that arrives while the watcher is down is
    picked up when it returns.

    No error ends the loop: a dropped connection, a refused login or a DNS
    failure is recorded and retried, after 5 s at first and at most 15 minutes.
    A mail whose `on_email` raises is tried again on later looks, up to five
    times; `TryLater` has no such limit.
    """
    stop = stop or threading.Event()
    state = MailboxState.load(config, state_dir)
    # Mail already dealt with in a long pass that a lost connection cut short.
    done: set[int] = set()
    delay = RECONNECT_DELAY_S
    while not stop.is_set():
        conn = None
        try:
            conn = _connect(config)
            validity = _uidvalidity(conn)
            if validity != state.uidvalidity:
                # A new mailbox, or one whose UIDs were reassigned: the old
                # position means nothing there.
                state.uidvalidity, state.last_uid, state.retry = validity, None, {}
                done.clear()
            while not stop.is_set():
                _look(conn, config, state, done, on_email, email_filter)
                delay = RECONNECT_DELAY_S
                stop.wait(poll_interval)
        except Exception as exc:  # noqa: BLE001 - one bad look must not end the account
            state.last_error = f"{type(exc).__name__}: {exc}"[:500]
            state.last_error_at = now_iso()
            state.save()
            logger.warning("[%s] %s; trying again in %d s", state.account, state.last_error, delay)
            stop.wait(delay)
            delay = min(delay * 2, MAX_RECONNECT_DELAY_S)
        finally:
            _close(conn)


def _look(
    conn: imaplib.IMAP4_SSL,
    config: dict,
    state: MailboxState,
    done: set[int],
    on_email: Callable[[CapturedContent], None],
    email_filter: Callable[[EmailMessage], bool] | None,
) -> None:
    """One pass over whatever is new in the mailbox."""
    conn.noop()  # lets the server tell us about new mail
    position = state.last_uid
    newest = max([*_uid_search(conn, "UID *"), position or 0])
    resync_since = state.requested_resync()
    if resync_since:
        logger.info("[%s] going back to %s", state.account, resync_since)
        uids = _uid_search(conn, f'SINCE "{_imap_date(resync_since)}"')
    elif position is None:
        # First pass: only what the account's settings ask for (unread mail by
        # default), so that a new account doesn't bring in its whole history.
        uids = _uid_search(conn, _build_search_criterion(config))
    else:
        # `n:*` always includes the newest mail, even when it is older than n.
        uids = [u for u in _uid_search(conn, f"UID {position + 1}:*") if u > position]

    for uid in sorted({*uids, *map(int, state.retry)} - done):
        _handle(conn, uid, state, on_email, email_filter)
        done.add(uid)
        if position is not None and not resync_since:
            state.last_uid = max(state.last_uid or 0, uid)
    state.last_uid = max([newest, *uids])
    done.clear()
    if resync_since:
        state.finish_resync()
    state.last_check_at = now_iso()
    state.save()


def _handle(
    conn: imaplib.IMAP4_SSL,
    uid: int,
    state: MailboxState,
    on_email: Callable[[CapturedContent], None],
    email_filter: Callable[[EmailMessage], bool] | None,
) -> None:
    # PEEK: looking at a mail must not mark it as read.
    _, data = conn.uid("FETCH", str(uid), "(BODY.PEEK[])")
    raw = next((part[1] for part in data or [] if isinstance(part, tuple)), None)
    if raw is None:
        state.retry.pop(str(uid), None)  # deleted since the search
        return
    try:
        msg = parse_raw_to_message(raw)
        content = extract_from_message(msg)
        sent = content.captured_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        state.last_message_at = max(state.last_message_at or "", min(sent, now_iso()))
        if email_filter and not email_filter(msg):
            state.retry.pop(str(uid), None)
            return
        on_email(content)
    except TryLater:
        raise
    except Exception as exc:  # noqa: BLE001 - keep going with the other mail
        tries = state.retry.get(str(uid), 0) + 1
        if tries >= MAX_TRIES_PER_MAIL:
            state.retry.pop(str(uid), None)
            state.gave_up += 1
            logger.error("[%s] gave up on mail %d after %d tries: %s", state.account, uid, tries, exc)
        else:
            state.retry[str(uid)] = tries
            logger.warning("[%s] mail %d not saved (try %d): %s", state.account, uid, tries, exc)
        return
    state.retry.pop(str(uid), None)
    state.last_saved_at = now_iso()
    conn.uid("STORE", str(uid), "+FLAGS", "(\\Seen)")


def _uid_search(conn: imaplib.IMAP4_SSL, criterion: str) -> list[int]:
    status, data = conn.uid("SEARCH", None, criterion)
    if status != "OK":
        raise imaplib.IMAP4.error(f"SEARCH {criterion} failed: {data}")
    return [int(u) for u in (data[0] or b"").split()] if data else []


def _uidvalidity(conn: imaplib.IMAP4_SSL) -> int | None:
    """What SELECT said. UIDs keep their meaning only while this stays the same."""
    _, data = conn.response("UIDVALIDITY")
    return int(data[0]) if data and data[0] else None
