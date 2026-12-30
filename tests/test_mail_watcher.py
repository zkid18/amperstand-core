from __future__ import annotations

import imaplib
import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from amperstand_core import imap
from amperstand_core.mail_state import MailboxState, health, quiet_after, read_all

from tests.fake_imap import FakeMailbox

CONFIG = {"email": "me@mail.example", "name": "main", "password": "secret",
          "server": "imap.mail.example", "port": 993, "mailbox": "INBOX"}


class Watch:
    """Runs `watch` in this thread for a set number of looks."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.box = FakeMailbox()
        self.dir = tmp_path
        self.saved: list[str] = []
        self.waits: list[float] = []
        self.on_email = lambda c: self.saved.append(c.title)
        self.filter = None
        self.before_wait: dict[int, object] = {}
        monkeypatch.setattr(imaplib, "IMAP4_SSL", self.box.connection)

    def run(self, looks: int = 1, config: dict = CONFIG) -> MailboxState:
        outer = self
        n = 0

        class Stop(threading.Event):
            def wait(self, timeout: float | None = None) -> bool:
                nonlocal n
                n += 1
                outer.waits.append(timeout)
                if n in outer.before_wait:
                    outer.before_wait[n]()
                if n >= looks:
                    self.set()
                return self.is_set()

        imap.watch(config, self.on_email, 30, self.filter, state_dir=self.dir, stop=Stop())
        return MailboxState.load(config, self.dir)


@pytest.fixture
def w(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Watch:
    return Watch(monkeypatch, tmp_path)


def test_first_pass_takes_unread_mail_only_then_everything_new(w: Watch) -> None:
    w.box.add("old and read", read=True)
    w.box.add("old, unread")
    w.before_wait[1] = lambda: w.box.add("new, read on the phone first", read=True)
    w.run(looks=2)
    assert w.saved == ["old, unread", "new, read on the phone first"]


def test_a_failed_reconnect_does_not_end_the_account(w: Watch) -> None:
    """It used to: the login ran outside the try, so a DNS failure while
    reconnecting killed that account's thread and left the others running."""
    w.box.add("before")
    w.box.fail_noop = [ConnectionResetError("gone")]
    w.box.fail_connect = []

    def lose_dns() -> None:
        w.box.fail_connect = [OSError("name resolution"), OSError("name resolution")]

    w.before_wait[1] = lose_dns
    state = w.run(looks=4)
    assert w.saved == ["before"]
    assert w.box.connects == 4
    assert w.waits == [5, 10, 20, 30]
    assert state.last_check_at and "name resolution" in state.last_error


def test_reads_time_out(w: Watch) -> None:
    w.box.fail_noop = [TimeoutError("timed out")]
    w.box.add("x")
    w.run(looks=2)
    assert w.box.timeout == imap.SOCKET_TIMEOUT_S
    assert w.saved == ["x"]


def test_wait_between_failures_stops_growing_at_15_minutes(w: Watch) -> None:
    w.box.fail_connect = [imaplib.IMAP4.error("bad login")] * 12
    w.run(looks=12)
    assert max(w.waits) == w.waits[-1] == 900


def test_mail_that_came_while_it_was_down_is_picked_up_even_if_read(w: Watch) -> None:
    w.box.add("one")
    w.run()
    w.box.add("two", read=True)
    w.box.add("three")
    w.run()
    assert w.saved == ["one", "two", "three"]


def test_nothing_new_fetches_nothing(w: Watch) -> None:
    w.box.add("one")
    w.run(looks=5)
    assert w.box.fetched == [1]


def test_skipped_mail_stays_unread_and_saved_mail_is_marked_read(w: Watch) -> None:
    keep, skip = w.box.add("keep"), w.box.add("skip")
    w.filter = lambda msg: msg["subject"] == "keep"
    w.run(looks=2)
    assert w.box.seen == {keep}
    assert w.box.fetched == [keep, skip]


def test_a_failed_save_is_tried_again_and_does_not_block_other_mail(w: Watch) -> None:
    w.box.add("a")
    w.box.add("b")
    server_down = [True]

    def save(content) -> None:
        if content.title == "a" and server_down:
            server_down.pop()
            raise ConnectionError("vault is restarting")
        w.saved.append(content.title)

    w.on_email = save
    state = w.run(looks=2)
    assert w.saved == ["b", "a"]
    assert state.retry == {} and state.gave_up == 0


def test_a_mail_that_never_saves_is_given_up_and_counted(w: Watch) -> None:
    w.box.add("bad")

    def fail(_content) -> None:
        raise ValueError("no")

    w.on_email = fail
    state = w.run(looks=8)
    assert len(w.box.fetched) == imap.MAX_TRIES_PER_MAIL
    assert state.retry == {} and state.gave_up == 1


def test_a_long_pass_continues_after_a_lost_connection(w: Watch) -> None:
    w.box.add("start")
    w.run()
    for i in range(4):
        w.box.add(f"m{i}")
    w.box.fetched.clear()
    real = w.on_email

    def drop_after_two(content) -> None:
        real(content)
        if content.title == "m1":
            w.box.fail_fetch = [ConnectionResetError("gone")]

    w.on_email = drop_after_two
    w.run(looks=2)
    assert w.saved == ["start", "m0", "m1", "m2", "m3"]
    assert w.box.fetched == [2, 3, 4, 5]


def test_new_uidvalidity_starts_over(w: Watch) -> None:
    w.box.add("one")
    w.run()
    w.box.validity = 8
    w.box.add("two")
    assert w.run().uidvalidity == 8
    assert w.saved == ["one", "two"]


def test_resync_goes_back_to_a_date_once(w: Watch) -> None:
    w.box.add("missed", read=True)
    state = w.run()
    assert w.saved == []
    state.resync_path.write_text("2025-10-15")
    w.run(looks=2)
    assert w.saved == ["missed"]
    assert 'SINCE "15-Oct-2025"' in w.box.searches
    assert state.requested_resync() is None


def test_state_on_disk_has_no_password_or_subjects(w: Watch) -> None:
    w.box.add("a private subject")
    w.run()
    text = "".join(p.read_text() for p in w.dir.iterdir())
    assert "secret" not in text and "private subject" not in text
    [state] = read_all(w.dir)
    assert (state.account, state.last_message_at) == ("main", "2025-12-01T09:00:00Z")


def test_unreadable_state_is_replaced(w: Watch) -> None:
    w.box.add("one")
    MailboxState.load(CONFIG, w.dir).path.write_text("{broken")
    w.run()
    assert json.loads(MailboxState.load(CONFIG, w.dir).path.read_text())["last_uid"] == 1


def test_health() -> None:
    now = datetime(2026, 1, 10, 12, tzinfo=timezone.utc)

    def ago(**kw) -> str:
        return (now - timedelta(**kw)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def h(**kw) -> str:
        return health(MailboxState("a", **kw), now)

    assert h() == "stopped"
    assert h(last_check_at=ago(minutes=1), last_message_at=ago(hours=5)) == "ok"
    assert h(last_check_at=ago(minutes=1), last_message_at=ago(days=4)) == "quiet"
    assert h(last_check_at=ago(hours=2), last_message_at=ago(hours=5)) == "stopped"
    assert h(last_check_at=ago(hours=2), last_error_at=ago(minutes=3)) == "failing"
    assert h(last_check_at=ago(minutes=1), last_error_at=ago(hours=1),
             last_message_at=ago(hours=1)) == "ok"


def test_quiet_means_quieter_than_usual() -> None:
    def usual(step: list[int]) -> int:
        day, days = datetime(2026, 1, 5), []  # a Monday
        for i in range(30):
            days.append(day.date().isoformat())
            day += timedelta(days=step[i % len(step)])
        return quiet_after(days).days

    assert usual([1]) == 2
    assert usual([1, 1, 1, 1, 3]) == 4  # weekdays only
    assert usual([7]) == 8
    assert usual([1] * 29 + [20]) == 2  # one outage doesn't make outages usual
    assert quiet_after([]).days == 3


def test_an_outage_of_the_server_costs_no_mail(w: Watch) -> None:
    w.box.add("one")
    w.box.add("two")
    down = 12

    def save(content) -> None:
        nonlocal down
        if down:
            down -= 1
            raise imap.TryLater("server is down")
        w.saved.append(content.title)

    w.on_email = save
    state = w.run(looks=13)
    assert w.saved == ["one", "two"]
    assert state.gave_up == 0 and state.retry == {}
