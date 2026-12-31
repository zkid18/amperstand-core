from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from amperstand_core import alerts, imap
from amperstand_core.alerts import Alerts, Problem, check, sender
from amperstand_core.backend import HTTPBackend
from amperstand_core.mail_accounts import MailSettings
from amperstand_core.mail_state import MailboxState, state_dir
from amperstand_core.server.admin_cli.cli import app as admin
from amperstand_core.server.admin_cli.commands.mail import saver
from amperstand_core.server.capture_jobs import JobStore
from amperstand_core.server.feed_registry import FeedRegistry
from amperstand_core.store import MarkdownStore

from tests.test_mail_watcher import Watch

NOW = datetime(2026, 3, 10, 12, tzinfo=timezone.utc)
TOKEN = "123:very-secret"


def ago(**kw) -> str:
    return (NOW - timedelta(**kw)).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A server where all is well, outside systemd."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("TELEGRAM_BOT_TOKEN", "BOT_ALLOWED_USER_IDS", "AMPERSTAND_ALERTS",
                 "AMPERSTAND_ALERT_TELEGRAM_CHATS", "AMPERSTAND_ALERT_WEBHOOK_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path / "vault"))
    monkeypatch.setattr(alerts, "_services", lambda: [])
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(200))
    return tmp_path / "vault"


def look(data: Path, **kw) -> dict[str, str]:
    return {p.source: f"{p.name} {p.text}" for p in check(data, now=kw.pop("now", NOW), **kw)}


ACCOUNT = {"server": "imap.mail.example", "port": 993, "mailbox": "INBOX", "password": "p"}


def mailbox(data: Path, email: str, **fields) -> None:
    account = {"email": email, **ACCOUNT}
    MailSettings().put_account(account)
    if fields:
        s = MailboxState.load(account, state_dir(data))
        for k, v in fields.items():
            setattr(s, k, v)
        s.save()


FINE = {"last_check_at": ago(minutes=1), "last_message_at": ago(hours=3)}


def test_nothing_set_up_is_not_a_problem(data: Path) -> None:
    assert look(data) == {}


def test_each_way_a_mailbox_can_stop(data: Path) -> None:
    mailbox(data, "ok@mail.example", **FINE)
    mailbox(data, "quiet@mail.example", **{**FINE, "last_message_at": ago(days=5)})
    mailbox(data, "login@mail.example", last_check_at=ago(days=1), last_error="error: bad login",
            last_error_at=ago(minutes=2))
    mailbox(data, "hung@mail.example", last_check_at=ago(hours=9), last_message_at=ago(hours=9))
    mailbox(data, "new@mail.example")
    assert look(data) == {
        "mail:quiet@mail.example": "Mailbox quiet@mail.example is being checked, but the newest mail is from 5 days ago",
        "mail:login@mail.example": "Mailbox login@mail.example can't be read: error: bad login",
        "mail:hung@mail.example": "Mailbox hung@mail.example is not being checked, last time 9 h ago",
        "mail:new@mail.example": "Mailbox new@mail.example is not being checked, and never was",
    }


def test_an_account_that_was_removed_is_forgotten(data: Path) -> None:
    mailbox(data, "old@mail.example", last_check_at=ago(days=30))
    MailSettings().remove_account("old@mail.example")
    assert look(data) == {}


def vault(answer: int) -> HTTPBackend:
    b = HTTPBackend("http://server.test", api_key="wrong")
    b._client = httpx.Client(base_url="http://server.test",
                             transport=httpx.MockTransport(lambda r: httpx.Response(answer)))
    return b


def test_a_watcher_whose_saves_are_refused_alerts(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The outage that went unseen for months: the watcher runs and reads its
    mailbox, and the vault server refuses every save."""
    account = {"email": "me@mail.example", "name": "personal", **ACCOUNT}
    MailSettings().put_account(account)
    w = Watch(monkeypatch, data)
    w.dir = state_dir(data)
    w.box.add("a newsletter")
    w.on_email = saver(MailSettings(), vault(401), "personal")
    w.run(looks=2, config=account)
    assert look(data, now=datetime.now(timezone.utc)) == {
        "mail:me@mail.example": "Mailbox personal is read, but the server refuses to save its mail: "
                                "HTTP 401 Unauthorized"}


def test_mail_that_is_given_up_alerts_for_a_day(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    account = {"email": "me@mail.example", "name": "personal", **ACCOUNT}
    MailSettings().put_account(account)
    w = Watch(monkeypatch, data)
    w.dir = state_dir(data)
    w.box.add("a newsletter", date=format_datetime(datetime.now(timezone.utc)))
    w.on_email = saver(MailSettings(), vault(422), "personal")
    state = w.run(looks=6, config=account)
    assert state.gave_up == 1
    now = datetime.now(timezone.utc)
    found = look(data, now=now)
    assert found["mail-lost:me@mail.example"] == (
        "Mailbox personal gave up on 1 mail(s) in the last day, the last with: HTTP 422 Unprocessable Entity. "
        "`amperstand-admin mail-status` shows how to try them again")
    assert "mail:me@mail.example" not in found  # the mailbox itself reads fine
    assert "mail-lost:me@mail.example" not in look(data, now=now + timedelta(days=1, minutes=1))


def test_mail_waiting_on_the_server_alerts_after_two_hours(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [NOW]
    monkeypatch.setattr(imap, "_clock", lambda: clock[0])
    account = {"email": "me@mail.example", "name": "personal", **ACCOUNT}
    MailSettings().put_account(account)
    w = Watch(monkeypatch, data)
    w.dir = state_dir(data)
    w.box.add("a long newsletter")
    w.on_email = saver(MailSettings(), vault(500), "personal")
    for _ in range(4):  # waits of 5, 10, 20, 40 minutes: 75 in all
        state = w.run(config=account)
        clock[0] = datetime.strptime(state.waiting["1"]["next_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    assert state.waiting["1"]["since"] == ago(minutes=0)
    assert "mail-waiting:me@mail.example" not in look(data, now=NOW + timedelta(hours=1, minutes=59))
    assert look(data, now=NOW + timedelta(hours=3))["mail-waiting:me@mail.example"] == (
        "Mailbox personal has 1 mail(s) the server hasn't saved for 3 h: HTTP 500 Internal Server Error")


def test_waiting_mail_from_before_since_was_kept_still_counts(data: Path) -> None:
    waiting = {"1": {"tries": 3, "next_at": ago(minutes=-20), "error": "TryMailLater: timed out"}}
    mailbox(data, "me@mail.example", **FINE, waiting=waiting)
    # 5 + 10 + 20 minutes of waits end 20 minutes from now: it first failed 15 minutes ago.
    assert "mail-waiting:me@mail.example" not in look(data)
    assert "mail-waiting:me@mail.example" in look(data, now=NOW + timedelta(hours=2))


def test_feeds_that_fail_and_a_sync_that_stopped(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = FeedRegistry(data / ".store" / "feed_registry.db")
    clock = {"now": ago(minutes=10)}
    monkeypatch.setattr("amperstand_core.server.feed_registry._now", lambda: clock["now"])
    good, bad = reg.add("https://a.example/feed")["id"], reg.add("https://b.example/feed", name="B")["id"]
    clock["now"] = ago(days=3)
    reg.record_sync(bad, status="ok", new=2)
    clock["now"] = ago(minutes=10)
    reg.record_sync(good, status="ok")
    reg.record_sync(bad, status="failed", error="HTTP 404")
    assert look(data) == {f"feed:{bad}": "Feed B fails: HTTP 404; the last new entry came 3 days ago"}
    clock["now"] = ago(hours=7)
    reg.record_sync(good, status="ok")
    reg.record_sync(bad, status="ok")
    assert look(data) == {"feeds": "RSS sync has not reached 2 feed(s), last time 7 h ago"}


def test_a_failing_feed_stays_failing_when_the_sync_stops(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = FeedRegistry(data / ".store" / "feed_registry.db")
    monkeypatch.setattr("amperstand_core.server.feed_registry._now", lambda: ago(hours=5))
    bad = reg.add("https://b.example/feed", name="B")["id"]
    reg.record_sync(bad, status="failed", error="HTTP 404")
    assert set(look(data)) == {f"feed:{bad}", "feeds"}


def test_saves_that_all_fail(data: Path) -> None:
    jobs = JobStore(data / ".store" / "capture_jobs.db")
    for i in range(5):
        assert "saves" not in look(data)
        job = jobs.enqueue(f"https://a.example/{i}")
        jobs.claim_next()
        jobs.fail_or_requeue(job, "RuntimeError: no browser", max_attempts=1)
    assert look(data)["saves"] == "Saving links failed 5 times in a row, the last with: RuntimeError: no browser"


def test_links_that_failed_for_good_say_nothing_about_saving(data: Path) -> None:
    jobs = JobStore(data / ".store" / "capture_jobs.db")
    for i in range(5):
        job = jobs.enqueue(f"https://x.example/status/{i}")
        jobs.claim_next()
        jobs.mark_failed(job, "CaptureError: post does not exist")
    assert look(data) == {}


def test_a_queue_that_no_longer_moves(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = JobStore(data / ".store" / "capture_jobs.db")
    t = {"now": "2026-03-10T11:00:00Z"}
    monkeypatch.setattr("amperstand_core.server.capture_jobs._now", lambda: t["now"])
    jobs.enqueue("https://a.example/1")
    assert look(data, now=NOW - timedelta(minutes=50)) == {}
    assert look(data) == {"queue": "Saving links is stuck: a link has waited 1 h for its turn"}
    t["now"] = "2026-03-10T12:05:00Z"
    jobs.claim_next()
    assert look(data, now=NOW + timedelta(minutes=10)) == {}  # a worker took it
    assert look(data, now=NOW + timedelta(hours=1)) == {
        "queue": "Saving links is stuck: one link has been saving for 55 min"}


def test_a_long_queue_that_moves_is_not_stuck(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = JobStore(data / ".store" / "capture_jobs.db")
    t = {"now": "2026-03-10T10:00:00Z"}
    monkeypatch.setattr("amperstand_core.server.capture_jobs._now", lambda: t["now"])
    for i in range(30):
        jobs.enqueue(f"https://a.example/{i}")
    t["now"] = "2026-03-10T11:55:00Z"
    jobs.mark_done(jobs.claim_next()["id"], doc_id="d", doc_path="p", body_hash="h")
    assert look(data) == {}


def test_newsletters_that_stop_and_hand_saved_types_that_pause(data: Path) -> None:
    store = MarkdownStore(data)
    for kind in ("newsletter", "video"):
        for day in range(5, 20):
            store.create("x", {"title": f"{kind}{day}", "type": kind, "captured_at": ago(days=day)})
    assert look(data) == {
        "type:newsletter": "Documents of type newsletter stopped arriving, newest from 2026-03-05"}
    assert set(look(data, types=["newsletter", "video"])) == {"type:newsletter", "type:video"}


def test_a_newsletter_dated_in_the_future_does_not_hide_the_silence(data: Path) -> None:
    store = MarkdownStore(data)
    for day in range(5, 20):
        store.create("x", {"title": f"n{day}", "type": "newsletter", "captured_at": ago(days=day)})
    store.create("x", {"title": "from 2027", "type": "newsletter", "captured_at": "2027-01-01T00:00:00Z"})
    assert "type:newsletter" in look(data)


def test_a_dead_server_and_a_broken_check_are_problems_too(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(url: str, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", down)
    (data.parent / ".amperstand").mkdir()
    (data.parent / ".amperstand" / "config.json").write_text("{oops")
    found = look(data)
    assert found["server"] == "The Amperstand server is not answering"
    assert found["check:mail"].startswith("The mail check could not run")


def systemctl(monkeypatch: pytest.MonkeyPatch, units: dict[str, tuple[str, str, str]], code: int = 0) -> None:
    def run(cmd, **kw):
        assert cmd[:2] == ["systemctl", "show"]
        blocks = []
        for unit in cmd[3:]:
            enabled, active, sub = units.get(unit, ("", "inactive", "dead"))
            blocks.append(f"Id={unit}\nUnitFileState={enabled}\nActiveState={active}\nSubState={sub}")
        return subprocess.CompletedProcess(cmd, code, stdout="\n\n".join(blocks) + "\n")

    monkeypatch.setattr(subprocess, "run", run)


def test_services_that_are_enabled_but_down(monkeypatch: pytest.MonkeyPatch) -> None:
    systemctl(monkeypatch, {
        "amperstand-server.service": ("enabled", "active", "running"),
        "amperstand-email-watch.service": ("enabled", "activating", "auto-restart"),
        "amperstand-vault-watcher.service": ("enabled", "failed", "failed"),
        "amperstand-feed-sync.timer": ("enabled", "inactive", "dead"),
        "amperstand-tg-bot.service": ("disabled", "inactive", "dead"),
    })
    assert {p.source: f"{p.name} {p.text}" for p in alerts._services()} == {
        "service:amperstand-email-watch.service": "amperstand-email-watch keeps restarting",
        "service:amperstand-vault-watcher.service": "amperstand-vault-watcher has failed",
        "service:amperstand-feed-sync.timer": "amperstand-feed-sync.timer is not running",
    }


def test_systemd_that_does_not_answer_is_not_all_fine(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 20)

    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(subprocess.TimeoutExpired):
        alerts._services()
    systemctl(monkeypatch, {}, code=1)
    with pytest.raises(RuntimeError):
        alerts._services()

    def missing(cmd, **kw):
        raise FileNotFoundError("systemctl")

    monkeypatch.setattr(subprocess, "run", missing)
    assert alerts._services() == []  # no systemd here


# ── telling ─────────────────────────────────────────────────────────


class Outbox:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.works = True

    def __call__(self, text: str) -> bool:
        if self.works:
            self.sent.append(text)
        return self.works


class Run:
    """One check every 15 minutes."""

    def __init__(self, path: Path) -> None:
        self.out, self.path, self.now = Outbox(), path, NOW

    def __call__(self, *problems: Problem) -> None:
        Alerts(self.path).update(list(problems), self.out, now=self.now)
        self.now += timedelta(minutes=15)


P = Problem("mail:a", "Mailbox a", "can't be read: x", check="mail")


def test_a_problem_is_told_once_and_its_end_once(tmp_path: Path) -> None:
    run = Run(tmp_path / "alerts.json")
    run(P)
    assert run.out.sent == []  # may be a blip
    run(P)
    run(Problem("mail:a", "Mailbox a", "is not being checked", check="mail"))
    assert run.out.sent == ["⚠️ Mailbox a can't be read: x"]
    run()
    assert len(run.out.sent) == 1  # one clean check is not enough
    run()
    assert run.out.sent[1:] == ["✅ Mailbox a is working again"]
    run(P)
    run()
    assert len(run.out.sent) == 2  # a blip is never mentioned, nor its end


def test_a_problem_that_comes_and_goes_is_told_at_most_once_in_six_hours(tmp_path: Path) -> None:
    run = Run(tmp_path / "alerts.json")
    for _ in range(7):  # 7 hours of two checks failing, two fine
        run(P), run(P), run(), run()
    assert run.out.sent == ["⚠️ Mailbox a can't be read: x", "✅ Mailbox a is working again"]
    run(P), run(P)  # the end was told 6 h 15 min ago
    assert run.out.sent[2:] == ["⚠️ Mailbox a can't be read: x"]


def test_a_problem_that_lasts_through_the_cooldown_is_told(tmp_path: Path) -> None:
    run = Run(tmp_path / "alerts.json")
    run(P), run(P), run(), run()
    for _ in range(4 * 6):
        run(P)
    assert run.out.sent == ["⚠️ Mailbox a can't be read: x", "✅ Mailbox a is working again",
                            "⚠️ Mailbox a can't be read: x"]


def test_a_check_that_could_not_run_keeps_what_it_had_found(tmp_path: Path) -> None:
    run = Run(tmp_path / "alerts.json")
    other = Problem("feeds", "RSS sync", "has not reached 2 feed(s)", check="feeds")
    broken = Problem("check:mail", "The mail check", "could not run: ValueError", fixed="runs again", check="mail")
    run(P, other), run(P, other)
    for _ in range(3):
        run(broken)
    assert run.out.sent == [
        "⚠️ Mailbox a can't be read: x\n⚠️ RSS sync has not reached 2 feed(s)",
        "⚠️ The mail check could not run: ValueError\n✅ RSS sync is working again",
    ]
    run(P), run(P)
    assert run.out.sent[2:] == ["✅ The mail check runs again"]  # and nothing new about mailbox a


def test_an_alert_that_did_not_go_out_is_tried_again(tmp_path: Path) -> None:
    run = Run(tmp_path / "alerts.json")
    p = Problem("s", "S", "is down")
    run.out.works = False
    for _ in range(3):
        run(p)
    run.out.works = True
    run(p)
    assert run.out.sent == ["⚠️ S is down"]
    run.out.works = False
    run(), run()
    run.out.works = True
    run()
    assert run.out.sent[1:] == ["✅ S is working again"]


def test_state_written_before_the_cooldown_is_read(tmp_path: Path) -> None:
    path = tmp_path / "alerts.json"
    path.write_text(json.dumps({"open": {"s": {"seen": 4, "told": True, "name": "S"}}}))
    run = Run(path)
    run(), run()
    assert run.out.sent == ["✅ S is working again"]


@pytest.mark.parametrize("env, channel", [
    ({}, "log"),
    ({"TELEGRAM_BOT_TOKEN": TOKEN}, "log"),
    ({"TELEGRAM_BOT_TOKEN": TOKEN, "BOT_ALLOWED_USER_IDS": "1, 2"}, "log"),  # the bot's users aren't asked
    ({"TELEGRAM_BOT_TOKEN": TOKEN, "AMPERSTAND_ALERT_TELEGRAM_CHATS": "1, 2"}, "telegram"),
    ({"TELEGRAM_BOT_TOKEN": TOKEN, "AMPERSTAND_ALERT_TELEGRAM_CHATS": "1", "AMPERSTAND_ALERTS": "log"}, "log"),
    ({"AMPERSTAND_ALERT_WEBHOOK_URL": "https://hook.example/x"}, "webhook"),
])
def test_the_channel_follows_from_the_settings(env: dict, channel: str) -> None:
    c = sender(env)
    assert (c.name, c.error) == (channel, None)


@pytest.mark.parametrize("env, channel", [
    ({"AMPERSTAND_ALERTS": "telegram", "TELEGRAM_BOT_TOKEN": TOKEN}, "log"),
    ({"AMPERSTAND_ALERTS": "webhook"}, "log"),
    ({"AMPERSTAND_ALERTS": "pigeon"}, "log"),
    ({"AMPERSTAND_ALERTS": "telegarm", "TELEGRAM_BOT_TOKEN": TOKEN, "AMPERSTAND_ALERT_TELEGRAM_CHATS": "1"},
     "telegram"),
    ({"AMPERSTAND_ALERTS": "telegram", "AMPERSTAND_ALERT_WEBHOOK_URL": "https://hook.example/x"}, "webhook"),
])
def test_a_channel_that_cannot_work_falls_back_and_says_so(env: dict, channel: str) -> None:
    c = sender(env)
    assert c.name == channel and c.error


def test_with_only_the_log_left_nothing_counts_as_told(tmp_path: Path) -> None:
    assert sender({}).send("x") is True  # the log is all that was set up
    send = sender({"AMPERSTAND_ALERTS": "pigeon"}).send
    for _ in range(3):
        Alerts(tmp_path / "alerts.json").update([P], send)
    good = Outbox()
    Alerts(tmp_path / "alerts.json").update([P], good)
    assert good.sent == ["⚠️ Mailbox a can't be read: x"]


def test_telegram_reaches_every_chat_and_never_logs_the_token(monkeypatch, caplog) -> None:
    calls = []

    def post(url: str, *, json: dict, timeout: float):
        calls.append((url, json))
        if json["chat_id"] == "2":
            raise httpx.ConnectError(f"cannot reach {url}")
        return httpx.Response(200)

    monkeypatch.setattr(httpx, "post", post)
    c = sender({"TELEGRAM_BOT_TOKEN": TOKEN, "BOT_ALLOWED_USER_IDS": "9",
                "AMPERSTAND_ALERT_TELEGRAM_CHATS": "2,1"})
    assert c.send("hello")
    assert [c[1] for c in calls] == [{"chat_id": "2", "text": "hello"}, {"chat_id": "1", "text": "hello"}]
    assert "ConnectError" in caplog.text and TOKEN not in caplog.text


def test_the_command(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    posts = []
    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: posts.append(json) or httpx.Response(200))
    monkeypatch.setenv("AMPERSTAND_ALERT_WEBHOOK_URL", "https://hook.example/x")
    mailbox(data, "new@mail.example")
    run = lambda *a: CliRunner().invoke(admin, ["check-sources", "--env-file", str(data / "none"), *a])  # noqa: E731
    r = run("--dry-run")
    assert "never was" in r.output and "1 problem(s); alerts go by webhook" in r.output
    assert not (data / ".store" / "alerts.json").exists()
    run(), run(), run()
    assert posts == [{"text": "⚠️ Mailbox new@mail.example is not being checked, and never was"}]
    assert json.loads((data / ".store" / "alerts.json").read_text())["open"]
    assert run("--test").exit_code == 0 and "test alert" in posts[-1]["text"]


def test_the_command_with_a_bad_channel_still_looks_and_fails(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMPERSTAND_ALERTS", "pigeon")
    mailbox(data, "new@mail.example")
    run = lambda *a: CliRunner().invoke(admin, ["check-sources", "--env-file", str(data / "none"), *a])  # noqa: E731
    r = run()
    assert r.exit_code == 1
    assert "'pigeon'" in r.output and "never was" in r.output and "alerts go by log" in r.output
    assert run("--test").exit_code == 1
