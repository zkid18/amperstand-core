from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from amperstand_core import alerts
from amperstand_core.alerts import Alerts, Problem, check, sender
from amperstand_core.mail_accounts import MailSettings
from amperstand_core.mail_state import MailboxState, state_dir
from amperstand_core.server.admin_cli.cli import app as admin
from amperstand_core.server.capture_jobs import JobStore
from amperstand_core.server.feed_registry import FeedRegistry
from amperstand_core.store import MarkdownStore

NOW = datetime(2026, 3, 10, 12, tzinfo=timezone.utc)
TOKEN = "123:very-secret"


def ago(**kw) -> str:
    return (NOW - timedelta(**kw)).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A server where all is well, outside systemd."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("TELEGRAM_BOT_TOKEN", "BOT_ALLOWED_USER_IDS", "AMPERSTAND_ALERTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path / "vault"))
    monkeypatch.setattr(alerts, "_services", lambda: [])
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(200))
    return tmp_path / "vault"


def look(data: Path, **kw) -> dict[str, str]:
    return {p.source: f"{p.name} {p.text}" for p in check(data, now=NOW, **kw)}


def mailbox(data: Path, email: str, **fields) -> None:
    account = {"email": email, "server": "imap.mail.example", "password": "p"}
    MailSettings().put_account(account)
    if fields:
        s = MailboxState.load(account, state_dir(data))
        for k, v in fields.items():
            setattr(s, k, v)
        s.save()


def test_nothing_set_up_is_not_a_problem(data: Path) -> None:
    assert look(data) == {}


def test_each_way_a_mailbox_can_stop(data: Path) -> None:
    fine = {"last_check_at": ago(minutes=1), "last_message_at": ago(hours=3)}
    mailbox(data, "ok@mail.example", **fine)
    mailbox(data, "quiet@mail.example", **{**fine, "last_message_at": ago(days=5)})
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


def test_feeds_that_fail_and_a_sync_that_stopped(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = FeedRegistry(data / ".store" / "feed_registry.db")
    clock = {"now": ago(minutes=10)}
    monkeypatch.setattr("amperstand_core.server.feed_registry._now", lambda: clock["now"])
    good, bad = reg.add("https://a.example/feed")["id"], reg.add("https://b.example/feed", name="B")["id"]
    reg.record_sync(good, status="ok")
    reg.record_sync(bad, status="failed", error="HTTP 404")
    assert look(data) == {f"feed:{bad}": "Feed B fails: HTTP 404"}
    clock["now"] = ago(hours=7)
    reg.record_sync(good, status="ok")
    reg.record_sync(bad, status="ok")
    assert look(data) == {"feeds": "RSS sync has not reached 2 feed(s), last time 7 h ago"}


def test_saves_that_all_fail(data: Path) -> None:
    jobs = JobStore(data / ".store" / "capture_jobs.db")
    for i in range(5):
        assert look(data) == {}
        jobs.mark_failed(jobs.enqueue(f"https://a.example/{i}"), "no browser")
    assert look(data)["saves"] == "Saving links failed 5 times in a row, last with: no browser"


def test_newsletters_that_stop_and_hand_saved_types_that_pause(data: Path) -> None:
    store = MarkdownStore(data)
    for kind in ("newsletter", "video"):
        for day in range(5, 20):
            store.create("x", {"title": f"{kind}{day}", "type": kind, "captured_at": ago(days=day)})
    assert look(data) == {
        "type:newsletter": "Documents of type newsletter stopped arriving, newest from 2026-03-05"}
    assert set(look(data, types=["newsletter", "video"])) == {"type:newsletter", "type:video"}


def test_a_dead_server_and_a_broken_check_are_problems_too(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(url: str, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", down)
    (data.parent / ".amperstand").mkdir()
    (data.parent / ".amperstand" / "config.json").write_text("{oops")
    found = look(data)
    assert found["server"] == "The Amperstand server is not answering"
    assert found["check:mail"].startswith("The mail check could not run")


def test_services_that_are_enabled_but_down(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"amperstand-server.service": ("enabled", "active"),
             "amperstand-email-watch.service": ("enabled", "failed"),
             "amperstand-tg-bot.service": ("disabled", "inactive")}

    def run(cmd, **kw):
        enabled, active = state.get(cmd[2], ("not-found", "inactive"))
        return subprocess.CompletedProcess(cmd, 0, stdout=(enabled if cmd[1] == "is-enabled" else active) + "\n")

    monkeypatch.setattr(subprocess, "run", run)
    assert alerts._services() == [
        Problem("service:amperstand-email-watch.service", "amperstand-email-watch", "is failed")]


class Outbox:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.works = True

    def __call__(self, text: str) -> bool:
        if self.works:
            self.sent.append(text)
        return self.works


def test_a_problem_is_told_once_and_its_end_once(tmp_path: Path) -> None:
    out, path = Outbox(), tmp_path / "alerts.json"
    p = Problem("mail:a", "Mailbox a", "can't be read: x")

    def run(*problems: Problem) -> None:
        Alerts(path).update(list(problems), out)

    run(p)
    assert out.sent == []  # may be a blip
    run(p)
    run(Problem("mail:a", "Mailbox a", "is not being checked"))
    assert out.sent == ["⚠️ Mailbox a can't be read: x"]
    run()
    run()
    assert out.sent[1:] == ["✅ Mailbox a is working again"]
    run(p)
    run()
    assert len(out.sent) == 2  # a blip is never mentioned, nor its end


def test_an_alert_that_did_not_go_out_is_tried_again(tmp_path: Path) -> None:
    out, path = Outbox(), tmp_path / "alerts.json"
    p = Problem("s", "S", "is down")
    out.works = False
    for _ in range(3):
        Alerts(path).update([p], out)
    out.works = True
    Alerts(path).update([p], out)
    assert out.sent == ["⚠️ S is down"]
    out.works = False
    Alerts(path).update([], out)
    out.works = True
    Alerts(path).update([], out)
    assert out.sent[1:] == ["✅ S is working again"]


@pytest.mark.parametrize("env, channel", [
    ({}, "log"),
    ({"TELEGRAM_BOT_TOKEN": TOKEN}, "log"),
    ({"TELEGRAM_BOT_TOKEN": TOKEN, "BOT_ALLOWED_USER_IDS": "1, 2"}, "telegram"),
    ({"TELEGRAM_BOT_TOKEN": TOKEN, "BOT_ALLOWED_USER_IDS": "1", "AMPERSTAND_ALERTS": "log"}, "log"),
    ({"AMPERSTAND_ALERT_WEBHOOK_URL": "https://hook.example/x"}, "webhook"),
])
def test_the_channel_follows_from_the_settings(env: dict, channel: str) -> None:
    assert sender(env)[0] == channel


@pytest.mark.parametrize("env", [{"AMPERSTAND_ALERTS": "telegram"}, {"AMPERSTAND_ALERTS": "webhook"},
                                 {"AMPERSTAND_ALERTS": "pigeon"}])
def test_a_channel_that_cannot_work_is_refused(env: dict) -> None:
    with pytest.raises(ValueError):
        sender(env)


def test_telegram_reaches_every_chat_and_never_logs_the_token(monkeypatch, caplog) -> None:
    calls = []

    def post(url: str, *, json: dict, timeout: float):
        calls.append((url, json))
        if json["chat_id"] == "2":
            raise httpx.ConnectError(f"cannot reach {url}")
        return httpx.Response(200)

    monkeypatch.setattr(httpx, "post", post)
    _, send = sender({"TELEGRAM_BOT_TOKEN": TOKEN, "BOT_ALLOWED_USER_IDS": "9",
                      "AMPERSTAND_ALERT_TELEGRAM_CHATS": "2,1"})
    assert send("hello")
    assert [c[1] for c in calls] == [{"chat_id": "2", "text": "hello"}, {"chat_id": "1", "text": "hello"}]
    assert "ConnectError" in caplog.text and TOKEN not in caplog.text


def test_the_command(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    posts = []
    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: posts.append(json) or httpx.Response(200))
    monkeypatch.setenv("AMPERSTAND_ALERT_WEBHOOK_URL", "https://hook.example/x")
    mailbox(data, "new@mail.example")
    run = lambda *a: CliRunner().invoke(admin, ["check-sources", *a])  # noqa: E731
    r = run("--dry-run")
    assert "never was" in r.output and "1 problem(s); alerts go by webhook" in r.output
    assert not (data / ".store" / "alerts.json").exists()
    run(), run(), run()
    assert posts == [{"text": "⚠️ Mailbox new@mail.example is not being checked, and never was"}]
    assert json.loads((data / ".store" / "alerts.json").read_text())["open"]
    assert run("--test").exit_code == 0 and "test alert" in posts[-1]["text"]
