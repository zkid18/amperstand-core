from __future__ import annotations

import imaplib
import json
import logging
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from amperstand_core import imap
from amperstand_core.backend import BackendError, HTTPBackend
from amperstand_core.email_parser import parse_email_bytes
from amperstand_core.mail_accounts import MailSettings
from amperstand_core.server.admin_cli.cli import app as admin
from amperstand_core.server.admin_cli.commands import mail as cmd

from tests.fake_imap import FakeMailbox, mail

OLD_CONFIG = {
    "imap": {"email": "me@mail.example", "server": "imap.mail.example", "password": "p1"},
    "imap_accounts": [{"email": "me@work.example", "name": "work", "server": "imap.work.example",
                       "password": "p2", "port": 993, "mailbox": "INBOX"}],
    "vault": {"backend": {"kind": "http"}},
}


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("AMPERSTAND_API_KEY", "devkey")
    d = tmp_path / ".amperstand"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(OLD_CONFIG))
    (d / "state.json").write_text(json.dumps(
        {"feeds": {}, "captured": ["email://old"], "email_senders": ["@letters.example"]}))
    return d


def test_accounts_set_up_with_the_old_cli_still_work(home: Path) -> None:
    s = MailSettings()
    assert [(a["name"], a["port"], a["mailbox"]) for a in s.accounts()] == [
        ("work", 993, "INBOX"), ("me@mail.example", 993, "INBOX")]
    assert s.always_saved("News@Letters.example") and not s.always_saved("a@notletters.example")
    assert s.is_saved("email://old")
    s.mark_saved("email://new")
    state = json.loads((home / "state.json").read_text())
    assert state["captured"] == ["email://old", "email://new"] and "feeds" in state


def test_changing_accounts_keeps_the_rest_of_the_file_private(home: Path) -> None:
    s = MailSettings()
    s.put_account({"email": "me@mail.example", "server": "imap.mail.example", "password": "new"})
    assert s.remove_account("me@work.example") and not s.remove_account("nobody@mail.example")
    config = json.loads((home / "config.json").read_text())
    assert [a["password"] for a in config["imap_accounts"]] == ["new"]
    assert "imap" not in config and config["vault"]
    assert (home / "config.json").stat().st_mode & 0o777 == 0o600


def test_a_damaged_config_is_not_overwritten(home: Path) -> None:
    (home / "config.json").write_text("{oops")
    with pytest.raises(ValueError):
        MailSettings().put_account({"email": "a@mail.example", "server": "x"})
    assert (home / "config.json").read_text() == "{oops"


def vault(handler) -> HTTPBackend:
    b = HTTPBackend("http://server.test", api_key="devkey")
    b._client = httpx.Client(base_url="http://server.test", transport=httpx.MockTransport(handler))
    return b


def refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused")


def raise_(exc: Exception):
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc
    return handler


@pytest.mark.parametrize("answer, kind", [
    (refuse, imap.TryLater),
    (raise_(httpx.ConnectTimeout("no answer to connect")), imap.TryLater),
    (lambda r: httpx.Response(401), imap.TryLater),
    (lambda r: httpx.Response(503), imap.TryLater),
    (raise_(httpx.ReadTimeout("timed out")), imap.TryMailLater),
    (raise_(httpx.RemoteProtocolError("server disconnected")), imap.TryMailLater),
    (raise_(httpx.ReadError("connection reset")), imap.TryMailLater),
    (lambda r: httpx.Response(500), imap.TryMailLater),
    (lambda r: httpx.Response(507), imap.TryMailLater),
    (lambda r: httpx.Response(422), BackendError),
    (lambda r: httpx.Response(413), BackendError),
])
def test_an_outage_is_told_apart_from_a_mail_that_cannot_be_saved(home: Path, answer, kind) -> None:
    """TryLater: the mailbox waits. TryMailLater: this mail waits, without
    counting toward giving up. Anything else counts."""
    save = cmd.saver(MailSettings(), vault(answer), "main")
    content = parse_email_bytes(mail("One"))
    with pytest.raises(Exception) as err:
        save(content)
    assert type(err.value) is kind
    assert not MailSettings().is_saved(content.url)


def test_a_mail_is_saved_once_with_its_time_in_utc(home: Path) -> None:
    sent = []

    def ok(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(201, json={"id": "d1"})

    save = cmd.saver(MailSettings(), vault(ok), "main")
    content = parse_email_bytes(mail("One", date="Mon, 01 Dec 2025 09:00:00 -0300"))
    save(content)
    save(content)
    assert len(sent) == 1
    assert sent[0]["frontmatter"]["captured_at"] == "2025-12-01T12:00:00Z"
    assert sent[0]["frontmatter"]["author"] == "News"
    assert sent[0]["body"].startswith("# One\n")


def test_skipped_mail_is_logged_without_its_subject(home: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    wanted = cmd.chooser(MailSettings(), "main")
    from amperstand_core.email_parser import parse_raw_to_message as parse
    assert wanted(parse(mail("Weekly")))  # its domain is on the allowlist
    assert not wanted(parse(mail("Your private invoice", sender="Bob <bob@people.example>")))
    assert "[main] skipped mail from bob@people.example: not a mailing list" in caplog.text
    assert "invoice" not in caplog.text


def test_mail_allow_adds_lists_and_removes(home: Path) -> None:
    r = CliRunner().invoke(admin, ["mail-allow", "Blog@TomTunguz.com", "notifications@github.com", "@meetup.com"])
    assert r.exit_code == 0, r.output
    assert "blog@tomtunguz.com: added" in r.output
    assert CliRunner().invoke(admin, ["mail-allow", "blog@tomtunguz.com"]).output.strip() == (
        "blog@tomtunguz.com: already on the allowlist")
    listed = CliRunner().invoke(admin, ["mail-allow"]).output.splitlines()
    assert listed == [
        "@letters.example",
        "blog@tomtunguz.com",
        "notifications@github.com  (notification domain github.com: its mail is saved)",
        "@meetup.com  (notification domain meetup.com: has no effect)",
    ]
    r = CliRunner().invoke(admin, ["mail-allow", "--remove", "notifications@github.com", "a@b.example"])
    assert r.output.splitlines() == ["notifications@github.com: removed", "a@b.example: was not on the allowlist"]
    state = json.loads((home / "state.json").read_text())
    assert state["email_senders"] == ["@letters.example", "blog@tomtunguz.com", "@meetup.com"]
    assert state["captured"] == ["email://old"]
    r = CliRunner().invoke(admin, ["mail-allow", "tomtunguz.com"])
    assert r.exit_code == 2 and "neither an address nor an @domain" in r.output
    assert MailSettings().allowed_senders() == ["@letters.example", "blog@tomtunguz.com", "@meetup.com"]


def test_mail_add_tries_the_account_first(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = FakeMailbox()
    monkeypatch.setattr(imaplib, "IMAP4_SSL", box.connection)
    args = ["mail-add", "--server", "imap.new.example", "--email", "me@new.example", "--name", "new"]
    box.fail_connect = [OSError("no route")]
    r = CliRunner().invoke(admin, args, input="app-pass\n")
    assert r.exit_code == 1 and "no route" in r.output and "app-pass" not in r.output
    assert len(MailSettings().accounts()) == 2
    r = CliRunner().invoke(admin, args, input="app-pass\n")
    assert r.exit_code == 0, r.output
    assert MailSettings().accounts()[-1]["password"] == "app-pass"
    assert "new (INBOX on imap.new.example): never checked" in CliRunner().invoke(admin, ["mail-status"]).output


def test_mail_watch_stops_as_a_whole_when_one_mailbox_ends(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = []
    monkeypatch.setattr(cmd.imap, "watch", lambda account, *a, **kw: started.append(account["name"]))
    r = CliRunner().invoke(admin, ["mail-watch"])
    assert r.exit_code == 1
    assert sorted(started) == ["me@mail.example", "work"]


def test_mail_watch_needs_accounts_and_a_key(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AMPERSTAND_API_KEY")
    assert CliRunner().invoke(admin, ["mail-watch", "--env-file", "/nonexistent"]).exit_code == 2
    (home / "config.json").unlink()
    assert CliRunner().invoke(admin, ["mail-watch"]).exit_code == 1


def test_mailboxes_watched_side_by_side_share_the_saved_list(home: Path) -> None:
    import threading

    settings = MailSettings()

    def mark(prefix: str) -> None:
        for i in range(40):
            settings.mark_saved(f"email://msg-id/{prefix}{i}@x.example")

    threads = [threading.Thread(target=mark, args=(p,)) for p in ("yahoo", "gmail")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    captured = json.loads((home / "state.json").read_text())["captured"]
    assert len(captured) == 81 and len(set(captured)) == 81  # with "email://old"
    assert settings.is_saved("email://msg-id/gmail39@x.example")


def test_status_lists_mail_given_up_and_how_to_try_again(home: Path) -> None:
    from amperstand_core.mail_state import MailboxState, now_iso, state_dir

    s = MailboxState.load({"email": "me@work.example", "name": "work", "server": "imap.work.example"},
                          state_dir())
    s.last_check_at = now_iso()
    s.retry = {"7": 2}
    s.waiting = {"8": {"tries": 1, "next_at": now_iso(), "sent": None, "error": "timed out"}}
    s.gave_up = 3
    s.gave_up_mail = {"5": {"sent": "2026-12-30T08:00:00Z", "error": "422 bad title", "at": now_iso()}}
    s.save()
    out = CliRunner().invoke(admin, ["mail-status", "--env-file", str(home / "none")]).output
    assert "not saved     2 to retry (1 waiting on the server), 3 given up" in out
    assert "given up      mail 5 sent 2026-12-30T08:00:00Z: 422 bad title" in out
    assert "mail-resync --since 2026-12-30 --account work" in out
