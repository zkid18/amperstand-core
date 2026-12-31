from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from amperstand_core.mail_state import MailboxState, now_iso, state_dir
from amperstand_core.server.admin_cli.cli import app as admin
from amperstand_core.server.app import app
from amperstand_core.server.feed_api.router import reset_registry_cache
from amperstand_core.server.vault_api.store_factory import reset_store_cache

HEAD = {"Authorization": "Bearer devkey"}
MAIN = {"email": "me@mail.example", "name": "main", "server": "imap.mail.example"}
WORK = {"email": "me@work.example", "server": "imap.work.example"}


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AMPERSTAND_API_KEY", "devkey")
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    reset_store_cache()
    reset_registry_cache()
    good = MailboxState.load(MAIN)
    good.last_check_at = good.last_message_at = now_iso()
    good.save()
    bad = MailboxState.load(WORK)
    bad.last_error, bad.last_error_at = "error: bad login", now_iso()
    bad.save()
    yield tmp_path
    reset_store_cache()
    reset_registry_cache()


def test_status_covers_mailboxes_feeds_and_doc_types(data_dir: Path) -> None:
    client = TestClient(app)
    client.post("/feeds/register", headers=HEAD, json={"url": "https://blog.example/feed"})
    for title, day in (("a", "2026-01-01"), ("b", "2026-02-01")):
        client.post("/vault", headers=HEAD, json={"body": "x", "frontmatter": {
            "title": title, "type": "video", "captured_at": f"{day}T00:00:00Z"}})
    r = client.get("/sync/status", headers=HEAD)
    assert r.status_code == 200, r.text
    data = r.json()
    assert {m["account"]: m["state"] for m in data["mailboxes"]} == {
        "main": "ok", "me@work.example": "failing"}
    assert data["feeds"][0]["url"] == "https://blog.example/feed"
    assert data["types"] == [{"type": "video", "docs": 2, "last_captured": "2026-02-01T00:00:00Z"}]


def test_status_needs_the_key(data_dir: Path) -> None:
    assert TestClient(app).get("/sync/status").status_code == 401


def test_admin_shows_status_and_asks_for_a_resync(data_dir: Path) -> None:
    run = CliRunner().invoke
    out = run(admin, ["mail-status", "--env-file", str(data_dir / "none")]).output
    assert "main (INBOX on imap.mail.example): ok" in out
    assert "bad login" in out
    r = run(admin, ["mail-resync", "--since", "2025-10-15", "--account", "main",
                    "--env-file", str(data_dir / "none")])
    assert r.exit_code == 0, r.output
    assert MailboxState.load(MAIN).requested_resync() == "2025-10-15"
    assert MailboxState.load(WORK).requested_resync() is None
    assert run(admin, ["mail-resync", "--since", "october"]).exit_code == 2
    assert run(admin, ["mail-resync", "--since", "2025-10-15", "--account", "x"]).exit_code == 1
    assert state_dir().is_dir()


def test_status_shows_mail_still_to_save_and_given_up(data_dir: Path) -> None:
    s = MailboxState.load(MAIN)
    s.retry = {"7": 1}
    s.waiting = {"8": {"tries": 2, "next_at": now_iso(), "sent": None, "error": "timed out"},
                 "7": {"tries": 1, "next_at": now_iso(), "sent": None, "error": "timed out"}}
    s.gave_up, s.gave_up_mail = 1, {"5": {"sent": "2026-12-30T08:00:00Z", "error": "422", "at": now_iso()}}
    s.save()
    [main] = [m for m in TestClient(app).get("/sync/status", headers=HEAD).json()["mailboxes"]
              if m["account"] == "main"]
    assert (main["to_retry"], main["waiting"], main["gave_up"]) == (2, 2, 1)
    assert main["gave_up_mail"] == [{"uid": 5, "sent": "2026-12-30T08:00:00Z", "error": "422",
                                     "at": s.gave_up_mail["5"]["at"]}]
