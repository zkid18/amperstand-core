"""The watcher over a real socket: imaplib's own parsing, and a server that
stops answering without closing the connection."""

from __future__ import annotations

import imaplib
import json
import re
import socket
import threading
import time
from pathlib import Path

import pytest

from amperstand_core import imap

from tests.fake_imap import mail


class TinyServer(threading.Thread):
    """Just enough IMAP. `mute_first` makes the first connection go silent
    after SELECT, like a NAT or a server that dropped it."""

    def __init__(self, mails: dict[int, bytes], *, mute_first: bool = False,
                 chatter: bool = False) -> None:
        super().__init__(daemon=True)
        self.mails, self.mute_first, self.chatter = mails, mute_first, chatter
        self.connections = 0
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.start()

    def run(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.connections += 1
            threading.Thread(target=self.talk, args=(conn, self.connections), daemon=True).start()

    def talk(self, conn: socket.socket, number: int) -> None:
        f = conn.makefile("rwb")

        def send(line: str | bytes) -> None:
            f.write((line.encode() if isinstance(line, str) else line) + b"\r\n")
            f.flush()

        send("* OK ready")
        for raw in f:
            tag, _, rest = raw.decode().strip().partition(" ")
            cmd = rest.upper()
            if self.mute_first and number == 1 and cmd.startswith("NOOP"):
                time.sleep(60)
                return
            if self.chatter and cmd.startswith(("NOOP", "UID")):
                # What a busy mailbox says unasked: flags changed on a phone,
                # new mail, several lines at once.
                send("* 1 FETCH (FLAGS (\\Seen))")
                send(f"* {len(self.mails)} EXISTS")
                send("* 1 RECENT")
            if cmd.startswith("CAPABILITY"):
                send("* CAPABILITY IMAP4REV1 IDLE")
            elif cmd.startswith("SELECT"):
                send(f"* {len(self.mails)} EXISTS")
                send("* OK [UIDVALIDITY 42] valid")
            elif cmd.startswith("UID SEARCH"):
                last = max(self.mails)
                m = re.search(r"UID (\d+):\*", cmd[10:])
                hits = [last] if cmd.endswith("UID *") else [
                    u for u in self.mails if u >= int(m.group(1))] or [last] if m else list(self.mails)
                send("* SEARCH " + " ".join(map(str, hits)))
            elif cmd.startswith("UID FETCH"):
                uid = int(cmd.split()[2])
                body = self.mails[uid]
                send(b"* 1 FETCH (UID %d BODY[] {%d}\r\n%b)" % (uid, len(body), body))
            send(f"{tag} OK done")
            if cmd.startswith("LOGOUT"):
                return


def _watch_until(server: TinyServer, saved: list[str], count: int, tmp_path: Path,
                 then=lambda content: None) -> None:
    stop = threading.Event()

    def on_email(content) -> None:
        saved.append(content.title)
        then(content)
        if len(saved) >= count:
            stop.set()

    t = threading.Thread(target=imap.watch, daemon=True, kwargs={
        "config": {"email": "me@mail.example", "password": "p", "server": "127.0.0.1",
                   "port": server.port, "mailbox": "INBOX"},
        "on_email": on_email, "poll_interval": 0.05, "state_dir": tmp_path, "stop": stop})
    t.start()
    t.join(timeout=10)
    assert not t.is_alive(), "the watcher hung"


@pytest.fixture(autouse=True)
def plain_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(imaplib, "IMAP4_SSL", imaplib.IMAP4)
    monkeypatch.setattr(imap, "SOCKET_TIMEOUT_S", 0.5)
    monkeypatch.setattr(imap, "RECONNECT_DELAY_S", 0.05)


def test_speaks_imap(tmp_path: Path) -> None:
    server = TinyServer({3: mail("first"), 9: mail("second")})
    saved: list[str] = []
    _watch_until(server, saved, 2, tmp_path)
    assert saved == ["first", "second"]
    state = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert (state["last_uid"], state["uidvalidity"]) == (9, 42)


def test_lines_the_server_sends_unasked_do_not_lose_mail(tmp_path: Path) -> None:
    server = TinyServer({3: mail("first")}, chatter=True)
    saved: list[str] = []

    def more(content) -> None:
        if content.title == "first":
            server.mails[4] = mail("second", sender="Other <other@letters.example>")

    _watch_until(server, saved, 2, tmp_path, then=more)
    assert saved == ["first", "second"]


def test_a_connection_that_goes_silent_is_replaced(tmp_path: Path) -> None:
    server = TinyServer({1: mail("hello")}, mute_first=True)
    saved: list[str] = []
    _watch_until(server, saved, 1, tmp_path)
    assert saved == ["hello"]
    assert server.connections == 2
