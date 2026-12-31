"""An in-memory IMAP server with the calls the watcher makes."""

from __future__ import annotations

import imaplib
from email.message import EmailMessage


def mail(subject: str, *, sender: str = "News <news@letters.example>",
         date: str = "Mon, 01 Dec 2025 09:00:00 +0000", body: str = "Hello there") -> bytes:
    m = EmailMessage()
    m["From"], m["Subject"], m["Date"] = sender, subject, date
    m["Message-ID"] = f"<{subject.replace(' ', '-')}@letters.example>"
    m.set_content(body)
    return m.as_bytes()


class FakeMailbox:
    """Shared by every connection to it, as on a real server."""

    def __init__(self) -> None:
        self.mails: dict[int, bytes] = {}
        self.seen: set[int] = set()
        self.validity = 7
        self.next_uid = 1
        self.connects = 0
        self.fetched: list[int] = []
        self.searches: list[str] = []
        self.fail_connect: list[Exception] = []
        self.fail_noop: list[Exception] = []
        self.fail_fetch: list[Exception] = []

    def add(self, subject: str, *, read: bool = False, **kw) -> int:
        uid = self.next_uid
        self.next_uid += 1
        self.mails[uid] = mail(subject, **kw)
        if read:
            self.seen.add(uid)
        return uid

    def connection(self, host: str, port: int, timeout: float | None = None) -> FakeConnection:
        self.connects += 1
        self.timeout = timeout
        if self.fail_connect:
            raise self.fail_connect.pop(0)
        return FakeConnection(self)


class FakeConnection:
    def __init__(self, box: FakeMailbox) -> None:
        self.box = box

    def login(self, user: str, password: str):
        return "OK", [b""]

    def select(self, name: str):
        return "OK", [b"1"]

    def response(self, code: str):
        return code, [str(self.box.validity).encode()]

    def noop(self):
        if self.box.fail_noop:
            raise self.box.fail_noop.pop(0)
        return "OK", [b""]

    def logout(self):
        return "BYE", [b""]

    def close(self):
        return "OK", [b""]

    # Sequence numbers are UIDs here, which is enough for `fetch_unseen`.
    def search(self, charset, criterion: str):
        return self.uid("SEARCH", charset, criterion)

    def fetch(self, num, parts: str):
        return self.uid("FETCH", num, parts)

    def store(self, num, op: str, flags: str):
        return self.uid("STORE", num, op, flags)

    def uid(self, command: str, *args):
        box = self.box
        if command == "SEARCH":
            crit = args[-1]
            box.searches.append(crit)
            uids = sorted(box.mails)
            if crit == "UID *":
                uids = uids[-1:]
            elif crit.startswith("UID "):
                start = int(crit[4:].split(":")[0])
                uids = [u for u in uids if u >= start] or uids[-1:]
            elif "UNSEEN" in crit:
                uids = [u for u in uids if u not in box.seen]
            elif not crit.startswith("SINCE"):
                raise imaplib.IMAP4.error(f"unexpected {crit}")
            return "OK", [" ".join(map(str, uids)).encode()]
        uid = int(args[0])
        if command == "FETCH":
            assert "PEEK" in args[1], "fetching must not mark mail as read"
            if box.fail_fetch:
                raise box.fail_fetch.pop(0)
            box.fetched.append(uid)
            if uid not in box.mails:
                return "OK", [None]
            return "OK", [(b"1 (UID", box.mails[uid]), b")"]
        if command == "STORE":
            box.seen.add(uid)
            return "OK", [b""]
        raise AssertionError(command)
