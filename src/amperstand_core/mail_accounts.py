"""The mail settings in `~/.amperstand/`.

`config.json` holds the accounts (`imap_accounts`, or the single `imap` of the
oldest layout). `state.json` holds the always-save senders (`email_senders`)
and the source of every mail saved (`captured`). These are the files and keys
of the `amperstand` CLI's `email` commands, so accounts set up with them work
here as they are.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

HOME = Path(".amperstand")


class MailSettings:
    """Safe to share between the threads that watch one mailbox each."""

    def __init__(self, directory: Path | None = None) -> None:
        directory = directory or Path.home() / HOME
        self._config = directory / "config.json"
        self._state = directory / "state.json"
        self._lock = threading.Lock()

    def accounts(self) -> list[dict]:
        config = _load(self._config)
        accounts = list(config.get("imap_accounts") or [])
        single = config.get("imap")  # the shape before several accounts were possible
        if single and all(a.get("email") != single.get("email") for a in accounts):
            accounts.append(single)
        return [{"port": 993, "mailbox": "INBOX", **a, "name": a.get("name") or a["email"]}
                for a in accounts]

    def put_account(self, account: dict) -> None:
        """Add an account, or replace the one with the same address."""
        self._write_accounts([a for a in self.accounts() if a["email"] != account["email"]] + [account])

    def remove_account(self, email: str) -> bool:
        before = self.accounts()
        after = [a for a in before if a["email"] != email]
        if len(after) == len(before):
            return False
        self._write_accounts(after)
        return True

    def _write_accounts(self, accounts: list[dict]) -> None:
        config = _load(self._config)
        config["imap_accounts"] = accounts
        config.pop("imap", None)
        _dump(self._config, config)

    def allowlist_entry(self, sender: str) -> str | None:
        """The allowlist entry for this address: the address itself, or its
        `@domain`. None if neither is on the list."""
        sender = sender.lower()
        allowed = self.allowed_senders()
        if sender in allowed:
            return sender
        return next((s for s in allowed if s.startswith("@") and sender.endswith(s)), None)

    def always_saved(self, sender: str) -> bool:
        """Is the address, or its `@domain`, on the allowlist?"""
        return self.allowlist_entry(sender) is not None

    def allowed_senders(self) -> list[str]:
        return [s.lower() for s in _load(self._state).get("email_senders", [])]

    def allow(self, sender: str) -> bool:
        """Put an address or `@domain` on the allowlist. False if it was there."""
        return self._change_allowlist(sender.strip().lower(), add=True)

    def disallow(self, sender: str) -> bool:
        """Take an address or `@domain` off the allowlist. False if it wasn't there."""
        return self._change_allowlist(sender.strip().lower(), add=False)

    def _change_allowlist(self, sender: str, *, add: bool) -> bool:
        with self._lock:
            state = _load(self._state)
            allowed = [s.lower() for s in state.get("email_senders", [])]
            if (sender in allowed) == add:
                return False
            state["email_senders"] = allowed + [sender] if add else [s for s in allowed if s != sender]
            _dump(self._state, state)
            return True

    def is_saved(self, source: str) -> bool:
        with self._lock:
            return source in _load(self._state).get("captured", [])

    def mark_saved(self, source: str) -> None:
        with self._lock:
            state = _load(self._state)
            saved = state.setdefault("captured", [])
            if source not in saved:
                saved.append(source)
                _dump(self._state, state)


def _load(path: Path) -> dict:
    """A damaged file is an error, not an empty one: writing over it would
    lose the accounts."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # holds passwords
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
