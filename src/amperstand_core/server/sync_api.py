"""GET /sync/status — is every source still bringing things in?

Mailboxes are watched by another process, which leaves its state on disk
(`amperstand_core.mail_state`); feeds are in the feed registry; for everything
else the only sign of life is the date of the newest doc.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from amperstand_core.mail_state import health, read_all
from amperstand_core.store import MarkdownStore

from amperstand_core.server.feed_api.router import FeedListItem, _registry
from amperstand_core.server.vault_api.auth import require_api_key
from amperstand_core.server.vault_api.store_factory import get_store

router = APIRouter(prefix="/sync", tags=["sync"], dependencies=[Depends(require_api_key)])


class GaveUpMail(BaseModel):
    uid: int
    sent: str | None = None
    error: str | None = None
    at: str | None = None


class MailboxStatus(BaseModel):
    account: str
    server: str
    mailbox: str
    state: str  # ok | quiet | failing | stopped; see mail_state.health
    last_check_at: str | None = None
    last_message_at: str | None = None
    last_saved_at: str | None = None
    last_error: str | None = None
    last_error_at: str | None = None
    to_retry: int = 0
    """Mail not saved yet that will be tried again, `waiting` included."""
    waiting: int = 0
    """Of those, mail waiting out a timeout or a server error."""
    gave_up: int = 0
    gave_up_mail: list[GaveUpMail] = []
    """The latest mail given up, by UID."""


class TypeStatus(BaseModel):
    type: str | None
    docs: int
    last_captured: str


class SyncStatus(BaseModel):
    mailboxes: list[MailboxStatus]
    feeds: list[FeedListItem]
    types: list[TypeStatus]


def _store_dep() -> MarkdownStore:
    return get_store()


@router.get("/status", response_model=SyncStatus)
def sync_status(store: Annotated[MarkdownStore, Depends(_store_dep)]) -> SyncStatus:
    """Every source with the last time it was checked and brought something."""
    return SyncStatus(
        mailboxes=[
            MailboxStatus(
                account=s.account, server=s.server, mailbox=s.mailbox, state=health(s),
                last_check_at=s.last_check_at, last_message_at=s.last_message_at,
                last_saved_at=s.last_saved_at, last_error=s.last_error,
                last_error_at=s.last_error_at, to_retry=len(set(s.retry) | set(s.waiting)),
                waiting=len(s.waiting), gave_up=s.gave_up,
                gave_up_mail=[GaveUpMail(uid=int(uid), **g) for uid, g in s.gave_up_mail.items()],
            )
            for s in read_all()
        ],
        feeds=[FeedListItem(**row) for row in _registry().list()],
        types=[
            TypeStatus(type=t, docs=n, last_captured=last) for t, n, last in store.newest_by_type()
        ],
    )
