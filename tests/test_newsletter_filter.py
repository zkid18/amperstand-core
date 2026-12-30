from __future__ import annotations

from email.message import EmailMessage
from pathlib import Path

import pytest

from amperstand_core import newsletter_domains, newsletter_filter
from amperstand_core.mail_accounts import MailSettings
from amperstand_core.newsletter_filter import is_newsletter, verdict
from amperstand_core.server.admin_cli.commands.mail import chooser


@pytest.fixture(autouse=True)
def _no_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Everything that reaches the classifier is kept, so a skip is the rules' doing."""
    monkeypatch.setattr(newsletter_filter, "predict_keep", lambda *a: True)
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    newsletter_domains.reload()
    yield
    newsletter_domains.reload()


def mail(sender: str, *, list_id: bool = True, calendar: bool = False, **headers: str) -> EmailMessage:
    m = EmailMessage()
    m["From"], m["Subject"] = f"Someone <{sender}>", "A subject"
    if list_id:
        m["List-Id"] = "<x.example>"
    for name, value in headers.items():
        m[name.replace("_", "-")] = value
    m.set_content("words " * 600)
    if calendar:
        m.add_attachment("BEGIN:VCALENDAR\nEND:VCALENDAR", subtype="calendar")
    return m


@pytest.mark.parametrize("msg, keep, reason", [
    (mail("notifications@github.com"), False, "notification (sender's domain)"),
    (mail("info@meetup.com"), False, "notification (sender's domain)"),
    (mail("ci@git.corp.example", X_GitHub_Reason="review_requested"), False, "notification (x-github-reason)"),
    (mail("host@club.example", calendar=True), False, "calendar invite"),
    (mail("no-reply@shop.example"), False, "noreply address"),
    (mail("ann@substack.com", list_id=False), True, "newsletter platform"),
    (mail("ann@mail.substack.com", list_id=False), True, "newsletter platform"),
    (mail("ann@letters.example"), True, "classifier"),
    (mail("bob@people.example", list_id=False), False, "not a mailing list"),
])
def test_verdicts(msg: EmailMessage, keep: bool, reason: str) -> None:
    assert verdict(msg) == (keep, reason)
    assert is_newsletter(msg) is keep


def test_a_domain_is_not_matched_by_its_last_letters() -> None:
    """`endswith` alone made notsubstack.com count as Substack."""
    assert verdict(mail("a@notsubstack.com", list_id=False)) == (False, "not a mailing list")
    assert verdict(mail("a@oogithub.com")) == (True, "classifier")


def test_your_own_lists_win(tmp_path: Path) -> None:
    f = tmp_path / ".classifier" / "newsletter_domains.yaml"
    f.parent.mkdir()
    f.write_text("newsletter_domains: [lu.ma]\nnotification_domains: [club.example]\n")
    newsletter_domains.reload()
    assert verdict(mail("a@lu.ma")) == (True, "newsletter platform")
    assert verdict(mail("a@club.example")) == (False, "notification (sender's domain)")


def test_the_allowlist_keeps_newsletters_but_not_notifications(tmp_path: Path) -> None:
    settings = MailSettings(tmp_path)
    (tmp_path / "state.json").write_text('{"email_senders": ["notifications@github.com", "@people.example"]}')
    wanted = chooser(settings, "main")
    assert wanted(mail("bob@people.example", list_id=False))
    assert not wanted(mail("notifications@github.com"))
