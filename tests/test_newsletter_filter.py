from __future__ import annotations

import json
import logging
from email.message import EmailMessage
from pathlib import Path

import pytest

from amperstand_core import newsletter_classifier, newsletter_domains, newsletter_filter
from amperstand_core.mail_accounts import MailSettings
from amperstand_core.newsletter_filter import is_newsletter, verdict
from amperstand_core.server.admin_cli.commands.mail import chooser


@pytest.fixture(autouse=True)
def _no_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Everything that reaches the classifier is kept, so a skip is the rules' doing."""
    monkeypatch.setattr(newsletter_filter, "classify", lambda *a: (True, 0.9))
    monkeypatch.setenv("AMPERSTAND_DATA_DIR", str(tmp_path))
    newsletter_domains.reload()
    yield
    newsletter_domains.reload()


def own_lists(tmp_path: Path, text: str) -> None:
    f = tmp_path / ".classifier" / "newsletter_domains.yaml"
    f.parent.mkdir(exist_ok=True)
    f.write_text(text)
    newsletter_domains.reload()


def mail(sender: str, *, list_id: bool = True, calendar: str | None = None,
         return_path: str | None = None, **headers: str) -> EmailMessage:
    m = EmailMessage()
    m["From"], m["Subject"] = f"Someone <{sender}>", "A subject"
    if return_path:
        m["Return-Path"] = f"<{return_path}>"
    if list_id:
        m["List-Id"] = "<x.example>"
    for name, value in headers.items():
        m[name.replace("_", "-")] = value
    m.set_content("words " * 600)
    if calendar is not None:
        params = {"method": calendar} if calendar else {}
        m.add_attachment("BEGIN:VCALENDAR\nEND:VCALENDAR", subtype="calendar", params=params)
    return m


@pytest.mark.parametrize("msg, keep, reason", [
    (mail("notifications@github.com"), False, "notification domain github.com (from)"),
    (mail("info@meetup.com"), False, "notification domain meetup.com (from)"),
    (mail("support@luma.com"), False, "notification domain luma.com (from)"),
    (mail("events@acme.example", return_path="b@calendar.luma-mail.com"), False,
     "notification domain luma-mail.com (return-path)"),
    (mail("ci@git.corp.example", X_GitHub_Reason="review_requested"), False,
     "notification header x-github-reason"),
    (mail("gitlab@git.corp.example", X_GitLab_Project="app"), False, "notification header x-gitlab-project"),
    (mail("jira@corp.example", X_JIRA_FingerPrint="abc"), False, "notification header x-jira-fingerprint"),
    (mail("host@club.example", calendar="REQUEST"), False, "calendar invite"),
    (mail("no-reply@shop.example"), False, "noreply address"),
    (mail("no-reply@substack.com", list_id=False), False, "noreply address"),
    (mail("news@shop.example", return_path="b@send.klaviyomail.com"), False,
     "promo domain klaviyomail.com (return-path)"),
    (mail("ann@substack.com", list_id=False), True, "newsletter platform substack.com (from)"),
    (mail("ann@mail.beehiiv.com", list_id=False), True, "newsletter platform beehiiv.com (from)"),
    (mail("ann@letters.example"), True, "classifier, keep probability 0.90"),
    (mail("bob@people.example", list_id=False), False, "not a mailing list"),
])
def test_verdicts(msg: EmailMessage, keep: bool, reason: str) -> None:
    assert verdict(msg) == (keep, reason)
    assert is_newsletter(msg) is keep


@pytest.mark.parametrize("method", ["", "PUBLISH"])
def test_an_add_to_calendar_file_is_not_an_invite(method: str) -> None:
    assert verdict(mail("ann@substack.com", calendar=method)) == (True, "newsletter platform substack.com (from)")
    assert verdict(mail("news@letters.example", calendar=method))[1].startswith("classifier")


def test_a_domain_is_not_matched_by_its_last_letters() -> None:
    """`endswith` alone made notsubstack.com count as Substack."""
    assert verdict(mail("a@notsubstack.com", list_id=False)) == (False, "not a mailing list")
    assert verdict(mail("a@oogithub.com"))[1].startswith("classifier")


def test_your_own_lists_win(tmp_path: Path) -> None:
    own_lists(tmp_path, "newsletter_domains: [lu.ma, kellblog.com, club.example]\n"
                        "notification_domains: [events.example]\n")
    assert verdict(mail("a@lu.ma")) == (True, "your newsletter domain lu.ma (from)")
    assert verdict(mail("a@events.example")) == (False, "notification domain events.example (from)")
    # over the noreply, calendar and header rules too
    assert verdict(mail("noreply@kellblog.com")) == (True, "your newsletter domain kellblog.com (from)")
    assert verdict(mail("host@club.example", calendar="REQUEST"))[0]
    assert verdict(mail("ci@club.example", X_GitHub_Reason="mention"))[0]


def test_a_leading_dot_or_at_in_a_list_is_ignored(tmp_path: Path) -> None:
    own_lists(tmp_path, "newsletter_domains: [.paragraph.xyz]\nnotification_domains: ['@events.example']\n")
    assert verdict(mail("avc@newsletter.paragraph.xyz", list_id=False))[0]
    assert not verdict(mail("a@events.example"))[0]


def test_the_allowlist(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    (tmp_path / "state.json").write_text(json.dumps({"email_senders": [
        "blog@tomtunguz.com", "noreply@kellblog.com", "changelog@linear.app", "@github.com", "@club.example"]}))
    wanted = chooser(MailSettings(tmp_path), "main")
    # An address on it beats every rule, notification domains included.
    assert wanted(mail("blog@tomtunguz.com", list_id=False))
    assert wanted(mail("noreply@kellblog.com"))
    assert wanted(mail("changelog@linear.app"))
    # An @domain beats the calendar and header rules, not a notification domain.
    assert wanted(mail("host@club.example", calendar="REQUEST", X_GitHub_Reason="mention"))
    assert not wanted(mail("notifications@github.com"))
    assert "[main] skipped mail from notifications@github.com: notification domain github.com (from)" in caplog.text
    assert "A subject" not in caplog.text


class _Model:
    classes_ = ["KEEP", "SKIP"]

    def predict(self, x):
        return ["SKIP"]

    def predict_proba(self, x):
        return [[0.46, 0.54]]


def test_the_classifier_gives_its_keep_probability(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(newsletter_classifier, "_load_model", lambda: _Model())
    monkeypatch.setattr(newsletter_filter, "classify", newsletter_classifier.classify)
    assert verdict(mail("x@letters.example")) == (False, "classifier, keep probability 0.46")
    assert newsletter_classifier.predict_keep("x@letters.example", "s", "b") is False
