"""Detect whether an email is a newsletter vs personal mail or promo.

Domain lists (NEWSLETTER_DOMAINS, PROMO_DOMAINS) live in
data/newsletter_domains.yaml and are loaded via `newsletter_domains.load_domains()`
— editable by the user without code changes. See that module for override
semantics. `amperstand-admin classifier domains` prints what's currently in
effect.
"""

from __future__ import annotations

import re
from email.message import EmailMessage

from amperstand_core.newsletter_classifier import predict_keep
from amperstand_core.newsletter_domains import load_domains

MIN_WORD_COUNT = 500

_EMAIL_RE = re.compile(r"<?\s*([^<>\s]+@[^<>\s]+)\s*>?")


def get_sender_email(msg: EmailMessage) -> str:
    """Extract bare email address from From header."""
    from_header = str(msg.get("from", ""))
    m = _EMAIL_RE.search(from_header)
    if m:
        return m.group(1).lower()
    return from_header.strip().lower()


def _domain_of(address: str) -> str:
    """Return the domain part of an email address."""
    _, _, domain = address.partition("@")
    return domain.lower()


def _matches_domain_set(msg: EmailMessage, domains) -> bool:
    """Check if Return-Path or From domain is in the given set."""
    for header_name in ("return-path", "from"):
        value = str(msg.get(header_name, ""))
        m = _EMAIL_RE.search(value)
        if m:
            domain = _domain_of(m.group(1))
            if any(domain == d or domain.endswith(f".{d}") for d in domains):
                return True
    return False


# Set by the service itself, whatever address it writes from.
_NOTIFICATION_HEADERS = ("x-github-reason", "x-gitlab-project", "x-jira-fingerprint")


def notification_reason(msg: EmailMessage) -> str | None:
    """Why this is a notification or an invite, or None if it is neither."""
    for name in _NOTIFICATION_HEADERS:
        if msg.get(name):
            return f"notification ({name})"
    if _matches_domain_set(msg, load_domains().notification_domains):
        return "notification (sender's domain)"
    if any(part.get_content_type() == "text/calendar" for part in msg.walk()):
        return "calendar invite"
    return None


def is_newsletter(msg: EmailMessage) -> bool:
    """Is this email a newsletter worth keeping? See `verdict`."""
    return verdict(msg)[0]


def verdict(msg: EmailMessage) -> tuple[bool, str]:
    """(keep it?, why), without anything from the mail in the reason.

    A bare `List-Id` header is not enough: every commercial mailing list sets
    one. So, in this order:
    - Notifications and invites, promo domains, noreply@ → reject.
    - Known newsletter platform domain → keep (Substack, Beehiiv, etc).
    - `List-Id` present → the classifier decides (TF-IDF + LogReg trained on
      LLM-bootstrapped labels), or the word count where it isn't available.
    - Anything else → reject. A sender can be put on the allowlist by hand.
    """
    sender = get_sender_email(msg)
    domains = load_domains()

    notification = notification_reason(msg)
    if notification:
        return False, notification
    if _matches_domain_set(msg, domains.promo_domains):
        return False, "promo domain"
    if sender.startswith(("noreply@", "no-reply@")):
        return False, "noreply address"
    if _matches_domain_set(msg, domains.newsletter_domains):
        return True, "newsletter platform"

    if msg.get("list-id"):
        text_body = _get_text_body(msg) or ""
        keep = predict_keep(sender, str(msg.get("subject", "")), text_body)
        if keep is not None:
            return keep, "classifier"
        keep = len(text_body.split()) >= MIN_WORD_COUNT
        return keep, "mailing list, long" if keep else "mailing list, short"
    return False, "not a mailing list"


def _get_text_body(msg: EmailMessage) -> str | None:
    """Extract plain text body for word-count heuristic."""
    if msg.get_content_type() == "text/plain":
        try:
            return msg.get_content()
        except Exception:
            return None

    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                try:
                    return part.get_content()
                except Exception:
                    return None
    return None
