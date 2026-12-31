"""Detect whether an email is a newsletter vs personal mail, promo or notification.

Domain lists (newsletter, promo and notification domains) live in
data/newsletter_domains.yaml and are loaded via `newsletter_domains.load_domains()`
— editable by the user without code changes. See that module for override
semantics. `amperstand-admin classifier domains` prints what's currently in
effect.
"""

from __future__ import annotations

import re
from email.message import EmailMessage
from email.utils import collapse_rfc2231_value

from amperstand_core.newsletter_classifier import classify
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


def _match(msg: EmailMessage, domains) -> str | None:
    """`<listed domain> (<header>)` if the From or Return-Path address is in
    one of `domains` or a subdomain of it, else None."""
    for header_name in ("from", "return-path"):
        m = _EMAIL_RE.search(str(msg.get(header_name, "")))
        if m:
            domain = _domain_of(m.group(1))
            hits = [d for d in domains if domain == d or domain.endswith(f".{d}")]
            if hits:
                return f"{max(hits, key=len)} ({header_name})"
    return None


# Set by the service itself, whatever address it writes from.
_NOTIFICATION_HEADERS = ("x-github-reason", "x-gitlab-project", "x-jira-fingerprint")


def _is_invite(msg: EmailMessage) -> bool:
    """A calendar part that asks for an answer. An "add to calendar" file
    (method PUBLISH, or none) is not an invite."""
    for part in msg.walk():
        if part.get_content_type() == "text/calendar":
            method = collapse_rfc2231_value(part.get_param("method", "") or "")
            if method.strip().upper() == "REQUEST":
                return True
    return False


def is_newsletter(msg: EmailMessage) -> bool:
    """Is this email a newsletter worth keeping? See `verdict`."""
    return verdict(msg)[0]


def verdict(msg: EmailMessage, allowed: str | None = None) -> tuple[bool, str]:
    """(keep it?, why). The reason names a rule, and at most a listed domain
    and the header it was found in: nothing from the mail itself.

    `allowed` is the allowlist entry the sender matches, if any: an address,
    or `@domain`. In this order:
    - An allowlisted address, or a domain in the user's own
      `newsletter_domains` → keep.
    - A notification domain → reject.
    - An allowlisted `@domain` → keep.
    - A notification header, a calendar invite, a promo domain, noreply@ → reject.
    - A bundled newsletter platform domain → keep (Substack, Beehiiv, etc).
    - `List-Id` present → the classifier decides (TF-IDF + LogReg trained on
      LLM-bootstrapped labels), or the word count where it isn't available.
      A bare `List-Id` is not enough: every commercial mailing list sets one.
    - Anything else → reject.
    """
    domains = load_domains()
    if allowed and not allowed.startswith("@"):
        return True, "allowlisted address"
    if hit := _match(msg, domains.own_newsletter_domains):
        return True, f"your newsletter domain {hit}"
    if hit := _match(msg, domains.notification_domains):
        return False, f"notification domain {hit}"
    if allowed:
        return True, f"allowlisted domain {allowed}"
    for name in _NOTIFICATION_HEADERS:
        if msg.get(name):
            return False, f"notification header {name}"
    if _is_invite(msg):
        return False, "calendar invite"
    if hit := _match(msg, domains.promo_domains):
        return False, f"promo domain {hit}"
    if get_sender_email(msg).startswith(("noreply@", "no-reply@")):
        return False, "noreply address"
    if hit := _match(msg, domains.newsletter_domains):
        return True, f"newsletter platform {hit}"

    if msg.get("list-id"):
        text_body = _get_text_body(msg) or ""
        result = classify(get_sender_email(msg), str(msg.get("subject", "")), text_body)
        if result is not None:
            keep, p_keep = result
            return keep, "classifier" if p_keep is None else f"classifier, keep probability {p_keep:.2f}"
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
