import time
from datetime import datetime, timezone
from email.message import EmailMessage

import pytest

from amperstand_core import email_parser
from amperstand_core.converter import to_markdown
from amperstand_core.email_parser import _clean_markdown, _parse_date, extract_from_message


def test_view_in_browser_preheader_does_not_discard_body() -> None:
    markdown = """[View in browser](https://example.com/view)

The paid newsletter body starts here.

And continues here.
"""

    assert _clean_markdown(markdown) == (
        "The paid newsletter body starts here.\n\nAnd continues here."
    )


def test_view_this_email_after_banner_does_not_discard_body() -> None:
    markdown = """![](https://example.com/banner.png)

[View this email](https://example.com/view)

The newsletter body starts here.
"""

    assert _clean_markdown(markdown) == (
        "![](https://example.com/banner.png)\n\nThe newsletter body starts here."
    )


def test_real_footer_marker_still_discards_footer() -> None:
    markdown = """The newsletter body.

[Unsubscribe](https://example.com/unsubscribe)

123 Example Street
"""

    assert _clean_markdown(markdown) == "The newsletter body."


def test_plain_text_fallback_when_html_cleans_to_empty() -> None:
    message = EmailMessage()
    message["Subject"] = "Newsletter"
    message["From"] = "Writer <writer@example.com>"
    message.set_content("The complete plain-text newsletter body.")
    message.add_alternative(
        '<html><body><a href="https://example.com">View in browser</a></body></html>',
        subtype="html",
    )

    result = extract_from_message(message)

    assert result.content_markdown == "The complete plain-text newsletter body."


def test_an_unsubscribe_link_on_top_does_not_discard_the_article() -> None:
    article = "\n\n".join(["A paragraph of the article."] * 60)
    markdown = f"[Unsubscribe](https://example.com/u) | [Preferences](https://example.com/p)\n\n{article}"
    assert _clean_markdown(markdown) == article


def test_an_article_about_unsubscribing_is_kept_whole() -> None:
    paragraph = "Half of the readers who " + "really " * 40 + "wanted to unsubscribe never did."
    article = "\n\n".join([paragraph, "Short aside: you can unsubscribe.", *["More text here."] * 100])
    cleaned = _clean_markdown(article + "\n\n[Unsubscribe](https://example.com/u)\n\n1 Example Street")
    assert paragraph in cleaned and cleaned.count("More text here.") == 100
    assert "Example Street" not in cleaned and "[Unsubscribe]" not in cleaned


def test_a_long_footer_after_a_long_article_is_still_dropped() -> None:
    article = "\n\n".join(["Some words of the article itself."] * 200)
    footer = "You are receiving this because you signed up.\n\n" + "Legal text about us. " * 60
    assert _clean_markdown(f"{article}\n\n{footer}") == article


def _html(body: str, date: str = "Mon, 01 Dec 2025 22:30:00 -0300"):
    message = EmailMessage()
    message["Subject"], message["From"], message["Date"] = "News", "Writer <writer@example.com>", date
    message.set_content("plain")
    message.add_alternative(f"<html><body>{body}</body></html>", subtype="html")
    return extract_from_message(message)


def test_rounded_cards_are_kept() -> None:
    cards = "".join(
        f'<div style="border-radius: 8px; overflow: hidden"><h3>Story {i}</h3>'
        f"<p>A short summary of story {i}.</p></div>"
        for i in range(8)
    )
    text = _html(f'<div style="overflow: hidden; border-radius: 12px">{cards}</div>').content_markdown
    assert all(f"A short summary of story {i}." in text for i in range(8))


FILLER = " ".join(["\u034f\u200c\u00a0"] * 120)


@pytest.mark.parametrize("style", [
    "display: none",
    "max-height: 0px; overflow: hidden",
    "visibility: hidden",
    "opacity: 0; color: transparent",
    "height: 0; overflow: hidden",
    "max-width: 0; overflow: hidden",
    "font-size: 0; line-height: 0; color: transparent",
])
def test_a_hidden_preview_is_dropped(style: str) -> None:
    pixel = '<img src="https://t.example.com/o.gif" width="1" height="1">'
    text = _html(f'<div style="{style}">Secret preview {FILLER}{pixel}</div>'
                 "<p>The article itself.</p>").content_markdown
    assert text == "The article itself."


def test_layout_cells_at_font_size_zero_keep_their_text_and_pictures() -> None:
    text = _html(
        '<table><tr><td style="font-size: 0px; padding: 10px 25px">'
        '<div style="font-family: Arial; font-size: 16px">Column text.</div></td></tr>'
        '<tr><td style="font-size: 0px"><img src="https://cdn.example.com/photo.jpg" alt="Photo" width="550"></td></tr>'
        '<tr><td style="font-size: 0" class="sized-by-stylesheet"><p>' + "Long text. " * 70 + "</p></td></tr></table>"
    ).content_markdown
    assert "Column text." in text and "photo.jpg" in text and text.count("Long text.") == 70


def test_promotions_after_the_article_are_dropped() -> None:
    article = "\n\n".join(["A sentence of the article, eight words long."] * 50)
    promos = "\n\n".join(["From our partners: [another newsletter](https://p.example.com) you may like."] * 25)
    footer = "[Unsubscribe](https://example.com/u) | [Manage preferences](https://example.com/p)\n\n123 Main Street"
    markdown = f"{article}\n\nYou are receiving this because you subscribed.\n\n{promos}\n\n{footer}"
    assert _clean_markdown(markdown) == article


def test_a_mention_of_unsubscribing_past_the_middle_keeps_the_rest() -> None:
    first = "\n\n".join(["First part of the article, with eight words."] * 45)
    rest = "\n\n".join(["Second part of the article, eight words too."] * 40)
    markdown = f"{first}\n\nMost readers who unsubscribe do it in week one.\n\n{rest}\n\n[Unsubscribe](https://u.example.com)"
    assert _clean_markdown(markdown) == f"{first}\n\n{rest}"


def test_a_heading_about_unsubscribing_is_part_of_the_article() -> None:
    body = "\n\n".join(["A paragraph of the article, about ten words long here."] * 80)
    tail = "\n\n".join(["The final section goes on for ten more words."] * 20)
    markdown = f"{body}\n\n## Why readers unsubscribe\n\n{tail}\n\n[Unsubscribe](https://u.example.com)"
    assert _clean_markdown(markdown) == f"{body}\n\n## Why readers unsubscribe\n\n{tail}"


def test_the_footer_scan_counts_each_line_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # A digest with an unsubscribe link under every item. Counting the words
    # before and after each link again made this take tens of seconds.
    lines = []
    for i in range(3000):
        lines += [f"Item {i}: " + "word " * 40, f"[Unsubscribe from this topic](https://x.example.com/{i})"]
    markdown = "\n\n".join(lines)
    counted = []
    count_words = email_parser._count_words
    monkeypatch.setattr(email_parser, "_count_words", lambda text: counted.append(1) or count_words(text))

    started = time.perf_counter()
    _clean_markdown(markdown)
    assert len(counted) == len(markdown.split("\n"))
    assert time.perf_counter() - started < 2


def test_the_date_is_in_utc_because_it_is_written_with_a_z() -> None:
    result = _html("<p>Hello</p>")
    assert result.captured_at.strftime("%Y-%m-%dT%H:%M:%SZ") == "2025-12-02T01:30:00Z"
    assert "captured: '2025-12-02T01:30:00Z'" in to_markdown(result)


@pytest.mark.parametrize("header, expected", [
    ("Mon, 01 Dec 2025 22:30:00 +0530", "2025-12-01T17:00:00Z"),
    ("Mon, 01 Dec 2025 22:30:00 -0000", "2025-12-01T22:30:00Z"),
    ("Mon, 01 Dec 2025 22:30:00 EST", "2025-12-02T03:30:00Z"),
    ("Mon, 01 Dec 2025 22:30:00", "2025-12-01T22:30:00Z"),
])
def test_dates_are_read_as_utc(header: str, expected: str) -> None:
    parsed = _parse_date(header)
    assert parsed.utcoffset().total_seconds() == 0
    assert parsed.strftime("%Y-%m-%dT%H:%M:%SZ") == expected


@pytest.mark.parametrize("header", ["", "not a date", "Mon, 99 Foo 2025"])
def test_a_missing_or_broken_date_is_the_time_it_was_read(header: str) -> None:
    parsed = _parse_date(header)
    assert parsed.tzinfo is not None
    assert abs((datetime.now(timezone.utc) - parsed).total_seconds()) < 60
