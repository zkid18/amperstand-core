from email.message import EmailMessage

from amperstand_core.converter import to_markdown
from amperstand_core.email_parser import _clean_markdown, extract_from_message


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


def test_a_layout_that_clips_its_content_is_not_hidden_text() -> None:
    result = _html('<div style="overflow: hidden">Preview line</div>'
                   '<div style="border-radius: 8px; overflow: hidden"><p>' + "Real text. " * 80 + "</p></div>"
                   '<div style="max-height: 0">Hidden</div>')
    assert "Real text." in result.content_markdown
    assert "Preview line" not in result.content_markdown and "Hidden" not in result.content_markdown


def test_the_date_is_in_utc_because_it_is_written_with_a_z() -> None:
    result = _html("<p>Hello</p>")
    assert result.captured_at.strftime("%Y-%m-%dT%H:%M:%SZ") == "2025-12-02T01:30:00Z"
    assert "captured: '2025-12-02T01:30:00Z'" in to_markdown(result)
