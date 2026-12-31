from emergency_prioritizer.preprocessing import clean_text


def test_clean_text_preserves_urgency_negation_and_hashtag_words() -> None:
    cleaned = clean_text("MAYDAY! #FloodRescue: do NOT enter @dispatch")

    assert cleaned == "MAYDAY! FloodRescue: do NOT enter"


def test_clean_text_removes_urls_and_decodes_html() -> None:
    cleaned = clean_text("Help &amp; supplies at https://example.test/rescue now")

    assert cleaned == "Help & supplies at now"


def test_clean_text_normalizes_whitespace_and_keeps_unicode() -> None:
    assert clean_text("  SOS\nCaf\u00e9   team  ") == "SOS Caf\u00e9 team"


def test_clean_text_handles_missing_empty_and_non_string_values() -> None:
    assert clean_text(None) == ""
    assert clean_text("") == ""
    assert clean_text(42) == ""
