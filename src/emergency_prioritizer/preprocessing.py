"""Conservative text normalization for short emergency messages."""

from __future__ import annotations

import html
import re

_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"(?<!\w)@\w+")
_HASHTAG_MARKER_PATTERN = re.compile(r"(?<!\w)#(?=\w)")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Normalize a message without discarding its semantic content.

    URLs and account handles are removed, while hashtag words, negation,
    urgency words, punctuation, and non-ASCII text are retained.
    Missing or non-string values become an empty string.
    """
    if not isinstance(text, str):
        return ""

    normalized = html.unescape(text)
    normalized = _URL_PATTERN.sub(" ", normalized)
    normalized = _MENTION_PATTERN.sub(" ", normalized)
    normalized = _HASHTAG_MARKER_PATTERN.sub("", normalized)
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()
