"""Exceptions raised by the search module."""

from __future__ import annotations


class SearchError(Exception):
    """Base class for search-related errors (bad query, index failure, etc.)."""


class NoSearchableWords(SearchError):
    """The query has text, but no word the keyword index can look for
    (only emoji or punctuation, say). Hybrid search answers it from
    vectors alone."""
