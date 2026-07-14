"""Tests for text normalization and chunking (no LLM required)."""
from src.preprocess import chunk_text, normalize_text


def test_normalize_collapses_whitespace():
    raw = "This   is\t\ta   test.\n\n\n\nNext paragraph."
    out = normalize_text(raw)
    assert "   " not in out
    assert "\n\n\n" not in out
    assert "This is a test." in out


def test_normalize_fixes_smart_quotes_and_dashes():
    raw = "\u201cHello\u201d \u2013 it\u2019s fine."
    out = normalize_text(raw)
    assert '"Hello"' in out
    assert "it's fine" in out


def test_normalize_rejoins_hyphenated_linebreaks():
    raw = "confiden-\ntiality"
    assert normalize_text(raw) == "confidentiality"


def test_normalize_handles_empty():
    assert normalize_text("") == ""


def test_chunk_short_text_single_chunk():
    text = "short text"
    assert chunk_text(text, max_chars=100) == ["short text"]


def test_chunk_empty_returns_empty_list():
    assert chunk_text("", max_chars=100) == []


def test_chunk_splits_long_text():
    para = "A" * 50
    text = "\n\n".join([para] * 10)  # 10 paragraphs
    chunks = chunk_text(text, max_chars=120, overlap=0)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_chunk_hard_splits_oversized_paragraph():
    text = "B" * 500
    chunks = chunk_text(text, max_chars=100, overlap=0)
    assert len(chunks) >= 5
