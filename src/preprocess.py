"""Text normalization and chunking utilities."""
from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str) -> str:
    """Clean up raw extracted contract text.

    - Normalizes unicode (curly quotes, ligatures, etc.).
    - Collapses excessive whitespace and blank lines.
    - Removes common PDF artifacts (form-feed, hyphenated line breaks).
    """
    if not text:
        return ""

    # Normalize unicode to a canonical form.
    text = unicodedata.normalize("NFKC", text)

    # Standardize quotes and dashes.
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\u00a0": " ",  # non-breaking space
        "\x0c": "\n",   # form feed (page break)
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Re-join words split across line breaks by hyphenation: "confiden-\ntiality".
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    # Collapse runs of spaces/tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Collapse 3+ newlines into a double newline (paragraph break).
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip trailing spaces on each line.
    text = "\n".join(line.strip() for line in text.split("\n"))

    return text.strip()


def chunk_text(text: str, max_chars: int, overlap: int = 0) -> list[str]:
    """Split text into overlapping chunks that respect paragraph boundaries.

    Falls back to hard character splits only when a single paragraph exceeds
    ``max_chars``.
    """
    if len(text) <= max_chars:
        return [text] if text else []

    paragraphs = text.split("\n\n")
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            # Flush current buffer, then hard-split the oversized paragraph.
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(para), max_chars - overlap):
                chunks.append(para[i : i + max_chars])
            continue

        if len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}" if current else para
        else:
            chunks.append(current)
            # Start new chunk with overlap tail from previous chunk for context.
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}" if tail else para

    if current:
        chunks.append(current)

    return chunks
